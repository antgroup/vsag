// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <future>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "algorithm/mci/mci_builder.h"
#include "algorithm/mci/mci_coverage.h"
#include "algorithm/mci/mci_local_builder.h"
#include "algorithm/mci/mci_runner.h"
#include "algorithm/mci/mci_seed_clique.h"
#include "analyzer/hgraph_analyzer.h"
#include "datacell/clique_datacell.h"
#include "hgraph.h"
#include "hgraph_component_names.h"
#include "impl/allocator/default_allocator.h"
#include "impl/allocator/safe_allocator.h"
#include "index/index_impl.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "storage/chunked_manifest.h"
#include "storage/serialization.h"
#include "unittest.h"
#include "vsag/attribute.h"
#include "vsag/bitset.h"
#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/filter.h"
#include "vsag/serialize_writer.h"

namespace vsag {

/// Test-only hook: expose the MCI companion so a case can install a known clique topology
/// instead of depending on the heuristic clique construction.
struct HGraphMCITestAccess {
    static CliqueDataCellPtr
    GetCliques(const HGraph& index) {
        return index.mci_cliques_;
    }

    static CliqueDataCellPtr
    GetCliques(const IndexPtr& index) {
        const auto wrapper = std::dynamic_pointer_cast<IndexImpl<HGraph>>(index);
        return std::dynamic_pointer_cast<HGraph>(wrapper->GetInnerIndex())->mci_cliques_;
    }
};

}  // namespace vsag

namespace {

// Observe the actual candidate-search entry used by both insertion and deletion repair.
class SearchCountingMCIHGraph : public vsag::HGraph {
public:
    using vsag::HGraph::HGraph;

    vsag::DatasetPtr
    KnnSearch(const vsag::DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const vsag::FilterPtr& filter) const override {
        INFO(parameters);
        const auto params = vsag::JsonType::Parse(parameters);
        // GetStats may also invoke public search to analyze the quantizer.
        if (params["hgraph"].Contains("use_mci")) {
            ++candidate_searches;
            REQUIRE_FALSE(params["hgraph"]["use_mci"].GetBool());
            REQUIRE(params["hgraph"]["ef_search"].GetInt() >= 100);
            if (fail_candidate_search) {
                throw std::bad_alloc();
            }
        }
        return vsag::HGraph::KnnSearch(query, k, parameters, filter);
    }

    mutable uint64_t candidate_searches{0};
    bool fail_candidate_search{false};
};

class Int8QueryCheckingHGraph : public vsag::HGraph {
public:
    using vsag::HGraph::HGraph;

    vsag::DatasetPtr
    KnnSearch(const vsag::DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const vsag::FilterPtr& filter) const override {
        // Build also calls this override from MCI workers. Catch2 assertions and the
        // query counter are only safe here once the serial analyzer checks begin.
        if (not inspect_queries) {
            return vsag::HGraph::KnnSearch(query, k, parameters, filter);
        }
        REQUIRE(query->GetFloat32Vectors() == nullptr);
        REQUIRE(query->GetInt8Vectors() != nullptr);
        const auto dim = static_cast<uint64_t>(query->GetDim());
        bool matches = false;
        for (uint64_t offset = 0; offset < expected_vectors.size(); offset += dim) {
            matches |= std::equal(query->GetInt8Vectors(),
                                  query->GetInt8Vectors() + dim,
                                  expected_vectors.data() + offset);
        }
        REQUIRE(matches);
        ++queries;
        return vsag::HGraph::KnnSearch(query, k, parameters, filter);
    }

    bool inspect_queries{false};
    std::vector<int8_t> expected_vectors;
    mutable uint64_t queries{0};
};

class HalfRatioAllValidFilter : public vsag::Filter {
public:
    explicit HalfRatioAllValidFilter(const std::vector<int64_t>& ids) : ids_(ids) {
    }

    bool
    CheckValid(int64_t id) const override {
        return std::find(ids_.begin(), ids_.end(), id) != ids_.end();
    }

    float
    ValidRatio() const override {
        return 0.5F;
    }

    void
    GetValidIds(const int64_t** valid_ids, int64_t& count) const override {
        *valid_ids = ids_.data();
        count = static_cast<int64_t>(ids_.size());
    }

private:
    std::vector<int64_t> ids_;
};

class CountingValidIdsFilter : public HalfRatioAllValidFilter {
public:
    explicit CountingValidIdsFilter(const std::vector<int64_t>& ids)
        : HalfRatioAllValidFilter(ids) {
    }

    bool
    CheckValid(int64_t id) const override {
        check_count_.fetch_add(1, std::memory_order_relaxed);
        return HalfRatioAllValidFilter::CheckValid(id);
    }

    [[nodiscard]] uint64_t
    CheckCount() const {
        return check_count_.load(std::memory_order_relaxed);
    }

private:
    mutable std::atomic<uint64_t> check_count_{0};
};

class CallbackOnlyFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t id) const override {
        return id >= 0;
    }

    float
    ValidRatio() const override {
        return 0.5F;
    }
};

// Keeps the `valid_count` labels that start at `first_label` and, when requested, also exposes a
// dense bitmap whose valid inner ids are given by `bitmap_valid_ids`. The two sets are only the same
// object when labels and inner ids coincide.
class RangeBitmapFilter : public vsag::Filter {
public:
    RangeBitmapFilter(int64_t first_label,
                      int64_t total,
                      int64_t valid_count,
                      const std::vector<int64_t>& bitmap_valid_ids,
                      bool expose_bitmap)
        : first_label_(first_label),
          valid_count_(valid_count),
          bitmap_(static_cast<uint64_t>(total), 0),
          expose_bitmap_(expose_bitmap) {
        valid_ids_.resize(static_cast<uint64_t>(valid_count));
        std::iota(valid_ids_.begin(), valid_ids_.end(), first_label_);
        for (auto id : bitmap_valid_ids) {
            if (id >= 0 and id < total) {
                bitmap_[static_cast<uint64_t>(id)] = 1;
            }
        }
    }

    bool
    CheckValid(int64_t id) const override {
        return id >= first_label_ and id < first_label_ + valid_count_;
    }

    float
    ValidRatio() const override {
        return static_cast<float>(valid_count_) / static_cast<float>(bitmap_.size());
    }

    void
    GetValidIds(const int64_t** valid_ids, int64_t& count) const override {
        *valid_ids = valid_ids_.data();
        count = static_cast<int64_t>(valid_ids_.size());
    }

    [[nodiscard]] const uint8_t*
    GetValidBitmap(uint64_t* size) const override {
        if (not expose_bitmap_) {
            if (size != nullptr) {
                *size = 0;
            }
            return nullptr;
        }
        if (size != nullptr) {
            *size = bitmap_.size();
        }
        return bitmap_.data();
    }

private:
    int64_t first_label_{0};
    int64_t valid_count_{0};
    std::vector<int64_t> valid_ids_;
    std::vector<uint8_t> bitmap_;
    bool expose_bitmap_{false};
};

// Inject at each allocation ordinal until the operation succeeds, not at a byte limit.
class FlushFailureAllocator : public vsag::DefaultAllocator {
public:
    void*
    Allocate(uint64_t bytes) override {
        if (remaining == 0) {
            throw std::bad_alloc();
        }
        if (remaining > 0) {
            --remaining;
        }
        return vsag::DefaultAllocator::Allocate(bytes);
    }

    int64_t remaining{-1};
};

struct TestEdge {
    uint32_t u{0};
    uint32_t v{0};
};

class WorkerFailAllocator : public vsag::Allocator {
public:
    WorkerFailAllocator() : owner_(std::this_thread::get_id()) {
    }

    std::string
    Name() override {
        return "worker-fail-allocator";
    }

    void*
    Allocate(uint64_t size) override {
        if (std::this_thread::get_id() != owner_) {
            throw std::bad_alloc();
        }
        auto* result = std::malloc(size);
        if (result == nullptr) {
            throw std::bad_alloc();
        }
        return result;
    }

    void
    Deallocate(void* pointer) override {
        std::free(pointer);
    }

    void*
    Reallocate(void* pointer, uint64_t size) override {
        if (std::this_thread::get_id() != owner_) {
            throw std::bad_alloc();
        }
        auto* result = std::realloc(pointer, size);
        if (result == nullptr) {
            throw std::bad_alloc();
        }
        return result;
    }

private:
    std::thread::id owner_;
};

std::string
generate_hgraph_mci_params(int64_t dim,
                           const std::string& knng_source = vsag::HGRAPH_MCI_KNNG_SOURCE_HGRAPH) {
    auto params = vsag::JsonType::Parse(R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "index_param": {
                "base_quantization_type": "fp32",
                "graph_type": "odescent",
                "max_degree": 6,
                "alpha": 1.2,
                "graph_iter_turn": 6,
                "neighbor_sample_rate": 0.3,
                "mci_mcs": 8,
                "mci_clique_max": 4,
                "mci_incremental_clique_max": 4,
                "mci_alpha": 1.2
            }
        }
    )");
    params["dim"].SetInt(dim);
    params["index_param"][vsag::HGRAPH_MCI_KNNG_SOURCE].SetString(knng_source);
    return params.Dump();
}

vsag::DatasetPtr
make_dataset(std::vector<int64_t>& ids,
             std::vector<float>& vectors,
             int64_t offset,
             int64_t count,
             int64_t dim) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data() + offset)
        ->Float32Vectors(vectors.data() + offset * dim)
        ->Owner(false);
    return dataset;
}

struct MCISnapshot {
    std::string bytes;
    uint64_t begin;
    uint64_t end;
    std::vector<int64_t> labels;
    vsag::CliqueDataCellPtr cliques;
};

// Inspect real serialized base/delta state without accessing HGraph private state.
MCISnapshot
read_mci_snapshot(const vsag::IndexPtr& index, vsag::Allocator* allocator) {
    const auto stats = vsag::JsonType::Parse(index->GetStats());
    const uint64_t n = stats["mci_total_nodes"].GetInt();
    std::stringstream stream;
    class PlainWriter : public vsag::SerializeWriter {
    public:
        explicit PlainWriter(std::stringstream& stream) : stream_(stream) {
        }
        void
        Write(const char* data, uint64_t size) override {
            stream_.write(data, static_cast<std::streamsize>(size));
        }

    private:
        std::stringstream& stream_;
    } writer(stream);
    REQUIRE(index->Serialize(writer, vsag::DEFAULT_SERIALIZE_CHUNK_SIZE).has_value());
    vsag::IOStreamReader reader(stream);
    auto footer = vsag::Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    REQUIRE_FALSE(footer->GetMetadata()->Get("has_conjugate_graph").GetBool());
    MCISnapshot snapshot;
    snapshot.bytes = stream.str();
    const auto manifest =
        vsag::ChunkedManifest::FromJson(footer->GetMetadata()->Get(vsag::CHUNKED_LAYOUT_KEY));
    manifest.Validate(snapshot.bytes.size() - footer->Length());
    const auto* component = manifest.FindComponent(vsag::COMPONENT_MCI_CLIQUES);
    REQUIRE(component != nullptr);
    REQUIRE(component->granularity == vsag::ComponentGranularity::Whole);
    snapshot.begin = component->offset;
    snapshot.end = component->offset + component->logical_size;
    reader.Seek(0);
    vsag::StreamReader::ReadVector(reader, snapshot.labels);
    snapshot.labels.resize(n);
    reader.Seek(snapshot.begin);
    snapshot.cliques = std::make_shared<vsag::CliqueDataCell>(allocator);
    snapshot.cliques->Deserialize(reader, 2);
    REQUIRE(reader.GetCursor() == snapshot.end);
    return snapshot;
}

uint64_t
snapshot_degree(const MCISnapshot& snapshot, vsag::InnerIdType node) {
    vsag::DefaultAllocator allocator;
    vsag::Vector<vsag::InnerIdType> cids(&allocator);
    snapshot.cliques->CollectNodeCliqueIds(node, cids);
    std::set<vsag::InnerIdType> neighbors;
    for (auto cid : cids) {
        vsag::Vector<vsag::InnerIdType> members(&allocator);
        snapshot.cliques->GetCliqueMembers(cid, members);
        neighbors.insert(members.begin(), members.end());
    }
    neighbors.erase(node);
    return neighbors.size();
}

// Replace only MCI in a valid small index, to control overlap and JOIN eligibility exactly.
vsag::IndexPtr
with_mci_fixture(const vsag::IndexPtr& index,
                 const std::string& parameters,
                 const std::vector<std::vector<vsag::InnerIdType>>& cliques) {
    vsag::DefaultAllocator allocator;
    const auto snapshot = read_mci_snapshot(index, &allocator);
    vsag::CliqueDataCell replacement(&allocator);
    replacement.Clear(snapshot.labels.size());
    for (const auto& clique : cliques) {
        vsag::Vector<vsag::InnerIdType> members(clique.begin(), clique.end(), &allocator);
        replacement.AppendNewClique(members, snapshot.labels.size());
    }
    replacement.Flush(snapshot.labels.size());
    std::stringstream stream;
    stream.write(snapshot.bytes.data(), static_cast<std::streamsize>(snapshot.begin));
    vsag::IOStreamWriter writer(stream);
    replacement.Serialize(writer);
    stream.write(snapshot.bytes.data() + snapshot.end,
                 static_cast<std::streamsize>(snapshot.bytes.size() - snapshot.end));
    auto result = vsag::Factory::CreateIndex("hgraph", parameters);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->Deserialize(stream).has_value());
    return result.value();
}

}  // namespace

TEST_CASE("HGraph companion MCI selects the KNNG build source", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 32;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 8000);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }

    auto verify_source = [&](const std::string& source) {
        auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim, source));
        REQUIRE(index.has_value());
        auto build_result = index.value()->Build(make_dataset(ids, vectors, 0, total, dim));
        REQUIRE(build_result.has_value());
        REQUIRE(build_result.value().empty());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);
    };

    SECTION("completed HGraph") {
        verify_source(vsag::HGRAPH_MCI_KNNG_SOURCE_HGRAPH);
    }
    SECTION("dedicated ODescent") {
        verify_source(vsag::HGRAPH_MCI_KNNG_SOURCE_ODESCENT);
    }
}

TEST_CASE("PathSeer routing respects label mapping and existing strategies",
          "[ut][hgraph][mci][pathseer]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 32;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 8000);
    std::vector<float> vectors(dim * count, 0);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
    }
    auto made = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(made.has_value());
    auto index = made.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, count, dim)).has_value());
    const std::string path = R"({"hgraph":{"ef_search":32,"use_mci":false,"use_pathseer":true}})";
    auto query = make_dataset(ids, vectors, 0, 1, dim);
    auto filter =
        std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{8000, 8001, 8003, 8007});
    auto check_route = [&](const vsag::DatasetPtr& q,
                           const std::string& settings,
                           const vsag::FilterPtr& ft,
                           const std::string& route) {
        auto result = index->KnnSearch(q, 2, settings, ft);
        REQUIRE(result.has_value());
        const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(stats["mci_hybrid_route"].GetString() == route);
        return result.value();
    };
    auto result = check_route(query, path, filter, "pathseer");
    REQUIRE(result->GetDim() == 2);
    CHECK(result->GetIds()[0] == 8000);
    CHECK(result->GetIds()[1] == 8001);
    auto batch = check_route(make_dataset(ids, vectors, 0, 2, dim), path, filter, "pathseer");
    REQUIRE(batch->GetNumElements() == 2);
    CHECK(vsag::JsonType::Parse(batch->GetStatistics())["batch_routes"]["pathseer"].GetInt() == 2);
    auto empty = std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{});
    CHECK(check_route(query, path, empty, "pathseer")->GetDim() == 0);
    check_route(query, path, nullptr, "disabled");
    check_route(query,
                R"({"hgraph":{"ef_search":32,"use_pathseer":true,"use_mci":true,)"
                R"("hgraph_valid_ratio_threshold":1.0}})",
                filter,
                "mci");
    check_route(query,
                R"({"hgraph":{"ef_search":32,"use_pathseer":true,)"
                R"("brute_force_threshold":1.0}})",
                filter,
                "brute_force");

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 2;
    request.params_str_ = path;
    auto check_bitset = [&](const std::string& route, int64_t nearest) {
        auto found = index->SearchWithRequest(request);
        REQUIRE(found.has_value());
        const auto stats = vsag::JsonType::Parse(found.value()->GetStatistics());
        CHECK(stats["mci_hybrid_route"].GetString() == route);
        REQUIRE(found.value()->GetDim() == 2);
        CHECK(found.value()->GetIds()[0] == nearest);
    };
    request.enable_bitset_filter_ = true;
    check_bitset("disabled", 8000);
    request.bitset_filter_ = vsag::Bitset::Make();
    request.bitset_filter_->Set(8000);
    check_bitset("pathseer", 8001);
    request.enable_bitset_filter_ = false;
    check_bitset("disabled", 8000);

    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = "allowed = 1";
    auto unsupported = index->SearchWithRequest(request);
    REQUIRE_FALSE(unsupported.has_value());
    CHECK(unsupported.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("HGraph request filters respect flags and intersect external labels",
          "[ut][hgraph][filter][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 32;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 8000);
    std::vector<float> vectors(dim * count, 0);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
    }
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    config["index_param"]["graph_type"].SetString("nsw");
    config["index_param"]["max_degree"].SetInt(16);
    config["index_param"]["build_thread_count"].SetInt(1);
    auto made = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, count, dim)).has_value());

    auto callback =
        std::make_shared<CountingValidIdsFilter>(std::vector<int64_t>{8001, 8003, 8004, 8005});
    vsag::SearchRequest req;
    req.query_ = make_dataset(ids, vectors, 0, 1, dim);
    req.filter_ = callback;
    req.bitset_filter_ = vsag::Bitset::Make();
    req.bitset_filter_->Set(8001);
    req.topk_ = 2;
    req.radius_ = 30.0F;
    req.limited_size_ = 2;
    auto check = [&](bool enable_callback, bool enable_mask, int64_t first, int64_t second) {
        req.enable_filter_ = enable_callback;
        req.enable_bitset_filter_ = enable_mask;
        const auto calls = callback->CheckCount();
        auto result = index->SearchWithRequest(req);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 2);
        CHECK(result.value()->GetIds()[0] == first);
        CHECK(result.value()->GetIds()[1] == second);
        if (not enable_callback) {
            CHECK(callback->CheckCount() == calls);
        }
    };
    for (auto mode : {vsag::SearchMode::KNN_SEARCH, vsag::SearchMode::RANGE_SEARCH}) {
        req.mode_ = mode;
        for (const auto* settings :
             {R"({"hgraph":{"ef_search":32,"skip_ratio":0}})",
              R"({"hgraph":{"ef_search":32,"skip_ratio":0,"hgraph_valid_ratio_threshold":1.0}})",
              R"({"hgraph":{"ef_search":32,"brute_force_threshold":1.0}})"}) {
            req.params_str_ = settings;
            CAPTURE(settings, mode);
            check(false, false, 8000, 8001);
            check(false, true, 8000, 8002);
            check(true, false, 8001, 8003);
            check(true, true, 8003, 8004);
        }
    }
}

TEST_CASE("HGraph brute force applies attributes before selecting neighbors",
          "[ut][hgraph][filter]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 32;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(dim * count, 0);
    std::vector<vsag::AttributeValue<int32_t>> parity(count);
    std::vector<vsag::AttributeSet> attrs(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        parity[i].name_ = "parity";
        parity[i].GetValue().push_back(static_cast<int32_t>(i % 2));
        attrs[i].attrs_.push_back(&parity[i]);
    }
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    config["index_param"]["graph_type"].SetString("nsw");
    config["index_param"]["use_attribute_filter"].SetBool(true);
    auto made = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    auto base = make_dataset(ids, vectors, 0, count, dim);
    base->AttributeSets(attrs.data());
    REQUIRE(index->Build(base).has_value());

    vsag::SearchRequest req;
    req.query_ = make_dataset(ids, vectors, 0, 1, dim);
    req.params_str_ = R"({"hgraph":{"ef_search":32,"brute_force_threshold":1.0}})";
    req.topk_ = 2;
    req.radius_ = 50.0F;
    req.limited_size_ = count;
    req.enable_attribute_filter_ = true;
    req.attribute_filter_str_ = R"(multi_in(parity, "1", "|"))";
    req.filter_ =
        std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{2, 3, 4, 5, 6, 7, 8, 9});
    req.bitset_filter_ = vsag::Bitset::Make();
    req.bitset_filter_->Set(3);

    auto check = [&](const std::vector<int64_t>& expected) {
        auto result = index->SearchWithRequest(req);
        REQUIRE(result.has_value());
        auto data = result.value();
        auto stats = vsag::JsonType::Parse(data->GetStatistics());
        CHECK(stats["mci_hybrid_route"].GetString() == "brute_force");
        REQUIRE(data->GetDim() == expected.size());
        CHECK(std::vector<int64_t>(data->GetIds(), data->GetIds() + data->GetDim()) == expected);
    };
    check({1, 3});
    req.enable_filter_ = true;
    req.enable_bitset_filter_ = true;
    check({5, 7});
    req.mode_ = vsag::SearchMode::RANGE_SEARCH;
    check({5, 7});
    req.enable_filter_ = false;
    req.enable_bitset_filter_ = false;
    check({1, 3, 5, 7});
}

TEST_CASE("HGraph companion MCI selectively repairs under-covered members", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 32;
    std::vector<int64_t> ids(total + 1);
    std::iota(ids.begin(), ids.end(), 9000);
    std::vector<float> vectors((total + 1) * dim);
    for (int64_t i = 0; i <= total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }

    auto parameters = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    parameters["index_param"]["mci_delete_clique_size_threshold"].SetInt(5);
    const auto parameter_string = parameters.Dump();
    auto index = vsag::Factory::CreateIndex("hgraph", parameter_string);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    auto remove_result = index.value()->Remove({ids[total / 2], ids[total / 2 + 1]});
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == 2);
    auto stats = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(stats["mci_has_index"].GetBool());
    REQUIRE(stats["mci_inactive_node_count"].GetInt() == 2);
    REQUIRE(stats["mci_retired_clique_count"].GetInt() > 0);
    REQUIRE(stats["mci_delta_clique_count"].GetInt() > 0);
    REQUIRE(stats["mci_covered_nodes"].GetInt() == total - 2);

    REQUIRE(index.value()->Add(make_dataset(ids, vectors, total, 1, dim)).has_value());
    stats = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(stats["mci_has_index"].GetBool());
    REQUIRE(stats["mci_inactive_node_count"].GetInt() == 2);
    REQUIRE(stats["mci_covered_nodes"].GetInt() == total - 1);

    auto binary = index.value()->Serialize();
    REQUIRE(binary.has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", parameter_string);
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(binary.value()).has_value());
    const auto restored_stats = vsag::JsonType::Parse(restored.value()->GetStats());
    REQUIRE(restored_stats["mci_has_index"].GetBool());
    REQUIRE(restored_stats["mci_inactive_node_count"].GetInt() == 2);
    REQUIRE(restored_stats["mci_retired_clique_count"].GetInt() ==
            stats["mci_retired_clique_count"].GetInt());
    REQUIRE(restored_stats["mci_delta_clique_count"].GetInt() ==
            stats["mci_delta_clique_count"].GetInt());
}

TEST_CASE("HGraph MCI mark removal projects the complete batch before repair",
          "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 8;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<float> vectors(total * dim, 0.0F);
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["mci_delete_clique_size_threshold"].SetInt(3);
    const auto json = params.Dump();
    auto built = vsag::Factory::CreateIndex("hgraph", json);
    REQUIRE(built.has_value());
    REQUIRE(built.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    // Each deletion alone leaves the first clique at the threshold; together they retire it.
    auto index = with_mci_fixture(built.value(), json, {{0, 1, 2, 3}, {2, 4, 5}, {3, 6, 7}});
    const auto removed = index->Remove({ids[1], ids[0], ids[1]});
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 2);
    const auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_inactive_node_count"].GetInt() == 2);
    REQUIRE(stats["mci_retired_clique_count"].GetInt() == 1);
    REQUIRE(stats["mci_covered_nodes"].GetInt() == total - 2);
    vsag::DefaultAllocator allocator;
    const auto snapshot = read_mci_snapshot(index, &allocator);
    REQUIRE(snapshot_degree(snapshot, 0) == 0);
    REQUIRE(snapshot_degree(snapshot, 1) == 0);
    REQUIRE(snapshot_degree(snapshot, 2) > 2);
    REQUIRE(snapshot_degree(snapshot, 3) > 2);
}

TEST_CASE("MCI retires whole cliques oldest first and publishes both CSR directions together",
          "[ut][hgraph][mci][clique_retirement]") {
    using Row = std::vector<vsag::InnerIdType>;
    constexpr uint64_t total = 11;
    FlushFailureAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(total);
    auto append = [&](std::initializer_list<vsag::InnerIdType> row) {
        cell.AppendNewClique(vsag::Vector<vsag::InnerIdType>(row, &allocator), total);
    };
    append({0, 1, 2});
    append({0, 1});
    append({6, 7});
    append({3, 4, 5, 10});
    cell.Flush(total);
    REQUIRE(cell.AppendNodeToClique(8, 3, total, 8));
    append({0, 1, 2, 3});
    append({2, 4});
    append({6, 9});
    append({0, 1, 2});
    append({6, 7});
    append({9, 10});
    REQUIRE(cell.AppendNodeToClique(6, 3, total, 8));
    cell.CommitDelete({{10}, &allocator}, {{9}, &allocator}, total);
    cell.MarkAvailable(total);

    auto read_rows = [&](bool inverse) {
        std::vector<Row> rows(inverse ? total : cell.TotalLogicalCliqueCount());
        vsag::Vector<vsag::InnerIdType> row(&allocator);
        for (vsag::InnerIdType i = 0; i < rows.size(); ++i) {
            row.clear();
            if (inverse) {
                cell.CollectNodeCliqueIds(i, row);
            } else {
                cell.GetCliqueMembers(i, row);
            }
            rows[i].assign(row.begin(), row.end());
        }
        return rows;
    };
    const auto original = read_rows(false);
    const auto inverse = read_rows(true);
    // Fail each scratch allocation in turn, including those used to compact the survivors.
    uint64_t retired = 0;
    for (int64_t budget = 0; budget < 256; ++budget) {
        allocator.remaining = budget;
        try {
            retired = cell.RetireRedundantCliques(total, 2);
        } catch (const std::bad_alloc&) {
            allocator.remaining = -1;
            REQUIRE(cell.HasCliqueIndex(total));
            REQUIRE(read_rows(false) == original);
            REQUIRE(read_rows(true) == inverse);
            continue;
        }
        allocator.remaining = -1;
        break;
    }
    REQUIRE(retired == 4);
    // Size two is below the qualifying size three. All small cliques of 7 and 9 survive,
    // even the duplicate. Of the overlapping large cliques of 0/1/2 the newest wins.
    const std::vector<Row> survivors{{6, 7}, {3, 4, 5, 8, 6}, {6, 9}, {0, 1, 2}, {6, 7}};
    REQUIRE(read_rows(false) == survivors);
    // Node 6 joined old clique 3 last. Renumbering must preserve that entrance order.
    const std::vector<Row> expected_inverse{
        {3}, {3}, {3}, {1}, {1}, {1}, {0, 2, 4, 1}, {0, 4}, {1}, {2}, {}};
    REQUIRE(read_rows(true) == expected_inverse);
    REQUIRE(cell.GetInactiveNodeIds() == vsag::Vector<vsag::InnerIdType>({10}, &allocator));
    REQUIRE(cell.RetireRedundantCliques(total, 2) == 0);
    REQUIRE(cell.CollectStats(total).delta_clique_count == 0);
}

namespace {
using CliqueRows = std::vector<std::vector<vsag::InnerIdType>>;

struct VisibleCliques {
    CliqueRows members;
    CliqueRows entrances;
    std::vector<vsag::InnerIdType> physical_ids;
};

VisibleCliques
visible_cliques(const vsag::CliqueDataCell& cell, uint64_t total) {
    vsag::CliqueDataCellSearchView view;
    REQUIRE(cell.TryGetSearchView(total, view));
    VisibleCliques result;
    const auto invalid = std::numeric_limits<vsag::InnerIdType>::max();
    std::vector<vsag::InnerIdType> live_id(view.total_clique_count, invalid);
    for (vsag::InnerIdType cid = 0; cid < view.total_clique_count; ++cid) {
        std::vector<vsag::InnerIdType> row;
        view.ForEachMember(cid, [&](auto id) { row.push_back(id); });
        if (not row.empty()) {
            live_id[cid] = static_cast<vsag::InnerIdType>(result.members.size());
            result.physical_ids.push_back(cid);
            result.members.push_back(std::move(row));
        }
    }
    result.entrances.resize(total);
    for (vsag::InnerIdType node = 0; node < total; ++node) {
        view.ForEachNodeClique(node, [&](auto cid) {
            REQUIRE(cid < live_id.size());
            REQUIRE(live_id[cid] != invalid);
            result.entrances[node].push_back(live_id[cid]);
            return true;
        });
    }
    return result;
}
}  // namespace

TEST_CASE("Incremental MCI retirement matches a full oldest-first scan after each mutation",
          "[ut][hgraph][mci][clique_retirement][incremental_retirement]") {
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell full(&allocator);
    vsag::CliqueDataCell incremental(&allocator);
    constexpr uint64_t total = 10;
    uint64_t degree = 2;
    full.Clear(total);
    incremental.Clear(total);
    auto compare = [&] {
        const auto expected = visible_cliques(full, total);
        const auto result = visible_cliques(incremental, total);
        REQUIRE(result.members == expected.members);
        REQUIRE(result.entrances == expected.entrances);
    };
    auto checkpoint = [&](uint64_t retired) {
        REQUIRE(full.RetireRedundantCliques(total, degree) == retired);
        REQUIRE(incremental.RetireRedundantCliquesIncremental(total, degree) == retired);
        full.MarkAvailable(total);
        incremental.MarkAvailable(total);
        compare();
    };
    auto append = [&](std::initializer_list<vsag::InnerIdType> row) {
        const vsag::Vector<vsag::InnerIdType> members(row, &allocator);
        full.AppendNewClique(members, total);
        incremental.AppendNewClique(members, total);
    };
    auto extend = [&](uint64_t ordinal, vsag::InnerIdType node) {
        for (auto* cell : {&full, &incremental}) {
            const auto cid = visible_cliques(*cell, total).physical_ids.at(ordinal);
            REQUIRE(cell->AppendNodeToClique(node, cid, total, total));
        }
    };
    append({0, 1});
    checkpoint(0);
    append({0, 2});
    checkpoint(0);
    append({1, 2});
    checkpoint(0);
    append({3, 4, 5});
    checkpoint(0);
    extend(0, 2);  // An old small clique turns large and covers two other small rows.
    checkpoint(2);
    append({1, 2, 3});  // Older cliques are required by 0 and 4. The newest can retire.
    checkpoint(1);
    append({6, 7});
    checkpoint(0);
    append({1, 6});
    checkpoint(0);
    extend(1, 6);  // An already large clique gives node 6 its first qualifying entrance.
    checkpoint(1);
    append({6, 8, 9});
    checkpoint(0);
    extend(0, 6);  // Node 6 joins the oldest clique after joining the newest.
    checkpoint(0);
    append({0, 1});
    checkpoint(1);

    // Read the v2 delta/tombstone representation before any physical compaction.
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    incremental.Serialize(writer);
    vsag::IOStreamReader reader(stream);
    incremental.Deserialize(reader, 2, total);
    compare();
    full.Flush(total);
    incremental.Flush(total);
    compare();
    degree = total;
    append({0, 1});
    checkpoint(0);
    append({0, 1});
    checkpoint(0);
    degree = 2;  // Existing rows now qualify even without a new clique.
    checkpoint(2);
    const vsag::Vector<vsag::InnerIdType> deleted({8}, &allocator);
    const vsag::Vector<vsag::InnerIdType> no_retired_cliques(&allocator);
    for (auto* cell : {&full, &incremental}) {
        cell->CommitDelete(deleted, no_retired_cliques, total);
    }
    checkpoint(0);
    append({0, 9});  // Node 9 lost its qualifying entrance when 8 was removed.
    checkpoint(0);
    append({6, 7, 9});
    checkpoint(3);
    checkpoint(0);
}

TEST_CASE("Incremental MCI retirement can retry an interrupted plan without changing either row",
          "[ut][hgraph][mci][clique_retirement][incremental_retirement]") {
    constexpr uint64_t total = 5;
    bool reached_success = false;
    for (int64_t budget = 0; budget < 128; ++budget) {
        CAPTURE(budget);
        FlushFailureAllocator allocator;
        vsag::CliqueDataCell cell(&allocator);
        cell.Clear(total);
        cell.AppendNewClique({{0, 1, 2}, &allocator}, total);
        cell.AppendNewClique({{0, 3, 4}, &allocator}, total);
        REQUIRE(cell.RetireRedundantCliquesIncremental(total, 2) == 0);
        cell.AppendNewClique({{1, 2, 3, 4}, &allocator}, total);
        cell.AppendNewClique({{1, 2}, &allocator}, total);
        cell.MarkAvailable(total);
        const auto before = visible_cliques(cell, total);
        uint64_t retired = 0;
        try {
            allocator.remaining = budget;
            retired = cell.RetireRedundantCliquesIncremental(total, 2);
            allocator.remaining = -1;
            reached_success = true;
        } catch (const std::bad_alloc&) {
            allocator.remaining = -1;
            const auto unchanged = visible_cliques(cell, total);
            REQUIRE(unchanged.members == before.members);
            REQUIRE(unchanged.entrances == before.entrances);
            retired = cell.RetireRedundantCliquesIncremental(total, 2);
        }
        REQUIRE(retired == 2);
        // Both old cliques appear removable until the first retirement makes node 0
        // depend on the second. The new small row still retires in the same checkpoint.
        const auto after = visible_cliques(cell, total);
        REQUIRE(after.members == CliqueRows{{0, 3, 4}, {1, 2, 3, 4}});
        REQUIRE(after.entrances == CliqueRows{{0}, {1}, {1}, {0, 1}, {0, 1}});
        REQUIRE(cell.RetireRedundantCliquesIncremental(total, 2) == 0);
        if (reached_success) {
            REQUIRE(budget > 0);
            break;
        }
    }
    REQUIRE(reached_success);
}

TEST_CASE("MCI reclaims tombstones under pressure and can defer reclamation on allocation failure",
          "[ut][hgraph][mci][clique_retirement][incremental_retirement]") {
    constexpr uint64_t total = 3;
    constexpr uint64_t copies = 4097;
    constexpr int64_t unlimited = std::numeric_limits<int64_t>::max();
    int64_t allocations = 0;
    for (bool fail_last_allocation : {false, true}) {
        CAPTURE(fail_last_allocation);
        FlushFailureAllocator allocator;
        vsag::CliqueDataCell cell(&allocator);
        cell.Clear(total);
        const vsag::Vector<vsag::InnerIdType> members({0, 1, 2}, &allocator);
        for (uint64_t i = 0; i < copies; ++i) {
            cell.AppendNewClique(members, total);
        }
        cell.MarkAvailable(total);
        // The last allocation belongs to physical compaction, after the logical retirements.
        allocator.remaining = fail_last_allocation ? allocations - 1 : unlimited;
        const auto retired = cell.RetireRedundantCliquesIncremental(total, 2);
        if (not fail_last_allocation) {
            allocations = unlimited - allocator.remaining;
        }
        allocator.remaining = -1;
        REQUIRE(allocations > 0);
        REQUIRE(retired == copies - 1);
        REQUIRE(cell.TotalLogicalCliqueCount() == (fail_last_allocation ? copies : 1));
        const auto visible = visible_cliques(cell, total);
        REQUIRE(visible.members == CliqueRows{{0, 1, 2}});
        REQUIRE(visible.entrances == CliqueRows{{0}, {0}, {0}});
        REQUIRE(cell.RetireRedundantCliquesIncremental(total, 2) == 0);
        REQUIRE(cell.TotalLogicalCliqueCount() == 1);
        cell.AppendNewClique(members, total);
        REQUIRE(cell.RetireRedundantCliquesIncremental(total, 2) == 1);
        REQUIRE(visible_cliques(cell, total).members == visible.members);
    }
}

TEST_CASE("MCI seeded witness fallback extends over the full radius graph",
          "[ut][hgraph][mci][clique_retirement]") {
    const std::vector<vsag::InnerIdType> order{0, 1, 2, 3, 4, 5};
    const std::vector<vsag::InnerIdType> preferred{0, 1, 2, 3};
    const std::vector<float> seed_distances{1, 1, 1, 1, 1, 3};
    // Greedy chooses the isolated first vertex. The exact witness is {1,2,3}.
    // Vertex 4 is already covered and must extend it. Vertex 5 is on the strict
    // seed boundary and must be excluded even though its pair distances fit.
    auto distance = [](auto a, auto b) { return a == 0 or b == 0 ? 4.0F : 3.0F; };
    auto result =
        vsag::mci::FindMaximalSeedNeighbors(order, preferred, seed_distances, 3, 3, distance);
    std::sort(result.begin(), result.end());
    const std::vector<vsag::InnerIdType> expected{1, 2, 3, 4};
    REQUIRE(result == expected);
}

TEST_CASE("MCI exact seed search preserves witness priority across word boundaries",
          "[ut][hgraph][mci][seed_witness]") {
    using Id = vsag::InnerIdType;
    // Position zero is isolated, forcing the greedy attempt to fail. A K3,3
    // at positions 1..6 survives peeling and forces backtracking before either
    // of two tied four-cliques. The first four-clique in witness order spans
    // positions 63, 64, 128 and 512, including the only bit in the last word.
    std::vector<Id> preferred(513);
    std::iota(preferred.rbegin(), preferred.rend(), 0);
    auto order = preferred;
    order.insert(order.begin(), {514, 513});
    const std::vector<float> distances(order.size(), 1.0F);
    auto group = [](Id id) {
        if (id == 449 or id == 448 or id == 384 or id == 0) {
            return 1;
        }
        if (id == 447 or id == 385 or id == 383 or id == 1) {
            return 2;
        }
        return 0;
    };
    // Covered neighbors 514 and 513 both fit the first witness, but not one
    // another. Only the first in extension order can enter the maximal clique.
    auto distance = [&](Id a, Id b) {
        if (a >= 506 and a <= 511 and b >= 506 and b <= 511) {
            return (a < 509) != (b < 509) ? 2.0F : 3.0F;
        }
        if (a >= 513 or b >= 513) {
            return group(std::min(a, b)) == 1 ? 2.0F : 3.0F;
        }
        return group(a) != 0 and group(a) == group(b) ? 2.0F : 3.0F;
    };
    const auto chosen =
        vsag::mci::FindMaximalSeedNeighbors(order, preferred, distances, 2, 4, distance);
    REQUIRE(chosen == std::vector<Id>{449, 448, 384, 0, 514});
}

TEST_CASE("MCI exact seed search rejects a wide core without a threshold clique",
          "[ut][hgraph][mci][seed_witness]") {
    // Every vertex survives degree peeling. Three independent color classes
    // still rule out a four-clique, including when the last word is partial.
    std::vector<vsag::InnerIdType> order(129);
    std::iota(order.begin(), order.end(), 0);
    const std::vector<float> distances(order.size(), 1.0F);
    auto distance = [](auto a, auto b) { return a % 3 == b % 3 ? 3.0F : 2.0F; };
    REQUIRE(vsag::mci::FindMaximalSeedNeighbors(order, order, distances, 2, 4, distance).empty());
}

TEST_CASE("MCI zero-similarity IP seeds admit ties but exclude the next larger distance",
          "[ut][hgraph][mci][seed_witness]") {
    const auto radius = vsag::mci::ExpandSeedRadius(1.0F, 1.2F, vsag::MetricType::METRIC_TYPE_IP);
    const std::vector<vsag::InnerIdType> order{0, 1, 2};
    const std::vector<float> distances{1.0F, 1.0F, std::nextafter(1.0F, 2.0F)};
    const auto chosen = vsag::mci::FindMaximalSeedNeighbors(
        order, order, distances, radius, 1, [](auto, auto) { return 1.0F; });
    REQUIRE(chosen == std::vector<vsag::InnerIdType>{0, 1});
}

TEST_CASE("MCI retirement on every public Add preserves the full maximal prefix after reload",
          "[ut][hgraph][mci][clique_retirement][incremental_retirement]") {
    constexpr int64_t count = 12;
    const std::string input = GENERATE("zero L2", "zero IP", "one-hot IP");
    CAPTURE(input);
    const bool one_hot = input == "one-hot IP";
    const int64_t dim = one_hot ? count : 4;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    if (input != "zero L2") {
        config["metric_type"].SetString("ip");
    }
    auto params = config["index_param"];
    params["graph_type"].SetString("nsw");
    params["max_degree"].SetInt(16);
    params["ef_construction"].SetInt(32);
    params["mci_mcs"].SetInt(16);
    params["build_thread_count"].SetInt(1);
    params["mci_clique_retirement_interval"].SetInt(1);
    const auto json = config.Dump();
    auto index = vsag::Factory::CreateIndex("hgraph", json).value();
    std::vector<int64_t> labels(count);
    std::iota(labels.begin(), labels.end(), 100);
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<vsag::InnerIdType> prefix;
    for (int64_t row = 0; row < count; ++row) {
        CAPTURE(row);
        if (one_hot) {
            vectors[row * dim + row] = 1.0F;
        }
        auto added = index->Add(make_dataset(labels, vectors, row, 1, dim));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        prefix.push_back(static_cast<vsag::InnerIdType>(row));
        if (row == 0) {
            // The native MCI build from the first Add has no graph edge or searchable clique.
            REQUIRE_FALSE(vsag::HGraphMCITestAccess::GetCliques(index)->HasCliqueIndex(1));
            continue;
        }
        // All pairs tie, so a single maximal clique covers the entire insertion pool.
        // The pool exceeds the initial witness size of four after the first few rows.
        const auto visible =
            visible_cliques(*vsag::HGraphMCITestAccess::GetCliques(index), row + 1);
        REQUIRE(visible.members == CliqueRows{prefix});
        REQUIRE(visible.entrances == CliqueRows(row + 1, {0}));
        if (row == 5) {
            std::stringstream snapshot;
            REQUIRE(index->Serialize(snapshot).has_value());
            auto restored = vsag::Factory::CreateIndex("hgraph", json).value();
            REQUIRE(restored->Deserialize(snapshot).has_value());
            index = std::move(restored);
        }
    }
    const std::vector<int64_t> valid{labels[0], labels[3], labels[8], labels[11]};
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid);
    for (bool immutable : {false, true}) {
        CAPTURE(immutable);
        if (immutable) {
            REQUIRE(index->SetImmutable().has_value());
        }
        auto result = index->KnnSearch(make_dataset(labels, vectors, 11, 1, dim),
                                       valid.size(),
                                       R"({"hgraph":{"ef_search":16,"use_mci":true,
                                           "hgraph_valid_ratio_threshold":0.9,
                                           "mci_seed_ratio":0.1,"mci_seed_coverage":0}})",
                                       filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == valid.size());
        const auto stats =
            result.value()->GetStatistics({"mci_hybrid_route", "mci_seed_count", "hops"});
        REQUIRE(stats[0] == R"("mci")");
        REQUIRE(std::stoull(stats[1]) == 1);
        REQUIRE(std::stoull(stats[2]) == 1);
        const auto* ids = result.value()->GetIds();
        if (one_hot) {
            REQUIRE(ids[0] == labels[11]);
        }
        std::vector<int64_t> found(ids, ids + valid.size());
        std::sort(found.begin(), found.end());
        REQUIRE(found == valid);
    }
}

TEST_CASE("HGraph single Add checkpoints retire entire cliques across native snapshot resume",
          "[ut][hgraph][mci][clique_retirement]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 8;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = config["index_param"];
    params["graph_type"].SetString("nsw");
    params["max_degree"].SetInt(16);
    params["ef_construction"].SetInt(32);
    params["mci_mcs"].SetInt(16);
    params["build_thread_count"].SetInt(1);
    const auto defaults = config.Dump();
    params["mci_clique_retirement_interval"].SetInt(4);
    const auto enabled = config.Dump();
    std::vector<int64_t> labels(total);
    std::iota(labels.begin(), labels.end(), 100);
    // Every candidate fits the first radius, so every Add after the first creates one
    // maximal clique containing the entire prefix.
    std::vector<float> vectors(total * dim, 0.0F);
    auto add = [&](const vsag::IndexPtr& index, int64_t start, int64_t end) {
        for (auto row = start; row < end; ++row) {
            auto result = index->Add(make_dataset(labels, vectors, row, 1, dim));
            REQUIRE(result.has_value());
            REQUIRE(result.value().empty());
        }
    };
    auto count = [](const vsag::IndexPtr& index) {
        return vsag::JsonType::Parse(index->GetStats())["mci_total_clique_count"].GetInt();
    };
    auto check_checkpoint = [&](const vsag::IndexPtr& index, int64_t rows) {
        const auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(stats["mci_total_clique_count"].GetInt() == 1);
        REQUIRE(stats["mci_total_membership_count"].GetInt() == rows);
        REQUIRE(stats["mci_covered_nodes"].GetInt() == rows);
    };
    auto index = vsag::Factory::CreateIndex("hgraph", enabled).value();
    add(index, 0, 4);
    check_checkpoint(index, 4);
    add(index, 4, 6);
    REQUIRE(count(index) == 3);
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    check_checkpoint(index, 6);
    auto resumed = vsag::Factory::CreateIndex("hgraph", enabled).value();
    REQUIRE(resumed->Deserialize(stream).has_value());
    check_checkpoint(resumed, 6);
    add(resumed, 6, 7);
    REQUIRE(count(resumed) == 2);
    add(resumed, 7, 8);
    check_checkpoint(resumed, 8);

    // The policy belongs to the receiving index. A default reader can continue an
    // already compacted v2 stream; an enabled reader can continue an unpruned one.
    auto unpruned = vsag::Factory::CreateIndex("hgraph", defaults).value();
    stream.seekg(0);
    REQUIRE(unpruned->Deserialize(stream).has_value());
    add(unpruned, 6, 7);
    // Main's default JOIN path can emit several bounded cliques for one seed.
    const auto unpruned_count = count(unpruned);
    REQUIRE(unpruned_count > 1);
    std::stringstream unpruned_stream;
    REQUIRE(unpruned->Serialize(unpruned_stream).has_value());
    REQUIRE(count(unpruned) == unpruned_count);
    add(unpruned, 7, 8);
    REQUIRE(count(unpruned) >= unpruned_count);
    auto enabled_reader = vsag::Factory::CreateIndex("hgraph", enabled).value();
    REQUIRE(enabled_reader->Deserialize(unpruned_stream).has_value());
    REQUIRE(count(enabled_reader) == unpruned_count);
    add(enabled_reader, 7, 8);
    check_checkpoint(enabled_reader, 8);

    const std::vector<int64_t> valid{labels[0], labels[2], labels[4], labels[6]};
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid);
    auto search = [&](const vsag::IndexPtr& target) {
        auto result = target->KnnSearch(make_dataset(labels, vectors, 6, 1, dim),
                                        valid.size(),
                                        R"({"hgraph":{"ef_search":16,"use_mci":true,
                                            "hgraph_valid_ratio_threshold":0.9,
                                            "mci_seed_ratio":0.1,"mci_seed_coverage":0}})",
                                        filter);
        REQUIRE(result.has_value());
        const auto stats =
            result.value()->GetStatistics({"mci_hybrid_route", "mci_seed_count", "hops"});
        REQUIRE(stats[0] == R"("mci")");
        REQUIRE(std::stoull(stats[1]) == 1);
        REQUIRE(std::stoull(stats[2]) > 0);
        REQUIRE(result.value()->GetDim() == valid.size());
        const auto* ids = result.value()->GetIds();
        std::vector<int64_t> found(ids, ids + valid.size());
        std::sort(found.begin(), found.end());
        REQUIRE(found == valid);
    };
    search(resumed);

    add(index, 6, 7);
    REQUIRE(count(index) == 2);
    REQUIRE(index->SetImmutable().has_value());
    check_checkpoint(index, 7);
    search(index);

    // The chunked writer has a separate serialization entry point on main.
    auto chunked = vsag::Factory::CreateIndex("hgraph", enabled).value();
    add(chunked, 0, 6);
    REQUIRE(count(chunked) == 3);
    vsag::DefaultAllocator allocator;
    const auto snapshot = read_mci_snapshot(chunked, &allocator);
    check_checkpoint(chunked, 6);
    REQUIRE(snapshot.cliques->TotalLogicalCliqueCount() == 1);
    REQUIRE(snapshot.cliques->CollectStats(6).total_membership_count == 6);
}

TEST_CASE("MCI batch maintenance does not retire a pending single-row stream early",
          "[ut][hgraph][mci][clique_retirement][auto_compact]") {
    constexpr int64_t dim = 4;
    constexpr int64_t prefix = 102;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = config["index_param"];
    params["graph_type"].SetString("nsw");
    params["max_degree"].SetInt(16);
    params["ef_construction"].SetInt(128);
    params["mci_mcs"].SetInt(128);
    params["build_thread_count"].SetInt(1);
    params["mci_clique_retirement_interval"].SetInt(1000);
    params["mci_delete_clique_size_threshold"].SetInt(1);
    params["mci_delete_node_mct_threshold"].SetInt(1);
    std::vector<int64_t> labels(prefix + 2);
    std::iota(labels.begin(), labels.end(), 100);
    std::vector<float> vectors(labels.size() * dim, 0.0F);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    for (int64_t row = 0; row < prefix; ++row) {
        auto result = index->Add(make_dataset(labels, vectors, row, 1, dim));
        REQUIRE(result.has_value());
        REQUIRE(result.value().empty());
    }
    // All prefix cliques can be covered by the last one. Only a retirement pass
    // could collapse these nested rows; a normal flush must preserve them.
    const auto cell = vsag::HGraphMCITestAccess::GetCliques(index);
    const auto before = cell->TotalLogicalCliqueCount();
    REQUIRE(before >= 100);
    SECTION("batch Add") {
        auto result = index->Add(make_dataset(labels, vectors, prefix, 2, dim));
        REQUIRE(result.has_value());
        REQUIRE(result.value().empty());
    }
    SECTION("MARK_REMOVE") {
        REQUIRE(index->Remove(labels[prefix - 1]).value() == 1);
    }
    REQUIRE(cell->CollectStats(cell->GetTotalNodes()).base_clique_count >= before);
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    REQUIRE(cell->TotalLogicalCliqueCount() >= before);
}

TEST_CASE("MCI default deletion threshold retires only affected cliques below thirty members",
          "[ut][hgraph][mci]") {
    const bool flush_before_delete = GENERATE(false, true);
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    constexpr uint64_t total = 64;
    cell.Clear(total);
    vsag::Vector<vsag::InnerIdType> members(&allocator);
    for (vsag::InnerIdType id = 0; id < 31; ++id) {
        members.push_back(id);
    }
    cell.AppendNewClique(members, total);
    members.clear();
    for (vsag::InnerIdType id = 31; id < 61; ++id) {
        members.push_back(id);
    }
    cell.AppendNewClique(members, total);
    members = {61, 62, 63};
    cell.AppendNewClique(members, total);
    if (flush_before_delete) {
        cell.Flush(total);
    }

    const vsag::HGraphMCIParameters defaults;
    const vsag::Vector<vsag::InnerIdType> removed({0, 31}, &allocator);
    const auto snapshot = cell.PrepareDelete(
        removed, defaults.delete_clique_size_threshold, defaults.delete_node_mct_threshold);
    // Remaining size 30 is retained; 29 is retired. The unrelated three-member clique stays.
    REQUIRE(snapshot.affected_clique_ids.size() == 2);
    REQUIRE(snapshot.retired_clique_ids.size() == 1);
    REQUIRE(snapshot.retired_clique_ids.front() == 1);
    REQUIRE(snapshot.repair_node_ids.size() == 29);
    for (uint64_t i = 0; i < snapshot.repair_node_ids.size(); ++i) {
        REQUIRE(snapshot.repair_node_ids[i] == i + 32);
    }
    cell.CommitDelete(removed, snapshot.retired_clique_ids, total);
    REQUIRE(cell.GetCliqueMemberCount(0) == 30);
    REQUIRE(cell.GetCliqueMemberCount(1) == 0);
    REQUIRE(cell.GetCliqueMemberCount(2) == 3);
}

TEST_CASE("Clique validation rejects empty node offsets and unknown formats", "[ut][hgraph][mci]") {
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    vsag::Vector<vsag::InnerIdType> p_maxc(&allocator);
    p_maxc.push_back(0);
    vsag::Vector<vsag::InnerIdType> maxcs(&allocator);
    vsag::Vector<vsag::InnerIdType> p_node_to_cid(&allocator);
    vsag::Vector<vsag::InnerIdType> node_to_cids(&allocator);
    REQUIRE_THROWS_AS(cell.Assign(std::move(p_maxc),
                                  std::move(maxcs),
                                  std::move(p_node_to_cid),
                                  std::move(node_to_cids),
                                  0),
                      vsag::VsagException);
    std::stringstream stream;
    vsag::IOStreamReader reader(stream);
    REQUIRE_THROWS_AS(cell.Deserialize(reader, 0), vsag::VsagException);
    REQUIRE_THROWS_AS(cell.Deserialize(reader, 3), vsag::VsagException);
}

TEST_CASE("HGraph FP32 MCI deletion repairs use the complete Add candidate pipeline",
          "[ut][hgraph][mci][repair_add]") {
    const auto mode = GENERATE(vsag::RemoveMode::MARK_REMOVE, vsag::RemoveMode::FORCE_REMOVE);
    const std::string io = GENERATE("memory_io", "block_memory_io");
    const int64_t repair_threshold = GENERATE(1, 2);
    CAPTURE(mode, io, repair_threshold);
    constexpr int64_t dim = 16;
    constexpr int64_t total = 16;
    std::vector<int64_t> ids(total + 1);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<float> vectors((total + 1) * dim);
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = i % dim == (i / dim) % dim ? 1.0F : 0.0F;
    }

    auto configuration = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = configuration["index_param"];
    params["graph_type"].SetString("nsw");
    params["build_thread_count"].SetInt(1);
    params["max_degree"].SetInt(32);
    params["support_force_remove"].SetBool(true);
    params["base_io_type"].SetString(io);
    params["base_quantization_type"].SetString("fp32");
    params["use_reorder"].SetBool(false);
    params["mci_mcs"].SetInt(total);
    params["mci_clique_max"].SetInt(total);
    params["mci_incremental_clique_max"].SetInt(total);
    params["mci_delete_clique_size_threshold"].SetInt(total + 1);
    params["mci_delete_node_mct_threshold"].SetInt(repair_threshold);

    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    SearchCountingMCIHGraph index(vsag::HGraph::CheckAndMappingExternalParam(params, common),
                                  common);
    auto dataset = [&](int64_t begin, int64_t count) {
        return make_dataset(ids, vectors, begin, count, dim);
    };
    REQUIRE(index.Build(dataset(0, total)).empty());
    index.candidate_searches = 0;
    // All distinct vectors are equidistant. Rebuild a clique around inner ID 0
    // using higher IDs as well, not clamp its capacity/visibility to the old ID + 1 prefix.
    REQUIRE(index.Remove({ids[total - 1]}, mode) == 1);
    // The first repair covers every survivor with one clique. At threshold 1, later seeds
    // are skipped; at threshold 2, they still require a recheck through the Add pipeline.
    // In particular, reused membership scratch must not accumulate rows across seeds.
    REQUIRE(index.candidate_searches == (repair_threshold == 1 ? 1 : total - 1));
    REQUIRE(index.GetNumElements() == total - 1);
    auto stats = vsag::JsonType::Parse(index.GetStats());
    REQUIRE(stats["mci_has_index"].GetBool());
    REQUIRE(stats["mci_covered_nodes"].GetInt() == total - 1);
    REQUIRE(stats["mci_max_clique_size"].GetInt() == total - 1);
    REQUIRE(stats["mci_total_nodes"].GetInt() ==
            (mode == vsag::RemoveMode::FORCE_REMOVE ? total - 1 : total));

    index.candidate_searches = 0;
    REQUIRE(index.Add(dataset(total, 1)).empty());
    REQUIRE(index.candidate_searches > 0);
    REQUIRE(index.GetNumElements() == total);
    auto result = index.KnnSearch(
        dataset(0, 1), total + 1, R"({"hgraph":{"ef_search":100,"use_mci":false}})", nullptr);
    REQUIRE(result->GetDim() == total);
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        REQUIRE(result->GetIds()[i] != ids[total - 1]);
    }
    std::vector<int64_t> live_ids(ids.begin(), ids.end() - 2);
    live_ids.push_back(ids.back());
    auto filter = std::make_shared<HalfRatioAllValidFilter>(live_ids);
    auto mci_result = index.vsag::HGraph::KnnSearch(
        dataset(0, 1),
        total,
        R"({"hgraph":{"ef_search":100,"use_mci":true,"mci_seed_ratio":100,
                       "hgraph_valid_ratio_threshold":1.0}})",
        filter);
    REQUIRE(mci_result->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    REQUIRE(mci_result->GetDim() == total);
}

TEST_CASE("HGraph rejects mismatched serialized MCI node counts", "[ut][hgraph][mci]") {
    constexpr uint64_t total = 6;
    const auto delta = GENERATE(-1, 1);
    const bool corrupt_metadata = GENERATE(false, true);
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(2));
    config["index_param"]["support_force_remove"].SetBool(true);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    std::vector<int64_t> ids{0, 1, 2, 3, 4, 5};
    std::vector<float> vectors{0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6};
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, 2)).has_value());
    vsag::DefaultAllocator allocator;
    const auto snapshot = read_mci_snapshot(index, &allocator);
    const auto wrong_total = static_cast<uint64_t>(static_cast<int64_t>(total) + delta);
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    if (corrupt_metadata) {
        std::stringstream original(snapshot.bytes);
        vsag::IOStreamReader reader(original);
        auto footer = vsag::Footer::Parse(reader);
        auto metadata = footer->GetMetadata();
        auto basic_info = metadata->Get(vsag::BASIC_INFO);
        basic_info["total_count"].SetUint64(wrong_total);
        metadata->Set(vsag::BASIC_INFO, basic_info);
        stream.write(snapshot.bytes.data(), static_cast<std::streamsize>(snapshot.end));
        footer->Write(writer);
    } else {
        // This MCI block is internally valid, but has a different physical ID domain.
        vsag::CliqueDataCell replacement(&allocator);
        replacement.Clear(wrong_total);
        vsag::Vector<vsag::InnerIdType> members({0, 1}, &allocator);
        replacement.AppendNewClique(members, wrong_total);
        replacement.Flush(wrong_total);
        stream.write(snapshot.bytes.data(), static_cast<std::streamsize>(snapshot.begin));
        replacement.Serialize(writer);
        stream.write(snapshot.bytes.data() + snapshot.end,
                     static_cast<std::streamsize>(snapshot.bytes.size() - snapshot.end));
    }
    auto restored = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    auto result = restored->Deserialize(stream);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
}

TEST_CASE("HGraph MCI stays unpublished when force-remove repair allocation fails",
          "[ut][hgraph][mci][force_remove]") {
    constexpr uint64_t kDeleteCliqueSizeThreshold = 30;
    constexpr uint64_t kDeleteNodeMctThreshold = 3;
    const std::string io = GENERATE("memory_io", "block_memory_io");
    CAPTURE(io);
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(2));
    auto params = config["index_param"];
    params["base_io_type"].SetString(io);
    params["support_force_remove"].SetBool(true);
    params["build_thread_count"].SetInt(1);
    params["mci_delete_clique_size_threshold"].SetInt(kDeleteCliqueSizeThreshold);
    params["mci_delete_node_mct_threshold"].SetInt(kDeleteNodeMctThreshold);
    vsag::IndexCommonParam common;
    common.dim_ = 2;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    SearchCountingMCIHGraph index(vsag::HGraph::CheckAndMappingExternalParam(params, common),
                                  common);
    std::vector<int64_t> ids{0, 1, 2, 3, 4, 5};
    std::vector<float> vectors{0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6};
    REQUIRE(index.Build(make_dataset(ids, vectors, 0, 6, 2)).empty());
    // Clique construction is heuristic: deleting a singleton has no surviving repair seed.
    // Install a known topology so the injected search failure is always reached, including
    // repair of old tail ID 5 after FORCE_REMOVE moves it into slot 0.
    auto cliques = vsag::HGraphMCITestAccess::GetCliques(index);
    // Discard the heuristic CSR and delta, then republish the replacement before removal.
    cliques->Clear(ids.size());
    vsag::Vector<vsag::InnerIdType> members({0, 5}, common.allocator_.get());
    cliques->AppendNewClique(members, ids.size());
    for (vsag::InnerIdType id = 1; id < 5; ++id) {
        members.assign(1, id);
        cliques->AppendNewClique(members, ids.size());
    }
    cliques->Flush(ids.size());
    cliques->MarkAvailable(ids.size());
    REQUIRE(cliques->HasCliqueIndex(ids.size()));
    vsag::Vector<vsag::InnerIdType> removed(1, 0, common.allocator_.get());
    const auto snapshot =
        cliques->PrepareDelete(removed, kDeleteCliqueSizeThreshold, kDeleteNodeMctThreshold);
    REQUIRE(snapshot.retired_clique_ids.size() == 1);
    REQUIRE(snapshot.repair_node_ids.size() == 1);
    REQUIRE(snapshot.repair_node_ids[0] == 5);
    index.candidate_searches = 0;
    index.fail_candidate_search = true;
    REQUIRE_THROWS_AS(index.Remove({ids[0]}, vsag::RemoveMode::FORCE_REMOVE), std::bad_alloc);
    index.fail_candidate_search = false;
    REQUIRE(index.candidate_searches == 1);
    // Physical deletion is not rolled back. Queries must fall back to the repaired HGraph,
    // never read the old CSR with moved IDs, even after a subsequent no-op removal.
    REQUIRE(index.GetNumElements() == 5);
    for (uint64_t pass = 0; pass < 2; ++pass) {
        REQUIRE_FALSE(vsag::JsonType::Parse(index.GetStats())["mci_has_index"].GetBool());
        auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
        auto result = index.vsag::HGraph::KnnSearch(
            make_dataset(ids, vectors, 5, 1, 2),
            5,
            R"({"hgraph":{"ef_search":100,"use_mci":true,"hgraph_valid_ratio_threshold":1}})",
            filter);
        REQUIRE(result->GetDim() == 5);
        REQUIRE(result->GetIds()[0] == ids[5]);
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            REQUIRE(result->GetIds()[i] != ids[0]);
        }
        REQUIRE(index.Remove({-1}, vsag::RemoveMode::MARK_REMOVE) == 0);
    }
}

TEST_CASE("HGraph companion MCI serializes concurrent initial Add", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t batch_count = 24;
    constexpr int64_t total = batch_count * 2;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 6000);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total * dim; ++i) {
        vectors[i] = static_cast<float>((i * 17) % 101);
    }

    auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(index.has_value());
    std::atomic<uint32_t> ready{0};
    std::atomic<bool> start{false};
    auto add_batch = [&](int64_t offset) {
        ready.fetch_add(1, std::memory_order_release);
        while (not start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        return index.value()->Add(make_dataset(ids, vectors, offset, batch_count, dim));
    };
    auto first = std::async(std::launch::async, add_batch, 0);
    auto second = std::async(std::launch::async, add_batch, batch_count);
    while (ready.load(std::memory_order_acquire) != 2) {
        std::this_thread::yield();
    }
    start.store(true, std::memory_order_release);

    REQUIRE(first.get().has_value());
    REQUIRE(second.get().has_value());
    REQUIRE(index.value()->GetNumElements() == total);
    const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(stats["mci_has_index"].GetBool());
}

TEST_CASE("HGraph MCI fast search survives mutations automatic compaction and serialization",
          "[ut][hgraph][mci][flush]") {
    constexpr int64_t total = 32;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total * dim; ++i) {
        vectors[i] = static_cast<float>((i * 17) % 101);
    }
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["base_io_type"].SetString("memory_io");
    params["index_param"]["mci_delete_clique_size_threshold"].SetInt(5);
    auto created = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto query = make_dataset(ids, vectors, 0, 1, dim);
    const auto search_params = R"({"hgraph":{"ef_search":64,"mci_seed_ratio":100,
        "hgraph_valid_ratio_threshold":1.0}})";
    auto verify = [&](const vsag::IndexPtr& target, bool removed) {
        auto result = target->KnnSearch(query, total, search_params, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetStatistics({"mci_raw_float_csr"})[0] == "true");
        REQUIRE(result.value()->GetDim() == total - (removed ? 1 : 0));
        std::vector<int64_t> found(result.value()->GetIds(),
                                   result.value()->GetIds() + result.value()->GetDim());
        std::sort(found.begin(), found.end());
        auto expected = ids;
        if (removed) {
            expected.erase(expected.begin());
        }
        REQUIRE(found == expected);
        return result.value();
    };
    verify(index, false);
    REQUIRE(index->Remove(ids[0]).value() == 1);
    verify(index, true);
    REQUIRE(index->Add(make_dataset(ids, vectors, 0, 1, dim)).has_value());
    auto before = verify(index, false);
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_inactive_node_count"].GetInt() == 1);
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(serialized.value()).has_value());
    auto after = verify(restored.value(), false);
    for (int64_t i = 0; i < before->GetDim(); ++i) {
        REQUIRE(before->GetIds()[i] == after->GetIds()[i]);
        REQUIRE(before->GetDistances()[i] == after->GetDistances()[i]);
    }
    REQUIRE(restored.value()->Remove(ids[0]).value() == 1);
    verify(restored.value(), true);

    auto concurrent_queries = std::async(std::launch::async, [&]() {
        for (uint64_t i = 0; i < 200; ++i) {
            auto result = index->KnnSearch(query, total, search_params, filter);
            if (not result.has_value()) {
                return result.error().message;
            }
            const auto count = result.value()->GetDim();
            // An in-flight mutation unpublishes MCI and may fall back to approximate HGraph
            // traversal, which can be empty with a deleted entry point. Check result safety
            // here, and complete coverage after mutations finish.
            if (count < 0 or count > total) {
                return std::string("unexpected count: ") + std::to_string(count) +
                       " route: " + result.value()->GetStatistics({"mci_hybrid_route"})[0];
            }
            if (count == 0) {
                continue;
            }
            std::vector<int64_t> labels(result.value()->GetIds(), result.value()->GetIds() + count);
            std::sort(labels.begin(), labels.end());
            if (std::adjacent_find(labels.begin(), labels.end()) != labels.end()) {
                return std::string("duplicate labels");
            }
            if (not std::includes(ids.begin(), ids.end(), labels.begin(), labels.end())) {
                return std::string("unknown labels");
            }
        }
        return std::string();
    });
    // Cross the 100-mutation boundary while queries run.
    for (uint64_t i = 0; i < 60; ++i) {
        REQUIRE(index->Remove(ids[0]).value() == 1);
        REQUIRE(index->Add(make_dataset(ids, vectors, 0, 1, dim)).has_value());
    }
    const auto concurrent_error = concurrent_queries.get();
    INFO(concurrent_error);
    REQUIRE(concurrent_error.empty());
    verify(index, false);
}

TEST_CASE("HGraph fallback discards candidates marked during traversal", "[ut][hgraph][mci]") {
    constexpr int64_t total = 8;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<float> vectors(total * dim, 1.0F);
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["mci_delete_clique_size_threshold"].SetInt(1);
    auto created = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    class PausedFilter : public HalfRatioAllValidFilter {
    public:
        PausedFilter(const std::vector<int64_t>& labels, std::shared_future<void> resume)
            : HalfRatioAllValidFilter(labels), last_(labels.back()), resume_(std::move(resume)) {
        }
        bool
        CheckValid(int64_t id) const override {
            if (id == last_ and not paused_.exchange(true)) {
                reached.set_value();
                timed_out = resume_.wait_for(std::chrono::seconds(10)) != std::future_status::ready;
            }
            return HalfRatioAllValidFilter::CheckValid(id);
        }
        mutable std::promise<void> reached;
        mutable bool timed_out{false};

    private:
        int64_t last_;
        std::shared_future<void> resume_;
        mutable std::atomic<bool> paused_{false};
    };
    std::promise<void> resume;
    auto filter = std::make_shared<PausedFilter>(ids, resume.get_future().share());
    auto reached = filter->reached.get_future();
    const auto mode = GENERATE(0, 1, 2);
    const bool range = mode == 1;
    const bool batch = mode == 2;
    auto query = make_dataset(ids, vectors, 0, batch ? 2 : 1, dim);
    const auto search_params =
        R"({"hgraph":{"ef_search":64,"use_mci":false,"brute_force_threshold":1.0}})";
    auto search = std::async(std::launch::async, [&]() {
        return range ? index->RangeSearch(query, 1.0F, search_params, filter, total)
                     : index->KnnSearch(query, total, search_params, filter);
    });
    // The ascending brute-force scan has already accepted the first ID when it pauses.
    // Deletion completes before the pending query resumes, even if its initial filter was null.
    const auto status = reached.wait_for(std::chrono::seconds(10));
    auto removed = index->Remove(ids[0]);
    resume.set_value();
    auto result = search.get();
    REQUIRE(status == std::future_status::ready);
    REQUIRE_FALSE(filter->timed_out);
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == (batch ? 2 : 1));
    REQUIRE(result.value()->GetDim() == (batch ? total : total - 1));
    for (int64_t row = 0; row < result.value()->GetNumElements(); ++row) {
        for (int64_t i = 0; i < total - 1; ++i) {
            const auto label = result.value()->GetIds()[row * result.value()->GetDim() + i];
            REQUIRE(label != ids[0]);
            REQUIRE(label != -1);
        }
        if (batch) {
            REQUIRE(result.value()->GetIds()[row * total + total - 1] == -1);
        }
    }
}

TEST_CASE("MCI local candidates deduplicate the bounded input and reset between seeds",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 6;
    params.candidate_limit = 5;
    params.clique_max = 4;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    std::vector<std::atomic<int>> coverage(6);
    for (auto& count : coverage) {
        count.store(0);
    }
    const vsag::InnerIdType neighbors[] = {1, 1, 0, 99, 2, 3};
    auto distance = [](auto, auto) { return 1.0F; };
    auto batch_distance = [](auto, auto, auto, auto, auto, float*) {};
    auto emit = [](const auto&) { FAIL("The candidates are below the local threshold"); };
    for (uint64_t round = 0; round < 2; ++round) {
        const auto stats =
            builder.Build<false>(0, neighbors, 6, 1.0F, coverage, distance, batch_distance, emit);
        REQUIRE(stats.candidates == 2);
    }
    coverage[1].store(3);
    const auto stats =
        builder.Build<false>(0, neighbors, 6, 1.0F, coverage, distance, batch_distance, emit);
    REQUIRE(stats.candidates == 1);
}

TEST_CASE("MCI restored tombstoned padding label permits batch KNN", "[ut][hgraph][mci][batch]") {
    constexpr int64_t total = 16;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), -1);
    std::vector<float> vectors(total * dim, 1.0F);
    auto json = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    json["index_param"]["graph_type"].SetString("nsw");
    json["index_param"]["support_force_remove"].SetBool(true);
    const auto params = json.Dump();
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    REQUIRE(index->Remove(-1, vsag::RemoveMode::MARK_REMOVE).value() == 1);
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == total - 1);
    const auto result = restored->KnnSearch(
        make_dataset(ids, vectors, 1, 2, dim), 3, R"({"hgraph":{"ef_search":32}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 2);
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < 6; ++i) {
        REQUIRE(result.value()->GetIds()[i] != -1);
    }
}

TEST_CASE("MCI failed emission does not publish coverage", "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 1;
    params.candidate_limit = 0;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    std::vector<std::atomic<int>> coverage(1);
    coverage[0].store(0);
    auto distance = [](auto, auto) { return 0.0F; };
    auto batch_distance = [](auto, auto, auto, auto, auto, float*) {};
    auto emit = [](const auto&) { throw std::bad_alloc(); };
    REQUIRE_THROWS_AS(
        builder.Build<false>(0, nullptr, 0, 200.0F, coverage, distance, batch_distance, emit),
        std::bad_alloc);
    REQUIRE(coverage[0].load() == 0);
}

TEST_CASE("HGraph MCI physical deletion compacts slots and preserves mixed mutations",
          "[ut][hgraph][mci][force_remove]") {
    constexpr int64_t total = 48;
    constexpr int64_t dim = 8;
    const bool int8 = GENERATE(false, true);
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<float> vectors(total * dim);
    std::vector<int8_t> int8_vectors(total * dim);
    for (int64_t i = 0; i < total * dim; ++i) {
        vectors[i] = int8_vectors[i] = static_cast<int8_t>((i * 17) % 101);
    }
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["dtype"].SetString(int8 ? "int8" : "float32");
    if (int8) {
        params["index_param"]["base_quantization_type"].SetString("int8");
    }
    params["index_param"]["graph_type"].SetString("nsw");
    params["index_param"]["base_io_type"].SetString("memory_io");
    params["index_param"]["support_force_remove"].SetBool(true);
    params["index_param"]["build_thread_count"].SetInt(2);
    params["index_param"]["mci_delete_clique_size_threshold"].SetInt(4);
    auto created = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    auto dataset = [&](int64_t begin, int64_t count) {
        auto data = make_dataset(ids, vectors, begin, count, dim);
        if (int8) {
            data->Int8Vectors(int8_vectors.data() + begin * dim);
        }
        return data;
    };
    REQUIRE(index->Build(dataset(0, total - 4)).has_value());
    REQUIRE(index->Add(dataset(total - 4, 4)).has_value());
    REQUIRE(index->Remove({ids[2], ids[47]}).value() == 2);
    const auto marked = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(marked["mci_total_nodes"].GetInt() == total);
    REQUIRE(marked["mci_inactive_node_count"].GetInt() == 2);
    auto memory_before = index->GetMemoryUsage();
    REQUIRE(index->Remove({ids[0], ids[47], ids[46], ids[0], -1}, vsag::RemoveMode::FORCE_REMOVE)
                .value() == 3);
    REQUIRE(index->GetMemoryUsage() < memory_before);
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_total_nodes"].GetInt() == 45);
    REQUIRE(stats["mci_inactive_node_count"].GetInt() == 1);
    REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    REQUIRE(index->GetNumElements() == 44);
    std::vector<int64_t> active;
    for (auto id : ids) {
        if (id != ids[0] and id != ids[2] and id != ids[46] and id != ids[47]) {
            active.push_back(id);
        }
    }
    auto query = dataset(1, 1);
    const auto search_params = R"({"hgraph":{"ef_search":64,"mci_seed_ratio":100,
        "hgraph_valid_ratio_threshold":1.0}})";
    auto verify = [&]() {
        auto filter = std::make_shared<HalfRatioAllValidFilter>(active);
        auto result = index->KnnSearch(query, total, search_params, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == static_cast<int64_t>(active.size()));
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        if (not int8) {
            REQUIRE(result.value()->GetStatistics({"mci_raw_float_csr"})[0] == "true");
        }
        std::vector<int64_t> found;
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            const auto label = result.value()->GetIds()[i];
            REQUIRE(std::find(active.begin(), active.end(), label) != active.end());
            float distance = 0.0F;
            for (int64_t j = 0; j < dim; ++j) {
                const auto delta = vectors[(label - 100) * dim + j] - vectors[dim + j];
                distance += delta * delta;
            }
            REQUIRE(result.value()->GetDistances()[i] == distance);
            found.push_back(label);
        }
        std::sort(found.begin(), found.end());
        auto expected = active;
        std::sort(expected.begin(), expected.end());
        REQUIRE(found == expected);
    };
    verify();
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(serialized.value()).has_value());
    index = restored.value();
    REQUIRE(index->GetNumElements() == 44);
    REQUIRE(index->GetNumberRemoved() == 1);
    verify();
    REQUIRE(index->Remove(ids[2], vsag::RemoveMode::FORCE_REMOVE).value() == 1);
    verify();
    REQUIRE(index->Add(dataset(46, 2)).has_value());
    active.push_back(ids[46]);
    active.push_back(ids[47]);
    verify();
    REQUIRE(index->Remove(active, vsag::RemoveMode::FORCE_REMOVE).value() == active.size());
    REQUIRE(index->GetNumElements() == 0);
    stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_total_nodes"].GetInt() == 0);
    REQUIRE(stats["mci_inactive_node_count"].GetInt() == 0);
    REQUIRE(index->Remove(-1, vsag::RemoveMode::FORCE_REMOVE).value() == 0);
    REQUIRE(index->Add(dataset(0, total)).has_value());
    active = ids;
    verify();
    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto concurrent_search = std::async(std::launch::async, [&]() {
        for (uint64_t i = 0; i < 100; ++i) {
            auto result = index->KnnSearch(query, total, search_params, filter);
            if (not result.has_value()) {
                return false;
            }
            for (int64_t j = 0; j < result.value()->GetDim(); ++j) {
                const auto label = result.value()->GetIds()[j];
                if (label < ids.front() or label > ids.back()) {
                    return false;
                }
                float expected = 0.0F;
                for (int64_t d = 0; d < dim; ++d) {
                    const auto delta = vectors[(label - 100) * dim + d] - vectors[dim + d];
                    expected += delta * delta;
                }
                if (result.value()->GetDistances()[j] != expected) {
                    return false;
                }
            }
        }
        return true;
    });
    for (uint64_t i = 0; i < 8; ++i) {
        REQUIRE(index->Remove(ids[0], vsag::RemoveMode::FORCE_REMOVE).value() == 1);
        REQUIRE(index->Add(dataset(0, 1)).has_value());
    }
    REQUIRE(concurrent_search.get());
    verify();
}

TEST_CASE("HGraph FP32 MCI fresh snapshots support physical mutation after reload",
          "[ut][hgraph][mci][force_remove][reload_remove]") {
    const bool stream_format = GENERATE(false, true);
    const std::string io = GENERATE("memory_io", "block_memory_io");
    CAPTURE(stream_format, io);
    constexpr int64_t total = 400;
    constexpr int64_t dim = 16;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 1000);
    auto vectors = fixtures::generate_vectors(total, dim);
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["metric_type"].SetString("cosine");
    auto build = params["index_param"];
    build["base_quantization_type"].SetString("fp32");
    build["base_io_type"].SetString(io);
    build["graph_type"].SetString("nsw");
    build["max_degree"].SetInt(32);
    build["ef_construction"].SetInt(200);
    build["build_thread_count"].SetInt(2);
    build["support_force_remove"].SetBool(true);
    build["mci_mcs"].SetInt(50);
    build["mci_clique_max"].SetInt(50);
    build["mci_incremental_clique_max"].SetInt(50);
    auto source = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
    REQUIRE(source->Build(make_dataset(ids, vectors, 0, total, dim)).value().empty());
    auto restored = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
    if (stream_format) {
        std::stringstream stream;
        REQUIRE(source->Serialize(stream).has_value());
        REQUIRE(restored->Deserialize(stream).has_value());
    } else {
        auto binary = source->Serialize();
        REQUIRE(binary.has_value());
        REQUIRE(restored->Deserialize(binary.value()).has_value());
    }
    // Exercise the un-compacted initial snapshot, not one already shrunk by FORCE_REMOVE.
    source.reset();
    for (int64_t stage = 0; stage < 2; ++stage) {
        std::vector<int64_t> removed(ids.begin() + stage * 40, ids.begin() + (stage + 1) * 40);
        REQUIRE(restored->Remove(removed, vsag::RemoveMode::FORCE_REMOVE).value() == 40);
        REQUIRE(restored->GetNumElements() == total - (stage + 1) * 40);
        const auto stats = vsag::JsonType::Parse(restored->GetStats());
        REQUIRE(stats["mci_total_nodes"].GetInt() == restored->GetNumElements());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == restored->GetNumElements());
    }
    for (int64_t stage = 0; stage < 2; ++stage) {
        REQUIRE(restored->Add(make_dataset(ids, vectors, stage * 40, 40, dim)).value().empty());
        REQUIRE(restored->GetNumElements() == total - 40 + stage * 40);
    }
    for (const bool use_mci : {false, true}) {
        auto search = vsag::JsonType::Parse(R"({"hgraph":{"ef_search":400,
            "mci_seed_ratio":100,"hgraph_valid_ratio_threshold":1.0}})");
        search["hgraph"]["use_mci"].SetBool(use_mci);
        auto result = restored->KnnSearch(make_dataset(ids, vectors, 100, 1, dim),
                                          10,
                                          search.Dump(),
                                          std::make_shared<HalfRatioAllValidFilter>(ids));
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 10);
        REQUIRE(result.value()->GetIds()[0] == ids[100]);
    }
}

TEST_CASE("HGraph MCI force remove handles marked entry points and shadowed labels",
          "[ut][hgraph][mci][force_remove]") {
    std::vector<int64_t> ids{100, 101, 102, 103, 104, 105};
    std::vector<float> vectors{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(2));
    params["index_param"]["graph_type"].SetString("nsw");
    params["index_param"]["base_io_type"].SetString("memory_io");
    params["index_param"]["support_force_remove"].SetBool(true);
    params["index_param"]["build_thread_count"].SetInt(2);
    auto created = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, 6, 2)).has_value());

    SECTION("Entry point replacement skips soft-deleted nodes") {
        REQUIRE(index->Remove({100, 101}).value() == 2);
        REQUIRE(index->Remove(100, vsag::RemoveMode::FORCE_REMOVE).value() == 1);
        auto result = index->KnnSearch(make_dataset(ids, vectors, 2, 1, 2),
                                       1,
                                       R"({"hgraph":{"ef_search":64,"use_mci":false}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == 102);
    }

    SECTION("Moving an old tombstone cannot hide the readded live label") {
        REQUIRE(index->Remove(104).value() == 1);
        REQUIRE(index->Add(make_dataset(ids, vectors, 4, 1, 2)).has_value());
        for (auto label : {100, 105, 101}) {
            REQUIRE(index->Remove(label, vsag::RemoveMode::FORCE_REMOVE).value() == 1);
        }
        REQUIRE(index->GetNumElements() == 3);
        REQUIRE(index->GetNumberRemoved() == 1);
        REQUIRE(index->CheckIdExist(104));
        auto blob = index->Serialize();
        REQUIRE(blob.has_value());
        auto restored = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(restored.has_value());
        REQUIRE(restored.value()->Deserialize(blob.value()).has_value());
        REQUIRE(restored.value()->GetNumElements() == 3);
        REQUIRE(restored.value()->CheckIdExist(104));
        auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
        auto result = restored.value()->KnnSearch(
            make_dataset(ids, vectors, 4, 1, 2),
            1,
            R"({"hgraph":{"ef_search":64,"mci_seed_ratio":100,"hgraph_valid_ratio_threshold":1}})",
            filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == 104);
        REQUIRE(result.value()->GetDistances()[0] == 0.0F);
    }
}

TEST_CASE("HGraph MCI filter queries labels under pinned deletion view",
          "[ut][hgraph][mci][label_table]") {
    constexpr int64_t total = 24;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<float> vectors(total * dim, 0.0F);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }
    auto created = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    REQUIRE(index->Remove(ids.back(), vsag::RemoveMode::MARK_REMOVE).value() == 1);

    class AbsentLookupFilter : public HalfRatioAllValidFilter {
    public:
        AbsentLookupFilter(const std::vector<int64_t>& valid, vsag::IndexPtr index)
            : HalfRatioAllValidFilter(valid), index_(std::move(index)) {
        }
        bool
        CheckValid(int64_t id) const override {
            ++callbacks_;
            if (index_->CheckIdExist(999999999) or not index_->CheckIdExist(1000) or
                index_->CheckIdExist(1023)) {
                saw_unexpected_label_ = true;
            }
            auto missing = index_->GetRawVectorByIds(&absent_label_, 1);
            if (missing.has_value()) {
                saw_unexpected_label_ = true;
            }
            return HalfRatioAllValidFilter::CheckValid(id);
        }
        vsag::IndexPtr index_;
        int64_t absent_label_ = 999999999;
        mutable int64_t callbacks_ = 0;
        mutable bool saw_unexpected_label_ = false;
    };
    const std::vector<int64_t> valid(ids.begin(), ids.end() - 1);
    auto filter = std::make_shared<AbsentLookupFilter>(valid, index);
    auto result = index->KnnSearch(
        make_dataset(ids, vectors, 1, 1, dim),
        3,
        R"({"hgraph":{"ef_search":32,"use_mci":true,"mci_seed_ratio":0.5,"mci_seed_coverage":0,"hgraph_valid_ratio_threshold":1.0}})",
        filter);
    if (not result.has_value()) {
        FAIL(result.error().message);
    }
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    REQUIRE(filter->callbacks_ > 0);
    REQUIRE_FALSE(filter->saw_unexpected_label_);
}

TEST_CASE("HGraph companion MCI incrementally updates cliques after Add", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t base_count = 24;
    constexpr int64_t add_count = 4;
    constexpr int64_t total = base_count + add_count;

    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 1000);

    std::vector<float> vectors(total * dim, 0.0F);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }

    auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(index.has_value());

    auto build_result = index.value()->Build(make_dataset(ids, vectors, 0, base_count, dim));
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    REQUIRE(index.value()->GetMemoryUsageDetail().count("mci_cliques") == 1);
    std::stringstream streaming;
    REQUIRE_FALSE(index.value()->SerializeStreaming(streaming).has_value());
    const auto memory_before_add = index.value()->GetMemoryUsage();

    auto add_result = index.value()->Add(make_dataset(ids, vectors, base_count, add_count, dim));
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value().empty());
    REQUIRE(index.value()->GetMemoryUsage() > memory_before_add);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(vectors.data() + (base_count + 1) * dim)
        ->Owner(false);

    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto result = index.value()->KnnSearch(
        query,
        3,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":0.5,"mci_seed_coverage":0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})",
        filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    const auto search_statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(search_statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    REQUIRE(search_statistics["distance_evaluations"].GetUint64() ==
            search_statistics["dist_cmp"].GetUint64());
    REQUIRE(search_statistics["distance_evaluations_by_backend"]["fp32"].GetUint64() ==
            search_statistics["distance_evaluations"].GetUint64());
    const auto expected_seed_count =
        static_cast<uint64_t>(std::ceil(std::sqrt(static_cast<double>(total)) * 0.5));
    REQUIRE(std::stoull(result.value()->GetStatistics({"mci_seed_count"})[0]) ==
            expected_seed_count);

    result = index.value()->KnnSearch(
        query,
        3,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":1.0,"mci_seed_coverage":0,)"
        R"("hgraph_valid_ratio_threshold":1.0,"timeout_ms":0}})",
        filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"is_timeout"})[0] == "true");

    const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(stats["mci_max_clique_size"].GetInt() > 0);

    auto callback_filter = std::make_shared<CallbackOnlyFilter>();
    result = index.value()->KnnSearch(
        query,
        3,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":1.0,"mci_seed_coverage":0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})",
        callback_filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("disabled")");

    auto invalid = vsag::Bitset::Make();
    for (int64_t i = 0; i < total; i += 2) {
        invalid->Set(ids[i]);
    }
    result = index.value()->KnnSearch(
        query,
        3,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":100.0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})",
        invalid);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    REQUIRE(std::stoull(result.value()->GetStatistics({"mci_seed_count"})[0]) == total / 2);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE_FALSE(invalid->Test(result.value()->GetIds()[i]));
    }

    auto all_invalid = vsag::Bitset::Make();
    for (auto id : ids) {
        all_invalid->Set(id);
    }
    result = index.value()->KnnSearch(
        query,
        3,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":1.0,"mci_seed_coverage":0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})",
        all_invalid);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hgraph")");

    const std::vector<int64_t> mixed_ids{9000, ids[base_count + 1]};
    auto mixed_filter = std::make_shared<HalfRatioAllValidFilter>(mixed_ids);
    result = index.value()->KnnSearch(
        query,
        1,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":0.1,"mci_seed_coverage":0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})",
        mixed_filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == ids[base_count + 1]);
    REQUIRE(std::stoull(result.value()->GetStatistics({"mci_seed_count"})[0]) == 0);
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hgraph")");

    const std::vector<int64_t> stale_ids{9000, 9001, 9002};
    auto stale_filter = std::make_shared<CountingValidIdsFilter>(stale_ids);
    result = index.value()->KnnSearch(
        query,
        3,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":1.0,"mci_seed_coverage":0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})",
        stale_filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hgraph")");
    REQUIRE(stale_filter->CheckCount() > 0);
}

TEST_CASE("HGraph cache-accelerated NSW build creates MCI companion", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 16;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 3000);
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<std::string> source_ids(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        vectors[i * dim + 1] = static_cast<float>(i % 3);
        source_ids[i] = "source-" + std::to_string(i);
    }
    auto dataset = vsag::Dataset::Make()
                       ->NumElements(count)
                       ->Dim(dim)
                       ->Ids(ids.data())
                       ->Float32Vectors(vectors.data())
                       ->SourceID(source_ids.data())
                       ->Owner(false);
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["graph_type"].SetString("nsw");

    auto source_index = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(source_index.has_value());
    auto result = source_index.value()->Build(dataset);
    REQUIRE(result.has_value());
    std::stringstream cache;
    REQUIRE(source_index.value()->ExportCache(cache).has_value());

    auto cached_index = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(cached_index.has_value());
    REQUIRE(cached_index.value()->ImportCache(cache).has_value());
    result = cached_index.value()->Build(dataset);
    REQUIRE(result.has_value());
    const auto stats = vsag::JsonType::Parse(cached_index.value()->GetStats());
    REQUIRE(stats["mci_has_index"].GetBool());
}

TEST_CASE("HGraph companion MCI incrementally adds INT8 vectors", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t base_count = 12;
    constexpr int64_t add_count = 2;
    constexpr int64_t total = base_count + add_count;

    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["dtype"].SetString("int8");
    params["index_param"]["base_quantization_type"].SetString("int8");
    auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(index.has_value());

    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 2000);
    std::vector<int8_t> vectors(total * dim);
    for (int64_t i = 0; i < total * dim; ++i) {
        vectors[i] = static_cast<int8_t>((i * 7) % 31);
    }
    auto make_int8_dataset = [&](int64_t offset, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data() + offset)
            ->Int8Vectors(vectors.data() + offset * dim)
            ->Owner(false);
    };

    auto result = index.value()->Build(make_int8_dataset(0, base_count));
    REQUIRE(result.has_value());
    REQUIRE(result.value().empty());
    result = index.value()->Add(make_int8_dataset(base_count, add_count));
    REQUIRE(result.has_value());
    REQUIRE(result.value().empty());
    REQUIRE(index.value()->GetNumElements() == total);

    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Int8Vectors(vectors.data())->Owner(false);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto search_result =
        index.value()->KnnSearch(query,
                                 3,
                                 R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":1.0,)"
                                 R"("hgraph_valid_ratio_threshold":1.0}})",
                                 filter);
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    // The seed budget covers every valid point, so neither clique expansion nor
    // HGraph navigation should add work, including after incremental insertion.
    REQUIRE(std::stoull(search_result.value()->GetStatistics({"dist_cmp"})[0]) == total);
    REQUIRE(std::stoull(search_result.value()->GetStatistics({"hops"})[0]) == 0);
    const auto search_stats = vsag::JsonType::Parse(search_result.value()->GetStatistics());
    REQUIRE(search_stats["distance_evaluations_by_phase"]["routing"].GetUint64() == 0);
}

TEST_CASE("HGraph analyzer sends only typed INT8 query buffers", "[ut][hgraph][mci]") {
    constexpr uint64_t dim = 4;
    constexpr uint64_t total = 12;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = config["index_param"];
    params["base_quantization_type"].SetString("int8");
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.data_type_ = vsag::DataTypes::DATA_TYPE_INT8;
    Int8QueryCheckingHGraph index(vsag::HGraph::CheckAndMappingExternalParam(params, common),
                                  common);
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 2000);
    index.expected_vectors.resize(total * dim);
    for (uint64_t i = 0; i < total * dim; ++i) {
        index.expected_vectors[i] = static_cast<int8_t>(static_cast<int>(i * 7 % 31) - 15);
    }
    auto dataset = vsag::Dataset::Make()
                       ->NumElements(total)
                       ->Dim(dim)
                       ->Ids(ids.data())
                       ->Int8Vectors(index.expected_vectors.data())
                       ->Owner(false);
    REQUIRE(index.Build(dataset).empty());
    index.inspect_queries = true;
    vsag::AnalyzerParam analyzer_params(common.allocator_.get());
    analyzer_params.base_sample_size = total;
    analyzer_params.topk = 3;
    vsag::HGraphAnalyzer analyzer(&index, analyzer_params);
    REQUIRE(std::isfinite(analyzer.GetBaseSearchRecall(R"({"hgraph":{"ef_search":100}})")));
    REQUIRE(std::isfinite(analyzer.GetBaseSearchTimeCost(R"({"hgraph":{"ef_search":100}})")));
    REQUIRE(index.queries == total);
}

TEST_CASE("MCI final coverage deduplicates wide neighborhoods in input order",
          "[ut][hgraph][mci][shared_build][coverage_repair]") {
    vsag::DefaultAllocator allocator;
    constexpr uint64_t total = 512;
    constexpr uint64_t degree = 256;
    std::vector<std::atomic<int>> coverage(total);
    for (auto& count : coverage) {
        count.store(1);
    }
    coverage.back().store(0);
    uint64_t visited = 0;
    auto visit_neighbors = [&](vsag::InnerIdType seed, auto visitor) {
        REQUIRE(seed == total - 1);
        REQUIRE(visitor(seed));
        REQUIRE(visitor(total));
        for (vsag::InnerIdType id = total - 2; id > 0; --id) {
            ++visited;
            if (not visitor(id)) {
                break;
            }
            REQUIRE(visitor(id));
        }
    };
    vsag::Vector<vsag::Vector<vsag::InnerIdType>> cliques(&allocator);
    REQUIRE(vsag::EnsureMCICliqueCoverage(
                total, degree, 100, coverage, visit_neighbors, cliques, &allocator) == 1);
    REQUIRE(visited == degree - 1);
    REQUIRE(cliques.size() == 1);
    REQUIRE(cliques[0].size() == 100);
    for (uint64_t i = 0; i < 99; ++i) {
        REQUIRE(cliques[0][i] == total - degree + i);
    }
    REQUIRE(cliques[0].back() == total - 1);
    for (uint64_t id = 0; id < total; ++id) {
        const bool added = id >= total - degree and id < total - degree + 99;
        REQUIRE(coverage[id].load() == 1 + static_cast<int>(added));
    }
}

TEMPLATE_TEST_CASE("MCI final coverage pass preserves seeds and stored membership counts",
                   "[ut][hgraph][mci][shared_build][coverage_repair]",
                   int,
                   uint32_t) {
    vsag::DefaultAllocator allocator;
    constexpr uint64_t total = 8;
    std::vector<std::atomic<TestType>> coverage(total);
    for (auto& count : coverage) {
        count.store(1);
    }
    coverage[6].store(0);
    coverage[7].store(0);
    vsag::Vector<vsag::Vector<vsag::InnerIdType>> cliques(&allocator);
    cliques.emplace_back(&allocator);
    cliques.back().assign({0, 1, 2, 3, 4, 5});
    uint64_t visited = 0;
    auto visit_neighbors = [&](vsag::InnerIdType seed, auto visitor) {
        ++visited;
        if (seed == 6) {
            // Duplicate/self/invalid neighbors must not consume the candidate budget.
            const vsag::InnerIdType row[]{6, 99, 0, 0, 1, 2, 3, 4, 5};
            for (auto id : row) {
                if (not visitor(id)) {
                    break;
                }
            }
        }
        // Seed 7 is isolated and needs a singleton.
    };
    REQUIRE(vsag::EnsureMCICliqueCoverage(
                total, 5, 3, coverage, visit_neighbors, cliques, &allocator) == 2);
    REQUIRE(visited == 2);
    REQUIRE(cliques.size() == 3);
    // Normalization truncates a high-ID seed, then restores it in the stored clique.
    REQUIRE(std::vector<vsag::InnerIdType>(cliques[1].begin(), cliques[1].end()) ==
            std::vector<vsag::InnerIdType>{0, 1, 6});
    REQUIRE(cliques[2].size() == 1);
    REQUIRE(cliques[2].front() == 7);
    std::vector<uint64_t> actual(total, 0);
    for (const auto& clique : cliques) {
        for (auto id : clique) {
            ++actual[id];
        }
    }
    for (uint64_t id = 0; id < total; ++id) {
        REQUIRE(coverage[id].load() == actual[id]);
        REQUIRE(actual[id] > 0);
    }
    // A second pass must neither read graph rows nor append duplicate cliques.
    REQUIRE(vsag::EnsureMCICliqueCoverage(
                total, 5, 3, coverage, visit_neighbors, cliques, &allocator) == 0);
    REQUIRE(visited == 2);
    REQUIRE(cliques.size() == 3);
}

TEST_CASE("MCI final coverage pass handles empty and singleton graphs",
          "[ut][hgraph][mci][shared_build][coverage_repair]") {
    vsag::DefaultAllocator allocator;
    const uint64_t total = GENERATE(0, 1);
    std::vector<std::atomic<int>> coverage(total);
    for (auto& count : coverage) {
        count.store(0);
    }
    vsag::Vector<vsag::Vector<vsag::InnerIdType>> cliques(&allocator);
    auto visit_neighbors = [](vsag::InnerIdType, auto) { FAIL("unexpected graph access"); };
    REQUIRE(vsag::EnsureMCICliqueCoverage(
                total, 0, 1, coverage, visit_neighbors, cliques, &allocator) == total);
    REQUIRE(cliques.size() == total);
    if (total == 1) {
        REQUIRE(cliques.front().size() == 1);
        REQUIRE(cliques.front().front() == 0);
        REQUIRE(coverage[0].load() == 1);
    }
}

TEST_CASE("MCI full build covers duplicate vectors after alpha exhaustion",
          "[ut][hgraph][mci][shared_build][coverage_repair]") {
    vsag::DefaultAllocator allocator;
    constexpr uint64_t total = 256;
    constexpr uint64_t mcs = 200;
    std::vector<float> vectors(total, 1.0F);
    std::vector<vsag::InnerIdType> rows(total * mcs);
    for (uint64_t seed = 0; seed < total; ++seed) {
        uint64_t count = 0;
        for (vsag::InnerIdType id = 0; count < mcs; ++id) {
            if (id != seed) {
                rows[seed * mcs + count++] = id;
            }
        }
    }
    vsag::MCIGraphView graph;
    graph.neighbors = rows.data();
    graph.total = total;
    graph.row_stride = mcs;
    graph.uniform_count = mcs;
    vsag::MCIV3BuildParams params;
    params.total = total;
    params.dim = 1;
    params.candidate_limit = mcs;
    params.clique_max = 50;
    params.thread_count = GENERATE(1, 4);
    params.metric = vsag::MetricType::METRIC_TYPE_COSINE;
    const auto cliques = vsag::BuildMCICliques(vectors.data(), graph, params, &allocator);
    std::vector<bool> covered(total, false);
    for (const auto& clique : cliques) {
        REQUIRE_FALSE(clique.empty());
        REQUIRE(clique.size() <= params.candidate_limit + 1);
        for (auto id : clique) {
            REQUIRE(id < total);
            covered[id] = true;
        }
    }
    REQUIRE(std::count(covered.begin(), covered.end(), true) == total);
}

TEST_CASE("MCI shared local builder expands past a two-node clique",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 3;
    params.dim = 1;
    params.candidate_limit = 2;
    params.clique_max = 3;
    params.max_degree = 2;
    params.metric = vsag::MetricType::METRIC_TYPE_L2SQR;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    std::vector<std::atomic<int>> coverage(3);
    coverage[0].store(0);
    coverage[1].store(1);
    coverage[2].store(1);
    const vsag::InnerIdType neighbors[]{1, 2};
    auto distance = [](vsag::InnerIdType lhs, vsag::InnerIdType rhs) {
        const float delta = static_cast<float>(lhs) - static_cast<float>(rhs);
        return delta * delta;
    };
    auto batch = [&](auto lhs, auto a, auto b, auto c, auto d, float* values) {
        const vsag::InnerIdType ids[]{a, b, c, d};
        for (uint64_t i = 0; i < 4; ++i) {
            values[i] = distance(lhs, ids[i]);
        }
    };
    std::vector<std::vector<vsag::InnerIdType>> emitted;
    auto emit = [&](const auto& clique) { emitted.emplace_back(clique.begin(), clique.end()); };
    builder.Build(0, neighbors, 2, 1.2F, coverage, distance, batch, emit);
    REQUIRE(emitted.empty());
    REQUIRE(coverage[0].load() == 0);
    builder.Build(0, neighbors, 2, 4.8F, coverage, distance, batch, emit);
    REQUIRE(emitted.size() == 1);
    std::sort(emitted[0].begin(), emitted[0].end());
    REQUIRE(emitted[0] == std::vector<vsag::InnerIdType>{0, 1, 2});
    REQUIRE(coverage[0].load() == 1);
    REQUIRE(coverage[1].load() == 2);
    REQUIRE(coverage[2].load() == 2);

    const std::vector<float> vectors{0.0F, 1.0F, 2.0F};
    const std::vector<vsag::InnerIdType> rows{1, 2, 0, 2, 0, 1};
    vsag::MCIGraphView graph;
    graph.neighbors = rows.data();
    graph.total = 3;
    graph.row_stride = 2;
    graph.uniform_count = 2;
    const auto full = vsag::BuildMCICliques(vectors.data(), graph, params, &allocator);
    REQUIRE(full.size() == 1);
    auto members = full[0];
    std::sort(members.begin(), members.end());
    REQUIRE(std::equal(members.begin(), members.end(), emitted[0].begin(), emitted[0].end()));
}

TEST_CASE("MCI shared builder fallback counts only stored members",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 6;
    params.candidate_limit = 5;
    params.clique_max = 3;
    params.clique_size_cap = 3;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    std::vector<std::atomic<int>> coverage(6);
    for (auto& count : coverage) {
        count.store(1);
    }
    coverage[0].store(0);
    // All distances vanish: the unchanged strict seed-edge bound triggers high-alpha fallback.
    auto distance = [](auto, auto) { return 0.0F; };
    uint64_t batches = 0;
    auto batch = [&](auto, auto, auto, auto, auto, float* values) {
        ++batches;
        std::fill_n(values, 4, 0.0F);
    };
    const vsag::InnerIdType neighbors[]{1, 2, 3, 4, 5};
    std::vector<vsag::InnerIdType> stored;
    builder.Build(0, neighbors, 5, 101.0F, coverage, distance, batch, [&](const auto& clique) {
        stored.assign(clique.begin(), clique.end());
    });
    REQUIRE(batches > 0);
    REQUIRE(stored.size() == 3);
    REQUIRE(stored.front() == 0);
    for (uint64_t i = 0; i < coverage.size(); ++i) {
        const int before = i == 0 ? 0 : 1;
        const bool present = std::find(stored.begin(), stored.end(), i) != stored.end();
        REQUIRE(coverage[i].load() == before + static_cast<int>(present));
    }

    for (auto& count : coverage) {
        count.store(1);
    }
    coverage[0].store(0);
    // Duplicates, the seed and out-of-range IDs do not count toward the threshold.
    const vsag::InnerIdType sparse_neighbors[]{1, 1, 0, 99};
    stored.clear();
    builder.Build(
        0, sparse_neighbors, 4, 100.0F, coverage, distance, batch, [&](const auto& clique) {
            stored.assign(clique.begin(), clique.end());
        });
    REQUIRE(stored.empty());
    builder.Build(
        0, sparse_neighbors, 4, 101.0F, coverage, distance, batch, [&](const auto& clique) {
            stored.assign(clique.begin(), clique.end());
        });
    REQUIRE(stored == std::vector<vsag::InnerIdType>{0, 1});
    REQUIRE(coverage[0].load() == 1);
    REQUIRE(coverage[1].load() == 2);
    REQUIRE(coverage[2].load() == 1);
}

TEST_CASE("HGraph Add uses the full-build local clique size threshold",
          "[ut][hgraph][mci][shared_build]") {
    const std::string io = GENERATE("memory_io", "block_memory_io");
    constexpr int64_t dim = 4;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = config["index_param"];
    params["graph_type"].SetString("nsw");
    params["base_io_type"].SetString(io);
    params["build_thread_count"].SetInt(1);
    params["mci_mcs"].SetInt(3);
    params["mci_clique_max"].SetInt(3);
    params["mci_incremental_clique_max"].SetInt(3);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(index.has_value());
    std::vector<int64_t> ids{10, 20, 30, 40};
    std::vector<float> vectors{1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0};
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, 3, dim)).has_value());
    auto before = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(before["mci_total_clique_count"].GetInt() == 1);
    REQUIRE(before["mci_max_clique_size"].GetInt() == 3);
    // The existing clique is full. At alpha=1.2, the old greedy branch emitted only {0,1}.
    REQUIRE(index.value()->Add(make_dataset(ids, vectors, 3, 1, dim)).has_value());
    auto after = vsag::JsonType::Parse(index.value()->GetStats());
    REQUIRE(after["mci_covered_nodes"].GetInt() == 4);
    // The shared builder first emits three members, then adds the remaining neighbor in
    // a two-member clique to reach min(50, N-1)=3 distinct neighbors.
    REQUIRE(after["mci_delta_clique_count"].GetInt() == 2);
    REQUIRE(after["mci_delta_clique_membership_count"].GetInt() == 5);
    vsag::DefaultAllocator allocator;
    REQUIRE(snapshot_degree(read_mci_snapshot(index.value(), &allocator), 3) == 3);
}

TEST_CASE("MCI Add stops at unique degree rather than clique count",
          "[ut][hgraph][mci][degree_add]") {
    const std::string scenario =
        GENERATE("join", "mixed", "build", "default", "configured", "exhausted", "marked");
    const std::string io = GENERATE("memory_io", "block_memory_io");
    CAPTURE(scenario, io);
    const bool large_index = scenario == "default" or scenario == "configured";
    const int64_t total = large_index ? 101 : 9;
    const int64_t dim = total;
    std::vector<int64_t> ids(total + 1);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<float> vectors((total + 1) * dim, 0.0F);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim + i] = 1.0F;
    }
    auto configuration = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto parameters = configuration["index_param"];
    parameters["graph_type"].SetString("nsw");
    parameters["max_degree"].SetInt(large_index ? 128 : 32);
    parameters["base_io_type"].SetString(io);
    parameters["build_thread_count"].SetInt(1);
    parameters["mci_mcs"].SetInt(large_index ? 200 : total);
    parameters["mci_clique_max"].SetInt(3);
    parameters["mci_incremental_clique_max"].SetInt(3);
    parameters["mci_incremental_join_ratio_threshold"].SetFloat(1.0F);
    if (scenario == "configured") {
        parameters["mci_incremental_degree_min"].SetInt(100);
    }
    if (not large_index) {
        parameters["mci_incremental_degree_n_divisor"].SetInt(scenario == "marked" ? 2 : 1);
        parameters["mci_incremental_degree_mcs_divisor"].SetInt(1);
    }
    const auto json = configuration.Dump();
    auto built = vsag::Factory::CreateIndex("hgraph", json);
    REQUIRE(built.has_value());
    REQUIRE(built.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    std::vector<std::vector<vsag::InnerIdType>> cliques;
    if (scenario == "build") {
        cliques = {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};  // All existing cliques are full.
    } else if (scenario == "mixed") {
        cliques = {{0, 1}, {2, 3, 4}, {5, 6, 7}, {6, 7, 8}};
    } else if (scenario == "exhausted") {
        // Saturated memberships exclude every candidate from local construction.
        for (uint64_t repeat = 0; repeat < 3; ++repeat) {
            cliques.insert(cliques.end(), {{0, 1, 2}, {3, 4, 5}, {6, 7, 8}});
        }
    } else {
        // The duplicate clique must be skipped because it contributes no new neighbor.
        cliques.push_back({0, 1});
        for (vsag::InnerIdType id = 1; id < total; ++id) {
            cliques.push_back(
                {0, id});  // Strong overlap: k joined cliques give only k+1 neighbors.
        }
    }
    auto index = with_mci_fixture(built.value(), json, cliques);
    REQUIRE(vsag::JsonType::Parse(index->GetStats())["mci_base_clique_count"].GetInt() ==
            static_cast<int64_t>(cliques.size()));
    if (scenario == "marked") {
        REQUIRE(index->Remove(ids[total - 1], vsag::RemoveMode::MARK_REMOVE).value() == 1);
    }
    REQUIRE(index->Add(make_dataset(ids, vectors, total, 1, dim)).has_value());
    const auto stats = vsag::JsonType::Parse(index->GetStats());
    INFO(stats.Dump());
    REQUIRE(stats["mci_covered_nodes"].GetInt() == total + (scenario == "marked" ? 0 : 1));
    if (scenario == "join") {
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 8);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    } else if (scenario == "mixed") {
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 1);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() > 0);
    } else if (scenario == "build") {
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 0);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() >= 5);
    } else if (scenario == "default") {
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 49);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    } else if (scenario == "configured") {
        // Target 100 requires 99 overlapping two-member cliques, not just the first JOIN.
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 99);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    } else if (scenario == "marked") {
        // The degree floor is capped at eight other live points, excluding the mark.
        REQUIRE(index->GetNumElements() == total);
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 7);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    } else {
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 1);
        REQUIRE(stats["mci_delta_clique_membership_count"].GetInt() == 1);
    }
    vsag::DefaultAllocator allocator;
    auto snapshot = read_mci_snapshot(index, &allocator);
    REQUIRE(snapshot.labels[total] == ids[total]);
    const uint64_t expected = scenario == "default"      ? 50
                              : scenario == "configured" ? 100
                              : scenario == "exhausted"  ? 0
                              : scenario == "marked"     ? total - 1
                                                         : total;
    REQUIRE(snapshot_degree(snapshot, total) == expected);
    auto restored = vsag::Factory::CreateIndex("hgraph", json);
    REQUIRE(restored.has_value());
    std::stringstream stream(snapshot.bytes);
    REQUIRE(restored.value()->Deserialize(stream).has_value());
    REQUIRE(snapshot_degree(read_mci_snapshot(restored.value(), &allocator), total) == expected);
}

TEST_CASE("MCI local builder relaxes negative similarities without accepting every edge",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 3;
    params.candidate_limit = 2;
    params.clique_max = 3;
    params.max_degree = 2;
    params.metric = vsag::MetricType::METRIC_TYPE_IP;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    const float vectors[3][2]{{1, 0}, {-1, 2}, {-1, -2}};
    auto distance = [&](auto lhs, auto rhs) {
        return 1.0F - vectors[lhs][0] * vectors[rhs][0] - vectors[lhs][1] * vectors[rhs][1];
    };
    auto batch = [&](auto lhs, auto a, auto b, auto c, auto d, float* values) {
        values[0] = distance(lhs, a);
        values[1] = distance(lhs, b);
        values[2] = distance(lhs, c);
        values[3] = distance(lhs, d);
    };
    std::vector<std::atomic<int>> coverage(3);
    coverage[0].store(0);
    coverage[1].store(1);
    coverage[2].store(1);
    const vsag::InnerIdType neighbors[]{1, 2};
    uint64_t emitted = 0;
    auto emit = [&](const auto& clique) {
        REQUIRE(clique.size() == 3);
        ++emitted;
    };
    const auto narrow = builder.Build(0, neighbors, 2, 2.0F, coverage, distance, batch, emit);
    REQUIRE(narrow.edges == 2);
    REQUIRE(emitted == 0);
    REQUIRE(coverage[0].load() == 0);
    const auto wide = builder.Build(0, neighbors, 2, 4.0F, coverage, distance, batch, emit);
    REQUIRE(wide.edges == 3);
    REQUIRE(emitted == 1);
    REQUIRE(coverage[0].load() == 1);
}

TEST_CASE("MCI compact local coverage retains global membership thresholds",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 1000;
    params.candidate_limit = 2;
    params.clique_max = 3;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    std::vector<std::atomic<int>> coverage(3);
    const auto memberships = GENERATE(9, 10);
    coverage[0].store(0);
    coverage[1].store(memberships);
    coverage[2].store(1);
    const vsag::InnerIdType neighbors[]{1, 2};
    auto distance = [](auto, auto) { return 1.0F; };
    auto batch = [](auto, auto, auto, auto, auto, float* values) { std::fill_n(values, 4, 1.0F); };
    uint64_t emitted = 0;
    auto stats = builder.Build(
        0, neighbors, 2, 2.0F, coverage, distance, batch, [&](const auto&) { ++emitted; });
    // Nine global memberships exceed the local vector length, but not 1000 / 100.
    REQUIRE(stats.candidates == (memberships == 9 ? 2 : 1));
    REQUIRE(emitted == (memberships == 9 ? 1 : 0));
    REQUIRE(coverage[0].load() == (memberships == 9 ? 1 : 0));
}

TEST_CASE("MCI builder expands negative inner-product distances", "[ut][hgraph][mci]") {
    constexpr uint64_t total = 3;
    constexpr uint64_t dim = 2;
    const std::vector<float> vectors{10.0F, 0.0F, 9.9F, 0.0F, 9.8F, 0.0F};
    const std::vector<vsag::InnerIdType> neighbors{1, 2, 0, 2, 0, 1};

    vsag::MCIGraphView graph;
    graph.neighbors = neighbors.data();
    graph.total = total;
    graph.row_stride = 2;
    graph.uniform_count = 2;
    vsag::MCIV3BuildParams params;
    params.total = total;
    params.dim = dim;
    params.candidate_limit = 2;
    params.clique_max = 3;
    params.max_degree = 2;
    params.alpha = 1.2F;
    params.thread_count = 1;
    params.metric = vsag::MetricType::METRIC_TYPE_IP;

    vsag::DefaultAllocator allocator;
    const auto cliques = vsag::BuildMCICliques(vectors.data(), graph, params, &allocator);
    REQUIRE(std::any_of(
        cliques.begin(), cliques.end(), [](const auto& clique) { return clique.size() == total; }));
}

TEST_CASE("MCI builder preserves L2 differences for large coordinates", "[ut][hgraph][mci]") {
    constexpr uint64_t total = 3;
    constexpr uint64_t dim = 2;
    const std::vector<float> vectors{1.0e8F, 1.0F, 1.0e8F, 2.0F, 1.0e8F, 100.0F};
    const std::vector<vsag::InnerIdType> neighbors{1, 2, 0, 2, 0, 1};

    vsag::MCIGraphView graph;
    graph.neighbors = neighbors.data();
    graph.total = total;
    graph.row_stride = 2;
    graph.uniform_count = 2;
    vsag::MCIV3BuildParams params;
    params.total = total;
    params.dim = dim;
    params.candidate_limit = 2;
    params.clique_max = 3;
    params.max_degree = 2;
    params.alpha = 1.2F;
    params.thread_count = 1;
    params.metric = vsag::MetricType::METRIC_TYPE_L2SQR;

    vsag::DefaultAllocator allocator;
    const auto cliques = vsag::BuildMCICliques(vectors.data(), graph, params, &allocator);
    REQUIRE(std::any_of(cliques.begin(), cliques.end(), [](const auto& clique) {
        return std::find(clique.begin(), clique.end(), 0) != clique.end() and
               std::find(clique.begin(), clique.end(), 1) != clique.end();
    }));
}

TEST_CASE("MCI builder includes duplicate-vector seed edges", "[ut][hgraph][mci]") {
    constexpr uint64_t total = 3;
    constexpr uint64_t dim = 2;
    const std::vector<float> vectors(total * dim, 1.0F);
    const std::vector<vsag::InnerIdType> neighbors{1, 2, 0, 2, 0, 1};

    vsag::MCIGraphView graph;
    graph.neighbors = neighbors.data();
    graph.total = total;
    graph.row_stride = 2;
    graph.uniform_count = 2;
    vsag::MCIV3BuildParams params;
    params.total = total;
    params.dim = dim;
    params.candidate_limit = 2;
    params.clique_max = 3;
    params.max_degree = 2;
    params.alpha = 1.2F;
    params.thread_count = 1;
    params.metric = vsag::MetricType::METRIC_TYPE_L2SQR;

    vsag::DefaultAllocator allocator;
    const auto cliques = vsag::BuildMCICliques(vectors.data(), graph, params, &allocator);
    REQUIRE(std::any_of(
        cliques.begin(), cliques.end(), [](const auto& clique) { return clique.size() == total; }));
}

TEST_CASE("MCI builder keeps maximal cliques larger than clique_max", "[ut][hgraph][mci]") {
    constexpr uint64_t total = 6;
    constexpr uint64_t dim = 2;
    const std::vector<float> vectors{
        0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F, 10.0F, 10.0F, 11.0F, 10.0F, 10.0F, 11.0F};
    const std::vector<vsag::InnerIdType> neighbors{1, 2, 0, 0, 0, 0, 2, 0, 1, 1, 1, 1,
                                                   0, 1, 2, 2, 2, 2, 4, 5, 3, 3, 3, 3,
                                                   5, 3, 4, 4, 4, 4, 3, 4, 5, 5, 5, 5};
    const std::vector<uint32_t> counts(total, 2);

    vsag::MCIGraphView graph;
    graph.neighbors = neighbors.data();
    graph.counts = counts.data();
    graph.total = total;
    graph.row_stride = 6;
    vsag::MCIV3BuildParams params;
    params.total = total;
    params.dim = dim;
    params.candidate_limit = 5;
    params.clique_max = 2;
    params.max_degree = 2;
    params.alpha = 2.1F;
    params.thread_count = 2;
    params.metric = vsag::MetricType::METRIC_TYPE_L2SQR;

    vsag::DefaultAllocator allocator;
    const auto cliques = vsag::BuildMCICliques(vectors.data(), graph, params, &allocator);
    REQUIRE_FALSE(cliques.empty());
    // clique_max is a lower bound on the size of a maximal clique, never a cap: an enumerated clique
    // is stored in full, so it may grow up to the candidate pool (mcs neighbours plus the seed).
    REQUIRE(std::all_of(cliques.begin(), cliques.end(), [&](const auto& clique) {
        return clique.size() >= params.clique_max and clique.size() <= params.candidate_limit + 1;
    }));
    // Both clusters of this data are triangles, so a size-3 maximal clique must survive intact.
    REQUIRE(std::any_of(
        cliques.begin(), cliques.end(), [](const auto& clique) { return clique.size() == 3; }));
}

TEST_CASE("MCI builder stores a full candidate-pool clique", "[ut][hgraph][mci]") {
    // Every pair of vectors is equally far apart, so each seed sees a complete graph over its
    // candidate pool and the only maximal clique has size candidate_limit + 1.
    constexpr uint64_t total = 7;
    constexpr uint64_t dim = 7;
    constexpr uint64_t candidate_limit = 6;
    std::vector<float> vectors(total * dim, 0.0F);
    for (uint64_t id = 0; id < total; ++id) {
        vectors[id * dim + id] = 1.0F;
    }
    std::vector<vsag::InnerIdType> neighbors(total * candidate_limit);
    for (uint64_t id = 0; id < total; ++id) {
        uint64_t rank = 0;
        for (uint64_t other = 0; other < total; ++other) {
            if (other == id) {
                continue;
            }
            neighbors[id * candidate_limit + rank] = static_cast<vsag::InnerIdType>(other);
            ++rank;
        }
    }
    const std::vector<uint32_t> counts(total, candidate_limit);

    vsag::MCIGraphView graph;
    graph.neighbors = neighbors.data();
    graph.counts = counts.data();
    graph.total = total;
    graph.row_stride = candidate_limit;
    vsag::MCIV3BuildParams params;
    params.total = total;
    params.dim = dim;
    params.candidate_limit = candidate_limit;
    params.clique_max = 3;
    params.max_degree = 32;
    params.alpha = 1.2F;
    params.thread_count = 2;
    params.metric = vsag::MetricType::METRIC_TYPE_L2SQR;

    vsag::DefaultAllocator allocator;
    const auto cliques = vsag::BuildMCICliques(vectors.data(), graph, params, &allocator);
    REQUIRE_FALSE(cliques.empty());
    REQUIRE(std::all_of(cliques.begin(), cliques.end(), [&](const auto& clique) {
        return clique.size() >= params.clique_max;
    }));
    REQUIRE(std::any_of(cliques.begin(), cliques.end(), [&](const auto& clique) {
        return clique.size() == candidate_limit + 1;
    }));
}

TEST_CASE("MCI builder transports worker exceptions", "[ut][hgraph][mci]") {
    constexpr uint64_t total = 3;
    constexpr uint64_t dim = 2;
    const std::vector<float> vectors{0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 1.0F};
    const std::vector<vsag::InnerIdType> neighbors{1, 2, 0, 2, 0, 1};

    vsag::MCIGraphView graph;
    graph.neighbors = neighbors.data();
    graph.total = total;
    graph.row_stride = 2;
    graph.uniform_count = 2;
    vsag::MCIV3BuildParams params;
    params.total = total;
    params.dim = dim;
    params.candidate_limit = 2;
    params.clique_max = 3;
    params.max_degree = 2;
    params.alpha = 1.2F;
    params.thread_count = 2;
    params.metric = vsag::MetricType::METRIC_TYPE_L2SQR;

    WorkerFailAllocator allocator;
    REQUIRE_THROWS_AS(vsag::BuildMCICliques(vectors.data(), graph, params, &allocator),
                      std::bad_alloc);
}

TEST_CASE("MCI runner handles empty and growing local graphs", "[ut][hgraph][mci]") {
    vsag::mci::ccrmce_runner<TestEdge, uint32_t> runner;
    std::vector<std::vector<uint32_t>> cliques(16);
    std::vector<std::atomic<int>> clique_counts(10);
    for (auto& count : clique_counts) {
        count.store(0, std::memory_order_relaxed);
    }

    std::vector<TestEdge> edges;
    REQUIRE(runner.run(edges, cliques, 2, clique_counts, 16) == 0);

    for (uint32_t vertex_count : {5U, 8U, 9U}) {
        edges.clear();
        for (uint32_t lhs = 0; lhs < vertex_count; ++lhs) {
            for (uint32_t rhs = lhs + 1; rhs < vertex_count; ++rhs) {
                edges.push_back({lhs, rhs});
            }
        }
        REQUIRE(runner.run(edges, cliques, 2, clique_counts, 16) > 0);
    }
}

TEST_CASE("MCI runner preserves the P extension in must cliques", "[ut][hgraph][mci]") {
    const std::vector<TestEdge> input_edges{{0, 1},
                                            {0, 2},
                                            {0, 4},
                                            {0, 5},
                                            {1, 3},
                                            {1, 4},
                                            {1, 5},
                                            {2, 3},
                                            {2, 4},
                                            {2, 5},
                                            {3, 4},
                                            {3, 5},
                                            {4, 5}};
    auto edges = input_edges;
    std::set<std::pair<uint32_t, uint32_t>> adjacency;
    for (const auto& edge : input_edges) {
        adjacency.emplace(std::min(edge.u, edge.v), std::max(edge.u, edge.v));
    }

    vsag::mci::ccrmce_runner<TestEdge, uint32_t> runner;
    std::vector<std::vector<uint32_t>> cliques(16);
    std::vector<std::atomic<int>> clique_counts(6);
    for (auto& count : clique_counts) {
        count.store(0, std::memory_order_relaxed);
    }

    const auto clique_count = runner.run(edges, cliques, 4, clique_counts, 16);
    REQUIRE(clique_count > 0);
    bool has_p_extension = false;
    for (uint32_t clique_id = 0; clique_id < clique_count; ++clique_id) {
        const auto& clique = cliques[clique_id];
        for (uint64_t i = 0; i < clique.size(); ++i) {
            for (uint64_t j = i + 1; j < clique.size(); ++j) {
                if (adjacency.count(
                        {std::min(clique[i], clique[j]), std::max(clique[i], clique[j])}) == 0) {
                    has_p_extension = true;
                }
            }
        }
    }
    REQUIRE(has_p_extension);
}

TEST_CASE("Clique search view pins CSR storage", "[ut][hgraph][mci]") {
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    auto assign_clique = [&]() {
        vsag::Vector<vsag::InnerIdType> p_maxc(&allocator);
        vsag::Vector<vsag::InnerIdType> maxcs(&allocator);
        vsag::Vector<vsag::InnerIdType> p_node_to_cid(&allocator);
        vsag::Vector<vsag::InnerIdType> node_to_cids(&allocator);
        p_maxc.insert(p_maxc.end(), {0, 2});
        maxcs.insert(maxcs.end(), {0, 1});
        p_node_to_cid.insert(p_node_to_cid.end(), {0, 1, 2});
        node_to_cids.insert(node_to_cids.end(), {0, 0});
        cell.Assign(std::move(p_maxc),
                    std::move(maxcs),
                    std::move(p_node_to_cid),
                    std::move(node_to_cids),
                    2);
    };
    assign_clique();
    REQUIRE(cell.HasCliqueIndex(2));
    cell.MarkUnavailable();
    REQUIRE_FALSE(cell.HasCliqueIndex(2));
    cell.MarkAvailable(2);
    REQUIRE(cell.HasCliqueIndex(2));

    vsag::CliqueDataCellSearchView view;
    REQUIRE(cell.TryGetSearchView(2, view));
    std::atomic<bool> writer_started{false};
    auto writer = std::async(std::launch::async, [&]() {
        writer_started.store(true, std::memory_order_release);
        assign_clique();
    });
    while (not writer_started.load(std::memory_order_acquire)) {
        std::this_thread::yield();
    }
    REQUIRE(writer.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout);

    view.guard.unlock();
    REQUIRE(writer.wait_for(std::chrono::seconds(2)) == std::future_status::ready);
    writer.get();
}

TEST_CASE("Clique delete retires only undersized cliques and shares the Add delta",
          "[ut][hgraph][mci]") {
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    constexpr uint64_t total = 7;

    vsag::Vector<vsag::InnerIdType> p_maxc(&allocator);
    vsag::Vector<vsag::InnerIdType> maxcs(&allocator);
    vsag::Vector<vsag::InnerIdType> p_node_to_cid(&allocator);
    vsag::Vector<vsag::InnerIdType> node_to_cids(&allocator);
    p_maxc.insert(p_maxc.end(), {0, 3, 5});
    maxcs.insert(maxcs.end(), {0, 1, 2, 0, 3});
    p_node_to_cid.insert(p_node_to_cid.end(), {0, 2, 3, 4, 5, 5, 5, 5});
    node_to_cids.insert(node_to_cids.end(), {0, 1, 0, 0, 1});
    cell.Assign(std::move(p_maxc),
                std::move(maxcs),
                std::move(p_node_to_cid),
                std::move(node_to_cids),
                total);

    REQUIRE(cell.AppendNodeToClique(4, 0, total, 8));
    vsag::Vector<vsag::InnerIdType> added_clique(&allocator);
    added_clique.insert(added_clique.end(), {0, 5});
    cell.AppendNewClique(added_clique, total);

    vsag::Vector<vsag::InnerIdType> removed(&allocator);
    removed.push_back(0);
    const auto snapshot = cell.PrepareDelete(removed, 3, 3);
    REQUIRE(snapshot.affected_clique_ids == vsag::Vector<vsag::InnerIdType>({0, 1, 2}, &allocator));
    REQUIRE(snapshot.retired_clique_ids == vsag::Vector<vsag::InnerIdType>({1, 2}, &allocator));
    REQUIRE(snapshot.repair_node_ids == vsag::Vector<vsag::InnerIdType>({3, 5}, &allocator));

    cell.CommitDelete(removed, snapshot.retired_clique_ids, total);

    vsag::Vector<vsag::InnerIdType> ids(&allocator);
    cell.CollectNodeCliqueIds(0, ids);
    REQUIRE(ids.empty());
    cell.GetCliqueMembers(0, ids);
    REQUIRE(ids == vsag::Vector<vsag::InnerIdType>({1, 2, 4}, &allocator));
    for (vsag::InnerIdType clique_id = 1; clique_id < 3; ++clique_id) {
        ids.clear();
        cell.GetCliqueMembers(clique_id, ids);
        REQUIRE(ids.empty());
        REQUIRE_FALSE(cell.AppendNodeToClique(6, clique_id, total, 8));
    }
    for (auto node_id : {1U, 2U, 4U}) {
        ids.clear();
        cell.CollectNodeCliqueIds(node_id, ids);
        REQUIRE_FALSE(ids.empty());
    }
    for (auto node_id : {3U, 5U}) {
        ids.clear();
        cell.CollectNodeCliqueIds(node_id, ids);
        REQUIRE(ids.empty());
    }

    vsag::Vector<vsag::InnerIdType> repair_clique(&allocator);
    repair_clique.insert(repair_clique.end(), {3, 5});
    cell.AppendNewClique(repair_clique, total);
    REQUIRE(cell.AppendNodeToClique(6, 0, total, 4));
    ids.clear();
    cell.GetCliqueMembers(0, ids);
    REQUIRE(std::find(ids.begin(), ids.end(), 6) != ids.end());
    REQUIRE_FALSE(cell.AppendNodeToClique(6, 0, total, 4));
    const auto stats = cell.CollectStats(total);
    REQUIRE(stats.inactive_node_count == 1);
    REQUIRE(stats.retired_clique_count == 2);
    REQUIRE(stats.delta_clique_count == 2);
    REQUIRE(stats.covered_nodes == 6);
    REQUIRE(stats.base_membership_count == 2);
    REQUIRE(stats.delta_extra_membership_count == 2);
    REQUIRE(stats.delta_clique_membership_count == 2);
    REQUIRE(stats.total_membership_count == 6);

    {
        vsag::CliqueDataCellSearchView view;
        REQUIRE(cell.TryGetSearchView(total, view));
        REQUIRE_FALSE(view.IsLiveNode(0));
    }

    cell.Flush(total);
    auto flushed = cell.CollectStats(total);
    REQUIRE(flushed.delta_clique_count == 0);
    REQUIRE(flushed.retired_clique_count == 0);
    REQUIRE(flushed.total_clique_count == 2);
    REQUIRE(flushed.covered_nodes == stats.covered_nodes);
    REQUIRE(flushed.total_membership_count == stats.total_membership_count);
    REQUIRE(flushed.inactive_node_count == 1);
    ids.clear();
    cell.CollectNodeCliqueIds(0, ids);
    REQUIRE(ids.empty());
    cell.GetCliqueMembers(0, ids);
    REQUIRE(ids == vsag::Vector<vsag::InnerIdType>({1, 2, 4, 6}, &allocator));
    REQUIRE_FALSE(cell.AppendNodeToClique(0, 0, total, 8));

    vsag::CliqueDataCellSearchView pinned;
    REQUIRE(cell.TryGetSearchView(total, pinned));
    std::atomic<bool> flushing{false};
    auto flush = std::async(std::launch::async, [&]() {
        flushing.store(true);
        cell.Flush(total);
    });
    while (not flushing.load()) {
        std::this_thread::yield();
    }
    const auto status = flush.wait_for(std::chrono::milliseconds(20));
    pinned.guard.unlock();
    flush.get();
    REQUIRE(status == std::future_status::timeout);
}

TEST_CASE("Clique delete repairs only members below the projected MCT threshold",
          "[ut][hgraph][mci]") {
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    constexpr uint64_t total = 7;

    vsag::Vector<vsag::InnerIdType> p_maxc(&allocator);
    vsag::Vector<vsag::InnerIdType> maxcs(&allocator);
    vsag::Vector<vsag::InnerIdType> p_node_to_cid(&allocator);
    vsag::Vector<vsag::InnerIdType> node_to_cids(&allocator);
    p_maxc.insert(p_maxc.end(), {0, 3, 5, 7, 9});
    maxcs.insert(maxcs.end(), {0, 1, 2, 1, 3, 1, 4, 1, 5});
    p_node_to_cid.insert(p_node_to_cid.end(), {0, 1, 5, 6, 7, 8, 9, 9});
    node_to_cids.insert(node_to_cids.end(), {0, 0, 1, 2, 3, 0, 1, 2, 3});
    cell.Assign(std::move(p_maxc),
                std::move(maxcs),
                std::move(p_node_to_cid),
                std::move(node_to_cids),
                total);

    vsag::Vector<vsag::InnerIdType> removed(&allocator);
    removed.push_back(0);
    const auto snapshot = cell.PrepareDelete(removed, 3, 3);
    REQUIRE(snapshot.affected_clique_ids.size() == 1);
    REQUIRE(snapshot.affected_clique_ids.front() == 0);
    REQUIRE(snapshot.retired_clique_ids.size() == 1);
    REQUIRE(snapshot.retired_clique_ids.front() == 0);
    REQUIRE(snapshot.repair_node_ids.size() == 1);
    REQUIRE(snapshot.repair_node_ids.front() == 2);
}

TEST_CASE("HGraph Merge rebuilds the MCI companion", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 16;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 5000);
    std::vector<float> vectors(count * dim, 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }

    auto source = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    auto destination = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(source.has_value());
    REQUIRE(destination.has_value());
    REQUIRE(source.value()->Build(make_dataset(ids, vectors, 0, count, dim)).has_value());

    vsag::MergeUnit unit;
    unit.index = source.value();
    unit.id_map_func = [](int64_t id) { return std::make_tuple(true, id); };
    REQUIRE(destination.value()->Merge({unit}).has_value());
    const auto stats = vsag::JsonType::Parse(destination.value()->GetStats());
    REQUIRE(stats["mci_has_index"].GetBool());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto result = destination.value()->KnnSearch(
        query,
        3,
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":1.0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})",
        filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
}

TEST_CASE("HGraph MCI inlines an identity-mapped filter bitmap", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 64;
    constexpr int64_t valid_count = total / 2;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }
    std::vector<int64_t> bitmap_valid_ids(valid_count);
    std::iota(bitmap_valid_ids.begin(), bitmap_valid_ids.end(), 0);

    auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    // Query with the vector of a filtered-out element, so that a wrong validity answer is visible.
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data() + (total - 1) * dim)
                     ->Owner(false);
    const std::string search_params =
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":5.0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})";

    auto bitmap_filter =
        std::make_shared<RangeBitmapFilter>(0, total, valid_count, bitmap_valid_ids, true);
    auto bitmap_result = index.value()->KnnSearch(query, 5, search_params, bitmap_filter);
    REQUIRE(bitmap_result.has_value());
    REQUIRE(bitmap_result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    REQUIRE(vsag::JsonType::Parse(bitmap_result.value()->GetStatistics())["mci_bitmap_fast_path"]
                .GetBool());
    REQUIRE(bitmap_result.value()->GetDim() > 0);
    for (int64_t i = 0; i < bitmap_result.value()->GetDim(); ++i) {
        REQUIRE(bitmap_result.value()->GetIds()[i] < valid_count);
    }

    // The same filter without a bitmap searches through the callback path and must agree exactly.
    auto callback_filter =
        std::make_shared<RangeBitmapFilter>(0, total, valid_count, bitmap_valid_ids, false);
    auto callback_result = index.value()->KnnSearch(query, 5, search_params, callback_filter);
    REQUIRE(callback_result.has_value());
    REQUIRE_FALSE(
        vsag::JsonType::Parse(callback_result.value()->GetStatistics())["mci_bitmap_fast_path"]
            .GetBool());
    REQUIRE(callback_result.value()->GetDim() == bitmap_result.value()->GetDim());
    for (int64_t i = 0; i < callback_result.value()->GetDim(); ++i) {
        REQUIRE(callback_result.value()->GetIds()[i] == bitmap_result.value()->GetIds()[i]);
    }
}

TEST_CASE("HGraph MCI ignores a bitmap whose ids are not inner ids", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 64;
    constexpr int64_t valid_count = total / 2;
    constexpr int64_t first_label = 8000;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), first_label);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }
    // The exposed bitmap marks exactly the ids this filter rejects. Reusing it as an inner-id
    // bitmap would return them, so the label table not being the identity must disable the bitmap.
    std::vector<int64_t> bitmap_valid_ids(valid_count);
    std::iota(bitmap_valid_ids.begin(), bitmap_valid_ids.end(), valid_count);

    auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data() + (total - 1) * dim)
                     ->Owner(false);
    const std::string search_params =
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":5.0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})";

    auto filter = std::make_shared<RangeBitmapFilter>(
        first_label, total, valid_count, bitmap_valid_ids, true);
    auto result = index.value()->KnnSearch(query, 5, search_params, filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    REQUIRE_FALSE(
        vsag::JsonType::Parse(result.value()->GetStatistics())["mci_bitmap_fast_path"].GetBool());
    REQUIRE(result.value()->GetDim() > 0);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        const auto id = result.value()->GetIds()[i];
        REQUIRE(id >= first_label);
        REQUIRE(id < first_label + valid_count);
    }
}

TEST_CASE("HGraph dynamic neighbor traversal mixes sparse and clique neighbors",
          "[ut][hgraph][mci][hybrid]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 64;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }

    auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);

    // Restrict the predicate to the second half of the ids so the filter is selective.
    std::vector<int64_t> valid_ids(total / 2);
    std::iota(valid_ids.begin(), valid_ids.end(), total / 2);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);

    // Routing baseline: MCI is considered but rejected by the selectivity threshold,
    // so the plain sparse-graph traversal runs and reports the "hgraph" route.
    const std::string baseline_params =
        R"({"hgraph":{"ef_search":64,"use_mci":true,"hgraph_valid_ratio_threshold":0.0}})";
    auto baseline = index.value()->KnnSearch(query, 5, baseline_params, filter);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hgraph")");

    // Same traversal budget, but the clique companion is expanded inside the same loop.
    const std::string hybrid_params =
        R"({"hgraph":{"ef_search":64,"use_mci":false,"use_hybrid_traversal":true,)"
        // coverage=0 keeps the seed list partial so the expansion path is exercised at all.
        R"("hybrid_vob":0.0,"hybrid_filter_cost_ratio":1.0,)"
        R"("mci_seed_coverage":0.0}})";
    auto hybrid = index.value()->KnnSearch(query, 5, hybrid_params, filter);
    REQUIRE(hybrid.has_value());
    REQUIRE(hybrid.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hybrid")");

    const auto stats = vsag::JsonType::Parse(hybrid.value()->GetStatistics());
    REQUIRE(stats["hybrid_expanded_nodes"].GetUint64() > 0);
    REQUIRE(stats["hybrid_dist_computations"].GetUint64() > 0);
    REQUIRE(stats["hybrid_mci_members_considered"].GetUint64() > 0);
    // The filter enumerates its valid ids, so the traversal is seeded from them.
    REQUIRE(stats["hybrid_seeded_entries"].GetUint64() > 0);
    // A disabled boundary must not cut the clique traversal short.
    REQUIRE_FALSE(stats["hybrid_mci_stopped_early"].GetBool());

    // Every returned id has to satisfy the predicate.
    REQUIRE(hybrid.value()->GetDim() > 0);
    for (int64_t i = 0; i < hybrid.value()->GetDim(); ++i) {
        const auto id = hybrid.value()->GetIds()[i];
        REQUIRE(std::find(valid_ids.begin(), valid_ids.end(), id) != valid_ids.end());
    }

    // Batch mode must report the traversal as its own route rather than folding it into
    // "hgraph", and its seed statistic must equal what the per-query traversals used.
    {
        auto batch_query = vsag::Dataset::Make()
                               ->NumElements(2)
                               ->Dim(dim)
                               ->Float32Vectors(vectors.data())
                               ->Owner(false);
        auto batch = index.value()->KnnSearch(batch_query, 5, hybrid_params, filter);
        REQUIRE(batch.has_value());
        const auto batch_stats = vsag::JsonType::Parse(batch.value()->GetStatistics());
        REQUIRE(batch_stats["mci_hybrid_route"].GetString() == "hybrid");
        REQUIRE(batch_stats["batch_routes"]["hybrid"].GetUint64() == 2);
        REQUIRE(batch_stats["batch_routes"]["hgraph"].GetUint64() == 0);
        REQUIRE(batch_stats["batch_routes"]["mci"].GetUint64() == 0);
        REQUIRE(batch_stats["batch_routes"]["brute_force"].GetUint64() == 0);

        // Summing the same rows one at a time gives the exact expected seed count, so a
        // double count (or a count of the collected list instead of the used seeds) fails.
        uint64_t expected_seeds = 0;
        for (int64_t row = 0; row < 2; ++row) {
            auto single_query = vsag::Dataset::Make()
                                    ->NumElements(1)
                                    ->Dim(dim)
                                    ->Float32Vectors(vectors.data() + row * dim)
                                    ->Owner(false);
            auto single = index.value()->KnnSearch(single_query, 5, hybrid_params, filter);
            REQUIRE(single.has_value());
            const auto single_stats = vsag::JsonType::Parse(single.value()->GetStatistics());
            expected_seeds += single_stats["hybrid_seeded_entries"].GetUint64();
        }
        REQUIRE(expected_seeds > 0);
        REQUIRE(batch_stats["mci_seed_count"].GetUint64() == expected_seeds);
    }

    // Zeroing both budget terms leaves the floor of the sqrt term: max(1, 0) == 1. The
    // aligned budget can never drop to zero seeds, so exactly one seed is used here.
    const std::string unseeded_params =
        R"({"hgraph":{"ef_search":64,"use_mci":false,"use_hybrid_traversal":true,)"
        R"("hybrid_vob":0.0,"mci_seed_ratio":0.0,"mci_seed_coverage":0.0}})";
    auto unseeded = index.value()->KnnSearch(query, 5, unseeded_params, filter);
    REQUIRE(unseeded.has_value());
    REQUIRE(unseeded.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hybrid")");
    {
        const auto stats = vsag::JsonType::Parse(unseeded.value()->GetStatistics());
        REQUIRE(stats["hybrid_seed_budget"].GetUint64() == 1);
        REQUIRE(stats["hybrid_seeded_entries"].GetUint64() == 1);
    }

    // The default coverage budget seeds the entire valid set for this small index.
    const std::string covered_params =
        R"({"hgraph":{"ef_search":64,"use_mci":false,"use_hybrid_traversal":true,)"
        R"("hybrid_vob":0.0,"mci_seed_ratio":0.0}})";
    auto covered = index.value()->KnnSearch(query, 5, covered_params, filter);
    REQUIRE(covered.has_value());
    const auto covered_stats = vsag::JsonType::Parse(covered.value()->GetStatistics());
    REQUIRE(covered_stats["hybrid_seed_budget"].GetUint64() >=
            static_cast<uint64_t>(valid_ids.size()));
    REQUIRE(covered_stats["hybrid_seeded_entries"].GetUint64() > 0);
    // The budget covers the whole valid set, so the traversal is answered from the seeds and
    // the clique expansion is skipped entirely.
    REQUIRE(covered_stats["hybrid_expansion_skipped"].GetBool());
    REQUIRE(covered_stats["hybrid_expanded_nodes"].GetUint64() == 0);
    REQUIRE(covered_stats["hybrid_mci_cliques_expanded"].GetUint64() == 0);
}

TEST_CASE("HGraph dynamic neighbor traversal stops early on a tight overhead boundary",
          "[ut][hgraph][mci][hybrid]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 64;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }

    auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);

    std::vector<int64_t> valid_ids(total / 2);
    std::iota(valid_ids.begin(), valid_ids.end(), total / 2);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);

    // With ratio = 1.0, each member costs at least 1.0, so a boundary of 2.0
    // admits at most two members per expanded node (one if the first is valid).
    const std::string tight_params =
        R"({"hgraph":{"ef_search":64,"use_mci":false,"use_hybrid_traversal":true,)"
        R"("hybrid_vob":2.0,"hybrid_filter_cost_ratio":1.0,)"
        R"("mci_seed_coverage":0.0}})";
    auto tight = index.value()->KnnSearch(query, 5, tight_params, filter);
    REQUIRE(tight.has_value());
    REQUIRE(tight.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hybrid")");
    const auto tight_stats = vsag::JsonType::Parse(tight.value()->GetStatistics());
    REQUIRE(tight_stats["hybrid_mci_stopped_early"].GetBool());
    REQUIRE(tight_stats["hybrid_mci_members_considered"].GetUint64() > 0);
    REQUIRE(tight_stats["hybrid_mci_members_considered"].GetUint64() <=
            2 * tight_stats["hybrid_expanded_nodes"].GetUint64());

    // Disabling the boundary must exercise MCI without stopping early. Total MCI
    // work is not monotonic: the budget changes the search path, and members reached
    // through sparse edges first are excluded from the MCI counter.
    const std::string relaxed_params =
        R"({"hgraph":{"ef_search":64,"use_mci":false,"use_hybrid_traversal":true,)"
        R"("hybrid_vob":0.0,"hybrid_filter_cost_ratio":1.0,)"
        R"("mci_seed_coverage":0.0}})";
    auto relaxed = index.value()->KnnSearch(query, 5, relaxed_params, filter);
    REQUIRE(relaxed.has_value());
    const auto relaxed_stats = vsag::JsonType::Parse(relaxed.value()->GetStatistics());
    REQUIRE_FALSE(relaxed_stats["hybrid_mci_stopped_early"].GetBool());
    REQUIRE(relaxed_stats["hybrid_mci_members_considered"].GetUint64() > 0);
    for (const auto& result : {tight.value(), relaxed.value()}) {
        REQUIRE(result->GetDim() == 5);
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            REQUIRE(std::find(valid_ids.begin(), valid_ids.end(), result->GetIds()[i]) !=
                    valid_ids.end());
        }
    }
}

TEST_CASE("HGraph hybrid seed budget follows the coverage rule", "[ut][hgraph][mci][hybrid]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 64;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i / 4);
        vectors[i * dim + 1] = static_cast<float>(i % 4);
        vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
    }

    auto index = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);

    // The filter admits exactly half of the 64 points, so valid == 32.
    constexpr uint64_t valid_count = total / 2;
    std::vector<int64_t> valid_ids(valid_count);
    std::iota(valid_ids.begin(), valid_ids.end(), valid_count);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);

    // N == 64 and mci_seed_ratio == 1.0 put the sqrt term at ceil(sqrt(64) * 1.0) == 8.
    auto budget_of =
        [&](const std::string& ratio, const std::string& coverage, const std::string& cap) {
            const std::string params =
                R"({"hgraph":{"ef_search":64,"use_mci":false,"use_hybrid_traversal":true,)"
                R"("mci_seed_ratio":)" +
                ratio + R"(,"mci_seed_coverage":)" + coverage + R"(,"mci_seed_max_count":)" + cap +
                "}}";
            auto result = index.value()->KnnSearch(query, 5, params, filter);
            REQUIRE(result.has_value());
            return vsag::JsonType::Parse(result.value()->GetStatistics())["hybrid_seed_budget"]
                .GetUint64();
        };

    // The coverage term raises the budget to the whole valid set, which is what makes the
    // traversal exact (and lets it skip the expansion).
    REQUIRE(budget_of("1.0", "1.0", "32768") == valid_count);
    // cap == 0 means unlimited, so it does not restrict the coverage term either.
    REQUIRE(budget_of("1.0", "1.0", "0") == valid_count);
    // A coverage target that misses the cap is dropped entirely rather than truncated, so
    // the budget falls back to the sqrt term instead of being clamped to the cap.
    REQUIRE(budget_of("1.0", "1.0", "16") == 8);
    // A coverage term below the sqrt term changes nothing.
    REQUIRE(budget_of("1.0", "0.1", "32768") == 8);
    // Both terms zero leave the max(1, ...) floor of the sqrt term.
    REQUIRE(budget_of("0.0", "0.0", "32768") == 1);
}
TEST_CASE("HGraph MCI automatically compacts after one hundred successful mutations",
          "[ut][hgraph][mci][auto_compact]") {
    constexpr int64_t base = 256;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(600);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<float> vectors(ids.size() * dim);
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = static_cast<float>((i * 17) % 257);
    }
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["graph_type"].SetString("nsw");
    params["index_param"]["base_io_type"].SetString("memory_io");
    params["index_param"]["build_thread_count"].SetInt(1);
    params["index_param"]["support_force_remove"].SetBool(true);
    params["index_param"]["mci_delete_clique_size_threshold"].SetInt(1);
    auto index = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, base, dim)).has_value());
    auto add = [&](int64_t offset, int64_t count) {
        auto result = index->Add(make_dataset(ids, vectors, offset, count, dim));
        REQUIRE(result.has_value());
        REQUIRE(result.value().empty());
    };
    auto delta_memberships = [&]() {
        const auto stats = vsag::JsonType::Parse(index->GetStats());
        return stats["mci_delta_extra_membership_count"].GetInt() +
               stats["mci_delta_clique_membership_count"].GetInt();
    };
    SECTION("Add counts vectors across requests and inside large batches, not failed IDs") {
        add(base, 99);
        REQUIRE(delta_memberships() > 0);
        REQUIRE(index->Remove({-1, -1}).value() == 0);
        auto duplicate = index->Add(make_dataset(ids, vectors, 0, 1, dim));
        REQUIRE(duplicate.has_value());
        REQUIRE(duplicate.value() == std::vector<int64_t>{ids[0]});
        REQUIRE(delta_memberships() > 0);
        add(base + 99, 1);
        REQUIRE(delta_memberships() == 0);
        add(base + 100, 101);
        REQUIRE(delta_memberships() > 0);
        add(base + 201, 99);
        REQUIRE(delta_memberships() == 0);
    }
    SECTION("Add and complete MARK_REMOVE batches share the counter") {
        add(base, 50);
        std::vector<int64_t> removed(ids.begin(), ids.begin() + 49);
        removed.push_back(ids[0]);
        removed.push_back(-1);
        REQUIRE(index->Remove(removed).value() == 49);
        REQUIRE(delta_memberships() > 0);
        REQUIRE(index->Remove(ids[49]).value() == 1);
        REQUIRE(delta_memberships() == 0);
        const auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(stats["mci_inactive_node_count"].GetInt() == 50);
        REQUIRE(stats["mci_total_nodes"].GetInt() == base + 50);
    }
    SECTION("A large deletion compacts after the whole batch and resets the counter") {
        add(base, 1);
        REQUIRE(index->Remove(std::vector<int64_t>(ids.begin(), ids.begin() + 200)).value() == 200);
        REQUIRE(delta_memberships() == 0);
        add(base + 1, 99);
        REQUIRE(delta_memberships() > 0);
        add(base + 100, 1);
        REQUIRE(delta_memberships() == 0);
    }
    SECTION("Restore preserves delta but starts a new runtime counter") {
        add(base, 99);
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        auto restored = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
        REQUIRE(restored->Deserialize(bytes.value()).has_value());
        index = restored;
        add(base + 99, 1);
        REQUIRE(delta_memberships() > 0);
        add(base + 100, 99);
        REQUIRE(delta_memberships() == 0);
    }
    SECTION("FORCE_REMOVE compacts immediately and clears earlier pending mutations") {
        add(base, 99);
        REQUIRE(index->Remove(ids[0], vsag::RemoveMode::FORCE_REMOVE).value() == 1);
        REQUIRE(delta_memberships() == 0);
        add(base + 99, 99);
        REQUIRE(delta_memberships() > 0);
        add(base + 198, 1);
        REQUIRE(delta_memberships() == 0);
    }
    std::vector<int64_t> live;
    for (auto id : ids) {
        if (index->CheckIdExist(id)) {
            live.push_back(id);
        }
    }
    REQUIRE(index->GetNumElements() == static_cast<int64_t>(live.size()));
    auto filter = std::make_shared<HalfRatioAllValidFilter>(live);
    auto result =
        index->KnnSearch(make_dataset(ids, vectors, base, 1, dim),
                         static_cast<int64_t>(live.size()),
                         R"({"hgraph":{"ef_search":1024,"use_mci":true,"mci_seed_ratio":100,
            "hgraph_valid_ratio_threshold":1}})",
                         filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    std::vector<int64_t> found(result.value()->GetIds(),
                               result.value()->GetIds() + result.value()->GetDim());
    std::sort(found.begin(), found.end());
    REQUIRE(found == live);
}

TEST_CASE("HGraph automatic MCI compaction retries allocation failure after Add or Remove",
          "[ut][hgraph][mci][auto_compact]") {
    class CompactionFailureAllocator : public vsag::DefaultAllocator {
    public:
        void*
        Allocate(uint64_t bytes) override {
            if (fail_bytes != 0 and bytes == fail_bytes) {
                fail_bytes = 0;
                ++failures;
                if (vsag_error) {
                    throw vsag::VsagException(vsag::ErrorType::NO_ENOUGH_MEMORY,
                                              "injected compaction allocation failure");
                }
                throw std::bad_alloc();
            }
            return vsag::DefaultAllocator::Allocate(bytes);
        }
        uint64_t fail_bytes{0};
        uint64_t failures{0};
        bool vsag_error{false};
    } allocator;
    // Cover both mutation entry points and both allocator failure conventions.
    const bool remove = GENERATE(false, true);
    allocator.vsag_error = GENERATE(false, true);
    CAPTURE(remove, allocator.vsag_error);
    constexpr int64_t base = 32;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(base + 102);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(ids.size() * dim);
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = static_cast<float>((i * 17) % 257);
    }
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["graph_type"].SetString("nsw");
    params["index_param"]["build_thread_count"].SetInt(1);
    auto index = vsag::Factory::CreateIndex("hgraph", params.Dump(), &allocator).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, base, dim)).has_value());
    REQUIRE(index->Add(make_dataset(ids, vectors, base, 99, dim)).has_value());
    // The replacement inverse CSR allocates exactly total + 1 offsets. Arm just this
    // allocation size to distinguish compaction from graph insertion and local construction.
    allocator.fail_bytes = (base + 100 + (remove ? 0 : 1)) * sizeof(vsag::InnerIdType);
    if (remove) {
        auto removed = index->Remove(ids[0]);
        REQUIRE(removed.has_value());
        REQUIRE(removed.value() == 1);
    } else {
        auto added = index->Add(make_dataset(ids, vectors, base + 99, 1, dim));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
    }
    REQUIRE(allocator.failures == 1);
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_has_index"].GetBool());
    REQUIRE(stats["mci_delta_clique_count"].GetInt() > 0);
    const auto expected_live = base + (remove ? 98 : 100);
    REQUIRE(index->GetNumElements() == expected_live);
    auto query = make_dataset(ids, vectors, base + 98, 1, dim);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto result =
        index->KnnSearch(query,
                         expected_live,
                         R"({"hgraph":{"ef_search":512,"use_mci":true,"mci_seed_ratio":100,
            "hgraph_valid_ratio_threshold":1}})",
                         filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    REQUIRE(result.value()->GetDim() == expected_live);
    if (remove) {
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(result.value()->GetIds()[i] != ids[0]);
        }
    }
    REQUIRE(index->Add(make_dataset(ids, vectors, base + (remove ? 99 : 100), 1, dim)).has_value());
    stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 0);
    REQUIRE(index->GetNumElements() == expected_live + 1);
}

TEST_CASE("MCI publication reports allocation failure and retries pending single Adds",
          "[ut][hgraph][mci][clique_retirement][flush]") {
    const bool freeze = GENERATE(false, true);
    const int interval = GENERATE(1, 100);
    CAPTURE(freeze, interval);
    constexpr int64_t dim = 4;
    FlushFailureAllocator allocator;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = config["index_param"];
    params["graph_type"].SetString("nsw");
    params["build_thread_count"].SetInt(1);
    params["mci_clique_retirement_interval"].SetInt(interval);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump(), &allocator).value();
    std::vector<int64_t> ids{0, 1, 2, 3};
    std::vector<float> vectors(ids.size() * dim, 0.0F);
    for (auto id : ids) {
        REQUIRE(index->Add(make_dataset(ids, vectors, id, 1, dim)).has_value());
    }
    auto cell = vsag::HGraphMCITestAccess::GetCliques(index);
    REQUIRE(cell->CollectStats(ids.size()).delta_clique_count > 0);
    std::stringstream stream;
    auto publish = [&]() { return freeze ? index->SetImmutable() : index->Serialize(stream); };
    allocator.remaining = 0;
    auto failed = publish();
    allocator.remaining = -1;
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(failed.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
    REQUIRE(stream.str().empty());
    REQUIRE(cell->CollectStats(ids.size()).delta_clique_count > 0);
    REQUIRE(publish().has_value());
    const auto stats = cell->CollectStats(ids.size());
    REQUIRE(stats.delta_clique_count == 0);
    REQUIRE(stats.covered_nodes == ids.size());
}

TEST_CASE("Clique flush is atomic on allocation failure", "[ut][hgraph][mci][flush]") {
    FlushFailureAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(3);
    vsag::Vector<vsag::InnerIdType> members({0, 1, 2}, &allocator);
    cell.AppendNewClique(members, 3);
    cell.MarkAvailable(3);
    bool succeeded = false;
    uint64_t failures = 0;
    for (int64_t budget = 0; budget < 64; ++budget) {
        allocator.remaining = budget;
        try {
            cell.Flush(3);
            succeeded = true;
        } catch (const std::bad_alloc&) {
            ++failures;
        }
        allocator.remaining = -1;
        const auto stats = cell.CollectStats(3);
        REQUIRE(stats.has_index);
        REQUIRE(stats.covered_nodes == 3);
        REQUIRE(stats.total_membership_count == 3);
        REQUIRE(stats.delta_clique_count == (succeeded ? 0 : 1));
        if (succeeded) {
            break;
        }
    }
    REQUIRE(succeeded);
    REQUIRE(failures > 0);
}

TEST_CASE("Clique clean flush and member checks do not allocate", "[ut][hgraph][mci][flush]") {
    FlushFailureAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(4);
    vsag::Vector<vsag::InnerIdType> members({0, 1, 2}, &allocator);
    cell.AppendNewClique(members, 4);
    cell.Flush(4);
    cell.MarkAvailable(4);

    allocator.remaining = 0;
    REQUIRE_NOTHROW(cell.Flush(4));
    REQUIRE(cell.GetCliqueMemberCount(0) == 3);
    REQUIRE(cell.GetCliqueMemberCount(99) == 0);
    REQUIRE_FALSE(cell.AppendNodeToClique(1, 0, 4, 4));
    REQUIRE_FALSE(cell.AppendNodeToClique(3, 0, 4, 3));
    REQUIRE_NOTHROW(cell.Flush(4));
    allocator.remaining = -1;

    uint64_t total = 4;
    SECTION("New members dirty the base CSR") {
        REQUIRE(cell.AppendNodeToClique(3, 0, total, 4));
    }
    SECTION("New cliques dirty the base CSR") {
        members.assign({2, 3});
        cell.AppendNewClique(members, total);
    }
    SECTION("Deletion dirties CSR even without retiring a clique") {
        members.assign({1});
        cell.CommitDelete(members, vsag::Vector<vsag::InnerIdType>(&allocator), total);
    }
    SECTION("Retirement alone dirties CSR") {
        members.assign({0});
        cell.CommitDelete(vsag::Vector<vsag::InnerIdType>(&allocator), members, total);
    }
    SECTION("Loaded dirty snapshots still require compaction") {
        REQUIRE(cell.AppendNodeToClique(3, 0, total, 4));
        std::stringstream stream;
        vsag::IOStreamWriter writer(stream);
        cell.Serialize(writer);
        vsag::IOStreamReader reader(stream);
        cell.Deserialize(reader, 2, total);
    }
    SECTION("Assigned empty clique rows still require compaction") {
        vsag::Vector<vsag::InnerIdType> offsets({0, 0, 2}, &allocator);
        vsag::Vector<vsag::InnerIdType> stored({0, 1}, &allocator);
        vsag::Vector<vsag::InnerIdType> inverse_offsets({0, 1, 2, 2, 2}, &allocator);
        vsag::Vector<vsag::InnerIdType> inverse({1, 1}, &allocator);
        cell.Assign(std::move(offsets),
                    std::move(stored),
                    std::move(inverse_offsets),
                    std::move(inverse),
                    total);
        REQUIRE(cell.GetCliqueMemberCount(0) == 0);
    }
    SECTION("Remapping already produces clean CSR with surviving tombstones") {
        members.assign({1});
        cell.CommitDelete(members, vsag::Vector<vsag::InnerIdType>(&allocator), total);
        vsag::Vector<vsag::InnerIdType> mapping({0, 1, 2, vsag::LabelTable::INVALID_ID},
                                                &allocator);
        total = 3;
        cell.RemapNodes(mapping, total);
        allocator.remaining = 0;
        REQUIRE_NOTHROW(cell.Flush(total));
        allocator.remaining = -1;
        REQUIRE_FALSE(cell.HasCliqueIndex(total));
        cell.MarkAvailable(total);
        REQUIRE(cell.CollectStats(total).inactive_node_count == 1);
        // Another deletion after remapping must dirty it again.
        members.assign({2});
        cell.CommitDelete(members, vsag::Vector<vsag::InnerIdType>(&allocator), total);
    }

    allocator.remaining = 0;
    REQUIRE_THROWS_AS(cell.Flush(total), std::bad_alloc);
    allocator.remaining = -1;
    const auto before = cell.CollectStats(total);
    REQUIRE_NOTHROW(cell.Flush(total));
    const auto after = cell.CollectStats(total);
    REQUIRE(after.total_membership_count == before.total_membership_count);
    REQUIRE(after.covered_nodes == before.covered_nodes);
    REQUIRE(after.inactive_node_count == before.inactive_node_count);
    REQUIRE(after.delta_clique_count == 0);
    REQUIRE(after.retired_clique_count == 0);
    allocator.remaining = 0;
    REQUIRE_NOTHROW(cell.Flush(total));
    allocator.remaining = -1;
}

TEST_CASE("Clique no-op mutations preserve clean CSR after deletion",
          "[ut][hgraph][mci][flush][noop_compaction]") {
    FlushFailureAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(4);
    vsag::Vector<vsag::InnerIdType> members({0, 1, 2}, &allocator);
    const vsag::Vector<vsag::InnerIdType> empty(&allocator);
    cell.AppendNewClique(members, 4);
    members.assign({1});
    cell.CommitDelete(members, empty, 4);
    cell.Flush(4);
    cell.MarkAvailable(4);

    SECTION("Empty input does not dirty CSR") {
        cell.AppendNewClique(empty, 4);
    }
    SECTION("Out-of-range input does not dirty CSR") {
        members.assign({4, 99});
        cell.AppendNewClique(members, 4);
    }
    SECTION("Inactive input does not dirty CSR") {
        members.assign({1, 1});
        cell.AppendNewClique(members, 4);
    }
    SECTION("Repeated and invalid deletion IDs do not dirty CSR") {
        members.assign({1, 1, 99});
        const vsag::Vector<vsag::InnerIdType> invalid_cliques({99}, &allocator);
        cell.CommitDelete(members, invalid_cliques, 4);
    }
    SECTION("Failure while normalizing input leaves clean CSR clean") {
        members.assign({0, 2});
        allocator.remaining = 0;
        REQUIRE_THROWS_AS(cell.AppendNewClique(members, 4), std::bad_alloc);
    }
    SECTION("Actual row growth still dirties CSR even if all members are discarded") {
        members.assign({99});
        cell.AppendNewClique(members, 5);
        allocator.remaining = 0;
        REQUIRE_THROWS_AS(cell.Flush(5), std::bad_alloc);
        allocator.remaining = -1;
        REQUIRE_NOTHROW(cell.Flush(5));
        REQUIRE(cell.GetTotalNodes() == 5);
        return;
    }
    // A clean Flush must not allocate, even with retained inactive-node markers.
    allocator.remaining = 0;
    REQUIRE_NOTHROW(cell.Flush(4));
    REQUIRE(cell.HasCliqueIndex(4));
    REQUIRE(cell.GetCliqueMemberCount(0) == 2);
    REQUIRE(cell.TotalLogicalCliqueCount() == 1);
    allocator.remaining = -1;
    const auto stats = cell.CollectStats(4);
    REQUIRE(stats.inactive_node_count == 1);
    REQUIRE(stats.covered_nodes == 2);
}

TEST_CASE("Clique deserialization recognizes clean CSR and retains dirty state",
          "[ut][hgraph][mci][flush]") {
    FlushFailureAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(4);
    vsag::Vector<vsag::InnerIdType> members({0, 1, 2}, &allocator);
    cell.AppendNewClique(members, 4);
    cell.Flush(4);
    const auto scenario = GENERATE("clean", "extra", "delta", "deleted", "retired", "empty_row");
    if (std::string(scenario) == "extra") {
        REQUIRE(cell.AppendNodeToClique(3, 0, 4, 4));
    } else if (std::string(scenario) == "delta") {
        cell.AppendNewClique(members, 4);
    } else if (std::string(scenario) == "deleted") {
        members.assign({1});
        cell.CommitDelete(members, vsag::Vector<vsag::InnerIdType>(&allocator), 4);
    } else if (std::string(scenario) == "retired") {
        members.assign({0});
        cell.CommitDelete(vsag::Vector<vsag::InnerIdType>(&allocator), members, 4);
    } else if (std::string(scenario) == "empty_row") {
        cell.Assign(vsag::Vector<vsag::InnerIdType>({0, 0, 2}, &allocator),
                    vsag::Vector<vsag::InnerIdType>({0, 1}, &allocator),
                    vsag::Vector<vsag::InnerIdType>({0, 1, 2, 2, 2}, &allocator),
                    vsag::Vector<vsag::InnerIdType>({1, 1}, &allocator),
                    4);
    }
    const auto before = cell.CollectStats(4);
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    cell.Serialize(writer);
    vsag::CliqueDataCell restored(&allocator);
    vsag::IOStreamReader reader(stream);
    restored.Deserialize(reader, 2, 4);
    allocator.remaining = 0;
    if (std::string(scenario) == "clean") {
        REQUIRE_NOTHROW(restored.Flush(4));
    } else {
        REQUIRE_THROWS_AS(restored.Flush(4), std::bad_alloc);
    }
    allocator.remaining = -1;
    REQUIRE_NOTHROW(restored.Flush(4));
    const auto after = restored.CollectStats(4);
    REQUIRE(after.total_membership_count == before.total_membership_count);
    REQUIRE(after.covered_nodes == before.covered_nodes);
    REQUIRE(after.inactive_node_count == before.inactive_node_count);
    REQUIRE(after.delta_clique_count == 0);
    allocator.remaining = 0;
    REQUIRE_NOTHROW(restored.Flush(4));
    allocator.remaining = -1;
}

TEST_CASE("MCI local builder rejects missing seeds but preserves singleton coverage",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = GENERATE(0, 1, 2);
    params.candidate_limit = 0;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    const auto coverage_size = GENERATE(0, 1);
    std::vector<std::atomic<int>> coverage(coverage_size);
    for (auto& count : coverage) {
        count.store(0);
    }
    auto distance = [](auto, auto) {
        FAIL("No distance is needed without candidates");
        return 0.0F;
    };
    auto batch = [](auto, auto, auto, auto, auto, float*) {
        FAIL("No batch distance is needed without candidates");
    };
    uint64_t emitted = 0;
    auto emit = [&](const auto& clique) {
        REQUIRE(clique == std::vector<vsag::InnerIdType>{0});
        ++emitted;
    };
    builder.Build(0, nullptr, 0, 100.0F, coverage, distance, batch, emit);
    REQUIRE(emitted == 0);
    builder.Build(0, nullptr, 0, 200.0F, coverage, distance, batch, emit);
    const bool valid_seed = params.total > 0 and coverage_size > 0;
    REQUIRE(emitted == (valid_seed ? 1 : 0));
    if (coverage_size > 0) {
        REQUIRE(coverage[0].load() == (valid_seed ? 1 : 0));
    }
    // Seed 1 is outside either the global population or the supplied compact coverage.
    builder.Build(1, nullptr, 0, 200.0F, coverage, distance, batch, emit);
    REQUIRE(emitted == (valid_seed ? 1 : 0));
}

TEST_CASE("MCI search view skips out of range base and delta clique IDs", "[ut][hgraph][mci]") {
    vsag::DefaultAllocator allocator;
    const vsag::InnerIdType offsets[]{0, 2};
    const vsag::InnerIdType base_cids[]{std::numeric_limits<vsag::InnerIdType>::max(), 0};
    const uint8_t inactive[]{0};
    uint8_t retired[]{0, 0};
    vsag::Vector<vsag::Vector<vsag::InnerIdType>> delta_cids(&allocator);
    delta_cids.emplace_back(&allocator);
    delta_cids[0].push_back(2);
    delta_cids[0].push_back(1);
    vsag::CliqueDataCellSearchView view;
    view.p_node_to_cid = offsets;
    view.node_to_cids = base_cids;
    view.total_clique_count = 2;
    view.base_clique_count = 1;
    view.base_node_count = 1;
    view.total_nodes = 1;
    view.delta_node_cids = &delta_cids;
    view.inactive_nodes = inactive;
    view.retired_cliques = retired;
    std::vector<vsag::InnerIdType> visited;
    auto visit = [&](auto cid) {
        visited.push_back(cid);
        return true;
    };
    view.ForEachNodeClique(0, visit);
    REQUIRE(visited == std::vector<vsag::InnerIdType>{0, 1});
    visited.clear();
    view.ForEachNodeClique(0, [&](auto cid) {
        visited.push_back(cid);
        return false;
    });
    REQUIRE(visited == std::vector<vsag::InnerIdType>{0});
    retired[0] = 1;
    visited.clear();
    view.ForEachNodeClique(0, visit);
    REQUIRE(visited == std::vector<vsag::InnerIdType>{1});
    visited.clear();
    view.ForEachNodeClique(1, visit);
    view.ForEachMember(2, visit);
    REQUIRE(visited.empty());
}

TEST_CASE("MCI alpha doubles on stalled seed coverage and adds after broad progress",
          "[ut][hgraph][mci][shared_build]") {
    REQUIRE(vsag::next_mci_alpha(8.0F, 2.0F, 1, 1) == 16.0F);
    REQUIRE(vsag::next_mci_alpha(8.0F, 2.0F, 100, 100) == 16.0F);
    REQUIRE(vsag::next_mci_alpha(8.0F, 2.0F, 80, 100) == 10.0F);
}

TEST_CASE("MCI optional timing does not change clique construction",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 4;
    params.candidate_limit = 3;
    params.clique_max = 3;
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    std::vector<std::atomic<int>> coverage(4);
    for (uint64_t i = 0; i < coverage.size(); ++i) {
        coverage[i].store(i == 0 ? 0 : 1);
    }
    const vsag::InnerIdType neighbors[]{1, 2, 3};
    auto distance = [](auto, auto) { return 1.0F; };
    auto batch = [](auto, auto, auto, auto, auto, float* values) { std::fill_n(values, 4, 1.0F); };
    std::vector<std::vector<vsag::InnerIdType>> timed_cliques;
    const auto timed =
        builder.Build(0, neighbors, 3, 2.0F, coverage, distance, batch, [&](const auto& clique) {
            timed_cliques.emplace_back(clique.begin(), clique.end());
        });
    REQUIRE_FALSE(timed_cliques.empty());
    std::vector<int> timed_coverage;
    for (uint64_t i = 0; i < coverage.size(); ++i) {
        timed_coverage.push_back(coverage[i].load());
        coverage[i].store(i == 0 ? 0 : 1);
    }
    std::vector<std::vector<vsag::InnerIdType>> untimed_cliques;
    const auto untimed = builder.Build<false>(
        0, neighbors, 3, 2.0F, coverage, distance, batch, [&](const auto& clique) {
            untimed_cliques.emplace_back(clique.begin(), clique.end());
        });
    REQUIRE(untimed_cliques == timed_cliques);
    REQUIRE(untimed.candidates == timed.candidates);
    REQUIRE(untimed.edges == timed.edges);
    REQUIRE(untimed.cliques == timed.cliques);
    for (uint64_t i = 0; i < coverage.size(); ++i) {
        REQUIRE(coverage[i].load() == timed_coverage[i]);
    }
    REQUIRE(untimed.candidate_collect == 0.0);
    REQUIRE(untimed.query_distance == 0.0);
    REQUIRE(untimed.pair_distance == 0.0);
    REQUIRE(untimed.edge_sort == 0.0);
    REQUIRE(untimed.mce == 0.0);
    REQUIRE(untimed.choose == 0.0);
}

TEST_CASE("Clique remapping preserves tombstones and is allocation failure atomic",
          "[ut][hgraph][mci][force_remove]") {
    FlushFailureAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(5);
    vsag::Vector<vsag::InnerIdType> members({0, 1, 4}, &allocator);
    cell.AppendNewClique(members, 5);
    cell.MarkAvailable(5);
    cell.Flush(5);
    REQUIRE(cell.AppendNodeToClique(3, 0, 5, 5));
    members = vsag::Vector<vsag::InnerIdType>({2, 3, 4}, &allocator);
    cell.AppendNewClique(members, 5);
    vsag::Vector<vsag::InnerIdType> removed({1}, &allocator);
    auto snapshot = cell.PrepareDelete(removed, 1, 3);
    cell.CommitDelete(removed, snapshot.retired_clique_ids, 5);
    // Physically remove 0; tail 4 moves to 0. Keep marked slot 1 and remap its mask.
    const auto invalid = std::numeric_limits<vsag::InnerIdType>::max();
    vsag::Vector<vsag::InnerIdType> mapping({invalid, 1, 2, 3, 0}, &allocator);
    vsag::Vector<vsag::InnerIdType> bad_mapping({invalid, 1, 2, 3, 3}, &allocator);
    REQUIRE_THROWS(cell.RemapNodes(bad_mapping, 4));
    REQUIRE(cell.HasCliqueIndex(5));
    bool succeeded = false;
    uint64_t failures = 0;
    for (int64_t budget = 0; budget < 64; ++budget) {
        allocator.remaining = budget;
        try {
            cell.RemapNodes(mapping, 4);
            succeeded = true;
        } catch (const std::bad_alloc&) {
            ++failures;
        }
        allocator.remaining = -1;
        if (succeeded) {
            break;
        }
        REQUIRE(cell.HasCliqueIndex(5));
        REQUIRE(cell.CollectStats(5).delta_clique_count == 1);
    }
    REQUIRE(succeeded);
    REQUIRE(failures > 0);
    cell.MarkAvailable(4);
    const auto stats = cell.CollectStats(4);
    REQUIRE(stats.has_index);
    REQUIRE(stats.inactive_node_count == 1);
    REQUIRE(stats.delta_clique_count == 0);
    REQUIRE(stats.covered_nodes == 3);
    REQUIRE(stats.total_membership_count == 5);
    members.clear();
    cell.GetCliqueMembers(0, members);
    std::sort(members.begin(), members.end());
    REQUIRE(members == vsag::Vector<vsag::InnerIdType>({0, 3}, &allocator));
    vsag::CliqueDataCellSearchView view;
    REQUIRE(cell.TryGetSearchView(4, view));
    REQUIRE_FALSE(view.IsLiveNode(1));
    REQUIRE(view.IsLiveNode(0));
}

TEST_CASE("Fresh clique IDs append unique memberships and discard inactive input",
          "[ut][hgraph][mci]") {
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(3);
    const vsag::Vector<vsag::InnerIdType> members({0, 0, 1, 1}, &allocator);
    for (uint64_t i = 0; i < 3; ++i) {
        cell.AppendNewClique(members, 3);
    }
    cell.MarkAvailable(3);
    {
        vsag::CliqueDataCellSearchView view;
        REQUIRE(cell.TryGetSearchView(3, view));
        REQUIRE((*view.delta_node_cids)[0].size() == 3);
        REQUIRE((*view.delta_node_cids)[1].size() == 3);
        for (uint64_t i = 0; i < 3; ++i) {
            REQUIRE((*view.delta_node_cids)[0][i] == i);
            REQUIRE((*view.delta_node_cids)[1][i] == i);
        }
    }
    for (uint64_t i = 0; i < 3; ++i) {
        REQUIRE(cell.GetCliqueMemberCount(i) == 2);
    }
    cell.Flush(3);
    cell.AppendNewClique(members, 3);
    vsag::Vector<vsag::InnerIdType> cids(&allocator);
    cell.CollectNodeCliqueIds(0, cids);
    REQUIRE(cids.size() == 4);
    const vsag::Vector<vsag::InnerIdType> removed({0, 1}, &allocator);
    cell.CommitDelete(removed, vsag::Vector<vsag::InnerIdType>(&allocator), 3);
    const auto before = cell.TotalLogicalCliqueCount();
    cell.AppendNewClique(members, 3);
    REQUIRE(cell.TotalLogicalCliqueCount() == before);
    cell.AppendNewClique(vsag::Vector<vsag::InnerIdType>({2, 2, 99}, &allocator), 3);
    REQUIRE(cell.TotalLogicalCliqueCount() == before + 1);
    REQUIRE(cell.GetCliqueMemberCount(before) == 1);
}

TEST_CASE("Clique flush handles fully deleted indexes and later additions",
          "[ut][hgraph][mci][flush]") {
    vsag::DefaultAllocator allocator;
    vsag::CliqueDataCell cell(&allocator);
    cell.Clear(2);
    vsag::Vector<vsag::InnerIdType> members({0, 1}, &allocator);
    cell.AppendNewClique(members, 2);
    const auto snapshot = cell.PrepareDelete(members, 3, 3);
    cell.CommitDelete(members, snapshot.retired_clique_ids, 2);
    cell.MarkAvailable(2);
    cell.Flush(2);
    auto stats = cell.CollectStats(2);
    REQUIRE(stats.total_clique_count == 0);
    REQUIRE(stats.inactive_node_count == 2);
    vsag::CliqueDataCellSearchView view;
    REQUIRE_FALSE(cell.TryGetSearchView(2, view));
    members.assign(1, 2);
    cell.AppendNewClique(members, 3);
    cell.MarkAvailable(3);
    cell.Flush(3);
    stats = cell.CollectStats(3);
    REQUIRE(stats.has_index);
    REQUIRE(stats.covered_nodes == 1);
    REQUIRE(stats.inactive_node_count == 2);
    REQUIRE(stats.delta_clique_count == 0);
    REQUIRE(cell.TryGetSearchView(3, view));
    REQUIRE_FALSE(view.IsLiveNode(0));
    REQUIRE(view.IsLiveNode(2));
    REQUIRE_FALSE(view.IsLiveNode(3));
}

TEST_CASE("MCI shared builder separates enumeration threshold from storage cap",
          "[ut][hgraph][mci][shared_build]") {
    vsag::DefaultAllocator allocator;
    vsag::MCIV3BuildParams params;
    params.total = 6;
    params.candidate_limit = 5;
    params.clique_max = 3;
    const bool incremental = GENERATE(false, true);
    if (incremental) {
        params.clique_size_cap = 3;
    }
    vsag::MCILocalCliqueBuilder builder(params, &allocator);
    std::vector<std::atomic<int>> coverage(6);
    for (auto& count : coverage) {
        count.store(1);
    }
    coverage[5].store(0);
    const vsag::InnerIdType neighbors[]{0, 1, 2, 3, 4};
    auto distance = [](auto, auto) { return 1.0F; };
    auto batch = [](auto, auto, auto, auto, auto, float* values) { std::fill_n(values, 4, 1.0F); };
    std::vector<vsag::InnerIdType> stored;
    builder.Build(5, neighbors, 5, 2.0F, coverage, distance, batch, [&](const auto& clique) {
        stored.assign(clique.begin(), clique.end());
    });
    REQUIRE(stored.size() == (incremental ? 3 : 6));
    REQUIRE(std::find(stored.begin(), stored.end(), 5) != stored.end());
    for (uint64_t id = 0; id < coverage.size(); ++id) {
        const bool present = std::find(stored.begin(), stored.end(), id) != stored.end();
        REQUIRE(coverage[id].load() == (id == 5 ? 0 : 1) + static_cast<int>(present));
    }
}

TEST_CASE("HGraph MCI bitmap remains equivalent after removal readdition and reload",
          "[ut][hgraph][mci][bitmap_mutation]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 64;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        vectors[i * dim + 1] = static_cast<float>(i % 7);
        vectors[i * dim + 2] = static_cast<float>(i % 11);
        vectors[i * dim + 3] = static_cast<float>(i % 13);
    }
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    const std::string io = GENERATE("memory_io", "block_memory_io");
    config["index_param"]["base_io_type"].SetString(io);
    config["index_param"]["support_force_remove"].SetBool(true);
    config["index_param"]["build_thread_count"].SetInt(1);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    std::vector<int64_t> valid_ids(total / 2);
    std::iota(valid_ids.begin(), valid_ids.end(), 0);
    // Cover the extra physical slot left by MARK_REMOVE followed by ADD.
    auto bitmap = std::make_shared<RangeBitmapFilter>(0, total + 1, total / 2, valid_ids, true);
    auto callback = std::make_shared<RangeBitmapFilter>(0, total + 1, total / 2, valid_ids, false);
    const std::string search = R"({"hgraph":{"ef_search":100,"use_mci":true,"mci_seed_ratio":10,)"
                               R"("hgraph_valid_ratio_threshold":1}})";
    auto verify = [&](bool fast_path, bool removed) {
        auto query = make_dataset(ids, vectors, 0, 1, dim);
        auto fast = index->KnnSearch(query, total, search, bitmap);
        auto slow = index->KnnSearch(query, total, search, callback);
        REQUIRE(fast.has_value());
        REQUIRE(slow.has_value());
        REQUIRE(fast.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(vsag::JsonType::Parse(fast.value()->GetStatistics())["mci_bitmap_fast_path"]
                    .GetBool() == fast_path);
        REQUIRE(fast.value()->GetDim() == total / 2 - static_cast<int64_t>(removed));
        REQUIRE(fast.value()->GetDim() == slow.value()->GetDim());
        for (int64_t i = 0; i < fast.value()->GetDim(); ++i) {
            const auto id = fast.value()->GetIds()[i];
            REQUIRE(id == slow.value()->GetIds()[i]);
            REQUIRE(fast.value()->GetDistances()[i] == slow.value()->GetDistances()[i]);
            REQUIRE(id >= 0);
            REQUIRE(id < total / 2);
            if (removed) {
                REQUIRE(id != 0);
            }
        }
    };
    auto reload = [&]() {
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        auto restored = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
        REQUIRE(restored->Deserialize(bytes.value()).has_value());
        index = std::move(restored);
    };
    verify(true, false);  // Warm the identity-mapping cache before changing labels.
    const auto mode = GENERATE(vsag::RemoveMode::MARK_REMOVE, vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(index->Remove(0, mode).value() == 1);
    const bool identity_after_remove = mode == vsag::RemoveMode::MARK_REMOVE;
    verify(identity_after_remove, true);
    reload();
    verify(identity_after_remove, true);
    REQUIRE(index->Add(make_dataset(ids, vectors, 0, 1, dim)).value().empty());
    verify(false, false);
    reload();
    verify(false, false);
}
TEST_CASE("HGraph MCI parallel incremental add keeps full coverage",
          "[ut][hgraph][mci][parallel_add]") {
    constexpr int64_t dim = 4;
    constexpr int64_t base = 256;
    constexpr int64_t max_added = 2500;
    constexpr int64_t total = base + max_added;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(total * dim);
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = static_cast<float>((i * 13) % 251);
    }
    // A batch above the parallel threshold exercises the worker path, a batch larger than the
    // planning chunk exercises the chunk loop and its flush points, and a small batch keeps the
    // serial branch reachable while workers are configured. The structure is not asserted because
    // Add inserts graph rows in parallel, so the graph itself is schedule dependent; coverage,
    // delta accounting and search usability are.
    auto build_and_add = [&](int64_t threads, int64_t added) {
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["base_io_type"].SetString("memory_io");
        params["index_param"]["build_thread_count"].SetInt(threads);
        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
        REQUIRE(index->Build(make_dataset(ids, vectors, 0, base, dim)).has_value());
        REQUIRE(vsag::JsonType::Parse(index->GetStats())["mci_covered_nodes"].GetInt() == base);
        auto added_result = index->Add(make_dataset(ids, vectors, base, added, dim));
        REQUIRE(added_result.has_value());
        REQUIRE(added_result.value().empty());
        const auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(stats["mci_total_nodes"].GetInt() == base + added);
        REQUIRE(stats["mci_covered_nodes"].GetInt() == base + added);
        REQUIRE(stats["mci_total_clique_count"].GetInt() > 0);
        return index;
    };
    auto stats_of = [](const vsag::IndexPtr& index) {
        return vsag::JsonType::Parse(index->GetStats());
    };
    // Every chunk ends with the serial per-chunk accounting, so the last chunk boundary drains the
    // whole batch delta instead of leaving it for a later mutation.
    auto require_drained_delta = [](const vsag::JsonType& stats) {
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
        REQUIRE(stats["mci_delta_clique_membership_count"].GetInt() == 0);
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 0);
    };
    SECTION("parallel workers cover every live node and drain the batch delta") {
        require_drained_delta(stats_of(build_and_add(4, 500)));
    }
    SECTION("a batch spanning several planning chunks stays covered and drained") {
        require_drained_delta(stats_of(build_and_add(4, 2500)));
    }
    SECTION("a batch below the parallel threshold stays covered and drained") {
        require_drained_delta(stats_of(build_and_add(4, 100)));
    }
    SECTION("serial reference reaches the same coverage") {
        REQUIRE(stats_of(build_and_add(1, 500))["mci_covered_nodes"].GetInt() == base + 500);
    }
    SECTION("sparse candidates keep coverage complete when rows fall back to the repair") {
        // Vectors placed on a coarse grid are far apart, so an incremental row finds fewer
        // candidates than the degree target and the merge hands the row to the serial repair.
        // Measured on this data: every one of the 600 added rows takes the fallback, which is the
        // branch that must keep coverage complete when a plan under-reports. The planned cliques
        // are walked before the live structure sees them, so the knn_empty/singleton branches are
        // reached as well. Coverage is the invariant that must hold either way.
        constexpr int64_t sparse_dim = 8;
        constexpr int64_t sparse_base = 200;
        constexpr int64_t sparse_added = 600;
        constexpr int64_t sparse_total = sparse_base + sparse_added;
        std::vector<int64_t> sparse_ids(sparse_total);
        std::iota(sparse_ids.begin(), sparse_ids.end(), 0);
        std::vector<float> sparse_vectors(sparse_total * sparse_dim);
        for (int64_t row = 0; row < sparse_total; ++row) {
            for (int64_t col = 0; col < sparse_dim; ++col) {
                // A large stride keeps distinct rows far apart in L2, so each row's candidate set
                // is small relative to the degree target.
                sparse_vectors[row * sparse_dim + col] =
                    static_cast<float>(((row * 7919 + col * 104729) % 100003)) * 1.0F;
            }
        }
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(sparse_dim));
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["base_io_type"].SetString("memory_io");
        params["index_param"]["build_thread_count"].SetInt(4);
        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
        REQUIRE(index->Build(make_dataset(sparse_ids, sparse_vectors, 0, sparse_base, sparse_dim))
                    .has_value());
        auto added = index->Add(
            make_dataset(sparse_ids, sparse_vectors, sparse_base, sparse_added, sparse_dim));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        const auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(stats["mci_total_nodes"].GetInt() == sparse_total);
        REQUIRE(stats["mci_covered_nodes"].GetInt() == sparse_total);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
        REQUIRE(stats["mci_delta_clique_membership_count"].GetInt() == 0);
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 0);
    }
    SECTION("search stays usable after a planned batch") {
        const auto index = build_and_add(4, 2500);
        for (const auto& search_param :
             {R"({"hgraph":{"ef_search":100,"use_mci":true}})",
              R"({"hgraph":{"ef_search":100,"use_mci":false}})",
              R"({"hgraph":{"ef_search":100,"use_hybrid_traversal":true}})"}) {
            auto result = index->KnnSearch(make_dataset(ids, vectors, 0, 1, dim), 10, search_param);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == 10);
            std::set<int64_t> unique;
            for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
                const auto id = result.value()->GetIds()[i];
                REQUIRE(id >= 0);
                REQUIRE(id < total);
                REQUIRE(unique.insert(id).second);
            }
        }
    }
}

TEST_CASE("HGraph prepared attribute and bitset predicates bypass ID-only MCI fast paths",
          "[ut][hgraph][mci][prepared_filter]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 400;
    const bool bitmap = GENERATE(false, true);
    const auto mode =
        GENERATE(std::string("attribute"), std::string("bitset"), std::string("both"));
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["use_attribute_filter"].SetBool(true);
    params["index_param"]["graph_type"].SetString("nsw");
    auto made = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(count * dim);
    std::vector<vsag::AttributeSet> attrs(count);
    std::vector<vsag::AttributeValue<int32_t>> values(count);
    for (int64_t id = 0; id < count; ++id) {
        vectors[id * dim] = static_cast<float>(id);
        values[id].name_ = "allowed";
        values[id].GetValue().push_back(id < 12 ? 1 : 0);
        attrs[id].attrs_.push_back(&values[id]);
    }
    auto data = make_dataset(ids, vectors, 0, count, dim);
    data->AttributeSets(attrs.data());
    REQUIRE(index->Build(data).has_value());
    auto query = vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Owner(false)->Float32Vectors(
        vectors.data() + 19 * dim);
    std::vector<int64_t> valid_ids(20);
    std::iota(valid_ids.begin(), valid_ids.end(), 0);
    auto filter = std::make_shared<RangeBitmapFilter>(0, count, 20, valid_ids, bitmap);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 5;
    request.filter_ = filter;
    request.enable_filter_ = true;
    request.params_str_ =
        R"({"hgraph":{"ef_search":400,"use_mci":true,"mci_seed_ratio":20,"hgraph_valid_ratio_threshold":1,"brute_force_threshold":0.02}})";
    auto control = index->SearchWithRequest(request);
    REQUIRE(control.has_value());
    REQUIRE(control.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    request.enable_attribute_filter_ = mode != "bitset";
    request.attribute_filter_str_ = "allowed = 1";
    request.enable_bitset_filter_ = mode != "attribute";
    auto excluded = vsag::Bitset::Make();
    for (int64_t id = 11; id < 20; ++id) {
        excluded->Set(id);
    }
    request.bitset_filter_ = excluded;
    auto found = index->SearchWithRequest(request);
    REQUIRE(found.has_value());
    auto result = found.value();
    REQUIRE(result->GetDim() == 5);
    CHECK(result->GetStatistics({"mci_hybrid_route"})[0] != R"("mci")");
    CHECK(result->GetStatistics({"mci_hybrid_route"})[0] != R"("brute_force")");
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        CHECK(result->GetIds()[i] < (request.enable_bitset_filter_ ? 11 : 12));
    }
}

TEST_CASE("Fused HGraph preserves MCI selectivity routing before implicit scans",
          "[ut][hgraph][mci][fused_mci_routing]") {
    constexpr int64_t dim = 128;
    constexpr int64_t count = 400;
    constexpr int64_t k = 5;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = config["index_param"];
    params["graph_type"].SetString("pipnn");
    params["graph_io_type"].SetString("memory_io");
    params["graph_storage_type"].SetString("flat");
    params["base_io_type"].SetString("memory_io");
    params["base_quantization_type"].SetString("rabitq");
    params["precise_quantization_type"].SetString("rabitq");
    params["rabitq_bits_per_dim_base"].SetInt(3);
    params["rabitq_bits_per_dim_precise"].SetInt(5);
    params["rabitq_bits_per_dim_query"].SetInt(32);
    params["rabitq_fused_datacell"].SetBool(true);
    params["rabitq_use_fht"].SetBool(true);
    params["use_reorder"].SetBool(true);
    params["reorder_source"].SetString("base");
    params["store_raw_vector"].SetBool(false);
    params["use_mci"].SetBool(true);
    params["use_attribute_filter"].SetBool(true);
    params["build_thread_count"].SetInt(4);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    const bool skipped_label = GENERATE(false, true);
    if (skipped_label) {
        ids[count - 2] = ids[count - 3];
    }
    std::vector<float> vectors(count * dim);
    std::vector<vsag::AttributeSet> attrs(count);
    std::vector<vsag::AttributeValue<int32_t>> values(count);
    for (int64_t i = 0; i < count; ++i) {
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = std::sin(static_cast<float>((i + 1) * (d + 7)) * 0.013F);
        }
        values[i].name_ = "allowed";
        values[i].GetValue().push_back(i < 8 ? 1 : 0);
        attrs[i].attrs_.push_back(&values[i]);
    }
    auto made = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    auto data = make_dataset(ids, vectors, 0, count, dim);
    data->AttributeSets(attrs.data());
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    CHECK(built.value().size() == static_cast<uint64_t>(skipped_label));
    REQUIRE(vsag::JsonType::Parse(index->GetStats())["mci_total_nodes"].GetInt() ==
            count - static_cast<int64_t>(skipped_label));
    auto query = make_dataset(ids, vectors, 0, 1, dim);
    const auto check = [&](int64_t valid,
                           float threshold,
                           const std::string& route,
                           const std::string& extra = "") {
        CAPTURE(valid, threshold, route, extra);
        std::vector<int64_t> valid_ids(static_cast<uint64_t>(valid));
        std::iota(valid_ids.begin(), valid_ids.end(), 0);
        auto filter = std::make_shared<RangeBitmapFilter>(0, count, valid, valid_ids, true);
        const std::string search =
            R"({"hgraph":{"ef_search":400,"rabitq_one_bit_search":true,"hgraph_valid_ratio_threshold":)" +
            std::to_string(threshold) + extra + "}}";
        auto result = index->KnnSearch(query, k, search, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == std::min(k, valid));
        CHECK(result.value()->GetStatistics({"mci_hybrid_route"})[0] == '"' + route + '"');
        auto control = index->KnnSearch(
            query, k, R"({"hgraph":{"ef_search":400,"brute_force_threshold":1}})", filter);
        REQUIRE(control.has_value());
        REQUIRE(control.value()->GetDim() == std::min(k, valid));
        for (int64_t i = 0; i < std::min(k, valid); ++i) {
            CHECK(filter->CheckValid(result.value()->GetIds()[i]));
            CHECK(result.value()->GetIds()[i] == control.value()->GetIds()[i]);
        }
    };
    // A matching set below the old implicit 2% scan threshold must now reach MCI.
    check(4, 0.05F, "mci");
    check(8, 0.05F, "mci");
    check(10, 0.05F, "mci");
    // The threshold boundary belongs to HGraph, including below the old scan threshold.
    check(20, 0.05F, "hgraph");
    check(40, 0.05F, "hgraph");
    check(4, 0.01F, "brute_force");
    check(4, 0.0F, "brute_force");
    check(4, 0.05F, "brute_force", R"(,"brute_force_threshold":0.02)");
    check(8, 0.05F, "mci", R"(,"brute_force_threshold":0)");
    check(4, 0.05F, "brute_force", R"(,"use_mci":false)");

    // A valid-ID source with the interface default ratio must still get sparse scan fallback
    // when MCI declines the hinted ratio of 1.
    {
        struct DefaultRatioFilter final : vsag::Filter {
            [[nodiscard]] bool
            CheckValid(int64_t id) const override {
                return id >= 0 and id < 4;
            }
            void
            GetValidIds(const int64_t** ids, int64_t& count) const override {
                *ids = valid_ids.data();
                count = static_cast<int64_t>(valid_ids.size());
            }
            std::array<int64_t, 4> valid_ids{0, 1, 2, 3};
        };
        auto filter = std::make_shared<DefaultRatioFilter>();
        auto found = index->KnnSearch(
            query, 4, R"({"hgraph":{"ef_search":30,"rabitq_one_bit_search":true}})", filter);
        REQUIRE(found.has_value());
        REQUIRE(found.value()->GetDim() == 4);
        CHECK(found.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("brute_force")");
        for (int64_t i = 0; i < 4; ++i) {
            CHECK(filter->CheckValid(found.value()->GetIds()[i]));
        }
    }

    // Seed only one valid ID. The query target is not that seed: recovering it requires
    // clique expansion rather than an exhaustive seed scan.
    {
        std::vector<int64_t> valid_ids(40);
        std::iota(valid_ids.begin(), valid_ids.end(), 0);
        auto filter = std::make_shared<RangeBitmapFilter>(0, count, 40, valid_ids, true);
        // Fix the clique topology so the test depends on expansion, not heuristic recall.
        std::vector<vsag::InnerIdType> members(40);
        std::iota(members.begin(), members.end(), 0);
        auto partial_index = with_mci_fixture(index, config.Dump(), {members});
        auto target = make_dataset(ids, vectors, 31, 1, dim);
        auto found = partial_index->KnnSearch(
            target,
            k,
            R"({"hgraph":{"ef_search":400,"rabitq_one_bit_search":true,"hgraph_valid_ratio_threshold":1,"mci_seed_coverage":0,"mci_seed_ratio":0.001,"mci_seed_max_count":1,"brute_force_threshold":0}})",
            filter);
        auto control = partial_index->KnnSearch(
            target, k, R"({"hgraph":{"ef_search":400,"brute_force_threshold":1}})", filter);
        REQUIRE(found.has_value());
        REQUIRE(control.has_value());
        REQUIRE(found.value()->GetDim() == k);
        CHECK(found.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        CHECK(std::stoull(found.value()->GetStatistics({"mci_seed_count"})[0]) == 1);
        CHECK(std::stoull(found.value()->GetStatistics({"dist_cmp"})[0]) > 1);
        uint64_t overlap = 0;
        for (int64_t i = 0; i < k; ++i) {
            CHECK(filter->CheckValid(found.value()->GetIds()[i]));
            for (int64_t j = 0; j < k; ++j) {
                overlap += static_cast<uint64_t>(found.value()->GetIds()[i] ==
                                                 control.value()->GetIds()[j]);
            }
        }
        CHECK(overlap >= 4);
    }

    check(8, 0.05F, "hybrid", R"(,"use_hybrid_traversal":true,"brute_force_threshold":0)");
    auto excluded = vsag::Bitset::Make();
    for (int64_t i = 8; i < count; ++i) {
        excluded->Set(i);
    }
    auto bitmap_result = index->KnnSearch(
        query,
        k,
        R"({"hgraph":{"ef_search":400,"use_mci":true,"hgraph_valid_ratio_threshold":1,"mci_seed_ratio":10}})",
        excluded);
    REQUIRE(bitmap_result.has_value());
    REQUIRE(bitmap_result.value()->GetDim() == k);
    CHECK(bitmap_result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    for (int64_t i = 0; i < k; ++i) {
        CHECK(bitmap_result.value()->GetIds()[i] >= 0);
        CHECK(bitmap_result.value()->GetIds()[i] < 8);
    }

    // The fused records and MCI companion must both survive ordinary serialization.
    std::stringstream bytes;
    REQUIRE(index->Serialize(bytes).has_value());
    auto loaded = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->Deserialize(bytes).has_value());
    index = loaded.value();
    check(8, 0.05F, "mci");
    check(20, 0.05F, "hgraph");

    std::vector<int64_t> added_ids{count, count + 1};
    std::vector<float> added_vectors(2 * dim);
    std::copy_n(vectors.begin(), 2 * dim, added_vectors.begin());
    auto added = index->Add(make_dataset(added_ids, added_vectors, 0, 2, dim));
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    check(8, 0.05F, "mci");
    REQUIRE(index->Remove(0).has_value());
    check(8, 0.05F, "mci");

    // Unsupported composed predicates retain their complete HGraph/scan predicate.
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = k;
    std::vector<int64_t> valid_ids(80);
    std::iota(valid_ids.begin(), valid_ids.end(), 0);
    request.filter_ = std::make_shared<RangeBitmapFilter>(0, count, 80, valid_ids, true);
    request.enable_filter_ = true;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = "allowed = 1";
    request.params_str_ = R"({"hgraph":{"ef_search":400,"rabitq_one_bit_search":true}})";
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == k);
    CHECK(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("brute_force")");
    for (int64_t i = 0; i < k; ++i) {
        CHECK(result.value()->GetIds()[i] >= 0);
        CHECK(result.value()->GetIds()[i] < 8);
    }
}

TEST_CASE("HGraph MCI clique activation order builds and searches for FP32 and INT8",
          "[ut][HGraph][MCI]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 48;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<int64_t> valid_ids;
    for (int64_t i = 0; i < total; i += 2) {
        valid_ids.push_back(ids[i]);
    }
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
    const std::string search_params =
        R"({"hgraph":{"ef_search":64,"use_mci":true,"hgraph_valid_ratio_threshold":0.9}})";

    SECTION("fp32 activation order") {
        std::vector<float> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i / 6);
            vectors[i * dim + 1] = static_cast<float>(i % 6);
            vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
            vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
        }
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(2);
        params["index_param"]["mci_mcs"].SetInt(16);
        params["index_param"]["mci_clique_max"].SetInt(3);
        params["index_param"]["mci_clique_activation_order"].SetBool(true);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);

        auto res = index.value()->KnnSearch(
            make_dataset(ids, vectors, 0, 1, dim), 8, search_params, filter);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(res.value()->GetDim() == 8);
        for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
            REQUIRE(filter->CheckValid(res.value()->GetIds()[i]));
        }
    }

    SECTION("int8 generic activation order") {
        std::vector<int8_t> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<int8_t>((i / 6) * 4);
            vectors[i * dim + 1] = static_cast<int8_t>((i % 6) * 5);
            vectors[i * dim + 2] = static_cast<int8_t>((i * 3) % 19);
            vectors[i * dim + 3] = static_cast<int8_t>((i * 7) % 23);
        }
        auto make_int8_dataset = [&](int64_t offset, int64_t count) {
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(count)
                ->Dim(dim)
                ->Ids(ids.data() + offset)
                ->Int8Vectors(vectors.data() + offset * dim)
                ->Owner(false);
            return dataset;
        };

        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["dtype"].SetString("int8");
        params["index_param"]["base_quantization_type"].SetString("int8");
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(2);
        params["index_param"]["mci_mcs"].SetInt(16);
        params["index_param"]["mci_clique_max"].SetInt(3);
        params["index_param"]["mci_clique_activation_order"].SetBool(true);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_int8_dataset(0, total)).has_value());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);

        auto res = index.value()->KnnSearch(make_int8_dataset(0, 1), 8, search_params, filter);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(res.value()->GetDim() == 8);
        for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
            REQUIRE(filter->CheckValid(res.value()->GetIds()[i]));
        }
    }
}

TEST_CASE("HGraph MCI external knng_path loads binary graph and rejects invalid files",
          "[ut][HGraph][MCI]") {
    fixtures::TempDir temp_dir("hgraph_mci_knng");
    constexpr int64_t dim = 4;
    constexpr int64_t total = 24;
    constexpr uint64_t file_degree = 6;

    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> fp32_vectors(total * dim);
    std::vector<int8_t> int8_vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        fp32_vectors[i * dim] = static_cast<float>(i / 4);
        fp32_vectors[i * dim + 1] = static_cast<float>(i % 4);
        fp32_vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
        fp32_vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
        for (int64_t d = 0; d < dim; ++d) {
            int8_vectors[i * dim + d] = static_cast<int8_t>(fp32_vectors[i * dim + d] * 3.0F);
        }
    }

    auto make_hgraph_with_knng =
        [&](const std::string& knng_path, vsag::DataTypes dtype, const std::string& quant) {
            auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
            auto index_param = config["index_param"];
            index_param["graph_type"].SetString("nsw");
            index_param["base_quantization_type"].SetString(quant);
            index_param["build_thread_count"].SetInt(1);
            index_param["mci_mcs"].SetInt(static_cast<int64_t>(file_degree));
            index_param["mci_clique_max"].SetInt(3);

            vsag::IndexCommonParam common;
            common.dim_ = dim;
            common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
            common.data_type_ = dtype;
            auto param = std::dynamic_pointer_cast<vsag::HGraphParameter>(
                vsag::HGraph::CheckAndMappingExternalParam(index_param, common));
            REQUIRE(param != nullptr);
            param->mci_parameters.knng_path = knng_path;
            // Keep common (and its SafeAllocator) before index so index is destroyed first.
            auto index = std::make_unique<vsag::HGraph>(param, common);
            return std::make_pair(std::move(common), std::move(index));
        };

    SECTION("valid external KNNG binary file builds FP32 and INT8 MCI") {
        const std::string knng_file = temp_dir.GenerateRandomFile(false);
        std::vector<vsag::InnerIdType> knng_entries(total * file_degree);
        for (uint64_t u = 0; u < static_cast<uint64_t>(total); ++u) {
            for (uint64_t j = 0; j < file_degree; ++j) {
                knng_entries[u * file_degree + j] =
                    static_cast<vsag::InnerIdType>((u + 1 + j) % static_cast<uint64_t>(total));
            }
        }
        // Place one out-of-range neighbor to exercise ForEachNeighbor bounds filtering.
        knng_entries[file_degree - 1] = static_cast<vsag::InnerIdType>(total + 10);
        {
            std::ofstream out(knng_file, std::ios::binary);
            REQUIRE(out.good());
            out.write(
                reinterpret_cast<const char*>(knng_entries.data()),
                static_cast<std::streamsize>(knng_entries.size() * sizeof(vsag::InnerIdType)));
            REQUIRE(out.good());
        }

        std::vector<int64_t> valid_ids;
        for (int64_t i = 0; i < total; i += 2) {
            valid_ids.push_back(ids[i]);
        }
        auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
        const std::string search_params =
            R"({"hgraph":{"ef_search":64,"use_mci":true,"hgraph_valid_ratio_threshold":0.9}})";

        auto [fp32_common, fp32_index] =
            make_hgraph_with_knng(knng_file, vsag::DataTypes::DATA_TYPE_FLOAT, "fp32");
        REQUIRE(fp32_index->Build(make_dataset(ids, fp32_vectors, 0, total, dim)).empty());
        const auto fp32_stats = vsag::JsonType::Parse(fp32_index->GetStats());
        REQUIRE(fp32_stats["mci_has_index"].GetBool());
        REQUIRE(fp32_stats["mci_covered_nodes"].GetInt() == total);
        auto fp32_res = fp32_index->KnnSearch(
            make_dataset(ids, fp32_vectors, 0, 1, dim), 6, search_params, filter);
        REQUIRE(fp32_res->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(fp32_res->GetDim() == 6);

        auto int8_data = vsag::Dataset::Make();
        int8_data->NumElements(total)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Int8Vectors(int8_vectors.data())
            ->Owner(false);
        auto [int8_common, int8_index] =
            make_hgraph_with_knng(knng_file, vsag::DataTypes::DATA_TYPE_INT8, "int8");
        REQUIRE(int8_index->Build(int8_data).empty());
        const auto int8_stats = vsag::JsonType::Parse(int8_index->GetStats());
        REQUIRE(int8_stats["mci_has_index"].GetBool());
        REQUIRE(int8_stats["mci_covered_nodes"].GetInt() == total);
    }

    SECTION("non-existent, empty, misaligned, and non-divisible KNNG files throw") {
        const std::string missing_file = temp_dir.path + "/does_not_exist.knng";
        const std::string empty_file = temp_dir.GenerateRandomFile(true);
        const std::string misaligned_file = temp_dir.GenerateRandomFile(false);
        {
            std::ofstream out(misaligned_file, std::ios::binary);
            const char bytes[5]{1, 2, 3, 4, 5};
            out.write(bytes, sizeof(bytes));
        }
        const std::string non_divisible_file = temp_dir.GenerateRandomFile(false);
        {
            std::ofstream out(non_divisible_file, std::ios::binary);
            std::vector<vsag::InnerIdType> bad_entries(static_cast<uint64_t>(total + 1), 0);
            out.write(reinterpret_cast<const char*>(bad_entries.data()),
                      static_cast<std::streamsize>(bad_entries.size() * sizeof(vsag::InnerIdType)));
        }

        for (const auto& bad_path :
             {missing_file, empty_file, misaligned_file, non_divisible_file}) {
            CAPTURE(bad_path);
            auto [common, index] =
                make_hgraph_with_knng(bad_path, vsag::DataTypes::DATA_TYPE_FLOAT, "fp32");
            REQUIRE_THROWS_AS(index->Build(make_dataset(ids, fp32_vectors, 0, total, dim)),
                              vsag::VsagException);
        }
    }
}

TEST_CASE("HGraph MCI generic build handles serial INT8, IP negative similarities, FP16, and BF16",
          "[ut][HGraph][MCI]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 24;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<int64_t> valid_ids;
    for (int64_t i = 0; i < total; i += 2) {
        valid_ids.push_back(ids[i]);
    }
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
    const std::string search_params =
        R"({"hgraph":{"ef_search":64,"use_mci":true,"hgraph_valid_ratio_threshold":0.9}})";

    SECTION("int8 serial build with build_thread_count 1") {
        std::vector<int8_t> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<int8_t>((i * 5) % 41 - 20);
            vectors[i * dim + 1] = static_cast<int8_t>((i * 7) % 37 - 18);
            vectors[i * dim + 2] = static_cast<int8_t>((i * 11) % 31 - 15);
            vectors[i * dim + 3] = static_cast<int8_t>((i * 13) % 29 - 14);
        }
        auto make_int8 = [&](int64_t offset, int64_t count) {
            auto ds = vsag::Dataset::Make();
            ds->NumElements(count)
                ->Dim(dim)
                ->Ids(ids.data() + offset)
                ->Int8Vectors(vectors.data() + offset * dim)
                ->Owner(false);
            return ds;
        };
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["dtype"].SetString("int8");
        params["index_param"]["base_quantization_type"].SetString("int8");
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(1);
        params["index_param"]["mci_mcs"].SetInt(10);
        params["index_param"]["mci_clique_max"].SetInt(3);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_int8(0, total)).has_value());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);

        auto res = index.value()->KnnSearch(make_int8(0, 1), 6, search_params, filter);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(res.value()->GetDim() == 6);
    }

    SECTION("int8 ip metric with negative similarities and small clique_max") {
        std::vector<int8_t> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            if (i == 12) {
                // Strictly negative inner product with every other vector -> nearest_similarity < 0.
                vectors[i * dim] = -10;
                vectors[i * dim + 1] = -10;
                vectors[i * dim + 2] = -10;
                vectors[i * dim + 3] = -10;
            } else {
                vectors[i * dim] = static_cast<int8_t>(5 + (i % 7));
                vectors[i * dim + 1] = static_cast<int8_t>(4 + (i % 5));
                vectors[i * dim + 2] = static_cast<int8_t>(3 + (i % 3));
                vectors[i * dim + 3] = 2;
            }
        }
        auto make_int8 = [&](int64_t offset, int64_t count) {
            auto ds = vsag::Dataset::Make();
            ds->NumElements(count)
                ->Dim(dim)
                ->Ids(ids.data() + offset)
                ->Int8Vectors(vectors.data() + offset * dim)
                ->Owner(false);
            return ds;
        };
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["dtype"].SetString("int8");
        params["metric_type"].SetString("ip");
        params["index_param"]["base_quantization_type"].SetString("int8");
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(1);
        params["index_param"]["mci_mcs"].SetInt(8);
        params["index_param"]["mci_clique_max"].SetInt(2);
        params["index_param"]["mci_alpha"].SetFloat(1.1F);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_int8(0, total)).has_value());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);

        auto res = index.value()->KnnSearch(make_int8(12, 1), 6, search_params, filter);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(res.value()->GetDim() == 6);
    }

    SECTION("float16 and bfloat16 generic builds") {
        const bool is_bf16 = GENERATE(false, true);
        CAPTURE(is_bf16);
        std::vector<uint16_t> half_vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            for (int64_t d = 0; d < dim; ++d) {
                const float value = static_cast<float>(((i * (d + 2) + d * 3) % 19) - 9) * 0.25F;
                half_vectors[i * dim + d] =
                    is_bf16 ? vsag::generic::FloatToBF16(value) : vsag::generic::FloatToFP16(value);
            }
        }
        auto make_half = [&](int64_t offset, int64_t count) {
            auto ds = vsag::Dataset::Make();
            ds->NumElements(count)
                ->Dim(dim)
                ->Ids(ids.data() + offset)
                ->Float16Vectors(half_vectors.data() + offset * dim)
                ->Owner(false);
            return ds;
        };

        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["dtype"].SetString(is_bf16 ? "bfloat16" : "float16");
        params["index_param"]["base_quantization_type"].SetString(is_bf16 ? "bf16" : "fp16");
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(1);
        params["index_param"]["mci_mcs"].SetInt(8);
        params["index_param"]["mci_clique_max"].SetInt(3);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_half(0, total)).has_value());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);

        auto res = index.value()->KnnSearch(make_half(0, 1), 6, search_params, filter);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(res.value()->GetDim() == 6);
    }
}

TEST_CASE(
    "HGraph MCI search handles RangeSearch, extra_info filter, conjugate graph, and packed filter",
    "[ut][HGraph][MCI]") {
    constexpr int64_t dim = 4;

    SECTION("RangeSearch on MCI-enabled HGraph falls back to hgraph route") {
        constexpr int64_t total = 32;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i % 8);
            vectors[i * dim + 1] = static_cast<float>(i / 8);
            vectors[i * dim + 2] = static_cast<float>((i * 3) % 5);
            vectors[i * dim + 3] = 0.0F;
        }
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["index_param"]["graph_type"].SetString("nsw");
        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

        std::vector<int64_t> valid_ids;
        for (int64_t i = 0; i < total; i += 2) {
            valid_ids.push_back(ids[i]);
        }
        auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
        auto res = index.value()->RangeSearch(
            make_dataset(ids, vectors, 0, 1, dim),
            20.0F,
            R"({"hgraph":{"ef_search":64,"use_mci":true,"hgraph_valid_ratio_threshold":0.9}})",
            filter,
            total);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("hgraph")");
        REQUIRE(res.value()->GetDim() > 0);
        for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
            REQUIRE(filter->CheckValid(res.value()->GetIds()[i]));
        }
    }

    SECTION("use_extra_info_filter routes through ExtraInfoWrapperFilter in MCI") {
        class ExtraInfoAndIdsFilter : public vsag::Filter {
        public:
            explicit ExtraInfoAndIdsFilter(std::vector<int64_t> ids) : ids_(std::move(ids)) {
            }

            bool
            CheckValid(int64_t id) const override {
                return std::find(ids_.begin(), ids_.end(), id) != ids_.end();
            }

            bool
            CheckValid(const char* data) const override {
                extra_checks_.fetch_add(1, std::memory_order_relaxed);
                return data != nullptr and data[0] == 'Y';
            }

            float
            ValidRatio() const override {
                return 0.25F;
            }

            void
            GetValidIds(const int64_t** valid_ids, int64_t& count) const override {
                *valid_ids = ids_.data();
                count = static_cast<int64_t>(ids_.size());
            }

            [[nodiscard]] uint64_t
            ExtraChecks() const {
                return extra_checks_.load(std::memory_order_relaxed);
            }

        private:
            std::vector<int64_t> ids_;
            mutable std::atomic<uint64_t> extra_checks_{0};
        };

        constexpr int64_t total = 32;
        constexpr int64_t extra_info_size = 4;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> vectors(total * dim);
        std::vector<char> extra_infos(static_cast<uint64_t>(total * extra_info_size), 'N');
        std::vector<int64_t> valid_ids;
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i % 8);
            vectors[i * dim + 1] = static_cast<float>(i / 8);
            vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
            vectors[i * dim + 3] = static_cast<float>((i * 5) % 9);
            if (i % 2 == 0) {
                extra_infos[static_cast<uint64_t>(i * extra_info_size)] = 'Y';
                valid_ids.push_back(ids[i]);
            }
        }

        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["extra_info_size"].SetInt(extra_info_size);
        params["index_param"]["graph_type"].SetString("nsw");
        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());

        auto base = make_dataset(ids, vectors, 0, total, dim);
        base->ExtraInfos(extra_infos.data())->ExtraInfoSize(extra_info_size);
        REQUIRE(index.value()->Build(base).has_value());

        auto filter = std::make_shared<ExtraInfoAndIdsFilter>(valid_ids);
        const std::string search_params =
            R"({"hgraph":{"ef_search":64,"use_mci":true,"use_extra_info_filter":true,)"
            R"("mci_seed_coverage":0.0,"mci_seed_ratio":0.3,"hgraph_valid_ratio_threshold":0.9}})";
        auto res = index.value()->KnnSearch(
            make_dataset(ids, vectors, 0, 1, dim), 6, search_params, filter);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(res.value()->GetDim() > 0);
        REQUIRE(filter->ExtraChecks() > 0);
        for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
            REQUIRE(res.value()->GetIds()[i] % 2 == 0);
        }
    }

    SECTION("use_conjugate_graph with MCI expands rerank_topk") {
        constexpr int64_t total = 32;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i % 8);
            vectors[i * dim + 1] = static_cast<float>(i / 8);
            vectors[i * dim + 2] = static_cast<float>((i * 5) % 7);
            vectors[i * dim + 3] = static_cast<float>((i * 3) % 11);
        }
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["use_conjugate_graph"].SetBool(true);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

        std::vector<int64_t> valid_ids;
        for (int64_t i = 0; i < total; i += 2) {
            valid_ids.push_back(ids[i]);
        }
        auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
        const std::string search_params =
            R"({"hgraph":{"ef_search":40,"use_mci":true,"use_conjugate_graph_search":true,)"
            R"("hgraph_valid_ratio_threshold":0.9}})";
        auto res = index.value()->KnnSearch(
            make_dataset(ids, vectors, 0, 1, dim), 5, search_params, filter);
        REQUIRE(res.has_value());
        REQUIRE(res.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(res.value()->GetDim() == 5);
        for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
            REQUIRE(filter->CheckValid(res.value()->GetIds()[i]));
        }
    }

    SECTION("non-exhaustive seeds with mci_packed_filter cover identity and remapped labels") {
        const bool identity_labels = GENERATE(true, false);
        CAPTURE(identity_labels);
        constexpr int64_t total = 64;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), identity_labels ? 0 : 1000);
        std::vector<float> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i % 8);
            vectors[i * dim + 1] = static_cast<float>(i / 8);
            vectors[i * dim + 2] = static_cast<float>((i * 3) % 9);
            vectors[i * dim + 3] = static_cast<float>((i * 7) % 13);
        }

        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(1);
        params["index_param"]["mci_mcs"].SetInt(12);
        params["index_param"]["mci_clique_max"].SetInt(3);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
        // Mark-remove one valid ID to cover deleted-ID filtering in collect_mci_valid_inner_ids.
        REQUIRE(index.value()->Remove(ids[2]).value() == 1);

        // Unsorted valid IDs with duplicates and out-of-range/unknown entries.
        std::vector<int64_t> valid_ids;
        for (int64_t i = total - 2; i >= 0; i -= 2) {
            valid_ids.push_back(ids[i]);
        }
        valid_ids.push_back(ids[0]);
        valid_ids.push_back(-5);
        valid_ids.push_back(99999);
        auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);

        const std::string search_params =
            R"({"hgraph":{"ef_search":64,"use_mci":true,"mci_seed_coverage":0.0,)"
            R"("mci_seed_ratio":0.2,"mci_packed_filter":true,)"
            R"("hgraph_valid_ratio_threshold":0.9}})";
        auto res = index.value()->KnnSearch(
            make_dataset(ids, vectors, 0, 1, dim), 8, search_params, filter);
        REQUIRE(res.has_value());
        const auto stats = vsag::JsonType::Parse(res.value()->GetStatistics());
        REQUIRE(stats["mci_hybrid_route"].GetString() == "mci");
        REQUIRE(stats["mci_seed_count"].GetInt() < 32);
        REQUIRE(res.value()->GetDim() > 0);
        for (int64_t i = 0; i < res.value()->GetDim(); ++i) {
            const auto returned = res.value()->GetIds()[i];
            REQUIRE(returned != ids[2]);
            REQUIRE(filter->CheckValid(returned));
        }
    }
}

TEST_CASE(
    "HGraph MCI covers duplicate build, sparse, int8 fallback, async add, and dense activation",
    "[ut][HGraph][MCI]") {
    constexpr int64_t dim = 4;

    SECTION("fp32 build with duplicate labels uses contiguous persistent codes") {
        constexpr int64_t total = 24;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        ids[5] = ids[0];  // Duplicate label triggers build_mci_clique_index(nullptr).
        std::vector<float> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i % 6);
            vectors[i * dim + 1] = static_cast<float>(i / 6);
            vectors[i * dim + 2] = static_cast<float>((i * 3) % 7);
            vectors[i * dim + 3] = static_cast<float>((i * 5) % 11);
        }

        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(1);
        params["index_param"]["mci_mcs"].SetInt(8);
        params["index_param"]["mci_clique_max"].SetInt(3);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        auto build_res = index.value()->Build(make_dataset(ids, vectors, 0, total, dim));
        REQUIRE(build_res.has_value());
        REQUIRE(build_res.value().size() == 1);
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total - 1);
    }

    SECTION("skipped labels fail MCI construction when multi-bit rows cannot be decoded") {
        constexpr int64_t row_dim = 64;
        constexpr int64_t count = 96;
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(row_dim));
        auto build = params["index_param"];
        build["graph_type"].SetString("nsw");
        build["base_quantization_type"].SetString("rabitq");
        build["rabitq_bits_per_dim_base"].SetInt(3);
        build["store_raw_vector"].SetBool(false);
        build["use_reorder"].SetBool(false);
        build["build_thread_count"].SetInt(1);
        auto ids = std::vector<int64_t>(count);
        std::iota(ids.begin(), ids.end(), 0);
        ids.back() = ids.front();
        auto vectors = fixtures::generate_vectors(count, row_dim, false, 73);
        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        auto result = index.value()->Build(make_dataset(ids, vectors, 0, count, row_dim));
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().message.find(
                  "failed to decode hgraph mci query vector for inner id") != std::string::npos);
    }

    SECTION("sparse HGraph with MCI covers sparse build and search") {
        constexpr int64_t total = 16;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<std::vector<uint32_t>> term_ids(total);
        std::vector<std::vector<float>> term_vals(total);
        std::vector<vsag::SparseVector> sparse_vecs(total);
        for (int64_t i = 0; i < total; ++i) {
            term_ids[i] = {static_cast<uint32_t>(i % 4), static_cast<uint32_t>(4 + (i % 4))};
            term_vals[i] = {1.0F + static_cast<float>(i % 3), 0.5F + static_cast<float>(i % 5)};
            sparse_vecs[i].len_ = static_cast<uint32_t>(term_ids[i].size());
            sparse_vecs[i].ids_ = term_ids[i].data();
            sparse_vecs[i].vals_ = term_vals[i].data();
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(total)
            ->Dim(16)
            ->Ids(ids.data())
            ->SparseVectors(sparse_vecs.data())
            ->Owner(false);

        auto params = vsag::JsonType::Parse(R"({
            "dtype": "sparse",
            "metric_type": "ip",
            "dim": 16,
            "index_param": {
                "base_quantization_type": "sparse",
                "graph_type": "nsw",
                "max_degree": 8,
                "ef_construction": 32,
                "build_thread_count": 1,
                "mci_mcs": 8,
                "mci_clique_max": 3,
                "mci_alpha": 1.2
            }
        })");
        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        auto build_res = index.value()->Build(base);
        REQUIRE(build_res.has_value());
        REQUIRE(build_res.value().empty());
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(16)->SparseVectors(&sparse_vecs[0])->Owner(false);
        auto search_res = index.value()->KnnSearch(query, 4, R"({"hgraph":{"ef_search":16}})");
        REQUIRE(search_res.has_value());
        REQUIRE(search_res.value()->GetDim() > 0);
    }

    SECTION("generic int8 MCI with outlier covers high-alpha fallback and coverage repair") {
        constexpr int64_t total = 20;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<int8_t> vectors(total * dim, 0);
        for (int64_t i = 0; i < total - 1; ++i) {
            vectors[i * dim] = static_cast<int8_t>((i / 5) * 20);
            vectors[i * dim + 1] = static_cast<int8_t>((i % 5) * 2);
            vectors[i * dim + 2] = static_cast<int8_t>((i * 3) % 7);
            vectors[i * dim + 3] = static_cast<int8_t>((i * 5) % 9);
        }
        // Place last vector far away so it requires high-alpha fallback / coverage repair.
        vectors[(total - 1) * dim] = 120;
        vectors[(total - 1) * dim + 1] = -120;
        vectors[(total - 1) * dim + 2] = 120;
        vectors[(total - 1) * dim + 3] = -120;

        auto base = vsag::Dataset::Make();
        base->NumElements(total)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Int8Vectors(vectors.data())
            ->Owner(false);

        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["dtype"].SetString("int8");
        params["index_param"]["base_quantization_type"].SetString("int8");
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["build_thread_count"].SetInt(1);
        params["index_param"]["mci_mcs"].SetInt(6);
        params["index_param"]["mci_clique_max"].SetInt(6);
        params["index_param"]["mci_alpha"].SetFloat(1.05F);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(base).has_value());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);
    }

    SECTION("parallel incremental add without thread pool uses std::async fallback") {
        constexpr int64_t init_count = 16;
        constexpr int64_t add_count = 260;
        constexpr int64_t total = init_count + add_count;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i % 8);
            vectors[i * dim + 1] = static_cast<float>((i / 8) % 8);
            vectors[i * dim + 2] = static_cast<float>((i * 3) % 11);
            vectors[i * dim + 3] = static_cast<float>((i * 5) % 13);
        }

        auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        auto params = config["index_param"];
        params["graph_type"].SetString("nsw");
        params["build_thread_count"].SetInt(2);
        params["mci_mcs"].SetInt(8);
        params["mci_clique_max"].SetInt(3);
        params["mci_incremental_clique_max"].SetInt(8);

        vsag::IndexCommonParam common;
        common.dim_ = dim;
        common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
        common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
        common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
        common.thread_pool_ = nullptr;

        vsag::HGraph index(vsag::HGraph::CheckAndMappingExternalParam(params, common), common);
        REQUIRE(index.Build(make_dataset(ids, vectors, 0, init_count, dim)).empty());
        REQUIRE(index.Add(make_dataset(ids, vectors, init_count, add_count, dim)).empty());
        const auto stats = vsag::JsonType::Parse(index.GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);
    }

    SECTION("dense activation order build exercises high-membership clique ranking") {
        constexpr int64_t total = 96;
        std::vector<int64_t> ids(total);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> vectors(total * dim);
        for (int64_t i = 0; i < total; ++i) {
            vectors[i * dim] = static_cast<float>(i % 12) * 0.25F;
            vectors[i * dim + 1] = static_cast<float>(i / 12) * 0.25F;
            vectors[i * dim + 2] = static_cast<float>((i * 3) % 9) * 0.1F;
            vectors[i * dim + 3] = static_cast<float>((i * 5) % 7) * 0.1F;
        }
        auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
        params["index_param"]["graph_type"].SetString("nsw");
        params["index_param"]["max_degree"].SetInt(48);
        params["index_param"]["ef_construction"].SetInt(128);
        params["index_param"]["build_thread_count"].SetInt(2);
        params["index_param"]["mci_mcs"].SetInt(70);
        params["index_param"]["mci_clique_max"].SetInt(2);
        params["index_param"]["mci_alpha"].SetFloat(2.5F);
        params["index_param"]["mci_clique_activation_order"].SetBool(true);

        auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
        const auto stats = vsag::JsonType::Parse(index.value()->GetStats());
        REQUIRE(stats["mci_has_index"].GetBool());
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);
    }
}
