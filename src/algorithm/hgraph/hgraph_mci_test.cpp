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

#include <algorithm>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <future>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "algorithm/mci/mci_builder.h"
#include "algorithm/mci/mci_coverage.h"
#include "algorithm/mci/mci_local_builder.h"
#include "algorithm/mci/mci_runner.h"
#include "algorithm/mci/mci_seed_clique.h"
#include "analyzer/hgraph_analyzer.h"
#include "datacell/clique_datacell.h"
#include "hgraph.h"
#include "hgraph_storage_state.h"
#include "impl/allocator/default_allocator.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/bitset/sparse_bitset.h"
#include "index/index_impl.h"
#include "storage/serialization.h"
#include "unittest.h"
#include "vsag/attribute.h"
#include "vsag/bitset.h"
#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/filter.h"

namespace vsag {
struct HGraphMCITestAccess {
    static void
    WithReservedAddRow(const IndexPtr& index, const std::function<void()>& search) {
        const auto wrapper = std::dynamic_pointer_cast<IndexImpl<HGraph>>(index);
        const auto graph = std::dynamic_pointer_cast<HGraph>(wrapper->GetInnerIndex());
        // Pause prepare_add_batch after reserving the ID but before LabelTable::Insert.
        HGraph::StorageState::AddGuard guard(*graph->storage_state_);
        guard.Reserve(graph->total_count_.load());
        graph->mci_cliques_->MarkUnavailable();
        graph->resize(graph->total_count_.load() + 1);
        ++graph->total_count_;
        search();
        --graph->total_count_;
        graph->mci_cliques_->MarkAvailable(graph->total_count_.load());
    }

    static void
    ConnectLine(const IndexPtr& index, InnerIdType total) {
        const auto wrapper = std::dynamic_pointer_cast<IndexImpl<HGraph>>(index);
        const auto hgraph = std::dynamic_pointer_cast<HGraph>(wrapper->GetInnerIndex());
        Vector<InnerIdType> neighbors(hgraph->allocator_);
        for (InnerIdType id = 0; id < total; ++id) {
            neighbors.clear();
            if (id > 0) {
                neighbors.push_back(id - 1);
            }
            if (id + 1 < total) {
                neighbors.push_back(id + 1);
            }
            hgraph->bottom_graph_->InsertNeighborsById(id, neighbors);
        }
    }

    static void
    CheckCompactedEdges(const IndexPtr& index) {
        const auto wrapper = std::dynamic_pointer_cast<IndexImpl<HGraph>>(index);
        const auto graph = std::dynamic_pointer_cast<HGraph>(wrapper->GetInnerIndex());
        const auto count = graph->total_count_.load();
        Vector<InnerIdType> neighbors(graph->allocator_);
        for (InnerIdType id = 0; id < count; ++id) {
            graph->bottom_graph_->GetNeighbors(id, neighbors);
            for (auto neighbor : neighbors) {
                REQUIRE(neighbor < count);
            }
        }
    }

    static std::vector<InnerIdType>
    GetDuplicateIds(const IndexPtr& index, InnerIdType id) {
        const auto wrapper = std::dynamic_pointer_cast<IndexImpl<HGraph>>(index);
        const auto graph = std::dynamic_pointer_cast<HGraph>(wrapper->GetInnerIndex());
        return graph->bottom_graph_->GetDuplicateIds(id);
    }

    static void
    DisableUpperLevels(HGraph& index) {
        index.mult_ = 0.0;
    }

    static bool
    HasUpperLevels(const HGraph& index) {
        return not index.route_graphs_.empty();
    }

    static CliqueDataCellPtr
    GetCliques(const HGraph& index) {
        return index.mci_cliques_;
    }

    static FlattenInterfacePtr
    GetPreciseCodes(const IndexPtr& index) {
        const auto wrapper = std::dynamic_pointer_cast<IndexImpl<HGraph>>(index);
        return std::dynamic_pointer_cast<HGraph>(wrapper->GetInnerIndex())->get_precise_codes();
    }

    static FlattenInterfacePtr
    GetBaseCodes(const IndexPtr& index) {
        const auto wrapper = std::dynamic_pointer_cast<IndexImpl<HGraph>>(index);
        return std::dynamic_pointer_cast<HGraph>(wrapper->GetInnerIndex())->basic_flatten_codes_;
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
                      bool expose_bitmap,
                      uint8_t valid_byte = 1,
                      uint64_t reported_size = std::numeric_limits<uint64_t>::max())
        : first_label_(first_label),
          valid_count_(valid_count),
          bitmap_(static_cast<uint64_t>(total), 0),
          expose_bitmap_(expose_bitmap),
          reported_size_(reported_size) {
        valid_ids_.resize(static_cast<uint64_t>(valid_count));
        std::iota(valid_ids_.begin(), valid_ids_.end(), first_label_);
        for (auto id : bitmap_valid_ids) {
            if (id >= 0 and id < total) {
                bitmap_[static_cast<uint64_t>(id)] = valid_byte;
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
            *size = std::min<uint64_t>(bitmap_.size(), reported_size_);
        }
        return bitmap_.data();
    }

private:
    int64_t first_label_{0};
    int64_t valid_count_{0};
    std::vector<int64_t> valid_ids_;
    std::vector<uint8_t> bitmap_;
    bool expose_bitmap_{false};
    uint64_t reported_size_;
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
            const auto ordinal = worker_allocations_.fetch_add(1);
            if (ordinal == 0) {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            completed_worker_allocations_.fetch_add(1);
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

    uint64_t
    CompletedWorkerAllocations() const {
        return completed_worker_allocations_.load();
    }

private:
    std::thread::id owner_;
    std::atomic<uint64_t> worker_allocations_{0};
    std::atomic<uint64_t> completed_worker_allocations_{0};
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
    REQUIRE(index->Serialize(stream).has_value());
    vsag::IOStreamReader reader(stream);
    auto footer = vsag::Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    MCISnapshot snapshot;
    snapshot.bytes = stream.str();
    std::stringstream clique_stream;
    vsag::IOStreamWriter clique_writer(clique_stream);
    vsag::HGraphMCITestAccess::GetCliques(index)->Serialize(clique_writer);
    snapshot.end = snapshot.bytes.size() - footer->Length();
    snapshot.begin = snapshot.end - clique_stream.str().size();
    REQUIRE(snapshot.bytes.substr(snapshot.begin, clique_stream.str().size()) ==
            clique_stream.str());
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

        const std::vector<int64_t> valid_ids(ids.begin(), ids.begin() + 8);
        auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
        const std::string search_params = R"({"hgraph":{"ef_search":32,"use_mci":true,
            "hgraph_valid_ratio_threshold":0.9,"mci_seed_ratio":1.0}})";
        auto verify_search = [&](const auto& target) {
            auto result = target->KnnSearch(query, 1, search_params, filter);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == 1);
            REQUIRE(result.value()->GetIds()[0] == ids[0]);
            REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        };
        verify_search(index.value());
        auto serialized = index.value()->Serialize();
        REQUIRE(serialized.has_value());
        auto restored =
            vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim, source));
        REQUIRE(restored.has_value());
        REQUIRE(restored.value()->Deserialize(serialized.value()).has_value());
        verify_search(restored.value());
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
    const std::string path = R"({"hgraph":{"ef_search":32,"use_mci":false}})";
    auto query = make_dataset(ids, vectors, 0, 1, dim);
    auto filter =
        std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{8000, 8001, 8003, 8007});
    auto check_route = [](const auto& result, const std::string& route) {
        REQUIRE(result.has_value());
        const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(stats["mci_hybrid_route"].GetString() == route);
        return result.value();
    };
    auto result = check_route(index->KnnSearch(query, 2, path, filter), "pathseer");
    REQUIRE(result->GetDim() == 2);
    CHECK(result->GetIds()[0] == 8000);
    CHECK(result->GetIds()[1] == 8001);
    auto empty = std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{});
    CHECK(check_route(index->KnnSearch(query, 2, path, empty), "pathseer")->GetDim() == 0);

    auto check_filtered = [&](const std::string& settings, const std::string& route) {
        check_route(index->KnnSearch(query, 2, settings, filter), route);
    };
    check_filtered(R"({"hgraph":{"ef_search":32}})", "pathseer");
    check_filtered(R"({"hgraph":{"ef_search":32,"use_pathseer":true}})", "pathseer");
    check_filtered(R"({"hgraph":{"ef_search":32,"use_pathseer":false}})", "hgraph");
    check_filtered(R"({"hgraph":{"ef_search":32,"use_mci":false,"use_pathseer":false}})",
                   "disabled");
    check_filtered(R"({"hgraph":{"ef_search":32,"use_pathseer":true,"use_mci":true,)"
                   R"("hgraph_valid_ratio_threshold":1.0}})",
                   "mci");
    check_filtered(R"({"hgraph":{"ef_search":32,"use_pathseer":true,)"
                   R"("brute_force_threshold":1.0}})",
                   "brute_force");
    check_filtered(R"({"hgraph":{"ef_search":32,"use_pathseer":true,)"
                   R"("use_hybrid_traversal":true}})",
                   "hybrid");
    check_filtered(R"({"hgraph":{"ef_search":32,"use_pathseer":true,"use_mci":false,)"
                   R"("parallelism":2}})",
                   "disabled");
    check_route(index->RangeSearch(query, 4.0F, path, filter, 2), "disabled");

    auto invalid = vsag::Bitset::Make();
    invalid->Set(8000);
    auto masked = check_route(index->KnnSearch(query, 2, path, invalid), "pathseer");
    REQUIRE(masked->GetDim() == 2);
    CHECK(masked->GetIds()[0] == 8001);
    check_route(index->KnnSearch(query, 2, path, vsag::BitsetPtr{}), "disabled");

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 2;
    request.params_str_ = path;
    request.enable_bitset_filter_ = true;
    check_route(index->SearchWithRequest(request), "disabled");
    request.bitset_filter_ = invalid;
    auto request_masked = check_route(index->SearchWithRequest(request), "pathseer");
    REQUIRE(request_masked->GetDim() == 2);
    CHECK(request_masked->GetIds()[0] == masked->GetIds()[0]);
    CHECK(request_masked->GetIds()[1] == masked->GetIds()[1]);
    request.enable_bitset_filter_ = false;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = "allowed = 1";
    auto unfiltered = check_route(index->SearchWithRequest(request), "disabled");
    REQUIRE(unfiltered->GetDim() == 2);
    CHECK(unfiltered->GetIds()[0] == 8000);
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
    auto made = vsag::Factory::CreateIndex("hgraph", generate_hgraph_mci_params(dim));
    REQUIRE(made.has_value());
    auto index = made.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, count, dim)).has_value());
    vsag::HGraphMCITestAccess::ConnectLine(index, count);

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

TEST_CASE("HGraph sparse bitset KNN returns all eligible labels up to k",
          "[ut][hgraph][filter][mci][sparse_bitset_regression]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 64;
    const int64_t offset = GENERATE(0, 8000);
    const std::string params = GENERATE(R"({"hgraph":{"ef_search":100}})",
                                        R"({"hgraph":{"ef_search":100,"use_mci":false}})");
    CAPTURE(offset, params);
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto build = config["index_param"];
    build["use_mci"].SetBool(true);
    build["graph_type"].SetString("nsw");
    build["build_thread_count"].SetInt(1);
    build["max_degree"].SetInt(16);
    build["ef_construction"].SetInt(64);
    auto made = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), offset);
    std::vector<float> vectors(count * dim, 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
    }
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, count, dim)).value().empty());

    // Keep only the two endpoints. Neither endpoint is a local neighbor of the other.
    vsag::SearchRequest req;
    req.query_ = make_dataset(ids, vectors, count - 1, 1, dim);
    req.params_str_ = params;
    req.enable_bitset_filter_ = true;
    req.bitset_filter_ = vsag::Bitset::Make();
    for (int64_t i = 1; i < count - 1; ++i) {
        req.bitset_filter_->Set(ids[i]);
    }
    auto check = [&](const std::vector<int64_t>& expected) {
        auto result = index->SearchWithRequest(req);
        REQUIRE(result.has_value());
        const auto& data = result.value();
        REQUIRE(data->GetDim() == expected.size());
        for (uint64_t i = 0; i < expected.size(); ++i) {
            CHECK(data->GetIds()[i] == expected[i]);
            const auto delta = static_cast<float>(ids.back() - expected[i]);
            CHECK(data->GetDistances()[i] == Catch::Approx(delta * delta));
        }
    };
    // KnnSearch wraps the bitset as a Filter, unlike the explicit SearchRequest below.
    auto direct = index->KnnSearch(req.query_, 2, params, req.bitset_filter_);
    REQUIRE(direct.has_value());
    CHECK(direct.value()->GetDim() == 2);
    req.topk_ = 2;
    check({ids.back(), ids.front()});
    req.topk_ = 3;
    check({ids.back(), ids.front()});

    req.enable_filter_ = true;
    req.filter_ = std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{ids[0], ids[1]});
    check({ids.front()});

    // Keep the old mask after deleting the nearest eligible label.
    req.enable_filter_ = false;
    REQUIRE(index->Remove(ids.back()).value() == 1);
    check({ids.front()});
    req.bitset_filter_->Set(ids.front());
    check({});
}

TEST_CASE("HGraph brute force counts scored IDs before result trimming",
          "[ut][hgraph][filter][mci][scan_stats_regression]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 130;
    const bool mci = GENERATE(false, true);
    const bool reorder = GENERATE(false, true);
    CAPTURE(mci, reorder);

    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2","dim":4,
        "index_param":{"graph_type":"nsw","build_thread_count":1,
                       "max_degree":16,"ef_construction":64}
    })");
    auto build = config["index_param"];
    build["use_mci"].SetBool(mci);
    build["base_quantization_type"].SetString(reorder ? "sq8" : "fp32");
    build["use_reorder"].SetBool(reorder);
    build["precise_quantization_type"].SetString("fp32");
    auto made = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(made.has_value());
    auto index = made.value();
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(count * dim, 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
    }
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, count, dim)).value().empty());

    vsag::SearchRequest req;
    req.query_ = make_dataset(ids, vectors, 0, 1, dim);
    req.topk_ = 2;
    req.limited_size_ = 2;
    req.radius_ = 20000.0F;
    req.enable_bitset_filter_ = true;
    auto check = [&](int64_t scored, int64_t returned) {
        auto result = index->SearchWithRequest(req);
        REQUIRE(result.has_value());
        const auto& data = result.value();
        REQUIRE(data->GetDim() == returned);
        const auto stats = vsag::JsonType::Parse(data->GetStatistics());
        CHECK(stats["mci_hybrid_route"].GetString() == "brute_force");
        CHECK(stats["dist_cmp"].GetInt() == scored);
        CHECK(stats["hops"].GetInt() == 0);
        CHECK(stats["reorder_distance_count"].GetInt() == 0);
    };

    for (const auto* params : {R"({"hgraph":{"ef_search":32,"brute_force_threshold":1}})",
                               R"({"hgraph":{"ef_search":32,"brute_force_threshold":1,
                                             "parallelism":2}})"}) {
        req.params_str_ = params;
        for (const auto mode : {vsag::SearchMode::KNN_SEARCH, vsag::SearchMode::RANGE_SEARCH}) {
            req.mode_ = mode;
            for (const int64_t valid : {0, 1, 2, 63, 64, 65, 130}) {
                CAPTURE(params, mode, valid);
                req.bitset_filter_ = vsag::Bitset::Make();
                for (int64_t i = valid; i < count; ++i) {
                    req.bitset_filter_->Set(i);
                }
                check(valid, std::min(valid, req.topk_));
            }
        }
    }

    // Deletion, mask and callback leave IDs 3 and 4. Neither passes the radius.
    REQUIRE(index->Remove(ids[2]).value() == 1);
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{1, 2, 3, 4});
    req.bitset_filter_ = vsag::Bitset::Make();
    req.bitset_filter_->Set(1);
    req.mode_ = vsag::SearchMode::RANGE_SEARCH;
    req.radius_ = 0.5F;
    check(2, 0);
    req.mode_ = vsag::SearchMode::KNN_SEARCH;
    check(2, 2);
}

TEST_CASE("HGraph brute force applies attributes before selecting neighbors",
          "[ut][hgraph][filter][scan_stats_regression]") {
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
        CHECK(stats["dist_cmp"].GetInt() == (req.enable_filter_ ? 3 : count / 2));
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
    REQUIRE(restored_stats["mci_retired_clique_count"].GetInt() == 0);
    REQUIRE(restored_stats["mci_delta_clique_count"].GetInt() == 0);
    REQUIRE(restored_stats["mci_covered_nodes"].GetInt() == total - 1);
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

TEST_CASE("MCI retirement on every public Add preserves the full maximal prefix after reload",
          "[ut][hgraph][mci][clique_retirement][incremental_retirement]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 12;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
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
        auto added = index->Add(make_dataset(labels, vectors, row, 1, dim));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        prefix.push_back(static_cast<vsag::InnerIdType>(row));
        if (row == 0) {
            // The native MCI build from the first Add has no graph edge or searchable clique.
            REQUIRE_FALSE(vsag::HGraphMCITestAccess::GetCliques(index)->HasCliqueIndex(1));
            continue;
        }
        // Identical vectors form a single maximal clique in the entire insertion pool.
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
    REQUIRE(count(unpruned) == 2);
    std::stringstream unpruned_stream;
    REQUIRE(unpruned->Serialize(unpruned_stream).has_value());
    REQUIRE(count(unpruned) == 2);
    add(unpruned, 7, 8);
    REQUIRE(count(unpruned) == 3);
    auto enabled_reader = vsag::Factory::CreateIndex("hgraph", enabled).value();
    REQUIRE(enabled_reader->Deserialize(unpruned_stream).has_value());
    REQUIRE(count(enabled_reader) == 2);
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

TEST_CASE("HGraph MCI resident RaBitQ defers disk SQ8 reads until reorder",
          "[ut][hgraph][mci][mci_memory]") {
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const bool complete_seeds = GENERATE(false, true);
    const bool batch_distance = GENERATE(false, true);
    const bool one_bit_search = GENERATE(false, true);
    const bool packed_filter = GENERATE(false, true);
    CAPTURE(metric, complete_seeds, batch_distance, one_bit_search, packed_filter);
    constexpr int64_t total = 160;
    constexpr int64_t dim = 32;
    constexpr int64_t ef = 24;
    constexpr int64_t topk = 5;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total * dim; ++i) {
        vectors[i] =
            std::sin(static_cast<float>(i) * 0.173F) + std::cos(static_cast<float>(i) * 0.037F);
    }
    const auto temporary_path = []() {
        return (std::filesystem::temp_directory_path() /
                ("vsag-mci-memory-" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    };
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    config["metric_type"].SetString(metric);
    auto build = config["index_param"];
    build["graph_type"].SetString("nsw");
    build["build_thread_count"].SetInt(1);
    build["base_quantization_type"].SetString("rabitq");
    build["rabitq_bits_per_dim_base"].SetInt(3);
    build["base_io_type"].SetString("block_memory_io");
    build["use_reorder"].SetBool(true);
    build["precise_quantization_type"].SetString("sq8");
    build["precise_io_type"].SetString("buffer_io");
    const auto precise_path = temporary_path();
    build["precise_file_path"].SetString(precise_path);
    auto created = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    std::vector<int64_t> valid_ids(ids.begin(), ids.begin() + total / 2);
    const auto removed = valid_ids.back();
    valid_ids.pop_back();
    REQUIRE(index->Remove({removed}).value() == 1);
    // Make partial-seed reachability deterministic: this test checks scoring and IO,
    // independently of the quality of the graph used to build the original cliques.
    vsag::DefaultAllocator allocator;
    vsag::Vector<vsag::InnerIdType> members(total, &allocator);
    std::iota(members.begin(), members.end(), 0);
    auto cliques = vsag::HGraphMCITestAccess::GetCliques(index);
    cliques->AppendNewClique(members, total);
    cliques->MarkAvailable(total);
    cliques->Flush(total);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
    auto query = make_dataset(ids, vectors, 20, 1, dim);
    auto search = vsag::JsonType::Parse(R"({"hgraph":{"ef_search":24,
        "use_mci":true,"hgraph_valid_ratio_threshold":1.0,"mci_seed_coverage":0.0}})");
    search["hgraph"]["mci_seed_ratio"].SetFloat(complete_seeds ? 100.0F : 0.4F);
    search["hgraph"]["mci_batch_distance"].SetBool(batch_distance);
    search["hgraph"]["mci_packed_filter"].SetBool(packed_filter);
    search["hgraph"]["rabitq_one_bit_search"].SetBool(one_bit_search);

    // Missing/false must preserve the precise route, even when reorder is disabled.
    search["hgraph"]["enable_reorder"].SetBool(false);
    auto legacy = index->KnnSearch(query, topk, search.Dump(), filter);
    REQUIRE(legacy.has_value());
    search["hgraph"]["mci_use_memory_quantization"].SetBool(false);
    auto disabled = index->KnnSearch(query, topk, search.Dump(), filter);
    REQUIRE(disabled.has_value());
    REQUIRE(legacy.value()->GetDim() == disabled.value()->GetDim());
    const std::vector<std::string> legacy_counters{
        "dist_cmp", "hops", "io_cnt", "reorder_distance_count", "mci_hybrid_route"};
    REQUIRE(legacy.value()->GetStatistics(legacy_counters) ==
            disabled.value()->GetStatistics(legacy_counters));
    for (int64_t i = 0; i < legacy.value()->GetDim(); ++i) {
        REQUIRE(legacy.value()->GetIds()[i] == disabled.value()->GetIds()[i]);
        REQUIRE(legacy.value()->GetDistances()[i] == disabled.value()->GetDistances()[i]);
    }

    search["hgraph"]["mci_use_memory_quantization"].SetBool(true);
    auto approximate = index->KnnSearch(query, ef, search.Dump(), filter);
    REQUIRE(approximate.has_value());
    if (packed_filter and not complete_seeds) {
        auto scalar_params = vsag::JsonType::Parse(search.Dump());
        scalar_params["hgraph"]["mci_packed_filter"].SetBool(false);
        auto scalar = index->KnnSearch(query, ef, scalar_params.Dump(), filter);
        REQUIRE(scalar.has_value());
        REQUIRE(approximate.value()->GetDim() == scalar.value()->GetDim());
        REQUIRE(approximate.value()->GetStatistics(legacy_counters) ==
                scalar.value()->GetStatistics(legacy_counters));
        for (int64_t i = 0; i < approximate.value()->GetDim(); ++i) {
            REQUIRE(approximate.value()->GetIds()[i] == scalar.value()->GetIds()[i]);
            REQUIRE(approximate.value()->GetDistances()[i] == scalar.value()->GetDistances()[i]);
        }
    }
    REQUIRE(approximate.value()->GetDim() == ef);
    const auto approximate_stats = vsag::JsonType::Parse(approximate.value()->GetStatistics());
    REQUIRE(approximate_stats["mci_hybrid_route"].GetString() == "mci");
    REQUIRE(approximate_stats["io_cnt"].GetInt() == 0);
    REQUIRE(approximate_stats["reorder_distance_count"].GetInt() == 0);
    REQUIRE_FALSE(approximate_stats["mci_raw_float_csr"].GetBool());
    REQUIRE(approximate_stats["dist_cmp"].GetInt() >= approximate_stats["mci_seed_count"].GetInt());
    if (not complete_seeds) {
        REQUIRE(approximate_stats["hops"].GetInt() > 0);
        REQUIRE(approximate_stats["dist_cmp"].GetInt() >
                approximate_stats["mci_seed_count"].GetInt());
    }
    if (complete_seeds) {
        REQUIRE(approximate_stats["mci_seed_count"].GetInt() == valid_ids.size());
        REQUIRE(approximate_stats["dist_cmp"].GetInt() == valid_ids.size());
        REQUIRE(approximate_stats["hops"].GetInt() == 0);
    }

    // Independently score the retained IDs with SQ8: final results must use these distances,
    // not RaBitQ scores, and must be selected from the entire ef-sized candidate heap.
    auto precise = vsag::HGraphMCITestAccess::GetPreciseCodes(index);
    REQUIRE_FALSE(precise->InMemory());
    auto computer = precise->FactoryComputer(query->GetFloat32Vectors());
    std::vector<std::pair<float, int64_t>> expected;
    for (int64_t i = 0; i < ef; ++i) {
        const auto label = approximate.value()->GetIds()[i];
        REQUIRE(filter->CheckValid(label));
        const auto inner_id = static_cast<vsag::InnerIdType>(label - ids.front());
        float distance = 0.0F;
        precise->Query(&distance, computer, &inner_id, 1);
        expected.emplace_back(distance, label);
    }
    std::sort(expected.begin(), expected.end());
    search["hgraph"]["enable_reorder"].SetBool(true);
    auto reordered = index->KnnSearch(query, topk, search.Dump(), filter);
    REQUIRE(reordered.has_value());
    REQUIRE(reordered.value()->GetDim() == topk);
    const auto reordered_stats = vsag::JsonType::Parse(reordered.value()->GetStatistics());
    REQUIRE(reordered_stats["mci_hybrid_route"].GetString() == "mci");
    REQUIRE(reordered_stats["io_cnt"].GetInt() == ef);
    REQUIRE(reordered_stats["reorder_distance_count"].GetInt() == ef);
    // A RaBitQ lower bound must never be used to prune a separate SQ8 precise store.
    REQUIRE(reordered_stats["reorder_lower_bound_probe_count"].GetInt() == 0);
    for (int64_t i = 0; i < topk; ++i) {
        REQUIRE(reordered.value()->GetIds()[i] == expected[i].second);
        REQUIRE(reordered.value()->GetDistances()[i] ==
                Catch::Approx(expected[i].first).margin(1e-5F));
    }

    if (complete_seeds and batch_distance) {
        std::stringstream stream;
        REQUIRE(index->Serialize(stream).has_value());
        build["precise_file_path"].SetString(temporary_path());
        auto restored = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
        REQUIRE(restored->Deserialize(stream).has_value());
        auto result = restored->KnnSearch(query, topk, search.Dump(), filter);
        REQUIRE(result.has_value());
        REQUIRE(vsag::JsonType::Parse(result.value()->GetStatistics())["io_cnt"].GetInt() == ef);
        for (int64_t i = 0; i < topk; ++i) {
            REQUIRE(result.value()->GetIds()[i] == reordered.value()->GetIds()[i]);
            REQUIRE(result.value()->GetDistances()[i] == reordered.value()->GetDistances()[i]);
        }
    }

    // A stronger guard than counters (single-record reads are not counted by this IO):
    // remove all SQ8 backing bytes. Seed scoring and expansion must still succeed,
    // while the legacy precise scorer must observe a real read failure.
    std::filesystem::resize_file(precise_path, 0);
    search["hgraph"]["enable_reorder"].SetBool(false);
    REQUIRE(index->KnnSearch(query, topk, search.Dump(), filter).has_value());
    if (batch_distance) {
        search["hgraph"]["mci_use_memory_quantization"].SetBool(false);
        REQUIRE_FALSE(index->KnnSearch(query, topk, search.Dump(), filter).has_value());
    }
}

TEST_CASE("HGraph MCI one-bit dispatch shares HGraph scoring and same-base reorder",
          "[ut][hgraph][mci][mci_one_bit]") {
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const bool complete_seeds = GENERATE(false, true);
    const bool batch = GENERATE(false, true);
    const bool configured_reorder = GENERATE(false, true);
    const bool packed_filter = GENERATE(false, true);
    CAPTURE(metric, complete_seeds, batch, configured_reorder, packed_filter);
    constexpr int64_t total = 79;
    constexpr int64_t dim = 64;
    constexpr int64_t ef = 24;
    constexpr int64_t k = 5;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    auto vectors = fixtures::generate_vectors(total, dim, 23);
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    config["metric_type"].SetString(metric);
    auto build = config["index_param"];
    build["graph_type"].SetString("nsw");
    build["build_thread_count"].SetInt(1);
    build["base_quantization_type"].SetString("rabitq");
    build["precise_quantization_type"].SetString("rabitq");
    build["rabitq_bits_per_dim_base"].SetInt(1);
    build["rabitq_bits_per_dim_precise"].SetInt(7);
    build["base_io_type"].SetString("block_memory_io");
    build["use_reorder"].SetBool(configured_reorder);
    // Keep raw vectors here to exercise the legacy precise MCI scoring path.
    build["store_raw_vector"].SetBool(true);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    auto cliques = vsag::HGraphMCITestAccess::GetCliques(index);
    vsag::DefaultAllocator allocator;
    vsag::Vector<vsag::InnerIdType> members(total, &allocator);
    std::iota(members.begin(), members.end(), 0);
    cliques->AppendNewClique(members, total);
    cliques->MarkAvailable(total);
    cliques->Flush(total);
    auto query = make_dataset(ids, vectors, 20, 1, dim);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto search = vsag::JsonType::Parse(R"({"hgraph":{"ef_search":24,
        "hgraph_valid_ratio_threshold":1.0,"mci_seed_coverage":0.0,
        "rabitq_one_bit_search":true,"enable_reorder":false}})");
    search["hgraph"]["mci_seed_ratio"].SetFloat(complete_seeds ? 100.0F : 0.4F);
    search["hgraph"]["mci_batch_distance"].SetBool(batch);
    search["hgraph"]["mci_packed_filter"].SetBool(packed_filter);

    // Existing one-bit flags alone must not change the legacy MCI precise path.
    auto legacy = index->KnnSearch(query, k, search.Dump(), filter);
    REQUIRE(legacy.has_value());
    REQUIRE(legacy.value()->GetStatistics({"rabitq_filter_count"})[0] == "0");
    search["hgraph"]["rabitq_one_bit_search"].SetBool(false);
    auto legacy_disabled = index->KnnSearch(query, k, search.Dump(), filter);
    REQUIRE(legacy_disabled.has_value());
    for (int64_t i = 0; i < k; ++i) {
        REQUIRE(legacy_disabled.value()->GetIds()[i] == legacy.value()->GetIds()[i]);
        REQUIRE(legacy_disabled.value()->GetDistances()[i] == legacy.value()->GetDistances()[i]);
    }
    search["hgraph"]["rabitq_one_bit_search"].SetBool(true);
    search["hgraph"]["mci_use_memory_quantization"].SetBool(true);
    auto coarse = index->KnnSearch(query, ef, search.Dump(), filter);
    REQUIRE(coarse.has_value());
    REQUIRE(coarse.value()->GetDim() == ef);
    const auto coarse_stats = vsag::JsonType::Parse(coarse.value()->GetStatistics());
    REQUIRE(coarse_stats["mci_hybrid_route"].GetString() == "mci");
    REQUIRE(coarse_stats["rabitq_filter_count"].GetInt() == total);
    REQUIRE(coarse_stats["reorder_distance_count"].GetInt() == 0);
    REQUIRE(coarse_stats["io_cnt"].GetInt() == 0);

    auto flatten = vsag::HGraphMCITestAccess::GetBaseCodes(index);
    REQUIRE(flatten->InMemory());
    auto computer = flatten->FactoryComputer(query->GetFloat32Vectors());
    std::vector<vsag::InnerIdType> inner_ids(total);
    std::iota(inner_ids.begin(), inner_ids.end(), 0);
    std::vector<float> expected_coarse(total);
    std::vector<float> expected_full(total);
    flatten->QueryWithDistanceLowerBound(
        expected_coarse.data(), nullptr, computer, inner_ids.data(), total);
    flatten->Query(expected_full.data(), computer, inner_ids.data(), total);
    for (int64_t i = 0; i < ef; ++i) {
        const auto id = coarse.value()->GetIds()[i];
        REQUIRE(coarse.value()->GetDistances()[i] ==
                Catch::Approx(expected_coarse[id]).margin(1e-5F));
    }
    search["hgraph"]["rabitq_one_bit_search"].SetBool(false);
    auto full = index->KnnSearch(query, k, search.Dump(), filter);
    REQUIRE(full.has_value());
    REQUIRE(full.value()->GetStatistics({"rabitq_filter_count"})[0] == "0");
    for (int64_t i = 0; i < k; ++i) {
        REQUIRE(full.value()->GetDistances()[i] ==
                Catch::Approx(expected_full[full.value()->GetIds()[i]]).margin(1e-5F));
    }

    search["hgraph"]["rabitq_one_bit_search"].SetBool(true);
    search["hgraph"]["enable_reorder"].SetBool(true);
    auto refined = index->KnnSearch(query, k, search.Dump(), filter);
    REQUIRE(refined.has_value());
    REQUIRE(refined.value()->GetDim() == k);
    const auto refined_stats = vsag::JsonType::Parse(refined.value()->GetStatistics());
    REQUIRE(refined_stats["io_cnt"].GetInt() == 0);
    REQUIRE(refined_stats["reorder_distance_count"].GetInt() > 0);
    if (configured_reorder) {
        // The same-base lower-bound candidate buffer is passed to the existing reorder.
        REQUIRE(refined_stats["reorder_lower_bound_probe_count"].GetInt() == ef);
    } else {
        REQUIRE(refined_stats["reorder_distance_count"].GetInt() == ef);
    }
    for (int64_t i = 0; i < k; ++i) {
        const auto id = refined.value()->GetIds()[i];
        REQUIRE(filter->CheckValid(id));
        REQUIRE(refined.value()->GetDistances()[i] ==
                Catch::Approx(expected_full[id]).margin(1e-5F));
        if (i != 0) {
            REQUIRE(refined.value()->GetDistances()[i - 1] <= refined.value()->GetDistances()[i]);
        }
    }
    if (complete_seeds and batch and configured_reorder) {
        std::stringstream stream;
        REQUIRE(index->Serialize(stream).has_value());
        auto restored = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
        REQUIRE(restored->Deserialize(stream).has_value());
        auto result = restored->KnnSearch(query, k, search.Dump(), filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(std::stoll(result.value()->GetStatistics({"rabitq_filter_count"})[0]) > 0);
        for (int64_t i = 0; i < k; ++i) {
            REQUIRE(result.value()->GetIds()[i] == refined.value()->GetIds()[i]);
            REQUIRE(result.value()->GetDistances()[i] == refined.value()->GetDistances()[i]);
        }
    }
}

TEST_CASE("HGraph MCI can append split RaBitQ codes without raw vectors",
          "[ut][hgraph][mci][mci_split_add][incremental_retirement]") {
#ifdef HAVE_LIBAIO
    const bool disk = GENERATE(false, true);
#else
    constexpr bool disk = false;
#endif
    CAPTURE(disk);
    constexpr int64_t total = 12;
    constexpr int64_t dim = 64;
    std::vector<int64_t> labels(total);
    std::iota(labels.begin(), labels.end(), 100);
    // Distinct equidistant vectors form one maximal clique, with a unique nearest self-match.
    std::vector<float> vectors(total * dim, 0.0F);
    for (int64_t row = 0; row < total; ++row) {
        vectors[row * dim + row] = 1.0F;
    }
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto build = config["index_param"];
    build["graph_type"].SetString("nsw");
    build["max_degree"].SetInt(16);
    build["ef_construction"].SetInt(32);
    build["build_thread_count"].SetInt(1);
    build["use_mci"].SetBool(true);
    build["mci_mcs"].SetInt(16);
    build["mci_alpha"].SetFloat(2.0F);
    build["mci_clique_retirement_interval"].SetInt(1);
    build["base_quantization_type"].SetString("rabitq");
    build["precise_quantization_type"].SetString("rabitq");
    build["rabitq_bits_per_dim_base"].SetInt(3);
    build["rabitq_bits_per_dim_precise"].SetInt(5);
    build["base_io_type"].SetString("block_memory_io");
    build["store_raw_vector"].SetBool(false);
    build["use_reorder"].SetBool(true);
    if (disk) {
        build["base_supplement_io_type"].SetString("async_io");
        build["base_supplement_file_path"].SetString(
            (std::filesystem::temp_directory_path() /
             ("vsag-split-add-" +
              std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                .string());
    }

    SECTION("Bootstrap with more neighbors than fit in the candidate pool") {
        const bool use_pca = GENERATE(false, true);
        CAPTURE(use_pca);
        if (use_pca) {
            build["rabitq_pca_dim"].SetInt(32);
        }
        build["mci_mcs"].SetInt(4);
        auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
        REQUIRE(index->Train(make_dataset(labels, vectors, 0, total, dim)).has_value());
        REQUIRE(index->Add(make_dataset(labels, vectors, 0, 1, dim)).has_value());
        REQUIRE_FALSE(vsag::HGraphMCITestAccess::GetCliques(index)->HasCliqueIndex(1));
        // Rebuild over all rows without source vectors. PCA forbids Decode on stored rows.
        auto batch = index->Add(make_dataset(labels, vectors, 1, total - 1, dim));
        REQUIRE(batch.has_value());
        REQUIRE(batch.value().empty());
        REQUIRE(index->GetNumElements() == total);
        REQUIRE(vsag::HGraphMCITestAccess::GetCliques(index)->HasCliqueIndex(total));
        REQUIRE(vsag::JsonType::Parse(index->GetStats())["mci_covered_nodes"].GetInt() == total);
    }

    SECTION("Single Add after reloading a partial index") {
        const bool scalar = GENERATE(false, true);
        // Training has fewer than 16 rows. Keep all center IDs valid across reload
        // and exercise both scalar-cache and packed-code distances during Add.
        const int centers = GENERATE(1, 16);
        CAPTURE(scalar, centers);
        build["rabitq_split_cluster_count"].SetInt(centers);
        build["mci_rabitq_scalar_cache"].SetBool(scalar);
        const auto json = config.Dump();
        auto index = vsag::Factory::CreateIndex("hgraph", json).value();
        REQUIRE(index->Train(make_dataset(labels, vectors, 0, total, dim)).has_value());
        REQUIRE(index->GetNumElements() == 0);
        for (int64_t row = 0; row < total; ++row) {
            CAPTURE(row);
            auto added = index->Add(make_dataset(labels, vectors, row, 1, dim));
            REQUIRE(added.has_value());
            REQUIRE(added.value().empty());
            if (row + 1 == total / 2) {
                std::stringstream snapshot;
                REQUIRE(index->Serialize(snapshot).has_value());
                index.reset();
                index = vsag::Factory::CreateIndex("hgraph", json).value();
                REQUIRE(index->Deserialize(snapshot).has_value());
                REQUIRE(index->GetNumElements() == row + 1);
                const auto stats = vsag::JsonType::Parse(index->GetStats());
                REQUIRE(stats["mci_add_candidate_reuse_count"].GetUint64() == 0);
            }
        }
        const auto base = vsag::HGraphMCITestAccess::GetBaseCodes(index);
        REQUIRE(vsag::HGraphMCITestAccess::GetPreciseCodes(index) == base);
        REQUIRE(base->InMemory() == not disk);
        const auto visible = visible_cliques(*vsag::HGraphMCITestAccess::GetCliques(index), total);
        REQUIRE(visible.entrances == CliqueRows(total, {0}));

        const std::vector<int64_t> valid{labels[0], labels[3], labels[8], labels.back()};
        auto filter = std::make_shared<HalfRatioAllValidFilter>(valid);
        auto result = index->KnnSearch(make_dataset(labels, vectors, total - 1, 1, dim),
                                       valid.size(),
                                       R"({"hgraph":{"ef_search":16,"use_mci":true,
                                       "hgraph_valid_ratio_threshold":1.0,
                                       "mci_seed_ratio":0.1,"mci_seed_coverage":0.0,
                                       "mci_use_memory_quantization":true,
                                       "rabitq_one_bit_search":true,"enable_reorder":true}})",
                                       filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == valid.size());
        const auto* ids = result.value()->GetIds();
        REQUIRE(ids[0] == labels.back());
        std::vector<int64_t> found(ids, ids + valid.size());
        std::sort(found.begin(), found.end());
        REQUIRE(found == valid);
        const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(stats["mci_hybrid_route"].GetString() == "mci");
        REQUIRE(stats["mci_seed_count"].GetInt() == 1);
        REQUIRE(stats["hops"].GetInt() == 1);
        REQUIRE(stats["rabitq_filter_count"].GetInt() > 0);
        REQUIRE(stats["reorder_distance_count"].GetInt() > 0);
        const auto index_stats = vsag::JsonType::Parse(index->GetStats());
        const auto reused = index_stats["mci_add_candidate_reuse_count"].GetUint64();
        if (disk) {
            REQUIRE(reused == 0);
        } else {
            REQUIRE(reused > 0);
            REQUIRE(reused <= total / 2);
        }
        const auto before_freeze = base->GetMemoryUsage();
        REQUIRE(index->SetImmutable().has_value());
        if (scalar and not disk) {
            REQUIRE(base->GetMemoryUsage() < before_freeze);
        } else {
            REQUIRE(base->GetMemoryUsage() == before_freeze);
        }
    }

    SECTION("Too small an insertion beam keeps the KNN fallback") {
        build["mci_mcs"].SetInt(64);
        build["mci_rabitq_scalar_cache"].SetBool(true);
        auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
        REQUIRE(index->Train(make_dataset(labels, vectors, 0, total, dim)).has_value());
        for (int64_t row = 0; row < total; ++row) {
            REQUIRE(index->Add(make_dataset(labels, vectors, row, 1, dim)).has_value());
        }
        const auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(stats["mci_add_candidate_reuse_count"].GetUint64() == 0);
        REQUIRE(stats["mci_covered_nodes"].GetInt() == total);
    }
}

#ifdef HAVE_LIBAIO
TEST_CASE("HGraph and MCI scan the resident RaBitQ split filter and refine from disk",
          "[ut][hgraph][mci][mci_split_disk]") {
    const int filter_bits = GENERATE(1, 3);
    constexpr int64_t total = 69;
    constexpr int64_t dim = 64;
    constexpr int64_t k = 3;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    auto vectors = fixtures::generate_vectors(total, dim, true, 23);
    // Opposite pairs have an exactly zero centroid. The center records exercise the
    // degenerate low-bit score in a four-record batch and the scalar tail of a full scan.
    for (int64_t row = 4; row < total - 1; row += 2) {
        for (int64_t j = 0; j < dim; ++j) {
            vectors[(row + 1) * dim + j] = -vectors[row * dim + j];
        }
    }
    std::fill_n(vectors.begin(), 4 * dim, 0.0F);
    std::fill_n(vectors.end() - dim, dim, 0.0F);

    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto build = config["index_param"];
    build["build_thread_count"].SetInt(1);
    build["graph_type"].SetString("nsw");
    build["base_quantization_type"].SetString("rabitq");
    build["precise_quantization_type"].SetString("rabitq");
    build["rabitq_bits_per_dim_base"].SetInt(filter_bits);
    build["rabitq_bits_per_dim_precise"].SetInt(8 - filter_bits);
    build["base_io_type"].SetString("block_memory_io");
    build["base_supplement_io_type"].SetString("async_io");
    build["base_supplement_file_path"].SetString(
        (std::filesystem::temp_directory_path() /
         ("vsag-split-supplement-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string());
    build["store_raw_vector"].SetBool(true);
    build["use_reorder"].SetBool(true);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    vsag::DefaultAllocator allocator;
    vsag::Vector<vsag::InnerIdType> members(total, &allocator);
    std::iota(members.begin(), members.end(), 0);
    auto cliques = vsag::HGraphMCITestAccess::GetCliques(index);
    cliques->AppendNewClique(members, total);
    cliques->MarkAvailable(total);
    cliques->Flush(total);
    auto all_valid = std::make_shared<HalfRatioAllValidFilter>(ids);
    std::vector<int64_t> valid_ids;
    std::copy_if(ids.begin(), ids.end(), std::back_inserter(valid_ids), [](int64_t id) {
        return id % 2 == 0;
    });
    auto even_ids = std::make_shared<HalfRatioAllValidFilter>(valid_ids);
    auto query = make_dataset(ids, vectors, 20, 1, dim);
    auto base = vsag::HGraphMCITestAccess::GetBaseCodes(index);
    REQUIRE_FALSE(base->InMemory());
    auto computer = base->FactoryComputer(query->GetFloat32Vectors());
    std::vector<float> full(total), coarse(total), lower_bounds(total);
    base->Query(full.data(), computer, members.data(), total);
    base->QueryWithDistanceLowerBound(
        coarse.data(), lower_bounds.data(), computer, members.data(), total);
    for (vsag::InnerIdType center : {0U, static_cast<vsag::InnerIdType>(total - 1)}) {
        float scalar = 0.0F;
        float bound = 0.0F;
        base->QueryWithDistanceLowerBound(&scalar, &bound, computer, &center, 1);
        REQUIRE(std::isfinite(scalar));
        REQUIRE(coarse[center] == Catch::Approx(scalar).margin(1e-5F));
        REQUIRE(lower_bounds[center] == bound);
        REQUIRE(bound <= full[center]);
    }

    // A final iterator page can contain just one candidate. Exercise that path
    // independently of how many candidates the traversal happens to discard.
    {
        vsag::SearchStatistics stats;
        vsag::QueryContext ctx{&allocator, &stats};
        const vsag::InnerIdType id = 20;
        float distance = 0.0F;
        float hint = 0.0F;
        float bound = 0.0F;
        base->QueryWithDistanceLowerBound(&hint, &bound, computer, &id, 1, &ctx);
        CHECK(stats.io_cnt.load() == 0);
        base->Query(&distance, computer, &id, 1, &ctx);
        CHECK(stats.io_cnt.load() == 1);
        CHECK(distance == Catch::Approx(full[id]).margin(1e-5F));
        base->QueryWithDistanceHint(&distance, &hint, computer, &id, 1, &ctx);
        CHECK(stats.io_cnt.load() == 2);
        CHECK(distance == Catch::Approx(full[id]).margin(1e-5F));
    }

    auto search = vsag::JsonType::Parse(R"({"hgraph":{"ef_search":24,"use_mci":true,
        "mci_use_memory_quantization":true,"mci_seed_coverage":0.0,"mci_seed_ratio":0.4,
        "rabitq_one_bit_search":true,"skip_strategy":"deterministic_accumulative"}})");
    auto params = search["hgraph"];
    for (const std::string route :
         {"hgraph", "pathseer", "iterator", "hybrid", "mci_full", "mci_cliques"}) {
        const bool mci = route == "mci_full" or route == "mci_cliques";
        const auto& filter = mci ? all_valid : even_ids;
        params["hgraph_valid_ratio_threshold"].SetFloat(mci ? 1.0F : 0.0F);
        params["mci_seed_coverage"].SetFloat(route == "mci_full" ? 1.0F : 0.0F);
        params["use_pathseer"].SetBool(route != "hgraph");
        params["use_hybrid_traversal"].SetBool(route == "hybrid");
        for (bool reorder : {false, true}) {
            CAPTURE(filter_bits, route, reorder);
            params["enable_reorder"].SetBool(reorder);
            vsag::IteratorContext* iter = nullptr;
            std::unique_ptr<vsag::IteratorContext> iter_owner;
            std::set<int64_t> seen;
            const int pages = route == "iterator" ? 3 : 1;
            for (int page = 0; page < pages; ++page) {
                CAPTURE(page);
                auto result =
                    route == "iterator"
                        ? index->KnnSearch(query, k, search.Dump(), filter, iter, page == 2)
                        : index->KnnSearch(query, k, search.Dump(), filter);
                if (page == 0) {
                    iter_owner.reset(iter);
                }
                REQUIRE(result.has_value());
                const auto count = result.value()->GetDim();
                REQUIRE(count > 0);
                REQUIRE(count <= k);
                if (page < 2) {
                    REQUIRE(count == k);
                }
                const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
                if (route != "iterator") {
                    REQUIRE(stats["mci_hybrid_route"].GetString() == (mci ? "mci" : route));
                }
                if (mci) {
                    REQUIRE((stats["hops"].GetInt() == 0) == (route == "mci_full"));
                    REQUIRE(stats["dist_cmp"].GetInt() == total);
                }
                if (route == "hybrid") {
                    REQUIRE(stats["hybrid_dist_computations"].GetInt() > 0);
                }
                if (page == 0) {
                    REQUIRE(stats["rabitq_filter_count"].GetInt() > 0);
                }
                REQUIRE(stats["rabitq_filter_fallback_full_count"].GetInt() == 0);
                const auto full_count = stats["rabitq_full_count"].GetInt();
                REQUIRE(full_count == stats["reorder_distance_count"].GetInt());
                REQUIRE((full_count > 0) == reorder);
                REQUIRE((stats["io_cnt"].GetInt() > 0) == reorder);
                for (int64_t j = 0; j < count; ++j) {
                    auto id = result.value()->GetIds()[j];
                    REQUIRE(filter->CheckValid(id));
                    REQUIRE(seen.insert(id).second);
                    REQUIRE(result.value()->GetDistances()[j] ==
                            Catch::Approx(reorder ? full[id] : coarse[id]).margin(1e-5F));
                }
            }
        }
    }
}
#endif

TEST_CASE("HGraph MCI memory quantization rejects unsupported base storage",
          "[ut][hgraph][mci][mci_memory]") {
#ifdef HAVE_LIBAIO
    const std::string layout = GENERATE("fp32", "disk_base", "disk_supplement");
#else
    const std::string layout = GENERATE("fp32", "disk_base");
#endif
    CAPTURE(layout);
    const int64_t total = 32;
    const int64_t dim = 16;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total * dim; ++i) {
        vectors[i] = std::sin(static_cast<float>(i) * 0.12F);
    }
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto build = config["index_param"];
    build["graph_type"].SetString("nsw");
    build["build_thread_count"].SetInt(1);
    build["base_quantization_type"].SetString(layout == "fp32" ? "fp32" : "rabitq");
    if (layout != "fp32") {
        build["base_io_type"].SetString(layout == "disk_base" ? "buffer_io" : "block_memory_io");
        build["base_file_path"].SetString(
            (std::filesystem::temp_directory_path() /
             ("vsag-mci-disk-base-" +
              std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                .string());
    }
    if (layout == "disk_supplement") {
        build["precise_quantization_type"].SetString("rabitq");
        build["base_supplement_io_type"].SetString("async_io");
        build["rabitq_bits_per_dim_base"].SetInt(3);
        build["rabitq_bits_per_dim_precise"].SetInt(5);
        build["use_reorder"].SetBool(true);
    }
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto query = make_dataset(ids, vectors, 0, 1, dim);
    auto search = vsag::JsonType::Parse(R"({"hgraph":{"ef_search":16,
        "hgraph_valid_ratio_threshold":1.0,"mci_use_memory_quantization":true,
        "rabitq_one_bit_search":true}})");
    // Disk supplements require selecting the resident low-bit scorer.
    if (layout == "disk_supplement") {
        search["hgraph"]["rabitq_one_bit_search"].SetBool(false);
    }
    auto unsupported = index->KnnSearch(query, 5, search.Dump(), filter);
    REQUIRE_FALSE(unsupported.has_value());
    REQUIRE(unsupported.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    search["hgraph"]["mci_use_memory_quantization"].SetBool(false);
    REQUIRE(index->KnnSearch(query, 5, search.Dump(), filter).has_value());
    search["hgraph"]["use_mci"].SetBool(false);
    search["hgraph"]["mci_use_memory_quantization"].SetBool(true);
    REQUIRE(index->KnnSearch(query, 5, search.Dump(), filter).has_value());
}

TEST_CASE("HGraph RaBitQ removal selects pair-capable codes before publishing changes",
          "[ut][hgraph][mci][rabitq_remove_regression]") {
    const bool mci = GENERATE(false, true);
    const std::string layout = GENERATE("sq8", "fp32", "raw", "split", "base_only");
    CAPTURE(mci, layout);
    constexpr int64_t dim = 64;
    std::vector<int64_t> ids{100, 101, 102};
    std::vector<float> vectors(3 * dim, 0.0F);
    for (int64_t i = 0; i < 3; ++i) {
        vectors[i * dim + i] = 1.0F;
    }
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32", "metric_type":"cosine", "dim":64,
        "index_param":{"graph_type":"nsw", "build_thread_count":1,
            "support_force_remove":true, "base_quantization_type":"rabitq",
            "rabitq_bits_per_dim_base":3}
    })");
    auto build = config["index_param"];
    build["use_mci"].SetBool(mci);
    build["store_raw_vector"].SetBool(layout == "raw");
    if (layout == "sq8" or layout == "fp32" or layout == "split") {
        build["use_reorder"].SetBool(true);
        build["precise_quantization_type"].SetString(layout == "split" ? "rabitq" : layout);
        if (layout == "split") {
            build["rabitq_bits_per_dim_precise"].SetInt(5);
        }
    }
    const auto created = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(created.has_value());
    const auto& index = created.value();
    auto built = index->Build(make_dataset(ids, vectors, 0, 3, dim));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());

    auto check_tail = [&]() {
        auto filter = std::make_shared<HalfRatioAllValidFilter>(std::vector<int64_t>{ids[2]});
        auto result = index->KnnSearch(make_dataset(ids, vectors, 2, 1, dim),
                                       1,
                                       R"({"hgraph":{"ef_search":16,"use_pathseer":false,
                                       "brute_force_threshold":0,
                                       "hgraph_valid_ratio_threshold":1.0}})",
                                       filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == ids[2]);
        if (mci) {
            REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        }
    };
    check_tail();
    constexpr auto force = vsag::RemoveMode::FORCE_REMOVE;
    REQUIRE(index->Remove(-1, force).value() == 0);
    auto removed = index->Remove({ids[1], ids[1], -1}, force);
    if (layout == "base_only") {
        REQUIRE_FALSE(removed.has_value());
        REQUIRE(removed.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        if (mci) {
            auto marked = index->Remove(ids[1], vsag::RemoveMode::MARK_REMOVE);
            REQUIRE_FALSE(marked.has_value());
            REQUIRE(marked.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }
        REQUIRE(index->GetNumElements() == 3);
        REQUIRE(index->CheckIdExist(ids[1]));
    } else {
        REQUIRE(removed.has_value());
        REQUIRE(removed.value() == 1);
        REQUIRE(index->GetNumElements() == 2);
        REQUIRE_FALSE(index->CheckIdExist(ids[1]));
        vsag::HGraphMCITestAccess::CheckCompactedEdges(index);
    }
    REQUIRE(index->CheckIdExist(ids[0]));
    REQUIRE(index->CheckIdExist(ids[2]));
    check_tail();
}

TEST_CASE("HGraph reloads compressed graphs that requested force removal",
          "[ut][hgraph][reload_remove][compressed_force_remove_regression]") {
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32", "metric_type":"l2", "dim":4,
        "index_param":{"graph_type":"nsw", "build_thread_count":1, "use_mci":false,
            "graph_storage_type":"compressed", "base_quantization_type":"fp32",
            "support_force_remove":true}
    })");
    constexpr int64_t dim = 4;
    constexpr int64_t count = 4;
    std::vector<int64_t> ids{100, 101, 102, 103};
    std::vector<float> vectors(count * dim, 0.0F);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim + i] = 1.0F;
    }
    auto made = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(made.has_value());
    auto source = made.value();
    REQUIRE(source->Build(make_dataset(ids, vectors, 0, count, dim)).value().empty());

    // Both formats reparse the saved INDEX_PARAM, including support_force_remove.
    vsag::IndexPtr restored;
    SECTION("BinarySet") {
        auto binary = source->Serialize();
        REQUIRE(binary.has_value());
        restored = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
        REQUIRE(restored->Deserialize(binary.value()).has_value());
    }
    SECTION("streaming Load") {
        std::stringstream stream;
        REQUIRE(source->SerializeStreaming(stream).has_value());
        auto loaded = vsag::Index::Load(stream, "{}");
        REQUIRE(loaded.has_value());
        restored = loaded.value();
    }
    REQUIRE(restored != nullptr);
    constexpr auto force = vsag::RemoveMode::FORCE_REMOVE;
    REQUIRE(restored->Remove(-1, force).value() == 0);
    auto removed = restored->Remove({-1, ids[1], ids[3]}, force);
    REQUIRE_FALSE(removed.has_value());
    REQUIRE(removed.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    REQUIRE(restored->GetNumElements() == count);
    REQUIRE(restored->GetNumberRemoved() == 0);
    REQUIRE(restored->CheckIdExist(ids[3]));
    auto query = make_dataset(ids, vectors, 1, 1, dim);
    auto result = restored->KnnSearch(query, 1, R"({"hgraph":{"ef_search":16}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == ids[1]);
    REQUIRE(restored->Remove(ids[1], vsag::RemoveMode::MARK_REMOVE).value() == 1);
    REQUIRE_FALSE(restored->CheckIdExist(ids[1]));

    // MCI has always required flat graph storage for physical removal.
    config["index_param"]["use_mci"].SetBool(true);
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", config.Dump()).has_value());
}

TEST_CASE("HGraph rejects physical deletion before changing attribute slots",
          "[ut][hgraph][filter][attribute_force_remove_regression]") {
    const std::string layout = GENERATE("raw", "fp32_reorder", "fp32");
    CAPTURE(layout);
    constexpr int64_t dim = 64;
    constexpr int64_t count = 3;
    std::vector<int64_t> ids{100, 101, 102};
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<vsag::AttributeValue<int32_t>> groups(count);
    std::vector<vsag::AttributeSet> attrs(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim + i] = 1.0F;
        groups[i].name_ = "group_id";
        groups[i].GetValue().push_back(static_cast<int32_t>(i));
        attrs[i].attrs_.push_back(&groups[i]);
    }
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32", "metric_type":"cosine", "dim":64,
        "index_param":{"graph_type":"nsw", "build_thread_count":1, "use_mci":false,
            "support_force_remove":true, "use_attribute_filter":true,
            "base_quantization_type":"fp32"}
    })");
    auto build = config["index_param"];
    if (layout != "fp32") {
        build["base_quantization_type"].SetString("rabitq");
        build["rabitq_bits_per_dim_base"].SetInt(3);
        build["store_raw_vector"].SetBool(layout == "raw");
        build["use_reorder"].SetBool(layout == "fp32_reorder");
        build["precise_quantization_type"].SetString("fp32");
    }
    auto base = make_dataset(ids, vectors, 0, count, dim);
    base->AttributeSets(attrs.data());
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Build(base).value().empty());

    vsag::SearchRequest req;
    req.query_ = make_dataset(ids, vectors, 1, 1, dim);
    req.params_str_ = R"({"hgraph":{"ef_search":16,"brute_force_threshold":1.0}})";
    req.topk_ = count;
    req.enable_attribute_filter_ = true;
    auto check_group = [&](const char* expr, int64_t expected) {
        req.attribute_filter_str_ = expr;
        auto result = index->SearchWithRequest(req);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == expected);
    };
    constexpr auto force = vsag::RemoveMode::FORCE_REMOVE;
    auto check_rejection = [&]() {
        REQUIRE(index->Remove(-1, force).value() == 0);
        auto removed = index->Remove({-1, ids[1], ids[2]}, force);
        REQUIRE_FALSE(removed.has_value());
        REQUIRE(removed.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        REQUIRE(index->GetNumElements() == count);
        REQUIRE(index->GetNumberRemoved() == 0);
        check_group(R"(multi_in(group_id, "1", "|"))", ids[1]);
        check_group(R"(multi_in(group_id, "2", "|"))", ids[2]);
    };
    check_rejection();
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Deserialize(binary.value()).has_value());
    check_rejection();

    REQUIRE(index->Remove(ids[1], vsag::RemoveMode::MARK_REMOVE).value() == 1);
    auto purge = index->Remove(ids[1], force);
    REQUIRE_FALSE(purge.has_value());
    REQUIRE(purge.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    REQUIRE(index->GetNumberRemoved() == 1);
    check_group(R"(multi_in(group_id, "2", "|"))", ids[2]);
}

TEST_CASE("HGraph rejects physical removal with a duplicate at the tail or inside the graph",
          "[ut][hgraph][duplicate][duplicate_force_remove_regression]") {
    const bool rabitq = GENERATE(false, true);
    // Row 3 is either the tail or an unwritten gap followed by a unique row.
    const int64_t count = GENERATE(4, 5);
    CAPTURE(rabitq, count);
    constexpr int64_t dim = 64;
    std::vector<int64_t> ids{0, 1, 2, 3, 4, 5};
    std::vector<float> vectors(ids.size() * dim, 0.0F);
    for (int64_t i = 0; i < 6; ++i) {
        vectors[i * dim + (i == 3 ? 0 : i)] = 1.0F;
    }
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32", "metric_type":"cosine", "dim":64,
        "index_param":{"graph_type":"nsw", "build_thread_count":1, "use_mci":false,
            "support_force_remove":true, "support_duplicate":true, "deduplicate_storage":false,
            "base_quantization_type":"fp32"}
    })");
    if (count == 5) {
        config["index_param"]["graph_io_type"].SetString("memory_io");
        config["index_param"]["support_remove"].SetBool(true);
    }
    if (rabitq) {
        auto build = config["index_param"];
        build["base_quantization_type"].SetString("rabitq");
        build["rabitq_bits_per_dim_base"].SetInt(3);
        build["use_reorder"].SetBool(true);
        build["precise_quantization_type"].SetString("fp32");
    }
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, count, dim)).value().empty());
    auto check_group = [&]() {
        REQUIRE(vsag::HGraphMCITestAccess::GetDuplicateIds(index, 0) ==
                std::vector<vsag::InnerIdType>{3});
        REQUIRE(vsag::HGraphMCITestAccess::GetDuplicateIds(index, 3) ==
                std::vector<vsag::InnerIdType>{0});
    };
    check_group();
    constexpr auto force = vsag::RemoveMode::FORCE_REMOVE;
    REQUIRE(index->Remove(-1, force).value() == 0);
    auto removed = index->Remove(ids[1], force);
    REQUIRE_FALSE(removed.has_value());
    REQUIRE(removed.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    REQUIRE(index->GetNumElements() == count);
    REQUIRE(index->CheckIdExist(ids[1]));
    check_group();

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Deserialize(binary.value()).has_value());
    auto batch = index->Remove({-1, ids[3], ids[0]}, force);
    REQUIRE_FALSE(batch.has_value());
    REQUIRE(batch.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    REQUIRE(index->Remove(ids[1], vsag::RemoveMode::MARK_REMOVE).value() == 1);
    REQUIRE(index->Add(make_dataset(ids, vectors, count, 1, dim)).value().empty());
    REQUIRE(index->GetNumElements() == count);
    REQUIRE(index->GetNumberRemoved() == 1);
    check_group();
    REQUIRE(vsag::HGraphMCITestAccess::GetDuplicateIds(index, count).empty());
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
    if (mode == vsag::RemoveMode::FORCE_REMOVE) {
        // Physical compaction leaves 15 live slots; all 15 candidates were captured
        // during insertion and the MCI update needs no second KNN traversal.
        REQUIRE(index.candidate_searches == 0);
    } else {
        // The 16-slot prefix still contains a tombstone. After filtering only
        // 15 valid candidates remain, so the short capture uses the KNN fallback.
        REQUIRE(index.candidate_searches > 0);
    }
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
    const std::string io = GENERATE("memory_io", "block_memory_io");
    CAPTURE(io);
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(2));
    auto params = config["index_param"];
    params["base_io_type"].SetString(io);
    params["support_force_remove"].SetBool(true);
    params["build_thread_count"].SetInt(1);
    params["mci_delete_clique_size_threshold"].SetInt(30);
    params["mci_delete_node_mct_threshold"].SetInt(3);
    vsag::IndexCommonParam common;
    common.dim_ = 2;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    SearchCountingMCIHGraph index(vsag::HGraph::CheckAndMappingExternalParam(params, common),
                                  common);
    std::vector<int64_t> ids{0, 1, 2, 3, 4, 5};
    std::vector<float> vectors{0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6};
    // Exercise the missing-entry-point regression on both libc++ and libstdc++.
    vsag::HGraphMCITestAccess::DisableUpperLevels(index);
    REQUIRE(index.Build(make_dataset(ids, vectors, 0, 6, 2)).empty());
    REQUIRE_FALSE(vsag::HGraphMCITestAccess::HasUpperLevels(index));
    // Clique construction is heuristic: deleting a singleton has no surviving repair seed.
    // Install a known topology so the injected search failure is always reached, including
    // repair of old tail ID 5 after FORCE_REMOVE moves it into slot 0.
    auto cliques = vsag::HGraphMCITestAccess::GetCliques(index);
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
    const auto snapshot = cliques->PrepareDelete(removed, 30, 3);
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
        // 1.0 can probabilistically skip even valid neighbors. Disable that unrelated
        // approximation so the fallback assertion checks all five surviving vectors.
        auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
        auto result = index.vsag::HGraph::KnnSearch(
            make_dataset(ids, vectors, 5, 1, 2),
            5,
            R"({"hgraph":{"ef_search":100,"skip_ratio":0,"use_mci":true,"hgraph_valid_ratio_threshold":1}})",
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
    REQUIRE(index->Remove({ids[0]}).value() == 1);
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
    REQUIRE(restored.value()->Remove({ids[0]}).value() == 1);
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
        REQUIRE(index->Remove({ids[0]}).value() == 1);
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
    // 1.0 exposes single-query KNN and range search, without the main batch API.
    const bool range = GENERATE(false, true);
    auto query = make_dataset(ids, vectors, 0, 1, dim);
    const auto search_params =
        R"({"hgraph":{"ef_search":64,"use_mci":false,"brute_force_threshold":1.0}})";
    auto search = std::async(std::launch::async, [&]() {
        return range ? index->RangeSearch(query, 1.0F, search_params, filter, total)
                     : index->KnnSearch(query, total, search_params, filter);
    });
    // The ascending brute-force scan has already accepted the first ID when it pauses.
    // Deletion completes before the pending query resumes, even if its initial filter was null.
    const auto status = reached.wait_for(std::chrono::seconds(10));
    auto removed = index->Remove({ids[0]});
    resume.set_value();
    auto result = search.get();
    REQUIRE(status == std::future_status::ready);
    REQUIRE_FALSE(filter->timed_out);
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == total - 1);
    for (int64_t row = 0; row < result.value()->GetNumElements(); ++row) {
        for (int64_t i = 0; i < total - 1; ++i) {
            const auto label = result.value()->GetIds()[row * result.value()->GetDim() + i];
            REQUIRE(label != ids[0]);
            REQUIRE(label != -1);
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

TEST_CASE("MCI restored tombstoned padding label stays excluded from KNN", "[ut][hgraph][mci]") {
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
    REQUIRE(index->Remove({-1}, vsag::RemoveMode::MARK_REMOVE).value() == 1);
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == total - 1);
    const auto result = restored->KnnSearch(
        make_dataset(ids, vectors, 1, 1, dim), 3, R"({"hgraph":{"ef_search":32}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < 3; ++i) {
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
    REQUIRE(index->Remove({ids[2]}, vsag::RemoveMode::FORCE_REMOVE).value() == 1);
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
    REQUIRE(index->Remove({-1}, vsag::RemoveMode::FORCE_REMOVE).value() == 0);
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
        REQUIRE(index->Remove({ids[0]}, vsag::RemoveMode::FORCE_REMOVE).value() == 1);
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
        REQUIRE(index->Remove({100}, vsag::RemoveMode::FORCE_REMOVE).value() == 1);
        auto result = index->KnnSearch(make_dataset(ids, vectors, 2, 1, 2),
                                       1,
                                       R"({"hgraph":{"ef_search":64,"use_mci":false}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == 102);
    }

    SECTION("Moving an old tombstone cannot hide the readded live label") {
        REQUIRE(index->Remove({104}).value() == 1);
        REQUIRE(index->Add(make_dataset(ids, vectors, 4, 1, 2)).has_value());
        for (auto label : {100, 105, 101}) {
            REQUIRE(index->Remove({label}, vsag::RemoveMode::FORCE_REMOVE).value() == 1);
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
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("pathseer")");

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
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("pathseer")");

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
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("pathseer")");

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
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("pathseer")");
    REQUIRE(stale_filter->CheckCount() > 0);
}

TEST_CASE("HGraph MCI Add maintains only successfully inserted rows", "[ut][hgraph][mci]") {
    constexpr int64_t dim = 4;
    constexpr int64_t total = 32;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 5000);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total * dim; ++i) {
        vectors[i] = static_cast<float>((i * 17) % 101);
    }
    auto params = generate_hgraph_mci_params(dim);
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, 24, dim)).has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", params).value();
    REQUIRE(restored->Deserialize(stream).has_value());
    REQUIRE(restored->GetNumElements() == 24);
    REQUIRE(vsag::JsonType::Parse(restored->GetStats())["mci_has_index"].GetBool());
    auto added = index->Add(make_dataset(ids, vectors, 20, 12, dim));
    REQUIRE(added.has_value());
    REQUIRE(added.value() == std::vector<int64_t>(ids.begin() + 20, ids.begin() + 24));
    REQUIRE(index->GetNumElements() == total);
    auto repeated = index->Add(make_dataset(ids, vectors, 20, 12, dim));
    REQUIRE(repeated.has_value());
    REQUIRE(repeated.value().size() == 12);
    REQUIRE(index->GetNumElements() == total);

    auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
    auto result = index->KnnSearch(make_dataset(ids, vectors, 31, 1, dim),
                                   total,
                                   R"({"hgraph":{"ef_search":64,"use_mci":true,"mci_seed_ratio":100,
            "hgraph_valid_ratio_threshold":1}})",
                                   filter);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    REQUIRE(result.value()->GetDim() == total);
    std::vector<int64_t> found(result.value()->GetIds(), result.value()->GetIds() + total);
    std::sort(found.begin(), found.end());
    REQUIRE(found == ids);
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
    REQUIRE(index.queries == 0);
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
    // The first radius admits two neighbors. The residual witness selects the third
    // at a wider radius and then extends over all previously covered candidates.
    REQUIRE(after["mci_delta_clique_count"].GetInt() == 2);
    REQUIRE(after["mci_delta_clique_membership_count"].GetInt() == 7);
    vsag::DefaultAllocator allocator;
    REQUIRE(snapshot_degree(read_mci_snapshot(index.value(), &allocator), 3) == 3);
}

TEST_CASE("Single HGraph Add extends a 50-member witness over its full candidate pool",
          "[ut][hgraph][mci][degree_add]") {
    constexpr int64_t count = 64;
    constexpr int64_t dim = 4;
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    auto params = config["index_param"];
    params["graph_type"].SetString("nsw");
    params["build_thread_count"].SetInt(1);
    params["max_degree"].SetInt(64);
    params["ef_construction"].SetInt(128);
    params["mci_mcs"].SetInt(count);
    params["mci_incremental_clique_max"].SetInt(50);
    params["mci_alpha"].SetFloat(2.0F);

    std::vector<int64_t> labels(count + 1);
    std::iota(labels.begin(), labels.end(), 1000);
    std::vector<float> vectors((count + 1) * dim, 0.0F);
    const bool identical = GENERATE(false, true);
    if (not identical) {
        for (int64_t i = 0; i < count; ++i) {
            vectors[i * dim] = 1.0F + static_cast<float>(i) / 1024.0F;
        }
    }
    const auto json = config.Dump();
    auto built = vsag::Factory::CreateIndex("hgraph", json).value();
    REQUIRE(built->Build(make_dataset(labels, vectors, 0, count, dim)).has_value());
    std::vector<vsag::InnerIdType> existing(count);
    std::iota(existing.begin(), existing.end(), 0);
    // All candidates satisfy the seed and pair
    // bounds at the first radius, so the sole maximal result has 65 members.
    // Overlapping two-member cliques would also qualify for a membership-only JOIN.
    auto index = with_mci_fixture(built, json, {existing, {0, 1}, {1, 2}});
    REQUIRE(index->Add(make_dataset(labels, vectors, count, 1, dim)).has_value());
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_delta_clique_count"].GetInt() == 1);
    REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 0);
    REQUIRE(stats["mci_delta_clique_membership_count"].GetInt() == 65);
    vsag::DefaultAllocator allocator;
    REQUIRE(snapshot_degree(read_mci_snapshot(index, &allocator), count) == count);
}

TEST_CASE("MCI seeded witness fallback extends over the full radius graph",
          "[ut][hgraph][mci][degree_add]") {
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
        REQUIRE(index->Remove({ids[total - 1]}, vsag::RemoveMode::MARK_REMOVE).value() == 1);
    }
    if (scenario == "build" or scenario == "exhausted") {
        REQUIRE(index->Add(make_dataset(ids, vectors, total, 1, dim)).has_value());
    } else {
        // Exercise the batch JOIN policy with one fresh row and one existing label.
        ids.push_back(ids.front());
        vectors.resize(vectors.size() + dim);
        auto added = index->Add(make_dataset(ids, vectors, total, 2, dim));
        REQUIRE(added.has_value());
        REQUIRE(added.value() == std::vector<int64_t>{ids.front()});
    }
    const auto stats = vsag::JsonType::Parse(index->GetStats());
    INFO(stats.Dump());
    REQUIRE(stats["mci_covered_nodes"].GetInt() == total + (scenario == "marked" ? 0 : 1));
    if (scenario == "join") {
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 8);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    } else if (scenario == "mixed") {
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 1);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() > 0);
    } else if (scenario == "build" or scenario == "exhausted") {
        // Even when all candidates hit the coverage cap, one geometric clique
        // covers the seed at the first radius admitting every pair.
        REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 0);
        REQUIRE(stats["mci_delta_clique_count"].GetInt() == 1);
        REQUIRE(stats["mci_delta_clique_membership_count"].GetInt() == total + 1);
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
    }
    vsag::DefaultAllocator allocator;
    auto snapshot = read_mci_snapshot(index, &allocator);
    REQUIRE(snapshot.labels[total] == ids[total]);
    const uint64_t expected = scenario == "default"      ? 50
                              : scenario == "configured" ? 100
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
    REQUIRE(allocator.CompletedWorkerAllocations() == params.thread_count);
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

    const auto quantizer = GENERATE(std::string("fp32"), std::string("sq8"));
    const auto restore = GENERATE(false, true);
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["index_param"]["base_quantization_type"].SetString(quantizer);
    params["index_param"]["base_io_type"].SetString("memory_io");
    auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());

    if (restore) {
        std::stringstream stream;
        REQUIRE(index.value()->Serialize(stream).has_value());
        index = vsag::Factory::CreateIndex("hgraph", params.Dump());
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Deserialize(stream).has_value());
    }

    // Query with the vector of a filtered-out element, so that a wrong validity answer is visible.
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data() + (total - 1) * dim)
                     ->Owner(false);
    const std::string search_params =
        R"({"hgraph":{"ef_search":16,"use_mci":true,"mci_seed_ratio":5.0,)"
        R"("hgraph_valid_ratio_threshold":1.0}})";

    for (const auto valid_byte : {uint8_t{1}, uint8_t{2}, uint8_t{255}}) {
        for (const auto short_bitmap : {false, true}) {
            std::iota(bitmap_valid_ids.begin(), bitmap_valid_ids.end(), 0);
            auto bitmap_filter =
                std::make_shared<RangeBitmapFilter>(0,
                                                    total,
                                                    valid_count,
                                                    bitmap_valid_ids,
                                                    true,
                                                    valid_byte,
                                                    short_bitmap ? total - 1 : total);
            auto bitmap_result = index.value()->KnnSearch(query, 5, search_params, bitmap_filter);
            REQUIRE(bitmap_result.has_value());
            REQUIRE(bitmap_result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
            REQUIRE(vsag::JsonType::Parse(
                        bitmap_result.value()->GetStatistics())["mci_bitmap_fast_path"]
                        .GetBool() == not short_bitmap);
            REQUIRE(
                vsag::JsonType::Parse(bitmap_result.value()->GetStatistics())["mci_raw_float_csr"]
                    .GetBool() == (quantizer == "fp32"));
            REQUIRE(bitmap_result.value()->GetDim() > 0);
            for (int64_t i = 0; i < bitmap_result.value()->GetDim(); ++i) {
                REQUIRE(bitmap_result.value()->GetIds()[i] < valid_count);
            }

            // The same filter without a bitmap searches through the callback path and must agree exactly.
            auto callback_filter =
                std::make_shared<RangeBitmapFilter>(0, total, valid_count, bitmap_valid_ids, false);
            auto callback_result =
                index.value()->KnnSearch(query, 5, search_params, callback_filter);
            REQUIRE(callback_result.has_value());
            REQUIRE_FALSE(vsag::JsonType::Parse(
                              callback_result.value()->GetStatistics())["mci_bitmap_fast_path"]
                              .GetBool());
            REQUIRE(callback_result.value()->GetDim() == bitmap_result.value()->GetDim());
            for (int64_t i = 0; i < callback_result.value()->GetDim(); ++i) {
                REQUIRE(callback_result.value()->GetIds()[i] == bitmap_result.value()->GetIds()[i]);
                REQUIRE(callback_result.value()->GetDistances()[i] ==
                        bitmap_result.value()->GetDistances()[i]);
            }
            // Per-search marks must be rebuilt for each filter, including after a serialized round trip.
            std::iota(bitmap_valid_ids.begin(), bitmap_valid_ids.end(), valid_count);
            auto second_filter = std::make_shared<RangeBitmapFilter>(
                valid_count, total, valid_count, bitmap_valid_ids, true, valid_byte);
            auto second = index.value()->KnnSearch(query, 5, search_params, second_filter);
            REQUIRE(second.has_value());
            REQUIRE(second.value()->GetDim() == 5);
            for (int64_t i = 0; i < second.value()->GetDim(); ++i) {
                REQUIRE(second.value()->GetIds()[i] >= valid_count);
            }
        }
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

TEST_CASE("HGraph generic MCI keeps whole cliques and honors the minimum", "[ut][hgraph][mci]") {
    constexpr int64_t total = 6;
    constexpr int64_t dim = total;
    const auto minimum = GENERATE(2, 4, 6);
    const auto separated = GENERATE(false, true);
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<int8_t> vectors(total * dim, 0);
    for (int64_t i = 0; i < total; ++i) {
        vectors[i * dim + i] = 1;
        if (separated and i >= total / 2) {
            for (int64_t j = 0; j < dim; ++j) {
                vectors[i * dim + j] += 2;
            }
        }
    }
    auto params = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    params["dtype"].SetString("int8");
    params["index_param"]["base_quantization_type"].SetString("int8");
    params["index_param"]["mci_clique_max"].SetInt(minimum);
    params["index_param"]["mci_mcs"].SetInt(total - 1);
    params["index_param"]["build_thread_count"].SetInt(1);
    auto index = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(index.has_value());
    auto data = vsag::Dataset::Make()
                    ->NumElements(total)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Int8Vectors(vectors.data())
                    ->Owner(false);
    REQUIRE(index.value()->Build(data).has_value());
    const auto stats = vsag::HGraphMCITestAccess::GetCliques(index.value())->CollectStats(total);
    REQUIRE(stats.has_index);
    // A regular simplex is a complete clique. Two separated triangles require alpha to grow
    // before a minimum above three can be met; ignoring the minimum leaves only triangles.
    const auto expected = separated and minimum <= 3 ? total / 2 : total;
    REQUIRE(stats.max_clique_size == expected);
    REQUIRE(stats.avg_clique_size >= minimum);
    std::stringstream stream;
    REQUIRE(index.value()->Serialize(stream).has_value());
    auto restored = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(stream).has_value());
    const auto restored_stats =
        vsag::HGraphMCITestAccess::GetCliques(restored.value())->CollectStats(total);
    REQUIRE(restored_stats.max_clique_size == expected);
    REQUIRE(restored_stats.total_membership_count == stats.total_membership_count);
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
        R"({"hgraph":{"ef_search":64,"use_mci":true,"use_pathseer":false,)"
        R"("hgraph_valid_ratio_threshold":0.0}})";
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

TEST_CASE("HGraph hybrid Bitset seeds only inspect published labels",
          "[ut][hgraph][mci][hybrid][hybrid_seed_publication_regression]") {
    class RecordingBitset : public vsag::SparseBitset {
    public:
        bool
        Test(int64_t label) const override {
            seen.insert(label);
            if (on_first_test) {
                std::exchange(on_first_test, nullptr)();
            }
            return SparseBitset::Test(label);
        }
        mutable std::set<int64_t> seen;
        mutable std::function<void()> on_first_test;
    };
    constexpr int64_t dim = 4;
    constexpr int64_t total = 8;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<float> vectors(total * dim);
    std::iota(vectors.begin(), vectors.end(), 0.0F);
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    config["index_param"]["graph_type"].SetString("nsw");
    config["index_param"]["build_thread_count"].SetInt(1);
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump()).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).value().empty());
    auto query = make_dataset(ids, vectors, 0, 1, dim);
    auto mask = std::make_shared<RecordingBitset>();
    mask->Set(ids[1], true);
    // Budget enough seeds to sample every slot, including a reserved tail on the old path.
    const std::string params = R"({"hgraph":{"ef_search":16,"use_hybrid_traversal":true,
                                             "mci_seed_ratio":100}})";

    SECTION("an unavailable companion does not expose the reserved row to Test") {
        vsag::HGraphMCITestAccess::WithReservedAddRow(index, [&] {
            auto result = index->KnnSearch(query, 1, params, mask).value();
            REQUIRE(result->GetDim() == 1);
            CHECK(mask->seen.count(result->GetIds()[0]) == 1);
            for (const auto label : mask->seen) {
                CHECK(std::find(ids.begin(), ids.end(), label) != ids.end());
            }
            CHECK(result->GetStatistics({"hybrid_seeded_entries"})[0] == "0");
        });
    }
    SECTION("explicit brute force scores only published rows during Add") {
        const bool range = GENERATE(false, true);
        CAPTURE(range);
        auto scan = vsag::JsonType::Parse(params);
        scan["hgraph"]["brute_force_threshold"].SetFloat(1.0F);
        const std::set<int64_t> published(ids.begin(), ids.end());
        auto eligible = published;
        eligible.erase(ids[1]);
        vsag::HGraphMCITestAccess::WithReservedAddRow(index, [&] {
            auto result = range ? index->RangeSearch(query, 4096.0F, scan.Dump(), mask).value()
                                : index->KnnSearch(query, total, scan.Dump(), mask).value();
            CHECK(mask->seen == published);
            const auto stats = vsag::JsonType::Parse(result->GetStatistics());
            CHECK(stats["mci_hybrid_route"].GetString() == "brute_force");
            CHECK(stats["dist_cmp"].GetUint64() == eligible.size());
            REQUIRE(result->GetDim() == eligible.size());
            const auto* labels = result->GetIds();
            CHECK(std::set<int64_t>(labels, labels + result->GetDim()) == eligible);
        });
    }
    SECTION("the seed callback can rename a published label") {
        std::future<bool> renamed;
        bool completed_in_callback = false;
        mask->on_first_test = [&] {
            renamed = std::async(std::launch::async,
                                 [&] { return index->UpdateId(ids.back(), 200).value(); });
            completed_in_callback =
                renamed.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
        };
        auto result = index->KnnSearch(query, 1, params, mask).value();
        REQUIRE(renamed.valid());
        REQUIRE(renamed.get());
        CHECK(completed_in_callback);
        CHECK(result->GetStatistics({"mci_hybrid_route"})[0] == R"("hybrid")");
    }
}

TEST_CASE("HGraph hybrid traversal preserves 1.0 fallback and reranking",
          "[ut][hgraph][mci][hybrid]") {
    constexpr int64_t total = 32;
    constexpr int64_t dim = 4;
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 100);
    std::vector<float> vectors(total * dim);
    for (int64_t i = 0; i < total; ++i) {
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = static_cast<float>(i + j);
        }
    }
    auto config = vsag::JsonType::Parse(generate_hgraph_mci_params(dim));
    config["index_param"]["build_thread_count"].SetInt(1);
    const auto quantized = GENERATE(false, true);
    if (quantized) {
        config["index_param"]["base_quantization_type"].SetString("sq8");
        config["index_param"]["use_reorder"].SetBool(true);
        config["index_param"]["precise_quantization_type"].SetString("fp32");
    }
    auto index = vsag::Factory::CreateIndex("hgraph", config.Dump());
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    // This tests routing/reranking, not approximate graph construction. A connected line
    // makes the exact nearest-label assertions independent of ODescent's random topology.
    vsag::HGraphMCITestAccess::ConnectLine(index.value(), total);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto filter = std::make_shared<HalfRatioAllValidFilter>(
        std::vector<int64_t>(ids.begin() + total / 2, ids.end()));
    const std::string params =
        R"({"hgraph":{"ef_search":32,"use_mci":false,"use_hybrid_traversal":true}})";
    SECTION("exhaustive label seeds retain exact reranked distances") {
        auto result = index.value()->KnnSearch(query, 3, params, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        for (int64_t i = 0; i < 3; ++i) {
            REQUIRE(result.value()->GetIds()[i] == 100 + total / 2 + i);
            REQUIRE(result.value()->GetDistances()[i] ==
                    Catch::Approx(static_cast<float>(dim * (total / 2 + i) * (total / 2 + i))));
        }
        const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(stats["mci_hybrid_route"].GetString() == "hybrid");
        REQUIRE(stats["hybrid_expansion_skipped"].GetBool());
    }
    SECTION("range search stays on the existing path") {
        auto fallback_filter = std::make_shared<HalfRatioAllValidFilter>(
            std::vector<int64_t>(ids.begin(), ids.begin() + total / 2));
        auto result = index.value()->RangeSearch(query, 10000.0F, params, fallback_filter, 3);
        REQUIRE(result.has_value());
        auto baseline_params = vsag::JsonType::Parse(params);
        baseline_params["hgraph"]["use_hybrid_traversal"].SetBool(false);
        auto baseline =
            index.value()->RangeSearch(query, 10000.0F, baseline_params.Dump(), fallback_filter, 3);
        REQUIRE(baseline.has_value());
        // Keep the valid region connected to the query's entry so this checks fallback
        // semantics without exercising the separate legacy empty-result reorder path.
        REQUIRE(result.value()->GetDim() == 3);
        REQUIRE(result.value()->GetDim() == baseline.value()->GetDim());
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(result.value()->GetIds()[i] == baseline.value()->GetIds()[i]);
            REQUIRE(result.value()->GetDistances()[i] == baseline.value()->GetDistances()[i]);
        }
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"}) ==
                baseline.value()->GetStatistics({"mci_hybrid_route"}));
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] != R"("hybrid")");
        auto all_valid = index.value()->RangeSearch(
            query, 10000.0F, params, std::make_shared<CallbackOnlyFilter>(), 3);
        REQUIRE(all_valid.has_value());
        REQUIRE(all_valid.value()->GetDim() == 3);
    }
    SECTION("missing companion falls back") {
        auto fallback_filter = std::make_shared<HalfRatioAllValidFilter>(
            std::vector<int64_t>(ids.begin(), ids.begin() + total / 2));
        vsag::HGraphMCITestAccess::GetCliques(index.value())->Clear(total);
        auto result = index.value()->KnnSearch(query, 3, params, fallback_filter);
        REQUIRE(result.has_value());
        auto baseline_params = vsag::JsonType::Parse(params);
        baseline_params["hgraph"]["use_hybrid_traversal"].SetBool(false);
        baseline_params["hgraph"]["use_pathseer"].SetBool(false);
        auto baseline = index.value()->KnnSearch(query, 3, baseline_params.Dump(), fallback_filter);
        REQUIRE(baseline.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        REQUIRE(result.value()->GetDim() == baseline.value()->GetDim());
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(result.value()->GetIds()[i] == baseline.value()->GetIds()[i]);
            REQUIRE(result.value()->GetDistances()[i] == baseline.value()->GetDistances()[i]);
        }
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"}) ==
                baseline.value()->GetStatistics({"mci_hybrid_route"}));
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] != R"("hybrid")");
        auto all_valid =
            index.value()->KnnSearch(query, 3, params, std::make_shared<CallbackOnlyFilter>());
        REQUIRE(all_valid.has_value());
        REQUIRE(all_valid.value()->GetDim() == 3);
        REQUIRE(all_valid.value()->GetIds()[0] == 100);
    }
    SECTION("brute force retains precedence") {
        auto search = vsag::JsonType::Parse(params);
        search["hgraph"]["brute_force_threshold"].SetFloat(1.0F);
        auto result = index.value()->KnnSearch(query, 3, search.Dump(), filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("brute_force")");
    }
    SECTION("bitset seeds never claim exhaustive coverage") {
        auto invalid = vsag::Bitset::Make();
        for (int64_t i = 0; i < total / 2; ++i) {
            invalid->Set(ids[i]);
        }
        auto result = index.value()->KnnSearch(query, 3, params, invalid);
        REQUIRE(result.has_value());
        const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(stats["mci_hybrid_route"].GetString() == "hybrid");
        REQUIRE_FALSE(stats["hybrid_expansion_skipped"].GetBool());
        REQUIRE(result.value()->GetDim() == 3);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(result.value()->GetIds()[i] >= 100 + total / 2);
        }
    }
    SECTION("callback only filter uses the entry point") {
        auto result =
            index.value()->KnnSearch(query, 3, params, std::make_shared<CallbackOnlyFilter>());
        REQUIRE(result.has_value());
        const auto stats = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(stats["mci_hybrid_route"].GetString() == "hybrid");
        REQUIRE(stats["hybrid_seeded_entries"].GetUint64() == 0);
        REQUIRE_FALSE(stats["hybrid_expansion_skipped"].GetBool());
        REQUIRE(result.value()->GetIds()[0] == 100);
    }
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
    FlushFailureAllocator allocator;
    auto index = vsag::Factory::CreateIndex("hgraph", params.Dump(), &allocator).value();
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
    SECTION("Multi-row Add counts successful insertions across requests") {
        add(base, 98);
        REQUIRE(delta_memberships() > 0);
        REQUIRE(index->Remove({-1, -1}).value() == 0);
        auto duplicate = index->Add(make_dataset(ids, vectors, 0, 1, dim));
        REQUIRE(duplicate.has_value());
        REQUIRE(duplicate.value() == std::vector<int64_t>{ids[0]});
        REQUIRE(delta_memberships() > 0);
        add(base + 98, 2);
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
        add(base + 1, 98);
        REQUIRE(delta_memberships() > 0);
        add(base + 99, 2);
        REQUIRE(delta_memberships() == 0);
    }
    SECTION("Single Add passes the interval and compacts once when saved") {
        for (int64_t i = 0; i < 101; ++i) {
            add(base + i, 1);
            REQUIRE(delta_memberships() > 0);
        }
        const auto memberships = delta_memberships();
        allocator.remaining = 0;
        const auto failed_snapshot = index->Serialize();
        allocator.remaining = -1;
        REQUIRE_FALSE(failed_snapshot.has_value());
        REQUIRE(delta_memberships() == memberships);
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        REQUIRE(delta_memberships() == 0);
        // Saving a mutable index starts a new interval for subsequent batch writes to it.
        add(base + 101, 98);
        REQUIRE(delta_memberships() > 0);
        add(base + 199, 2);
        REQUIRE(delta_memberships() == 0);
        auto restored = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
        REQUIRE(restored->Deserialize(bytes.value()).has_value());
        index = restored;
        REQUIRE(delta_memberships() == 0);
        REQUIRE(index->GetNumElements() == base + 101);
        add(base + 101, 1);
        REQUIRE(delta_memberships() > 0);
    }
    SECTION("Freezing materializes pending single Adds before lock-free searches") {
        add(base, 1);
        REQUIRE(delta_memberships() > 0);
        REQUIRE(index->SetImmutable().has_value());
        REQUIRE(delta_memberships() == 0);
        auto filter = std::make_shared<HalfRatioAllValidFilter>(ids);
        auto result =
            index->KnnSearch(make_dataset(ids, vectors, base, 1, dim),
                             1,
                             R"({"hgraph":{"ef_search":64,"use_mci":true,"search_no_lock":true,
                "mci_seed_ratio":100,"hgraph_valid_ratio_threshold":1}})",
                             filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
        REQUIRE(index->Serialize().has_value());
        REQUIRE(delta_memberships() == 0);
    }
    SECTION("Restore preserves multi-row delta but starts a new runtime counter") {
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
        add(base + 99, 98);
        REQUIRE(delta_memberships() > 0);
        add(base + 197, 2);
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
    REQUIRE(index->Add(make_dataset(ids, vectors, base, remove ? 99 : 98, dim)).has_value());
    // The replacement inverse CSR allocates exactly total + 1 offsets. Arm just this
    // allocation size to distinguish compaction from graph insertion and local construction.
    allocator.fail_bytes = (base + 100 + (remove ? 0 : 1)) * sizeof(vsag::InnerIdType);
    if (remove) {
        auto removed = index->Remove(ids[0]);
        REQUIRE(removed.has_value());
        REQUIRE(removed.value() == 1);
    } else {
        auto added = index->Add(make_dataset(ids, vectors, base + 98, 2, dim));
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
    REQUIRE(index->Remove(ids[1]).value() == 1);
    stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["mci_delta_clique_count"].GetInt() == 0);
    REQUIRE(stats["mci_delta_extra_membership_count"].GetInt() == 0);
    REQUIRE(index->GetNumElements() == expected_live - 1);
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
    REQUIRE(index->Remove({0}, mode).value() == 1);
    const bool identity_after_remove = mode == vsag::RemoveMode::MARK_REMOVE;
    verify(identity_after_remove, true);
    reload();
    verify(identity_after_remove, true);
    REQUIRE(index->Add(make_dataset(ids, vectors, 0, 1, dim)).value().empty());
    verify(false, false);
    reload();
    verify(false, false);
}

TEST_CASE("HGraph MCI restores default MARK_REMOVE tombstones after rebuild and reload",
          "[ut][hgraph][mci][review_regression]") {
    const bool remove_all = GENERATE(false, true);
    const bool binary_set = GENERATE(false, true);
    constexpr int64_t total = 8;
    constexpr int64_t dim = 2;
    std::vector<int64_t> ids(total + 1);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors((total + 1) * dim);
    for (int64_t i = 0; i <= total; ++i) {
        vectors[i * dim] = static_cast<float>(i);
    }
    const auto config = generate_hgraph_mci_params(dim);
    auto index = vsag::Factory::CreateIndex("hgraph", config).value();
    REQUIRE(index->Build(make_dataset(ids, vectors, 0, total, dim)).has_value());
    std::vector<int64_t> removed{0};
    if (remove_all) {
        removed.assign(ids.begin(), ids.begin() + total);
    }
    REQUIRE(index->Remove(removed, vsag::RemoveMode::MARK_REMOVE).value() == removed.size());
    if (remove_all) {
        REQUIRE(index->Add(make_dataset(ids, vectors, total, 1, dim)).value().empty());
    }
    auto verify = [&]() {
        REQUIRE(index->GetNumElements() == (remove_all ? 1 : total - 1));
        const auto cell = vsag::HGraphMCITestAccess::GetCliques(index);
        REQUIRE(cell->GetInactiveNodeIds().size() == removed.size());
        for (bool use_mci : {false, true}) {
            auto params = vsag::JsonType::Parse(
                R"({"hgraph":{"ef_search":100,"skip_ratio":0,"mci_seed_ratio":10}})");
            params["hgraph"]["use_mci"].SetBool(use_mci);
            auto result = index->KnnSearch(
                make_dataset(ids, vectors, total, 1, dim), total + 1, params.Dump());
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == (remove_all ? 1 : total - 1));
            for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
                REQUIRE(std::find(removed.begin(), removed.end(), result.value()->GetIds()[i]) ==
                        removed.end());
            }
        }
    };
    verify();
    auto restored = vsag::Factory::CreateIndex("hgraph", config).value();
    if (binary_set) {
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        REQUIRE(restored->Deserialize(bytes.value()).has_value());
    } else {
        std::stringstream stream;
        REQUIRE(index->Serialize(stream).has_value());
        REQUIRE(restored->Deserialize(stream).has_value());
    }
    index = restored;
    verify();
    REQUIRE(index->Add(make_dataset(ids, vectors, 0, 1, dim)).value().empty());
    REQUIRE(index->GetNumElements() == (remove_all ? 2 : total));
    auto result =
        index->KnnSearch(make_dataset(ids, vectors, 0, 1, dim),
                         1,
                         R"({"hgraph":{"ef_search":100,"use_mci":false,"skip_ratio":0}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 0);
}

TEST_CASE("Clique malformed snapshot validates extra rows and bounds compaction members",
          "[ut][hgraph][mci][review_regression]") {
    vsag::DefaultAllocator allocator;
    const char* scenario = GENERATE("missing_extra", "excess_extra", "base", "extra", "delta");
    const bool remap = GENERATE(false, true);
    const std::string kind(scenario);
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    auto write_ids = [&](std::initializer_list<vsag::InnerIdType> ids) {
        vsag::StreamWriter::WriteVector(writer, vsag::Vector<vsag::InnerIdType>(ids, &allocator));
    };
    // Two physical nodes; member ID 2 is invalid in each storage origin.
    write_ids({0, 2});
    write_ids({0, kind == "base" ? 2U : 1U});
    write_ids({0, 1, 2});
    write_ids({0, 0});
    vsag::StreamWriter::WriteObj(writer, uint64_t{1});
    vsag::StreamWriter::WriteObj(writer, uint64_t{kind == "delta" ? 1U : 0U});
    if (kind == "delta") {
        write_ids({0, 2});
    }
    const uint64_t extra_rows = kind == "missing_extra" ? 0 : (kind == "excess_extra" ? 2 : 1);
    vsag::StreamWriter::WriteObj(writer, extra_rows);
    for (uint64_t i = 0; i < extra_rows; ++i) {
        if (kind == "extra") {
            write_ids({2});
        } else {
            write_ids({});
        }
    }
    vsag::StreamWriter::WriteObj(writer, uint64_t{2});
    write_ids({});
    write_ids({});
    vsag::StreamWriter::WriteVector(writer, vsag::Vector<uint8_t>({0, 0}, &allocator));
    vsag::Vector<uint8_t> retired(kind == "delta" ? 2 : 1, 0, &allocator);
    vsag::StreamWriter::WriteVector(writer, retired);
    vsag::IOStreamReader reader(stream);
    vsag::CliqueDataCell cell(&allocator);
    if (kind == "missing_extra" or kind == "excess_extra") {
        REQUIRE_THROWS_AS(cell.Deserialize(reader, 2, 2), vsag::VsagException);
        vsag::CliqueDataCellSearchView view;
        REQUIRE_FALSE(cell.TryGetSearchView(2, view));
        return;
    }
    REQUIRE_NOTHROW(cell.Deserialize(reader, 2, 2));
    if (remap) {
        vsag::Vector<vsag::InnerIdType> permutation({1, 0}, &allocator);
        REQUIRE_NOTHROW(cell.RemapNodes(permutation, 2));
        cell.MarkAvailable(2);
    } else {
        REQUIRE_NOTHROW(cell.Flush(2));
    }
    vsag::CliqueDataCellSearchView view;
    REQUIRE(cell.TryGetSearchView(2, view));
    std::vector<vsag::InnerIdType> members;
    view.ForEachMember(0, [&](auto id) {
        members.push_back(id);
        return true;
    });
    std::sort(members.begin(), members.end());
    if (kind == "base") {
        REQUIRE(members == std::vector<vsag::InnerIdType>{remap ? 1U : 0U});
    } else {
        REQUIRE(members == std::vector<vsag::InnerIdType>{0, 1});
    }
    REQUIRE(view.total_clique_count == (kind == "delta" ? 2 : 1));
    if (kind == "delta") {
        members.clear();
        view.ForEachMember(1, [&](auto id) { members.push_back(id); });
        REQUIRE(members == std::vector<vsag::InnerIdType>{remap ? 1U : 0U});
    }
}
