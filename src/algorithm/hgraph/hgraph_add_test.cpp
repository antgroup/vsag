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
#include <chrono>
#include <functional>
#include <future>
#include <initializer_list>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#include "framework/hgraph_storage.h"
#include "hgraph.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index/index_impl.h"
#include "index_common_param.h"
#include "mci_add_candidates.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "storage/serialization.h"
#include "storage/stream_reader.h"
#include "storage/streaming_serialization_test_utils.h"
#include "unittest.h"
#include "vsag/bitset.h"
#include "vsag/options.h"

TEST_CASE("HGraph single Add selects distinct live MCI candidates", "[hgraph][mci]") {
    const auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::Vector<vsag::DistanceHeap::DistanceRecord> scores(
        {{2, 2}, {1, 3}, {7, 2}, {0, 4}, {1, 1}, {9, 0}, {0, 5}}, allocator.get());
    vsag::Vector<vsag::InnerIdType> ids(allocator.get());
    const auto removed = [](vsag::InnerIdType id) { return id == 4; };
    SECTION("nearest live IDs with deterministic distance ties") {
        REQUIRE(vsag::SelectMciAddCandidates(scores, 5, 1, removed, ids));
        REQUIRE(ids == vsag::Vector<vsag::InnerIdType>({1}, allocator.get()));
    }
    SECTION("return IDs in canonical order") {
        REQUIRE(vsag::SelectMciAddCandidates(scores, 5, 3, removed, ids));
        REQUIRE(ids == vsag::Vector<vsag::InnerIdType>({1, 2, 3}, allocator.get()));
    }
    SECTION("fall back when the distinct live set is too small") {
        REQUIRE_FALSE(vsag::SelectMciAddCandidates(scores, 5, 5, removed, ids));
        REQUIRE(ids.empty());
    }
    SECTION("reuse finite candidates after dropping nonfinite records") {
        scores.front().first = std::numeric_limits<float>::quiet_NaN();
        scores.emplace_back(std::numeric_limits<float>::infinity(), 0);
        REQUIRE(vsag::SelectMciAddCandidates(scores, 5, 3, removed, ids));
        REQUIRE(ids == vsag::Vector<vsag::InnerIdType>({1, 2, 3}, allocator.get()));
    }
    SECTION("fall back when too few IDs have finite distances") {
        scores[1].first = std::numeric_limits<float>::infinity();
        REQUIRE_FALSE(vsag::SelectMciAddCandidates(scores, 5, 4, removed, ids));
        REQUIRE(ids.empty());
    }
}

namespace {

vsag::DatasetPtr
MakeFloatDataset(std::vector<float>& vectors,
                 std::vector<int64_t>& ids,
                 int64_t dim,
                 int64_t count) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    return dataset;
}

vsag::DatasetPtr
MakeFloatDatasetWithSourceIds(std::vector<float>& vectors,
                              std::vector<int64_t>& ids,
                              std::vector<std::string>& source_ids,
                              int64_t dim,
                              int64_t count) {
    auto dataset = MakeFloatDataset(vectors, ids, dim, count);
    dataset->SourceID(source_ids.data());
    return dataset;
}

vsag::DatasetPtr
MakeFloatQuery(std::vector<float>& vector, int64_t dim) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(1)->Dim(dim)->Float32Vectors(vector.data())->Owner(false);
    return dataset;
}

class BlockSizeLimitGuard {
public:
    explicit BlockSizeLimitGuard(uint64_t block_size_limit)
        : old_block_size_limit_(vsag::Options::Instance().block_size_limit()) {
        vsag::Options::Instance().set_block_size_limit(block_size_limit);
    }

    ~BlockSizeLimitGuard() {
        vsag::Options::Instance().set_block_size_limit(old_block_size_limit_);
    }

private:
    uint64_t old_block_size_limit_;
};

vsag::IndexCommonParam
MakeCommonParam(int64_t dim, uint64_t thread_count = 0) {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    if (thread_count > 0) {
        common_param.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
        common_param.thread_pool_->SetPoolSize(thread_count);
    }
    return common_param;
}

vsag::JsonType
MakeFp32HGraphJson(bool deduplicate_storage = true, int64_t build_thread_count = 1) {
    auto hgraph_json = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 1,
        "support_duplicate": true,
        "deduplicate_storage": true
    })");
    hgraph_json["build_thread_count"].SetInt(build_thread_count);
    hgraph_json["deduplicate_storage"].SetBool(deduplicate_storage);
    return hgraph_json;
}

vsag::JsonType
MakeFp32ReorderHGraphJson() {
    auto hgraph_json = MakeFp32HGraphJson();
    hgraph_json["use_reorder"].SetBool(true);
    hgraph_json["precise_quantization_type"].SetString("fp32");
    return hgraph_json;
}

vsag::JsonType
MakeRabitQRawVectorHGraphJson() {
    auto hgraph_json = MakeFp32HGraphJson();
    hgraph_json["base_quantization_type"].SetString("rabitq");
    hgraph_json["rabitq_bits_per_dim_base"].SetInt(1);
    hgraph_json["rabitq_bits_per_dim_query"].SetInt(32);
    hgraph_json["store_raw_vector"].SetBool(true);
    return hgraph_json;
}

std::shared_ptr<vsag::IndexImpl<vsag::HGraph>>
MakeHGraphIndex(const vsag::JsonType& hgraph_json, const vsag::IndexCommonParam& common_param) {
    return std::make_shared<vsag::IndexImpl<vsag::HGraph>>(hgraph_json, common_param);
}

bool
ResultContainsId(const vsag::DatasetPtr& result, int64_t id) {
    const auto* ids = result->GetIds();
    return std::find(ids, ids + result->GetDim(), id) != ids + result->GetDim();
}

void
RequireRangeContains(const std::shared_ptr<vsag::IndexImpl<vsag::HGraph>>& index,
                     const vsag::DatasetPtr& query,
                     std::initializer_list<int64_t> expected_ids,
                     int64_t expected_count = -1,
                     float radius = 0.01F,
                     const std::string& parameters = R"({"hgraph": {"ef_search": 32}})") {
    auto search_result = index->RangeSearch(query, radius, parameters);
    REQUIRE(search_result.has_value());
    if (expected_count >= 0) {
        REQUIRE(search_result.value()->GetDim() == expected_count);
    }
    for (auto expected_id : expected_ids) {
        REQUIRE(ResultContainsId(search_result.value(), expected_id));
    }
}

// Pause a worker only after Add has reserved its entire batch and prepared temporary codes.
class PausedAddPool : public vsag::ThreadPool {
public:
    explicit PausedAddPool(bool fail = false)
        : pool_(4), resume_(resume_promise_.get_future().share()), fail_(fail) {
    }

    ~PausedAddPool() override {
        Release();
    }

    void
    Arm() {
        armed_.store(true);
    }

    std::future<void>
    Reached() {
        return reached_.get_future();
    }

    void
    Release() {
        if (not released_.exchange(true)) {
            resume_promise_.set_value();
        }
    }

    std::future<void>
    Enqueue(std::function<void()> task) override {
        const auto pause = armed_.exchange(false);
        return pool_.Enqueue([this, pause, task = std::move(task)]() {
            if (pause) {
                reached_.set_value();
                resume_.wait();
                if (fail_) {
                    throw std::runtime_error("injected PiPNN worker failure");
                }
            }
            task();
        });
    }

    void
    WaitUntilEmpty() override {
        pool_.WaitUntilEmpty();
    }

    void
    SetQueueSizeLimit(uint64_t limit) override {
        pool_.SetQueueSizeLimit(limit);
    }

    void
    SetPoolSize(uint64_t count) override {
        pool_.SetPoolSize(count);
    }

private:
    vsag::DefaultThreadPool pool_;
    std::promise<void> resume_promise_;
    std::shared_future<void> resume_;
    std::promise<void> reached_;
    std::atomic<bool> armed_{false};
    std::atomic<bool> released_{false};
    const bool fail_;
};

// Pause a candidate query after its internal visibility scope is entered.
class PausedMCISearchHGraph : public vsag::HGraph {
public:
    using vsag::HGraph::HGraph;

    vsag::DatasetPtr
    KnnSearch(const vsag::DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const vsag::FilterPtr& filter) const override {
        if (first_search_.exchange(false)) {
            on_first_search();
        }
        return vsag::HGraph::KnnSearch(query, k, parameters, filter);
    }

    std::function<void()> on_first_search;

private:
    mutable std::atomic<bool> first_search_{true};
};

class PausedMCIMutationHGraph : public vsag::HGraph {
public:
    using vsag::HGraph::HGraph;

    std::vector<int64_t>
    Add(const vsag::DatasetPtr& data) override {
        before_mutation();
        return HGraph::Add(data);
    }

    uint32_t
    Remove(const std::vector<int64_t>& ids, vsag::RemoveMode mode) override {
        before_mutation();
        return HGraph::Remove(ids, mode);
    }

    std::function<void()> before_mutation = [] {};
};

class PausedUpdateAllocator : public vsag::Allocator {
public:
    PausedUpdateAllocator() : resume_(resume_promise_.get_future().share()) {
    }

    std::string
    Name() override {
        return "paused-update";
    }

    void
    Arm() {
        thread_ = std::this_thread::get_id();
        armed_.store(true);
    }

    std::future<void>
    Reached() {
        return reached_.get_future();
    }

    void
    Release() {
        if (not released_.exchange(true)) {
            resume_promise_.set_value();
        }
    }

    void*
    Allocate(uint64_t size) override {
        if (armed_.load() and thread_ == std::this_thread::get_id() and armed_.exchange(false)) {
            reached_.set_value();
            resume_.wait();
        }
        return base_->Allocate(size);
    }

    void
    Deallocate(void* ptr) override {
        base_->Deallocate(ptr);
    }

    void*
    Reallocate(void* ptr, uint64_t size) override {
        return base_->Reallocate(ptr, size);
    }

private:
    std::shared_ptr<vsag::Allocator> base_{vsag::SafeAllocator::FactoryDefaultAllocator()};
    std::thread::id thread_;
    std::atomic<bool> armed_{false};
    std::atomic<bool> released_{false};
    std::promise<void> resume_promise_;
    std::shared_future<void> resume_;
    std::promise<void> reached_;
};

const std::string kBruteForceSearchParams =
    R"({"hgraph": {"ef_search": 32, "brute_force_threshold": 1.0}})";

}  // namespace

TEST_CASE("MCI rejects a mutation that passed the public check before freezing",
          "[ut][hgraph][mci][freeze_mutation]") {
    const std::string operation =
        GENERATE("add", "initial pipnn add", "mark remove", "force remove");
    CAPTURE(operation);
    const bool initial = operation == "initial pipnn add";
    constexpr int64_t dim = 4;
    auto parameters = MakeFp32HGraphJson(false);
    parameters["graph_type"].SetString(initial ? "pipnn" : "nsw");
    parameters["support_duplicate"].SetBool(false);
    parameters["support_force_remove"].SetBool(operation == "force remove");
    parameters["mci_mcs"].SetInt(8);
    const auto common = MakeCommonParam(dim, 1);
    auto inner = std::make_shared<PausedMCIMutationHGraph>(
        vsag::HGraph::CheckAndMappingExternalParam(parameters, common), common);
    vsag::IndexImpl<vsag::HGraph> index(inner, common);
    std::vector<int64_t> ids{10, 20, 30};
    std::vector<float> vectors{1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    const auto base = MakeFloatDataset(vectors, ids, dim, ids.size());
    if (not initial) {
        REQUIRE(index.Build(base).has_value());
    }
    const auto before = index.GetNumElements();
    bool frozen = false;
    inner->before_mutation = [&] {
        // IndexImpl already accepted the write. Freeze before the real HGraph writer takes
        // its mutation lock, deterministically exercising the losing side of the race.
        frozen =
            std::async(std::launch::async, [&] { return index.SetImmutable(); }).get().has_value();
    };
    const auto check_rejected = [](const auto& result) {
        CHECK_FALSE(result.has_value());
        if (not result.has_value()) {
            CHECK(result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        }
    };
    std::vector<int64_t> new_id{40};
    if (initial) {
        check_rejected(index.Add(base));
    } else if (operation == "add") {
        check_rejected(index.Add(MakeFloatDataset(vectors, new_id, dim, 1)));
    } else {
        auto mode = operation == "mark remove" ? vsag::RemoveMode::MARK_REMOVE
                                               : vsag::RemoveMode::FORCE_REMOVE;
        check_rejected(index.Remove({ids.front()}, mode));
    }
    REQUIRE(frozen);
    CHECK(index.GetNumElements() == before);
    CHECK_FALSE(index.CheckIdExist(new_id.front()));
    for (auto id : ids) {
        CHECK(index.CheckIdExist(id) == not initial);
    }
}

TEST_CASE("HGraph exact duplicate fallback supports every dense data type",
          "[ut][hgraph][duplicate][data_type]") {
    constexpr int64_t dim = 8;
    auto hgraph_json = MakeFp32HGraphJson();
    std::vector<int64_t> base_ids = {10, 20};
    std::vector<int64_t> duplicate_id = {30};

    SECTION("int8") {
        auto common_param = MakeCommonParam(dim);
        common_param.data_type_ = vsag::DataTypes::DATA_TYPE_INT8;
        hgraph_json["base_quantization_type"].SetString("int8");
        auto index = MakeHGraphIndex(hgraph_json, common_param);
        std::vector<int8_t> base_vectors = {0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8};
        auto base = vsag::Dataset::Make();
        base->NumElements(2)
            ->Dim(dim)
            ->Ids(base_ids.data())
            ->Int8Vectors(base_vectors.data())
            ->Owner(false);
        REQUIRE(index->Build(base).has_value());

        auto duplicate = vsag::Dataset::Make();
        duplicate->NumElements(1)
            ->Dim(dim)
            ->Ids(duplicate_id.data())
            ->Int8Vectors(base_vectors.data() + dim)
            ->Owner(false);
        REQUIRE(index->Add(duplicate).has_value());
        RequireRangeContains(index, duplicate, {20, 30}, 2);
    }

    SECTION("fp16") {
        auto common_param = MakeCommonParam(dim);
        common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FP16;
        hgraph_json["base_quantization_type"].SetString("fp16");
        auto index = MakeHGraphIndex(hgraph_json, common_param);
        std::vector<uint16_t> base_vectors(static_cast<uint64_t>(dim * 2));
        for (int64_t i = 0; i < dim; ++i) {
            base_vectors[dim + i] = vsag::generic::FloatToFP16(static_cast<float>(i + 1));
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(2)
            ->Dim(dim)
            ->Ids(base_ids.data())
            ->Float16Vectors(base_vectors.data())
            ->Owner(false);
        REQUIRE(index->Build(base).has_value());

        auto duplicate = vsag::Dataset::Make();
        duplicate->NumElements(1)
            ->Dim(dim)
            ->Ids(duplicate_id.data())
            ->Float16Vectors(base_vectors.data() + dim)
            ->Owner(false);
        REQUIRE(index->Add(duplicate).has_value());
        RequireRangeContains(index, duplicate, {20, 30}, 2);
    }

    SECTION("bf16") {
        auto common_param = MakeCommonParam(dim);
        common_param.data_type_ = vsag::DataTypes::DATA_TYPE_BF16;
        hgraph_json["base_quantization_type"].SetString("bf16");
        auto index = MakeHGraphIndex(hgraph_json, common_param);
        std::vector<uint16_t> base_vectors(static_cast<uint64_t>(dim * 2));
        for (int64_t i = 0; i < dim; ++i) {
            base_vectors[dim + i] = vsag::generic::FloatToBF16(static_cast<float>(i + 1));
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(2)
            ->Dim(dim)
            ->Ids(base_ids.data())
            ->Float16Vectors(base_vectors.data())
            ->Owner(false);
        REQUIRE(index->Build(base).has_value());

        auto duplicate = vsag::Dataset::Make();
        duplicate->NumElements(1)
            ->Dim(dim)
            ->Ids(duplicate_id.data())
            ->Float16Vectors(base_vectors.data() + dim)
            ->Owner(false);
        REQUIRE(index->Add(duplicate).has_value());
        RequireRangeContains(index, duplicate, {20, 30}, 2);
    }
}

TEST_CASE("HGraph deduplicate_storage rejects non-dense vector representations",
          "[ut][hgraph][duplicate][data_type][config]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 16;
    auto hgraph_json = MakeFp32HGraphJson();

    SECTION("sparse") {
        auto common_param = MakeCommonParam(dim);
        common_param.data_type_ = vsag::DataTypes::DATA_TYPE_SPARSE;
        common_param.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        hgraph_json["base_quantization_type"].SetString("sparse");
        REQUIRE_THROWS(MakeHGraphIndex(hgraph_json, common_param));
    }

    SECTION("multi-vector") {
        auto common_param = MakeCommonParam(dim);
        common_param.repr_ = vsag::RecordRepr::MULTI_VECTOR;
        REQUIRE_THROWS(MakeHGraphIndex(hgraph_json, common_param));
    }
}

TEST_CASE("HGraph Add exact duplicate keeps duplicate label searchable",
          "[ut][hgraph][duplicate][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    vsag::IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.allocator_ = allocator;

    auto hgraph_json = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 1,
        "support_duplicate": true,
        "deduplicate_storage": true
    })");
    auto index = std::make_shared<vsag::IndexImpl<vsag::HGraph>>(hgraph_json, common_param);

    std::vector<float> base_vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> base_ids = {10, 20};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 2);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());

    std::vector<float> duplicate_vector = {1.0F, 0.0F};
    std::vector<int64_t> duplicate_id = {30};
    auto duplicate = MakeFloatDataset(duplicate_vector, duplicate_id, dim, 1);
    auto add_result = index->Add(duplicate);
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value().empty());
    REQUIRE(index->CheckIdExist(duplicate_id[0]));

    auto search_result = index->RangeSearch(duplicate, 0.01F, R"({"hgraph": {"ef_search": 16}})");
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() == 2);

    const auto* result_ids = search_result.value()->GetIds();
    std::vector<int64_t> returned_ids(result_ids, result_ids + search_result.value()->GetDim());
    REQUIRE(std::find(returned_ids.begin(), returned_ids.end(), base_ids[1]) != returned_ids.end());
    REQUIRE(std::find(returned_ids.begin(), returned_ids.end(), duplicate_id[0]) !=
            returned_ids.end());

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = std::make_shared<vsag::IndexImpl<vsag::HGraph>>(hgraph_json, common_param);
    auto deserialize_result = restored->Deserialize(binary.value());
    REQUIRE(deserialize_result.has_value());
    REQUIRE(restored->CheckIdExist(duplicate_id[0]));

    auto restored_search_result =
        restored->RangeSearch(duplicate, 0.01F, R"({"hgraph": {"ef_search": 16}})");
    REQUIRE(restored_search_result.has_value());
    REQUIRE(restored_search_result.value()->GetDim() == 2);

    const auto* restored_result_ids = restored_search_result.value()->GetIds();
    std::vector<int64_t> restored_returned_ids(
        restored_result_ids, restored_result_ids + restored_search_result.value()->GetDim());
    REQUIRE(std::find(restored_returned_ids.begin(), restored_returned_ids.end(), base_ids[1]) !=
            restored_returned_ids.end());
    REQUIRE(std::find(restored_returned_ids.begin(),
                      restored_returned_ids.end(),
                      duplicate_id[0]) != restored_returned_ids.end());
}

TEST_CASE("HGraph can extend a split RaBitQ build without keeping raw vectors",
          "[ut][hgraph][add][rabitq_pair]") {
    BlockSizeLimitGuard block_size(512 * 1024);
    constexpr int64_t dim = 64;
    const bool split = GENERATE(false, true);
    auto params = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "store_raw_vector": false,
        "graph_type": "nsw",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 1
    })");
    if (split) {
        params["precise_quantization_type"].SetString("rabitq");
        params["rabitq_bits_per_dim_precise"].SetInt(5);
        params["use_reorder"].SetBool(true);
    }
    auto index = MakeHGraphIndex(params, MakeCommonParam(dim));
    std::vector<int64_t> ids{0, 1, 2, 3};
    std::vector<float> vectors(ids.size() * dim, 0.0F);
    for (uint64_t i = 0; i < ids.size(); ++i) {
        vectors[i * dim + i] = 1.0F;
    }
    REQUIRE(index->Build(MakeFloatDataset(vectors, ids, dim, ids.size())).has_value());
    std::vector<int64_t> extra_ids{4, 5};
    std::vector<float> extra(2 * dim, 0.0F);
    extra[4] = 1.0F;
    extra[dim + 5] = 1.0F;
    auto added = index->Add(MakeFloatDataset(extra, extra_ids, dim, extra_ids.size()));
    if (split) {
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        REQUIRE(index->GetNumElements() == 6);
    } else {
        REQUIRE_FALSE(added.has_value());
        REQUIRE(added.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index->GetNumElements() == 4);
    }
}

TEST_CASE("HGraph uncached split Add pins candidate records against UpdateVector",
          "[ut][hgraph][add][concurrent][rabitq_pair][split_update]") {
    BlockSizeLimitGuard blocks(512ULL * 1024);
    constexpr int64_t dim = 64;
    auto common = MakeCommonParam(dim);
    auto pool = std::make_shared<PausedAddPool>();
    common.thread_pool_ = std::make_shared<vsag::SafeThreadPool>(pool);
    auto params = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "store_raw_vector": false,
        "use_reorder": true,
        "graph_type": "nsw",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 4,
        "mci_mcs": 4,
        "mci_rabitq_scalar_cache": false
    })");
    params["use_mci"].SetBool(GENERATE(false, true));
    auto index = MakeHGraphIndex(params, common);
    std::vector<int64_t> ids{0, 1, 2, 3};
    std::vector<float> vectors(ids.size() * dim, 0.0F);
    for (uint64_t i = 0; i < ids.size(); ++i) {
        vectors[i * dim + i] = 1.0F;
    }
    REQUIRE(index->Build(MakeFloatDataset(vectors, ids, dim, ids.size())).has_value());

    // Pause after ID reservation, while a worker still needs to probe and prune.
    pool->Arm();
    auto reached = pool->Reached();
    std::vector<float> extra(dim, 0.0F);
    extra[4] = 1.0F;
    std::vector<int64_t> extra_ids{4};
    auto add = std::async(std::launch::async,
                          [&]() { return index->Add(MakeFloatDataset(extra, extra_ids, dim, 1)); });
    const auto paused = reached.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    std::vector<float> changed(dim, 0.0F);
    changed[5] = 1.0F;
    std::promise<void> updating;
    auto started = updating.get_future();
    auto update = std::async(std::launch::async, [&]() {
        updating.set_value();
        return index->UpdateVector(ids[0], MakeFloatDataset(changed, ids, dim, 1), true);
    });
    started.wait();
    const auto blocked =
        update.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
    pool->Release();
    auto added = add.get();
    auto updated = update.get();
    REQUIRE(paused);
    REQUIRE(blocked);
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    REQUIRE(updated.has_value());
    REQUIRE(updated.value());
    REQUIRE(index->GetNumElements() == 5);
}

TEST_CASE("HGraph RabitQ Build exact duplicate with temporary read codes",
          "[ut][hgraph][duplicate][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 960;
    constexpr int64_t count = 3;
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    vsag::IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.allocator_ = allocator;

    auto hgraph_json = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 1,
        "support_duplicate": true,
        "deduplicate_storage": true,
        "rabitq_bits_per_dim_base": 1,
        "rabitq_bits_per_dim_query": 32
    })");
    auto index = std::make_shared<vsag::IndexImpl<vsag::HGraph>>(hgraph_json, common_param);

    std::vector<float> vectors(static_cast<uint64_t>(dim * count));
    for (int64_t d = 0; d < dim; ++d) {
        vectors[d] = static_cast<float>(d % 17) * 0.01F;
        vectors[dim + d] = 1.0F + static_cast<float>(d % 13) * 0.01F;
        vectors[2 * dim + d] = vectors[dim + d];
    }
    std::vector<int64_t> ids = {10, 20, 30};
    auto base = MakeFloatDataset(vectors, ids, dim, count);

    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    REQUIRE(index->CheckIdExist(ids[2]));

    std::vector<float> query(vectors.begin() + dim, vectors.begin() + 2 * dim);
    std::vector<int64_t> query_id = {100};
    auto query_dataset = MakeFloatDataset(query, query_id, dim, 1);
    auto search_result =
        index->RangeSearch(query_dataset, 1000000.0F, R"({"hgraph": {"ef_search": 16}})");
    REQUIRE(search_result.has_value());

    const auto* result_ids = search_result.value()->GetIds();
    std::vector<int64_t> returned_ids(result_ids, result_ids + search_result.value()->GetDim());
    REQUIRE(std::find(returned_ids.begin(), returned_ids.end(), ids[1]) != returned_ids.end());
    REQUIRE(std::find(returned_ids.begin(), returned_ids.end(), ids[2]) != returned_ids.end());
}

TEST_CASE("HGraph fp32 Build exact duplicate with deduplicate_storage",
          "[ut][hgraph][duplicate][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        1.0F,
        0.0F,
        3.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {10, 20, 30, 40};
    auto base = MakeFloatDataset(vectors, ids, dim, 4);

    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    REQUIRE(index->GetNumElements() == 4);

    std::vector<float> query_vector = {1.0F, 0.0F};
    auto query = MakeFloatQuery(query_vector, dim);
    RequireRangeContains(index, query, {20, 30}, 2);
}

TEST_CASE("HGraph deduplicate_storage uses representative vector for approximate duplicates",
          "[ut][hgraph][duplicate][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    hgraph_json["duplicate_distance_threshold"].SetFloat(0.0001F);
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        1.005F,
        0.0F,
        3.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {10, 20, 30, 40};
    auto base = MakeFloatDataset(vectors, ids, dim, 4);

    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    REQUIRE(index->GetNumElements() == 4);

    std::vector<float> query_vector = {1.005F, 0.0F};
    auto query = MakeFloatQuery(query_vector, dim);
    RequireRangeContains(index, query, {20, 30}, 2);

    auto representative_distance = index->CalcDistanceById(query_vector.data(), ids[1]);
    auto approximate_duplicate_distance = index->CalcDistanceById(query_vector.data(), ids[2]);
    REQUIRE(representative_distance.has_value());
    REQUIRE(approximate_duplicate_distance.has_value());
    REQUIRE(approximate_duplicate_distance.value() == representative_distance.value());
}

TEST_CASE("HGraph deduplicate_storage keeps physical flatten capacity slot-based",
          "[ut][hgraph][duplicate][serialize][memory]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 16;
    constexpr int64_t count = 5000;
    BlockSizeLimitGuard block_size_limit_guard(256UL * 1024);
    auto common_param = MakeCommonParam(dim);

    std::vector<float> vectors(static_cast<uint64_t>(dim * count), 1.0F);
    std::vector<int64_t> ids(static_cast<uint64_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        ids[static_cast<uint64_t>(i)] = i;
    }
    auto base = MakeFloatDataset(vectors, ids, dim, count);

    auto dedup_index = MakeHGraphIndex(MakeFp32HGraphJson(), common_param);
    auto dedup_build = dedup_index->Build(base);
    REQUIRE(dedup_build.has_value());
    REQUIRE(dedup_build.value().empty());
    auto dedup_hgraph = std::dynamic_pointer_cast<vsag::HGraph>(dedup_index->GetInnerIndex());
    REQUIRE(dedup_hgraph != nullptr);
    fixtures::require_code_storage_counts(dedup_index, count, 1);

    auto old_storage_index = MakeHGraphIndex(MakeFp32HGraphJson(false), common_param);
    auto old_storage_build = old_storage_index->Build(base);
    REQUIRE(old_storage_build.has_value());
    REQUIRE(old_storage_build.value().empty());

    auto dedup_memory = dedup_index->GetMemoryUsageDetail();
    auto old_storage_memory = old_storage_index->GetMemoryUsageDetail();
    REQUIRE(dedup_memory.at("basic_flatten_codes") < old_storage_memory.at("basic_flatten_codes"));
    REQUIRE(dedup_memory.count("code_slot_map") == 1);
    uint64_t dedup_total = 0;
    for (const auto& item : dedup_memory) {
        dedup_total += item.second;
    }
    uint64_t old_storage_total = 0;
    for (const auto& item : old_storage_memory) {
        old_storage_total += item.second;
    }
    REQUIRE(dedup_total < old_storage_total);
}

TEST_CASE("HGraph support_duplicate without deduplicate_storage keeps old storage semantics",
          "[ut][hgraph][duplicate][regression][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson(false);
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> base_ids = {10, 20};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 2);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> duplicate_vector = {1.0F, 0.0F};
    std::vector<int64_t> duplicate_id = {30};
    auto duplicate = MakeFloatDataset(duplicate_vector, duplicate_id, dim, 1);
    REQUIRE(index->Add(duplicate).has_value());
    REQUIRE(index->GetNumElements() == 3);
    RequireRangeContains(index, duplicate, {20, 30}, 2);

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakeHGraphIndex(hgraph_json, common_param);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == 3);
    RequireRangeContains(restored, duplicate, {20, 30}, 2);

    auto dedup_index = MakeHGraphIndex(MakeFp32HGraphJson(), common_param);
    auto wrong_deserialize = dedup_index->Deserialize(binary.value());
    REQUIRE_FALSE(wrong_deserialize.has_value());
    REQUIRE(wrong_deserialize.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("HGraph deduplicate_storage Add unique then duplicate of added point",
          "[ut][hgraph][duplicate][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors = {
        0.0F,
        0.0F,
    };
    std::vector<int64_t> base_ids = {10};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 1);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> unique_vector = {2.0F, 0.0F};
    std::vector<int64_t> unique_id = {20};
    auto unique = MakeFloatDataset(unique_vector, unique_id, dim, 1);
    REQUIRE(index->Add(unique).has_value());

    std::vector<float> duplicate_vector = {2.0F, 0.0F};
    std::vector<int64_t> duplicate_id = {30};
    auto duplicate = MakeFloatDataset(duplicate_vector, duplicate_id, dim, 1);
    REQUIRE(index->Add(duplicate).has_value());
    REQUIRE(index->GetNumElements() == 3);

    auto query = MakeFloatQuery(unique_vector, dim);
    RequireRangeContains(index, query, {20, 30}, 2);
}

TEST_CASE("HGraph deduplicate_storage handles duplicate chains", "[ut][hgraph][duplicate][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors = {
        1.0F,
        0.0F,
    };
    std::vector<int64_t> base_ids = {10};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 1);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> duplicate_vector_1 = {1.0F, 0.0F};
    std::vector<int64_t> duplicate_id_1 = {20};
    auto duplicate_1 = MakeFloatDataset(duplicate_vector_1, duplicate_id_1, dim, 1);
    REQUIRE(index->Add(duplicate_1).has_value());

    std::vector<float> duplicate_vector_2 = {1.0F, 0.0F};
    std::vector<int64_t> duplicate_id_2 = {30};
    auto duplicate_2 = MakeFloatDataset(duplicate_vector_2, duplicate_id_2, dim, 1);
    REQUIRE(index->Add(duplicate_2).has_value());
    REQUIRE(index->GetNumElements() == 3);

    auto query = MakeFloatQuery(base_vectors, dim);
    RequireRangeContains(index, query, {10, 20, 30}, 3, 0.01F, kBruteForceSearchParams);
    for (auto id : {10, 20, 30}) {
        auto distance = index->CalcDistanceById(base_vectors.data(), id);
        REQUIRE(distance.has_value());
        REQUIRE(distance.value() == 0.0F);
    }
}

TEST_CASE("HGraph deduplicate_storage skips duplicate external labels without binding storage",
          "[ut][hgraph][duplicate][label][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> base_ids = {10, 20};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 2);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> add_vectors = {
        3.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> add_ids = {20, 30};
    auto add = MakeFloatDataset(add_vectors, add_ids, dim, 2);
    auto add_result = index->Add(add);
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value() == std::vector<int64_t>{20});
    REQUIRE(index->GetNumElements() == 3);
    REQUIRE_FALSE(index->CheckIdExist(40));

    std::vector<float> query_vector = {1.0F, 0.0F};
    auto query = MakeFloatQuery(query_vector, dim);
    RequireRangeContains(index, query, {20, 30}, 2);
}

TEST_CASE("HGraph deduplicate_storage Build skips duplicate external labels",
          "[ut][hgraph][duplicate][label][build]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        2.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {10, 10, 20};
    auto base = MakeFloatDataset(vectors, ids, dim, 3);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value() == std::vector<int64_t>{10});
    REQUIRE(index->GetNumElements() == 2);
    REQUIRE(index->CheckIdExist(10));
    REQUIRE(index->CheckIdExist(20));
}

TEST_CASE("HGraph deduplicate_storage deserialize keeps map extensible",
          "[ut][hgraph][duplicate][serialize][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> base_ids = {10, 20};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 2);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> first_duplicate_vector = {1.0F, 0.0F};
    std::vector<int64_t> first_duplicate_id = {30};
    auto first_duplicate = MakeFloatDataset(first_duplicate_vector, first_duplicate_id, dim, 1);
    REQUIRE(index->Add(first_duplicate).has_value());

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());

    auto wrong_config = MakeFp32HGraphJson(false);
    auto wrong_index = MakeHGraphIndex(wrong_config, common_param);
    auto wrong_deserialize = wrong_index->Deserialize(binary.value());
    REQUIRE_FALSE(wrong_deserialize.has_value());
    REQUIRE(wrong_deserialize.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto restored = MakeHGraphIndex(hgraph_json, common_param);
    auto deserialize_result = restored->Deserialize(binary.value());
    REQUIRE(deserialize_result.has_value());
    REQUIRE(restored->GetNumElements() == 3);

    std::vector<float> unique_vector = {2.0F, 0.0F};
    std::vector<int64_t> unique_id = {40};
    auto unique = MakeFloatDataset(unique_vector, unique_id, dim, 1);
    REQUIRE(restored->Add(unique).has_value());

    std::vector<float> second_duplicate_vector = {2.0F, 0.0F};
    std::vector<int64_t> second_duplicate_id = {50};
    auto second_duplicate = MakeFloatDataset(second_duplicate_vector, second_duplicate_id, dim, 1);
    REQUIRE(restored->Add(second_duplicate).has_value());
    REQUIRE(restored->GetNumElements() == 5);

    std::vector<float> base_duplicate_query_vector = {1.0F, 0.0F};
    auto base_duplicate_query = MakeFloatQuery(base_duplicate_query_vector, dim);
    RequireRangeContains(restored, base_duplicate_query, {20, 30}, 2);

    std::vector<float> added_duplicate_query_vector = {2.0F, 0.0F};
    auto added_duplicate_query = MakeFloatQuery(added_duplicate_query_vector, dim);
    RequireRangeContains(restored, added_duplicate_query, {40, 50}, 2);
}

TEST_CASE("HGraph BinarySet detects a deletion between sizing and writing",
          "[ut][hgraph][serialize][remove]") {
    class MutatingHGraph : public vsag::HGraph {
    public:
        using vsag::HGraph::HGraph;

        uint64_t
        CalSerializeSize() const override {
            const auto size = HGraph::CalSerializeSize();
            after_sizing();
            return size;
        }

        std::function<void()> after_sizing;
    };

    BlockSizeLimitGuard default_block_size(512 * 1024);
    auto params = MakeFp32HGraphJson(false);
    params["use_mci"].SetBool(false);
    const auto common = MakeCommonParam(2);
    auto inner = std::make_shared<MutatingHGraph>(
        vsag::HGraph::CheckAndMappingExternalParam(params, common), common);
    vsag::IndexImpl<vsag::HGraph> index(inner, common);
    std::vector<float> vectors{0, 0, 1, 0, 2, 0};
    std::vector<int64_t> ids{0, 1, 2};
    REQUIRE(index.Build(MakeFloatDataset(vectors, ids, 2, ids.size())).has_value());
    const bool already_marked = GENERATE(false, true);
    CAPTURE(already_marked);
    if (already_marked) {
        REQUIRE(index.Remove({1}).value() == 1);
    }
    uint32_t removed = 0;
    inner->after_sizing = [&] { removed = index.Remove({0}).value(); };
    auto result = index.Serialize();
    REQUIRE(removed == 1);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::WRONG_STATUS);
    inner->after_sizing = [] {};
    REQUIRE(index.Serialize().has_value());
}

TEST_CASE("HGraph duplicate snapshots exclude spare label slots",
          "[ut][hgraph][serialize][remove][duplicate]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    const bool streaming = GENERATE(false, true);
    const bool marked = GENERATE(false, true);
    CAPTURE(streaming, marked);
    auto params = MakeFp32HGraphJson(false);
    params["use_mci"].SetBool(false);
    auto common = MakeCommonParam(2);
    auto index = MakeHGraphIndex(params, common);
    std::vector<float> vectors{0, 0, 1, 0, 2, 0};
    std::vector<int64_t> ids{0, 1, 2};
    REQUIRE(index->Build(MakeFloatDataset(vectors, ids, 2, ids.size())).has_value());
    if (marked) {
        REQUIRE(index->Remove({0}).value() == 1);
    }
    auto restored = MakeHGraphIndex(params, common);
    if (streaming) {
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        REQUIRE(restored->DeserializeStreaming(stream).has_value());
    } else {
        auto binary = index->Serialize();
        REQUIRE(binary.has_value());
        REQUIRE(restored->Deserialize(binary.value()).has_value());
    }
    REQUIRE(restored->CheckIdExist(0) != marked);
    REQUIRE(restored->Remove({0}).value() == (marked ? 0 : 1));
    REQUIRE(restored->GetNumberRemoved() == 1);
    auto binary = restored->Serialize();
    REQUIRE(binary.has_value());
    auto reloaded = MakeHGraphIndex(params, common);
    REQUIRE(reloaded->Deserialize(binary.value()).has_value());
    REQUIRE_FALSE(reloaded->CheckIdExist(0));
    REQUIRE(reloaded->CheckIdExist(1));
}

TEST_CASE("HGraph split RaBitQ preserves mixed removals across reload",
          "[ut][hgraph][rabitq_split][serialize][remove]") {
    BlockSizeLimitGuard default_block_size(512ULL * 1024);
    constexpr int64_t dim = 128;
    auto common = MakeCommonParam(dim);
    auto params = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "use_reorder": true,
        "reorder_source": "base",
        "graph_type": "nsw",
        "graph_storage_type": "flat",
        "max_degree": 8,
        "ef_construction": 32,
        "build_thread_count": 1,
        "use_mci": false,
        "use_reverse_edges": true,
        "support_force_remove": true
    })");
    // Two rows isolate tail compaction from RaBitQ pairwise neighbor pruning.
    std::vector<int64_t> ids{0, 1};
    std::vector<float> vectors(2 * dim, 0.0F);
    vectors[0] = 1.0F;
    vectors[dim + 1] = 1.0F;
    auto index = MakeHGraphIndex(params, common);
    REQUIRE(index->Build(MakeFloatDataset(vectors, ids, dim, 2)).value().empty());
    REQUIRE(index->Remove({ids.front()}, vsag::RemoveMode::MARK_REMOVE).value() == 1);
    REQUIRE(index->Remove({ids.back()}, vsag::RemoveMode::FORCE_REMOVE).value() == 1);
    auto restored = MakeHGraphIndex(params, common);
    SECTION("BinarySet") {
        auto binary = index->Serialize();
        REQUIRE(binary.has_value());
        REQUIRE(restored->Deserialize(binary.value()).has_value());
    }
    SECTION("streaming") {
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        REQUIRE(restored->DeserializeStreaming(stream).has_value());
    }
    REQUIRE(restored->GetNumElements() == 0);
    REQUIRE(restored->GetNumberRemoved() == 1);
    REQUIRE_FALSE(restored->CheckIdExist(ids.front()));
    REQUIRE_FALSE(restored->CheckIdExist(ids.back()));
}

TEST_CASE("HGraph preserves marked deletions without MCI", "[ut][hgraph][serialize][remove]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 4;
    constexpr int64_t count = 256;
    auto common_param = MakeCommonParam(dim);
    auto params = MakeFp32HGraphJson(false);
    params["support_duplicate"].SetBool(false);
    params["use_mci"].SetBool(false);
    params["graph_type"].SetString("nsw");
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
        vectors[i * dim] = static_cast<float>(i);
    }
    auto index = MakeHGraphIndex(params, common_param);
    REQUIRE(index->Build(MakeFloatDataset(vectors, ids, dim, count)).has_value());
    REQUIRE(index->Remove({0, 1, 2, 3, 4, 5, 6, 7}).value() == 8);
    auto restored = MakeHGraphIndex(params, common_param);
    SECTION("BinarySet") {
        auto binary = index->Serialize();
        REQUIRE(binary.has_value());
        REQUIRE(restored->Deserialize(binary.value()).has_value());
    }
    SECTION("stream") {
        std::stringstream stream;
        REQUIRE(index->Serialize(stream).has_value());
        REQUIRE(restored->Deserialize(stream).has_value());
    }
    SECTION("streaming") {
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        REQUIRE(restored->DeserializeStreaming(stream).has_value());
    }
    SECTION("streaming preserves fully marked graphs") {
        REQUIRE(index->Remove(ids).value() == count - 8);
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        std::istringstream header(stream.str());
        auto metadata = vsag::Index::GetStreamingMetadata(header);
        REQUIRE(metadata.has_value());
        const auto& blocks = metadata->blocks;
        REQUIRE(blocks.size() >= 2);
        REQUIRE(blocks[0].name == "label_table");
        REQUIRE(blocks[0].version == 1);
        REQUIRE(blocks[1].name == "hgraph_deleted_ids");
        REQUIRE(blocks[1].critical);
        REQUIRE(restored->DeserializeStreaming(stream).has_value());
        REQUIRE(restored->GetNumElements() == 0);
        REQUIRE(restored->GetNumberRemoved() == count);
        REQUIRE_FALSE(restored->CheckIdExist(0));
        return;
    }
    SECTION("marked snapshots require a supported deletion block") {
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        constexpr auto tag = vsag::StreamSerializationTag::HGRAPH_DELETED_IDS;
        std::istringstream missing(vsag::test::EraseStreamingBlock(stream.str(), tag));
        auto result = restored->DeserializeStreaming(missing);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
        std::istringstream newer(vsag::test::SetStreamingBlockVersion(stream.str(), tag, 99));
        result = MakeHGraphIndex(params, common_param)->DeserializeStreaming(newer);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        return;
    }
    SECTION("v0.14 cannot persist deletion marks") {
        common_param.use_old_serial_format_ = true;
        auto legacy = MakeHGraphIndex(params, common_param);
        REQUIRE(legacy->Build(MakeFloatDataset(vectors, ids, dim, count)).has_value());
        REQUIRE(legacy->Remove({0}).value() == 1);
        auto result = legacy->Serialize();
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        return;
    }
    SECTION("reject out-of-range deleted IDs") {
        std::stringstream stream;
        REQUIRE(index->Serialize(stream).has_value());
        vsag::IOStreamReader reader(stream);
        auto footer = vsag::Footer::Parse(reader);
        REQUIRE(footer != nullptr);
        const vsag::InnerIdType invalid_id = count;
        stream.seekp(-static_cast<std::streamoff>(footer->Length() + sizeof(invalid_id)),
                     std::ios::end);
        stream.write(reinterpret_cast<const char*>(&invalid_id), sizeof(invalid_id));
        auto result = restored->Deserialize(stream);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
        return;
    }

    REQUIRE(restored->GetNumElements() == count - 8);
    REQUIRE(restored->GetNumberRemoved() == 8);
    for (int64_t i = 0; i < 8; ++i) {
        REQUIRE_FALSE(restored->CheckIdExist(i));
    }
    REQUIRE(restored->CheckIdExist(8));
    auto query = MakeFloatQuery(vectors, dim);
    const std::string search = R"({"hgraph":{"ef_search":256}})";
    auto result = restored->KnnSearch(query, 4, search);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 4);
    REQUIRE(result.value()->GetIds()[0] == 8);

    auto invalid = vsag::Bitset::Make();
    invalid->Set(8);
    auto filtered = restored->KnnSearch(query, 4, search, invalid);
    REQUIRE(filtered.has_value());
    REQUIRE(filtered.value()->GetDim() == 4);
    REQUIRE(filtered.value()->GetIds()[0] == 9);
}

TEST_CASE("HGraph deduplicate_storage rejects v0.14 serialization",
          "[ut][hgraph][duplicate][serialize]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    common_param.use_old_serial_format_ = true;
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {10, 20};
    auto base = MakeFloatDataset(vectors, ids, dim, 2);
    REQUIRE(index->Build(base).has_value());

    auto binary = index->Serialize();
    REQUIRE_FALSE(binary.has_value());
    REQUIRE(binary.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(binary.error().message.find("v0.14") != std::string::npos);
}

TEST_CASE("HGraph deduplicate_storage supports precise reorder code path",
          "[ut][hgraph][duplicate][reorder][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 4;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32ReorderHGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
        0.0F,
    };
    std::vector<int64_t> base_ids = {10, 20};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 2);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> duplicate_vector = {1.0F, 0.0F, 0.0F, 0.0F};
    std::vector<int64_t> duplicate_id = {30};
    auto duplicate = MakeFloatDataset(duplicate_vector, duplicate_id, dim, 1);
    REQUIRE(index->Add(duplicate).has_value());

    auto query = MakeFloatQuery(duplicate_vector, dim);
    RequireRangeContains(index, query, {20, 30}, 2, 0.01F, kBruteForceSearchParams);

    auto knn = index->KnnSearch(
        query, 2, R"({"hgraph": {"ef_search": 16, "brute_force_threshold": 1.0}})");
    REQUIRE(knn.has_value());
    REQUIRE(knn.value()->GetDim() == 2);
    REQUIRE(ResultContainsId(knn.value(), 20));
    REQUIRE(ResultContainsId(knn.value(), 30));
}

TEST_CASE("HGraph deduplicate_storage supports RabitQ raw-vector graph read path",
          "[ut][hgraph][duplicate][raw_vector][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 960;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeRabitQRawVectorHGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors(dim * 3);
    for (int64_t d = 0; d < dim; ++d) {
        base_vectors[d] = static_cast<float>(d % 17) * 0.01F;
        base_vectors[dim + d] = 1.0F + static_cast<float>(d % 13) * 0.01F;
        base_vectors[2 * dim + d] = 2.0F + static_cast<float>(d % 11) * 0.01F;
    }
    std::vector<int64_t> base_ids = {10, 20, 30};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 3);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> duplicate_vector(base_vectors.begin() + dim, base_vectors.begin() + dim * 2);
    std::vector<int64_t> duplicate_id = {40};
    auto duplicate = MakeFloatDataset(duplicate_vector, duplicate_id, dim, 1);
    auto duplicate_add_result = index->Add(duplicate);
    REQUIRE(duplicate_add_result.has_value());
    REQUIRE(duplicate_add_result.value().empty());

    std::vector<float> unique_vector(dim);
    for (int64_t d = 0; d < dim; ++d) {
        unique_vector[d] = 10.0F + static_cast<float>(d % 19) * 0.02F;
    }
    std::vector<int64_t> unique_id = {50};
    auto unique = MakeFloatDataset(unique_vector, unique_id, dim, 1);
    auto unique_add_result = index->Add(unique);
    REQUIRE(unique_add_result.has_value());
    REQUIRE(unique_add_result.value().empty());
    REQUIRE(index->CheckIdExist(unique_id[0]));
    auto unique_distance = index->CalcDistanceById(unique_vector.data(), unique_id[0]);
    REQUIRE(unique_distance.has_value());
    REQUIRE(unique_distance.value() == 0.0F);

    auto duplicate_query = MakeFloatQuery(duplicate_vector, dim);
    RequireRangeContains(index, duplicate_query, {20, 40}, 2, 0.01F, kBruteForceSearchParams);

    auto unique_query = MakeFloatQuery(unique_vector, dim);
    RequireRangeContains(index, unique_query, {50}, 1, 0.01F, kBruteForceSearchParams);
}

TEST_CASE("HGraph deduplicate_storage Tune keeps physical slots isolated",
          "[ut][hgraph][duplicate][tune]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 960;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeRabitQRawVectorHGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> base_vectors(dim * 2);
    for (int64_t d = 0; d < dim; ++d) {
        base_vectors[d] = static_cast<float>(d % 17) * 0.01F;
        base_vectors[dim + d] = 1.0F + static_cast<float>(d % 13) * 0.01F;
    }
    std::vector<int64_t> base_ids = {10, 20};
    auto base = MakeFloatDataset(base_vectors, base_ids, dim, 2);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> duplicate_vector(base_vectors.begin() + dim, base_vectors.end());
    std::vector<int64_t> duplicate_id = {30};
    auto duplicate = MakeFloatDataset(duplicate_vector, duplicate_id, dim, 1);
    REQUIRE(index->Add(duplicate).has_value());

    auto tune_result = index->Tune(R"({
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 8,
            "ef_construction": 32,
            "support_duplicate": true,
            "deduplicate_storage": true,
            "store_raw_vector": true
        }
    })");
    REQUIRE(tune_result.has_value());
    REQUIRE(tune_result.value());

    std::vector<float> unique_vector(dim);
    for (int64_t d = 0; d < dim; ++d) {
        unique_vector[d] = 10.0F + static_cast<float>(d % 19) * 0.02F;
    }
    std::vector<int64_t> unique_id = {40};
    auto unique = MakeFloatDataset(unique_vector, unique_id, dim, 1);
    REQUIRE(index->Add(unique).has_value());

    auto duplicate_base_distance =
        index->CalcDistanceById(duplicate_vector.data(), duplicate_id[0], false);
    REQUIRE(duplicate_base_distance.has_value());
    REQUIRE(duplicate_base_distance.value() == 0.0F);
}

TEST_CASE("HGraph deduplicate_storage rejects Merge", "[ut][hgraph][duplicate][merge]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();

    auto target = MakeHGraphIndex(hgraph_json, common_param);
    REQUIRE_FALSE(target->CheckFeature(vsag::IndexFeature::SUPPORT_MERGE_INDEX));
    std::vector<float> target_vectors = {0.0F, 0.0F};
    std::vector<int64_t> target_ids = {10};
    auto target_data = MakeFloatDataset(target_vectors, target_ids, dim, 1);
    REQUIRE(target->Build(target_data).has_value());

    auto source = MakeHGraphIndex(hgraph_json, common_param);
    std::vector<float> source_vectors = {4.0F, 0.0F};
    std::vector<int64_t> source_ids = {20};
    auto source_data = MakeFloatDataset(source_vectors, source_ids, dim, 1);
    REQUIRE(source->Build(source_data).has_value());

    vsag::IdMapFunction id_map = [](int64_t id) -> std::tuple<bool, int64_t> {
        return std::make_tuple(true, id);
    };
    auto merge_result = target->Merge({vsag::MergeUnit{source, id_map}});
    REQUIRE_FALSE(merge_result.has_value());
    REQUIRE(merge_result.error().message.find("deduplicate_storage") != std::string::npos);
    REQUIRE(target->GetNumElements() == 1);
}

TEST_CASE("HGraph deduplicate_storage ExportModel keeps an empty reusable model",
          "[ut][hgraph][duplicate][export_model]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {10, 20};
    auto base = MakeFloatDataset(vectors, ids, dim, 2);
    REQUIRE(index->Build(base).has_value());

    auto model_result = index->ExportModel();
    REQUIRE(model_result.has_value());
    auto model = model_result.value();
    REQUIRE(model->GetNumElements() == 0);

    std::vector<float> model_vectors = {
        3.0F,
        0.0F,
        3.0F,
        0.0F,
    };
    std::vector<int64_t> model_ids = {30, 40};
    auto model_data = MakeFloatDataset(model_vectors, model_ids, dim, 2);
    REQUIRE(model->Build(model_data).has_value());

    std::vector<float> query_vector = {3.0F, 0.0F};
    auto query = MakeFloatQuery(query_vector, dim);
    auto search_result = model->RangeSearch(query, 0.01F, kBruteForceSearchParams);
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() == 2);
    REQUIRE(ResultContainsId(search_result.value(), 30));
    REQUIRE(ResultContainsId(search_result.value(), 40));
}

TEST_CASE("HGraph deduplicate_storage rejects UpdateVector for a shared duplicate group",
          "[ut][hgraph][duplicate][update]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> vectors = {
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        1.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {10, 20, 30};
    auto base = MakeFloatDataset(vectors, ids, dim, 3);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> updated_vector = {3.0F, 0.0F};
    std::vector<int64_t> update_id = {30};
    auto update_data = MakeFloatDataset(updated_vector, update_id, dim, 1);
    auto update_result = index->UpdateVector(update_id[0], update_data, true);
    REQUIRE_FALSE(update_result.has_value());
    REQUIRE(update_result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);

    std::vector<float> original_duplicate_vector = {1.0F, 0.0F};
    auto representative_distance =
        index->CalcDistanceById(original_duplicate_vector.data(), 20, false);
    REQUIRE(representative_distance.has_value());
    REQUIRE(representative_distance.value() == 0.0F);

    auto duplicate_distance = index->CalcDistanceById(original_duplicate_vector.data(), 30, false);
    REQUIRE(duplicate_distance.has_value());
    REQUIRE(duplicate_distance.value() == 0.0F);

    std::vector<float> unique_update_vector = {4.0F, 0.0F};
    std::vector<int64_t> unique_update_id = {10};
    auto unique_update_data = MakeFloatDataset(unique_update_vector, unique_update_id, dim, 1);
    auto unique_update_result = index->UpdateVector(unique_update_id[0], unique_update_data, true);
    REQUIRE(unique_update_result.has_value());
    REQUIRE(unique_update_result.value());
    auto unique_distance =
        index->CalcDistanceById(unique_update_vector.data(), unique_update_id[0], false);
    REQUIRE(unique_distance.has_value());
    REQUIRE(unique_distance.value() == 0.0F);
}

TEST_CASE("HGraph deduplicate_storage batch Add supports internal parallel add",
          "[ut][hgraph][duplicate][parallel][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 4;
    constexpr uint64_t build_threads = 4;
    auto common_param = MakeCommonParam(dim, build_threads);
    auto hgraph_json = MakeFp32HGraphJson(true, static_cast<int64_t>(build_threads));
    hgraph_json["graph_type"].SetString(GENERATE("nsw", "pipnn"));
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> seed_vectors = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        100.0F,
        0.0F,
        0.0F,
        0.0F,
        200.0F,
        0.0F,
        0.0F,
        0.0F,
        300.0F,
        0.0F,
        0.0F,
        0.0F,
    };
    std::vector<int64_t> seed_ids = {10, 20, 30, 40};
    auto seed = MakeFloatDataset(seed_vectors, seed_ids, dim, 4);
    REQUIRE(index->Build(seed).has_value());

    constexpr int64_t add_count = 8;
    std::vector<float> add_vectors(dim * add_count);
    std::vector<int64_t> add_ids(add_count);
    for (int64_t i = 0; i < add_count; ++i) {
        add_ids[i] = 100 + i;
        if (i < 4) {
            std::copy(seed_vectors.begin() + dim,
                      seed_vectors.begin() + dim * 2,
                      add_vectors.begin() + i * dim);
            continue;
        }
        for (int64_t d = 0; d < dim; ++d) {
            add_vectors[i * dim + d] = static_cast<float>(1000 + i * 100 + d);
        }
    }

    auto batch = MakeFloatDataset(add_vectors, add_ids, dim, add_count);
    auto add_result = index->Add(batch);
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value().empty());
    REQUIRE(index->GetNumElements() == 12);
    for (auto id : add_ids) {
        REQUIRE(index->CheckIdExist(id));
    }

    std::vector<float> duplicate_query_vector(seed_vectors.begin() + dim,
                                              seed_vectors.begin() + dim * 2);
    auto duplicate_query = MakeFloatQuery(duplicate_query_vector, dim);
    RequireRangeContains(index, duplicate_query, {20, 100, 101, 102, 103}, 5);

    std::vector<float> unique_query_vector(add_vectors.begin() + dim * 4,
                                           add_vectors.begin() + dim * 5);
    auto unique_query = MakeFloatQuery(unique_query_vector, dim);
    RequireRangeContains(index, unique_query, {104}, 1);
}

TEST_CASE("HGraph deduplicate_storage physical growth stays searchable during concurrent Add",
          "[ut][hgraph][duplicate][parallel][resize][review_round3]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 128;
    constexpr int64_t base_count = 500;
    constexpr uint64_t search_threads = 8;
    constexpr uint64_t resize_threads = 32;
    BlockSizeLimitGuard block_size_limit_guard(256UL * 1024);

    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> vectors(dim * base_count, 0.0F);
    std::vector<int64_t> ids(base_count);
    for (int64_t i = 0; i < base_count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        ids[i] = i;
    }
    auto base = MakeFloatDataset(vectors, ids, dim, base_count);
    REQUIRE(index->Build(base).has_value());

    // The public storage breakdown bounds the current physical reservation. Grow through
    // actual Add calls, while readers run, without exposing implementation-only resize hooks.
    constexpr uint64_t bytes_per_code = dim * sizeof(float);
    const auto memory_before = index->GetMemoryUsageDetail().at("basic_flatten_codes");
    const auto required_capacity =
        static_cast<vsag::InnerIdType>(memory_before / bytes_per_code + 1024);

    std::vector<float> query_vector(dim, 0.0F);
    auto query = MakeFloatQuery(query_vector, dim);
    std::atomic<bool> keep_searching{true};
    std::atomic<uint64_t> searchers_started{0};
    std::vector<std::future<bool>> searchers;
    searchers.reserve(search_threads);
    for (uint64_t i = 0; i < search_threads; ++i) {
        searchers.emplace_back(std::async(std::launch::async, [&]() {
            searchers_started.fetch_add(1, std::memory_order_release);
            while (keep_searching.load(std::memory_order_acquire)) {
                auto result = index->KnnSearch(query, 10, R"({"hgraph": {"ef_search": 128}})");
                if (not result.has_value()) {
                    return false;
                }
                // Leave room for Add's global writer lock between overlapping searches.
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return true;
        }));
    }
    while (searchers_started.load(std::memory_order_acquire) < search_threads) {
        std::this_thread::yield();
    }

    std::atomic<uint64_t> resizers_ready{0};
    std::atomic<bool> start_resizing{false};
    const uint64_t rows_per_batch =
        (required_capacity - base_count + resize_threads - 1) / resize_threads;
    std::vector<std::future<bool>> resizers;
    resizers.reserve(resize_threads);
    for (uint64_t i = 0; i < resize_threads; ++i) {
        resizers.emplace_back(std::async(std::launch::async, [&, i]() {
            resizers_ready.fetch_add(1, std::memory_order_release);
            while (not start_resizing.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            std::vector<float> added(rows_per_batch * dim, 0.0F);
            std::vector<int64_t> added_ids(rows_per_batch);
            for (uint64_t row = 0; row < rows_per_batch; ++row) {
                const auto offset = i * rows_per_batch + row;
                added[row * dim] = static_cast<float>(base_count + offset);
                added_ids[row] = static_cast<int64_t>(10000 + offset);
            }
            const auto result = index->Add(
                MakeFloatDataset(added, added_ids, dim, static_cast<int64_t>(rows_per_batch)));
            return result.has_value() and result.value().empty();
        }));
    }
    while (resizers_ready.load(std::memory_order_acquire) < resize_threads) {
        std::this_thread::yield();
    }
    start_resizing.store(true, std::memory_order_release);

    bool all_resizers_finished = true;
    for (auto& resizer : resizers) {
        if (resizer.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
            all_resizers_finished = false;
            break;
        }
    }
    keep_searching.store(false, std::memory_order_release);
    for (auto& searcher : searchers) {
        REQUIRE(searcher.get());
    }
    for (auto& resizer : resizers) {
        REQUIRE(resizer.get());
    }
    REQUIRE(all_resizers_finished);
    REQUIRE(index->GetNumElements() == base_count + resize_threads * rows_per_batch);
    REQUIRE(index->GetMemoryUsageDetail().at("basic_flatten_codes") >=
            static_cast<uint64_t>(required_capacity) * bytes_per_code);
}

TEST_CASE("HGraph deduplicate_storage concurrent Add keeps visible duplicates searchable",
          "[ut][hgraph][duplicate][concurrent][add]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    hgraph_json["graph_type"].SetString(GENERATE("nsw", "pipnn"));
    auto index = MakeHGraphIndex(hgraph_json, common_param);

    std::vector<float> seed_vectors = {
        0.0F,
        0.0F,
        100.0F,
        0.0F,
    };
    std::vector<int64_t> seed_ids = {10, 20};
    auto seed = MakeFloatDataset(seed_vectors, seed_ids, dim, 2);
    REQUIRE(index->Build(seed).has_value());

    constexpr int64_t add_count = 10;
    std::vector<std::future<bool>> futures;
    futures.reserve(add_count);
    for (int64_t i = 0; i < add_count; ++i) {
        futures.emplace_back(std::async(std::launch::async, [index, i, dim]() {
            std::vector<float> vector(dim);
            if (i % 2 == 0) {
                vector[0] = 0.0F;
                vector[1] = 0.0F;
            } else {
                vector[0] = static_cast<float>(1000 + i * 100);
                vector[1] = 0.0F;
            }
            std::vector<int64_t> id = {1000 + i};
            auto dataset = MakeFloatDataset(vector, id, dim, 1);
            return index->Add(dataset).has_value();
        }));
    }
    for (auto& future : futures) {
        REQUIRE(future.get());
    }

    REQUIRE(index->GetNumElements() == 12);
    for (int64_t i = 0; i < add_count; ++i) {
        REQUIRE(index->CheckIdExist(1000 + i));
    }

    std::vector<float> duplicate_query_vector = {0.0F, 0.0F};
    auto duplicate_query = MakeFloatQuery(duplicate_query_vector, dim);
    RequireRangeContains(index,
                         duplicate_query,
                         {10, 1000, 1002, 1004, 1006, 1008},
                         6,
                         0.01F,
                         kBruteForceSearchParams);

    std::vector<float> unique_query_vector = {1100.0F, 0.0F};
    auto unique_query = MakeFloatQuery(unique_query_vector, dim);
    RequireRangeContains(index, unique_query, {1001}, 1, 0.01F, kBruteForceSearchParams);
}

TEST_CASE("HGraph deduplicate_storage rejects cache accelerated Build",
          "[ut][hgraph][duplicate][cache]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 4;
    constexpr int64_t count = 4;
    auto common_param = MakeCommonParam(dim);

    std::vector<float> vectors(dim * count);
    for (int64_t i = 0; i < count; ++i) {
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>(i * 10 + d);
        }
    }
    std::vector<int64_t> ids = {10, 20, 30, 40};
    std::vector<std::string> source_ids = {"sid_10", "sid_20", "sid_30", "sid_40"};
    auto base = MakeFloatDatasetWithSourceIds(vectors, ids, source_ids, dim, count);

    auto cache_source_json = MakeFp32HGraphJson(false);
    auto cache_source = MakeHGraphIndex(cache_source_json, common_param);
    REQUIRE(cache_source->Build(base).has_value());

    std::stringstream cache_stream;
    auto export_result = cache_source->ExportCache(cache_stream);
    REQUIRE(export_result.has_value());
    cache_stream.seekg(0);

    auto warmed = MakeHGraphIndex(MakeFp32HGraphJson(), common_param);
    auto import_result = warmed->ImportCache(cache_stream);
    REQUIRE(import_result.has_value());

    auto build_result = warmed->Build(base);
    REQUIRE_FALSE(build_result.has_value());
    REQUIRE(build_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(build_result.error().message.find("deduplicate_storage") != std::string::npos);
}

TEST_CASE("HGraph deduplicate_storage rejects unsupported graph type",
          "[ut][hgraph][duplicate][config]") {
    BlockSizeLimitGuard default_block_size(512 * 1024);
    constexpr int64_t dim = 2;
    auto common_param = MakeCommonParam(dim);
    auto hgraph_json = MakeFp32HGraphJson();
    hgraph_json["graph_type"].SetString("odescent");

    REQUIRE_THROWS(MakeHGraphIndex(hgraph_json, common_param));
}

TEST_CASE("HGraph direct scan sees a completed Add beyond a pending row",
          "[ut][hgraph][add][concurrent][scan_add_publication_regression]") {
    BlockSizeLimitGuard blocks(512ULL * 1024);
    auto common = MakeCommonParam(2);
    auto pool = std::make_shared<PausedAddPool>();
    common.thread_pool_ = std::make_shared<vsag::SafeThreadPool>(pool);
    auto params = MakeFp32HGraphJson(false, 4);
    params["support_duplicate"].SetBool(false);
    auto index = MakeHGraphIndex(params, common);
    std::vector<float> seed{0, 0};
    std::vector<int64_t> ids{10};
    REQUIRE(index->Build(MakeFloatDataset(seed, ids, 2, 1)).has_value());
    auto query = MakeFloatQuery(seed, 2);
    pool->Arm();
    auto reached = pool->Reached();
    auto add = [&](int64_t label) {
        std::vector<float> row{static_cast<float>(label), 0};
        std::vector<int64_t> labels{label};
        return index->Add(MakeFloatDataset(row, labels, 2, 1));
    };
    auto first = std::async(std::launch::async, add, 20);
    const auto paused = reached.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    auto second = std::async(std::launch::async, add, 30);
    const auto completed = second.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    auto during = index->KnnSearch(query, 3, kBruteForceSearchParams);
    pool->Release();
    REQUIRE(first.get().has_value());
    REQUIRE(second.get().has_value());
    REQUIRE(paused);
    REQUIRE(completed);
    REQUIRE(during.has_value());
    REQUIRE(during.value()->GetDim() == 2);
    REQUIRE(ResultContainsId(during.value(), 10));
    REQUIRE(ResultContainsId(during.value(), 30));
    RequireRangeContains(index, query, {10, 20, 30}, 3, 1000.0F, kBruteForceSearchParams);
}

TEST_CASE("HGraph reserved dedup batches stay invisible and first Adds do not overlap",
          "[ut][hgraph][duplicate][concurrent][review_storage]") {
    BlockSizeLimitGuard blocks(512ULL * 1024);
    const bool initially_empty = GENERATE(false, true);
    auto common = MakeCommonParam(2);
    auto pool = std::make_shared<PausedAddPool>();
    common.thread_pool_ = std::make_shared<vsag::SafeThreadPool>(pool);
    auto index = MakeHGraphIndex(MakeFp32HGraphJson(true, 4), common);
    std::vector<float> seed_vectors{0, 0};
    std::vector<int64_t> seed_ids{10};
    if (not initially_empty) {
        REQUIRE(index->Build(MakeFloatDataset(seed_vectors, seed_ids, 2, 1)).has_value());
    }
    pool->Arm();
    auto reached = pool->Reached();
    std::vector<float> first_vectors{2, 0};
    std::vector<int64_t> first_ids{20};
    auto first = std::async(std::launch::async, [&]() {
        return index->Add(MakeFloatDataset(first_vectors, first_ids, 2, 1));
    });
    const auto paused = reached.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    auto query = MakeFloatQuery(seed_vectors, 2);
    auto knn = index->KnnSearch(query, 10, kBruteForceSearchParams);
    auto range = index->RangeSearch(query, 100.0F, kBruteForceSearchParams);
    std::vector<float> second_vectors{4, 0};
    std::vector<int64_t> second_ids{30};
    auto second = std::async(std::launch::async, [&]() {
        return index->Add(MakeFloatDataset(second_vectors, second_ids, 2, 1));
    });
    const auto blocked =
        second.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
    pool->Release();
    auto first_result = first.get();
    auto second_result = second.get();
    REQUIRE(paused);
    if (initially_empty) {
        CHECK(blocked);
    }
    REQUIRE(knn.has_value());
    REQUIRE(range.has_value());
    REQUIRE(knn.value()->GetDim() == (initially_empty ? 0 : 1));
    REQUIRE(range.value()->GetDim() == (initially_empty ? 0 : 1));
    REQUIRE(first_result.has_value());
    REQUIRE(second_result.has_value());
    REQUIRE(index->GetNumElements() == (initially_empty ? 2 : 3));
    RequireRangeContains(
        index, query, {20, 30}, initially_empty ? 2 : 3, 100.0F, kBruteForceSearchParams);
}

TEST_CASE("HGraph dedup update cannot overwrite a newly published duplicate",
          "[ut][hgraph][duplicate][concurrent][review_storage]") {
    BlockSizeLimitGuard blocks(512ULL * 1024);
    auto common = MakeCommonParam(2);
    auto allocator = std::make_shared<PausedUpdateAllocator>();
    common.allocator_ = allocator;
    auto index = MakeHGraphIndex(MakeFp32HGraphJson(), common);
    std::vector<float> seed{0, 0};
    std::vector<int64_t> seed_ids{10};
    REQUIRE(index->Build(MakeFloatDataset(seed, seed_ids, 2, 1)).has_value());
    std::vector<float> changed{7, 7};
    auto reached = allocator->Reached();
    auto update = std::async(std::launch::async, [&]() {
        allocator->Arm();
        return index->UpdateVector(10, MakeFloatDataset(changed, seed_ids, 2, 1), true);
    });
    const auto paused = reached.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    std::vector<int64_t> added_ids{20};
    auto add = std::async(std::launch::async,
                          [&]() { return index->Add(MakeFloatDataset(seed, added_ids, 2, 1)); });
    const auto blocked =
        add.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
    allocator->Release();
    auto updated = update.get();
    auto added = add.get();
    REQUIRE(paused);
    CHECK(blocked);
    REQUIRE(updated.has_value());
    REQUIRE(added.has_value());
    auto distance = index->CalcDistanceById(seed.data(), 20, false);
    REQUIRE(distance.has_value());
    REQUIRE(distance.value() == 0.0F);

    // Exercise validation without holding the label lock while crossing the resize gate.
    constexpr uint64_t bytes_per_code = 2 * sizeof(float);
    const uint64_t grow_count =
        index->GetMemoryUsageDetail().at("basic_flatten_codes") / bytes_per_code + 32;
    std::vector<float> growth_vectors(grow_count * 2, 0.0F);
    std::vector<int64_t> growth_ids(grow_count);
    for (uint64_t i = 0; i < grow_count; ++i) {
        growth_vectors[i * 2] = static_cast<float>(100 + i);
        growth_ids[i] = static_cast<int64_t>(10000 + i);
    }
    auto resize = std::async(std::launch::async, [&]() {
        return index->Add(
            MakeFloatDataset(growth_vectors, growth_ids, 2, static_cast<int64_t>(grow_count)));
    });
    REQUIRE(index->UpdateVector(10, MakeFloatDataset(changed, seed_ids, 2, 1), false).has_value());
    const auto growth_result = resize.get();
    REQUIRE(growth_result.has_value());
    REQUIRE(growth_result.value().empty());
    REQUIRE(index->GetMemoryUsageDetail().at("basic_flatten_codes") >= grow_count * bytes_per_code);
}

TEST_CASE("HGraph first PiPNN Add hides its graph until all storage is published",
          "[ut][hgraph][pipnn][duplicate][concurrent][review_round3]") {
    BlockSizeLimitGuard blocks(512ULL * 1024);
    constexpr int64_t dim = 2;
    constexpr int64_t count = 64;
    auto common = MakeCommonParam(dim);
    auto pool = std::make_shared<PausedAddPool>();
    common.thread_pool_ = std::make_shared<vsag::SafeThreadPool>(pool);
    auto parameter = MakeFp32HGraphJson(true, 4);
    parameter["graph_type"].SetString("pipnn");
    auto index = MakeHGraphIndex(parameter, common);
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        ids[i] = 100 + i;
    }
    auto reached = pool->Reached();
    pool->Arm();
    auto add = std::async(std::launch::async,
                          [&]() { return index->Add(MakeFloatDataset(vectors, ids, dim, count)); });
    const auto paused = reached.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    const auto reserved = index->GetNumElements();
    std::vector<float> query_vector{0, 0};
    auto query = MakeFloatQuery(query_vector, dim);
    const std::string params =
        R"({"hgraph":{"ef_search":128,"skip_ratio":0,"brute_force_threshold":0.0}})";
    auto knn = index->KnnSearch(query, 10, params);
    auto range = index->RangeSearch(query, 0.01F, params);
    pool->Release();
    auto added = add.get();
    REQUIRE(paused);
    REQUIRE(reserved == count);
    REQUIRE(knn.has_value());
    REQUIRE(range.has_value());
    REQUIRE(knn.value()->GetDim() == 0);
    REQUIRE(range.value()->GetDim() == 0);
    REQUIRE(added.has_value());
    auto ready = index->KnnSearch(query, 10, params);
    REQUIRE(ready.has_value());
    REQUIRE(ResultContainsId(ready.value(), 100));
    RequireRangeContains(index, query, {100}, 1, 0.01F, params);
}

TEST_CASE("PiPNN initial Add validation failure allows a valid retry",
          "[ut][hgraph][pipnn][duplicate][review_round4]") {
    const bool retry_with_build = GENERATE(false, true);
    constexpr int64_t dim = 2;
    constexpr int64_t count = 16;
    auto parameter = MakeFp32HGraphJson();
    parameter["graph_type"].SetString("pipnn");
    auto index = MakeHGraphIndex(parameter, MakeCommonParam(dim));
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        ids[i] = 100 + i;
    }
    auto invalid = MakeFloatDataset(vectors, ids, dim + 1, 1);
    REQUIRE_FALSE(index->Add(invalid).has_value());
    REQUIRE(index->GetNumElements() == 0);
    auto valid = MakeFloatDataset(vectors, ids, dim, count);
    const auto result = retry_with_build ? index->Build(valid) : index->Add(valid);
    REQUIRE(result.has_value());
    REQUIRE(result.value().empty());
    auto query = MakeFloatQuery(vectors, dim);
    const auto found = index->KnnSearch(query, 4, R"({"hgraph":{"ef_search":32}})");
    REQUIRE(found.has_value());
    REQUIRE(found.value()->GetDim() == 4);
    REQUIRE(ResultContainsId(found.value(), 100));
    RequireRangeContains(index, query, {100}, 1);
}

TEST_CASE("PiPNN failed partial initial Add remains hidden and rejects later Add",
          "[ut][hgraph][pipnn][duplicate][review_round4]") {
    constexpr int64_t dim = 2;
    constexpr int64_t count = 32;
    auto common = MakeCommonParam(dim);
    auto pool = std::make_shared<PausedAddPool>(true);
    common.thread_pool_ = std::make_shared<vsag::SafeThreadPool>(pool);
    auto parameter = MakeFp32HGraphJson(true, 4);
    parameter["graph_type"].SetString("pipnn");
    auto index = MakeHGraphIndex(parameter, common);
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i);
        ids[i] = 100 + i;
    }
    auto dataset = MakeFloatDataset(vectors, ids, dim, count);
    pool->Arm();
    pool->Release();
    REQUIRE_FALSE(index->Add(dataset).has_value());
    REQUIRE(index->GetNumElements() == count);
    auto query = MakeFloatQuery(vectors, dim);
    const auto found = index->KnnSearch(query, 4, R"({"hgraph":{"ef_search":32}})");
    REQUIRE(found.has_value());
    REQUIRE(found.value()->GetDim() == 0);
    const auto retry = index->Add(dataset);
    REQUIRE_FALSE(retry.has_value());
    REQUIRE(retry.error().message.find("recreate") != std::string::npos);
    const auto update = index->UpdateVector(100, MakeFloatDataset(vectors, ids, dim, 1), true);
    REQUIRE_FALSE(update.has_value());
    REQUIRE(update.error().message.find("recreate") != std::string::npos);
    RequireRangeContains(index, query, {}, 0);
}

TEST_CASE("PiPNN initial Add builds connected MCI cliques with storage deduplication",
          "[ut][hgraph][pipnn][duplicate][mci][review_round4]") {
    const int64_t threads = GENERATE(1, 4);
    constexpr int64_t dim = 32;
    constexpr int64_t count = 32;
    auto parameter = MakeFp32HGraphJson(true, threads);
    parameter["graph_type"].SetString("pipnn");
    parameter["mci_mcs"].SetInt(16);
    parameter["mci_clique_max"].SetInt(8);
    parameter["mci_knng_source"].SetString("hgraph");
    auto common = MakeCommonParam(dim, threads);
    PausedMCISearchHGraph index(vsag::HGraph::CheckAndMappingExternalParam(parameter, common),
                                common);
    std::promise<void> reached;
    auto candidate_started = reached.get_future();
    std::promise<void> resume;
    const auto resumed = resume.get_future().share();
    index.on_first_search = [&]() {
        reached.set_value();
        resumed.wait();
    };
    std::vector<float> vectors(count * dim, 0.0F);
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim + i] = 1.0F;
        ids[i] = 100 + i;
    }
    auto add = std::async(std::launch::async,
                          [&]() { return index.Add(MakeFloatDataset(vectors, ids, dim, count)); });
    const auto paused =
        candidate_started.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    auto query = MakeFloatQuery(vectors, dim);
    const std::string search_params = R"({"hgraph":{"ef_search":64,"use_mci":false}})";
    const auto hidden_knn = index.KnnSearch(query, 8, search_params, nullptr);
    const auto hidden_range = index.RangeSearch(query, 0.01F, search_params, nullptr);
    resume.set_value();
    const auto added = add.get();
    REQUIRE(paused);
    REQUIRE(added.empty());
    REQUIRE(hidden_knn->GetDim() == 0);
    REQUIRE(hidden_range->GetDim() == 0);
    const auto stats = vsag::JsonType::Parse(index.GetStats());
    INFO(stats.Dump());
    REQUIRE(stats["mci_has_index"].GetBool());
    REQUIRE(stats["mci_covered_nodes"].GetInt() == count);
    REQUIRE(stats["mci_max_clique_size"].GetInt() > 1);
    const auto found =
        index.KnnSearch(query, 8, R"({"hgraph":{"ef_search":64,"use_mci":true}})", nullptr);
    REQUIRE(found->GetDim() == 8);
    REQUIRE(ResultContainsId(found, 100));
}

TEST_CASE("HGraph temporary duplicate codes reuse a pretrained persistent SQ8 model",
          "[ut][hgraph][duplicate][review_round5]") {
    auto parameter = MakeFp32HGraphJson();
    parameter["base_quantization_type"].SetString("sq8");
    parameter["base_io_type"].SetString(GENERATE("memory_io", "block_memory_io"));
    auto index = MakeHGraphIndex(parameter, MakeCommonParam(1));
    std::vector<float> training{0.0F, 1.0F};
    std::vector<int64_t> training_ids{1, 2};
    REQUIRE(index->Train(MakeFloatDataset(training, training_ids, 1, 2)).has_value());
    std::vector<float> vectors{0.0F, 0.5F, 1.0F, 1000.0F};
    std::vector<int64_t> ids{100, 101, 102, 103};
    const auto added = index->Add(MakeFloatDataset(vectors, ids, 1, 4));
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    fixtures::require_code_storage_counts(index, 4, 3);
    const float query = 0.5F;
    const auto distance = index->CalcDistanceById(&query, 101, false);
    REQUIRE(distance.has_value());
    REQUIRE(distance.value() < 0.001F);
}
