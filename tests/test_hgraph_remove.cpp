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
#include <catch2/catch_test_macros.hpp>
#include <future>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include "fixtures/functest.h"
#include "vsag/options.h"
#include "vsag/vsag.h"

namespace {

constexpr int64_t DIM = 16;
constexpr int64_t NUM_ELEMENTS = 50;
constexpr int64_t MAX_DEGREE = 8;
constexpr int64_t EF_CONSTRUCTION = 30;
constexpr int64_t EF_SEARCH = 20;
constexpr int64_t THREAD_COUNT = 4;
constexpr int64_t SEARCH_TOPK = 10;

class RemoveTestRows {
public:
    explicit RemoveTestRows(int64_t count, uint32_t seed = 47) : ids(count), vectors(DIM * count) {
        std::iota(ids.begin(), ids.end(), int64_t{0});
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> distribution(0.1F, 0.9F);
        for (auto& value : vectors) {
            value = distribution(rng);
        }
    }

    vsag::DatasetPtr
    Base() const {
        return vsag::Dataset::Make()
            ->Dim(DIM)
            ->NumElements(ids.size())
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);
    }

    vsag::DatasetPtr
    Row(int64_t row) const {
        return RowWithLabel(row, ids[row]);
    }

    vsag::DatasetPtr
    RowWithLabel(int64_t row, const int64_t& label) const {
        return Query(row)->Ids(&label);
    }

    vsag::DatasetPtr
    Query(int64_t row) const {
        return vsag::Dataset::Make()
            ->Dim(DIM)
            ->NumElements(1)
            ->Float32Vectors(&vectors[row * DIM])
            ->Owner(false);
    }

    std::vector<int64_t> ids;
    std::vector<float> vectors;
};

std::string
RemoveTestSearchParams() {
    return nlohmann::json{{"hgraph", {{"ef_search", EF_SEARCH}}}}.dump();
}

class ScopedBlockSizeLimit {
public:
    explicit ScopedBlockSizeLimit(uint64_t limit) {
        vsag::Options::Instance().set_block_size_limit(limit);
    }

    ~ScopedBlockSizeLimit() {
        vsag::Options::Instance().set_block_size_limit(previous_);
    }

private:
    const uint64_t previous_ = vsag::Options::Instance().block_size_limit();
};

vsag::IndexPtr
CreateHGraphIndex(bool support_force_remove = true) {
    const ScopedBlockSizeLimit small_blocks(2 * 1024 * 1024);

    nlohmann::json index_param;
    index_param["base_quantization_type"] = "fp32";
    index_param["max_degree"] = MAX_DEGREE;
    index_param["ef_construction"] = EF_CONSTRUCTION;
    index_param["build_thread_count"] = 0;
    index_param["use_reverse_edges"] = true;
    index_param["support_force_remove"] = support_force_remove;

    nlohmann::json param;
    param["dtype"] = "float32";
    param["metric_type"] = "l2";
    param["dim"] = DIM;
    param["index_param"] = index_param;

    auto index = vsag::Factory::CreateIndex("hgraph", param.dump());
    REQUIRE(index.has_value());

    return index.value();
}

}  // namespace

TEST_CASE("HGraph Sequential Add and ForceRemove", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    const RemoveTestRows input(NUM_ELEMENTS);

    const auto search_param = RemoveTestSearchParams();

    for (int64_t i = 0; i < NUM_ELEMENTS; ++i) {
        auto dataset = input.Row(i);
        auto result = index->Add(dataset);
        REQUIRE(result.has_value());
    }

    REQUIRE(index->GetNumElements() == NUM_ELEMENTS);

    for (int64_t i = 0; i < NUM_ELEMENTS / 2; ++i) {
        auto result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(result.has_value());
    }

    REQUIRE(index->GetNumElements() == NUM_ELEMENTS / 2);
    for (int64_t i = 0; i < NUM_ELEMENTS / 2; ++i) {
        CAPTURE(input.ids[i]);
        REQUIRE_FALSE(index->CheckIdExist(input.ids[i]));
    }

    for (int64_t i = NUM_ELEMENTS / 2; i < NUM_ELEMENTS; ++i) {
        auto query = input.Query(i);
        auto result = index->KnnSearch(query, SEARCH_TOPK, search_param);
        REQUIRE(result.has_value());
        CAPTURE(input.ids[i]);
        REQUIRE(result.value()->GetDim() > 0);
        for (int64_t hit = 0; hit < result.value()->GetDim(); ++hit) {
            const auto found_label = result.value()->GetIds()[hit];
            CAPTURE(found_label);
            REQUIRE(found_label >= input.ids[NUM_ELEMENTS / 2]);
            REQUIRE(found_label <= input.ids.back());
        }
    }
}

TEST_CASE("HGraph Concurrent Add and ForceRemove", "[ft][hgraph][concurrent]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    const RemoveTestRows input(NUM_ELEMENTS);

    fixtures::ThreadPool pool(THREAD_COUNT);
    std::vector<std::future<bool>> futures;

    std::atomic<int64_t> add_success{0};
    std::atomic<int64_t> remove_success{0};

    auto add_func = [&](int64_t i) -> bool {
        auto dataset = input.Row(i);

        auto add_result = index->Add(dataset);
        if (add_result.has_value()) {
            add_success++;
            return true;
        }
        return false;
    };

    auto remove_func = [&](int64_t i) -> bool {
        auto remove_result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        if (remove_result.has_value()) {
            remove_success++;
            return true;
        }
        return false;
    };

    for (int64_t i = 0; i < NUM_ELEMENTS; ++i) {
        futures.emplace_back(pool.enqueue(add_func, i));
    }

    for (auto& future : futures) {
        REQUIRE(future.get());
    }

    REQUIRE(index->GetNumElements() == NUM_ELEMENTS);
    futures.clear();

    for (int64_t i = 0; i < NUM_ELEMENTS / 2; ++i) {
        futures.emplace_back(pool.enqueue(remove_func, i));
    }

    for (auto& future : futures) {
        REQUIRE(future.get());
    }

    REQUIRE(index->GetNumElements() == NUM_ELEMENTS / 2);
    REQUIRE(add_success == NUM_ELEMENTS);
    REQUIRE(remove_success == NUM_ELEMENTS / 2);
}

TEST_CASE("HGraph Sequential Add Remove ReAdd", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    const RemoveTestRows input(NUM_ELEMENTS);

    const auto search_param = RemoveTestSearchParams();

    for (int64_t i = 0; i < NUM_ELEMENTS; ++i) {
        auto dataset = input.Row(i);
        auto result = index->Add(dataset);
        REQUIRE(result.has_value());
    }

    REQUIRE(index->GetNumElements() == NUM_ELEMENTS);

    for (int64_t i = 0; i < NUM_ELEMENTS / 2; ++i) {
        auto result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(result.has_value());
    }

    REQUIRE(index->GetNumElements() == NUM_ELEMENTS / 2);

    for (int64_t i = 0; i < NUM_ELEMENTS / 2; ++i) {
        auto dataset = input.Row(i);
        auto result = index->Add(dataset);
        REQUIRE(result.has_value());
    }

    REQUIRE(index->GetNumElements() == NUM_ELEMENTS);

    for (int64_t i = 0; i < NUM_ELEMENTS; ++i) {
        CAPTURE(input.ids[i]);
        REQUIRE(index->CheckIdExist(input.ids[i]));
        auto query = input.Query(i);
        auto result = index->KnnSearch(query, SEARCH_TOPK, search_param);
        REQUIRE(result.has_value());
    }
}

TEST_CASE("HGraph ForceRemove All Elements", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    const RemoveTestRows input(NUM_ELEMENTS);

    const auto search_param = RemoveTestSearchParams();

    auto base_dataset = input.Base();
    auto build_result = index->Build(base_dataset);
    REQUIRE(build_result.has_value());
    REQUIRE(index->GetNumElements() == NUM_ELEMENTS);

    for (int64_t i = 0; i < NUM_ELEMENTS; ++i) {
        auto query = input.Query(i);
        auto result = index->KnnSearch(query, SEARCH_TOPK, search_param);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() > 0);
    }

    for (int64_t i = 0; i < NUM_ELEMENTS; ++i) {
        auto remove_result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() > 0);
    }

    REQUIRE(index->GetNumElements() == 0);

    auto empty_query = input.Query(0);
    auto empty_result = index->KnnSearch(empty_query, SEARCH_TOPK, search_param);
    REQUIRE(empty_result.has_value());
    REQUIRE(empty_result.value()->GetDim() == 0);

    auto empty_range_result =
        index->RangeSearch(empty_query, std::numeric_limits<float>::max(), search_param);
    REQUIRE(empty_range_result.has_value());
    REQUIRE(empty_range_result.value()->GetDim() == 0);

    int64_t new_id = NUM_ELEMENTS;
    auto new_dataset = input.RowWithLabel(0, new_id);
    auto add_result = index->Add(new_dataset);
    REQUIRE(add_result.has_value());

    auto rebuilt_result = index->KnnSearch(empty_query, SEARCH_TOPK, search_param);
    REQUIRE(rebuilt_result.has_value());
    REQUIRE(rebuilt_result.value()->GetDim() == 1);
    REQUIRE(rebuilt_result.value()->GetIds()[0] == new_id);
}

TEST_CASE("HGraph ForceRemove All Elements Twice", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    constexpr int64_t FULL_REMOVE_NUM_ELEMENTS = 100;
    const RemoveTestRows input(FULL_REMOVE_NUM_ELEMENTS);

    auto base_dataset = input.Base();
    auto build_result = index->Build(base_dataset);
    REQUIRE(build_result.has_value());
    REQUIRE(index->GetNumElements() == FULL_REMOVE_NUM_ELEMENTS);

    for (int64_t i = 0; i < FULL_REMOVE_NUM_ELEMENTS; ++i) {
        auto first_remove_result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(first_remove_result.has_value());
        REQUIRE(first_remove_result.value() > 0);
    }

    REQUIRE(index->GetNumElements() == 0);

    for (int64_t i = 0; i < FULL_REMOVE_NUM_ELEMENTS; ++i) {
        auto second_remove_result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(second_remove_result.has_value());
        REQUIRE(second_remove_result.value() == 0);
    }

    REQUIRE(index->GetNumElements() == 0);
}

TEST_CASE("HGraph ForceRemove MarkRemoved Elements", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    constexpr int64_t MARK_REMOVE_NUM_ELEMENTS = 6;
    const RemoveTestRows input(MARK_REMOVE_NUM_ELEMENTS);

    auto base_dataset = input.Base();
    auto build_result = index->Build(base_dataset);
    REQUIRE(build_result.has_value());
    REQUIRE(index->GetNumElements() == MARK_REMOVE_NUM_ELEMENTS);
    REQUIRE(index->GetNumberRemoved() == 0);

    std::vector<int64_t> remove_ids{input.ids.front(), input.ids.back()};
    auto mark_remove_result = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(mark_remove_result.has_value());
    REQUIRE(mark_remove_result.value() == remove_ids.size());
    REQUIRE(index->GetNumElements() == MARK_REMOVE_NUM_ELEMENTS - remove_ids.size());
    REQUIRE(index->GetNumberRemoved() == remove_ids.size());

    auto first_force_remove = index->Remove(input.ids.front(), vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(first_force_remove.has_value());
    REQUIRE(first_force_remove.value() > 0);
    REQUIRE(index->GetNumElements() == MARK_REMOVE_NUM_ELEMENTS - remove_ids.size());
    REQUIRE(index->GetNumberRemoved() == 1);

    auto second_force_remove = index->Remove(input.ids.back(), vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(second_force_remove.has_value());
    REQUIRE(second_force_remove.value() > 0);
    REQUIRE(index->GetNumElements() == MARK_REMOVE_NUM_ELEMENTS - remove_ids.size());
    REQUIRE(index->GetNumberRemoved() == 0);

    auto duplicate_force_remove = index->Remove(input.ids.back(), vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(duplicate_force_remove.has_value());
    REQUIRE(duplicate_force_remove.value() == 0);
}

TEST_CASE("HGraph Batch ForceRemove", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    const RemoveTestRows input(NUM_ELEMENTS);

    auto base_dataset = input.Base();
    auto build_result = index->Build(base_dataset);
    REQUIRE(build_result.has_value());

    std::vector<int64_t> remove_ids(input.ids.begin(), input.ids.begin() + 5);
    auto remove_result = index->Remove(remove_ids, vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == remove_ids.size());
    REQUIRE(index->GetNumElements() == NUM_ELEMENTS - remove_ids.size());
}

TEST_CASE("HGraph ForceRemove Requires support_force_remove", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex(false);

    int64_t id = 1;
    std::vector<float> vector(DIM, 0.5F);
    auto dataset = vsag::Dataset::Make();
    dataset->Dim(DIM)->NumElements(1)->Ids(&id)->Float32Vectors(vector.data())->Owner(false);

    auto add_result = index->Add(dataset);
    REQUIRE(add_result.has_value());

    auto force_remove_result = index->Remove(id, vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE_FALSE(force_remove_result.has_value());
    REQUIRE(force_remove_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(index->CheckIdExist(id));

    auto mark_remove_result = index->Remove(id, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(mark_remove_result.has_value());
    REQUIRE(mark_remove_result.value() == 1);
}

// ---------------------------------------------------------------------------
// Regression: force-removing elements from the tail can leave the entry point
// stale, causing a null-pointer crash in the next Add's bottom-graph probe.
// The fix ensures find_new_entry_point falls back to the bottom graph when
// upper-level route graphs are empty, and shrink_to_fit synchronises
// max_capacity_ so the subsequent Add allocates enough storage.
// ---------------------------------------------------------------------------

TEST_CASE("HGraph ForceRemove tail then Add (regression)", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    // Use a separate seeded random generator so data differs from the other
    // tests; build_thread_count=0 gives deterministic level assignment.
    constexpr int64_t kN = 8;
    const RemoveTestRows input(kN, 77);

    auto base_dataset = input.Base();
    REQUIRE(index->Build(base_dataset).has_value());

    // Force-remove from the tail — each removal shrinks storage and may
    // leave entry_point_id_ pointing past the live range.
    for (int64_t i = kN - 1; i > 0; --i) {
        auto remove_result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() > 0);
    }
    REQUIRE(index->GetNumElements() == 1);

    // Add — must not crash.
    int64_t new_id = kN;
    auto add_dataset = input.RowWithLabel(0, new_id);
    auto add_result = index->Add(add_dataset);
    REQUIRE(add_result.has_value());

    const auto search_param = RemoveTestSearchParams();
    auto query = input.Query(0);
    auto search_result = index->KnnSearch(query, 2, search_param);
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() >= 1);

    bool found_new = false;
    const auto* result_ids = search_result.value()->GetIds();
    for (int64_t j = 0; j < search_result.value()->GetDim(); ++j) {
        if (result_ids[j] == new_id) {
            found_new = true;
            break;
        }
    }
    REQUIRE(found_new);
}

TEST_CASE("HGraph ForceRemove all then Add (regression)", "[ft][hgraph]") {
    fixtures::logger::LoggerReplacer _;

    auto index = CreateHGraphIndex();

    constexpr int64_t kN = 50;
    const RemoveTestRows input(kN);

    const auto search_param = RemoveTestSearchParams();

    auto base_dataset = input.Base();
    REQUIRE(index->Build(base_dataset).has_value());
    REQUIRE(index->GetNumElements() == kN);

    // Force-remove all.
    for (int64_t i = 0; i < kN; ++i) {
        auto remove_result = index->Remove(input.ids[i], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() > 0);
    }
    REQUIRE(index->GetNumElements() == 0);

    // Add after full clear — must not crash.
    int64_t new_id = kN;
    auto add_dataset = input.RowWithLabel(0, new_id);
    auto add_result = index->Add(add_dataset);
    REQUIRE(add_result.has_value());

    auto query = input.Query(0);
    auto search_result = index->KnnSearch(query, SEARCH_TOPK, search_param);
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() > 0);
    REQUIRE(search_result.value()->GetDim() == 1);
    REQUIRE(search_result.value()->GetIds()[0] == new_id);
}
