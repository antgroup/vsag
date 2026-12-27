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
#include <cstring>
#include <limits>
#include <thread>
#include <unordered_set>

#include "bruteforce_case_matrix.h"
#include "bruteforce_tracking_allocator.h"

static void
TestBruteForceMarkRemove(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestMarkRemoveIndex(index, dataset, bruteforce_search_param_tmp, true);
        BruteForceTestIndex::TestGeneral(
            index, dataset, bruteforce_search_param_tmp, config.recall);
    });
}

TEST_CASE("(PR) BruteForce Mark Remove", "[ft][remove][bruteforce][pr]") {
    auto test_index = std::make_shared<fixtures::BruteForceTestIndex>();
    auto resource = test_index->GetResource(true, __FILE__);
    TestBruteForceMarkRemove(resource);
}

TEST_CASE("(Daily) BruteForce Mark Remove", "[ft][remove][bruteforce][daily]") {
    auto test_index = std::make_shared<fixtures::BruteForceTestIndex>();
    auto resource = test_index->GetResource(false, __FILE__);
    TestBruteForceMarkRemove(resource);
}

TEST_CASE("(PR) BruteForce RangeSearch After MarkRemove",
          "[ft][remove][range_search][bruteforce][pr]") {
    // Regression: RangeSearch must exclude documents removed via MARK_REMOVE,
    // mirroring KnnSearch behavior (see create_search_filter usage).
    using namespace fixtures;
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    ForEachBruteForceBuildConfig(resource, [](const BruteForceBuildConfig& config) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();

        // Build and add
        auto train_result = index->Train(dataset->base_);
        REQUIRE(train_result.has_value());
        auto add_results = index->Add(dataset->base_);
        REQUIRE(add_results.has_value());

        auto base_num = dataset->base_->GetNumElements();
        auto base_dim = dataset->base_->GetDim();
        auto ids = dataset->base_->GetIds();

        // Mark-remove half of the base data
        int64_t remove_count = base_num / 2;
        std::vector<int64_t> remove_ids(ids, ids + remove_count);
        auto remove_result = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(index->GetNumberRemoved() == remove_count);

        // RangeSearch from each query; verify no removed id appears.
        // Build a hash set of removed ids for O(1) lookup.
        std::unordered_set<int64_t> removed_set(remove_ids.begin(), remove_ids.end());
        auto queries = dataset->range_query_;
        auto query_count = queries->GetNumElements();
        auto radius = dataset->range_radius_;
        for (int64_t q = 0; q < query_count; ++q) {
            auto query = vsag::Dataset::Make();
            query->NumElements(1)
                ->Dim(base_dim)
                ->Float32Vectors(queries->GetFloat32Vectors() + q * base_dim)
                ->Owner(false);
            auto res = index->RangeSearch(query, radius[q], bruteforce_search_param_tmp);
            REQUIRE(res.has_value());
            auto result_ids = res.value()->GetIds();
            auto result_dim = res.value()->GetDim();
            for (int64_t j = 0; j < result_dim; ++j) {
                REQUIRE(removed_set.count(result_ids[j]) == 0);
            }
        }
    });
}

TEST_CASE("(PR) BruteForce Force Remove Reclaims Storage",
          "[ft][remove][memory][bruteforce][concurrent][pr]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 32 * 1024;
    BlockSizeLimitGuard block_size_guard(256 * 1024);
    std::vector<int64_t> ids(count);
    std::vector<float> vectors(count * dim);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = static_cast<float>(i * dim + j);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto param =
        fixtures::BruteForceTestIndex::GenerateBruteForceBuildParametersString("l2", dim, "fp32");
    auto allocator = std::make_shared<TrackingAllocator>();
    auto index_result =
        vsag::Factory::CreateIndex(fixtures::BruteForceTestIndex::name, param, allocator.get());
    REQUIRE(index_result.has_value());
    auto index = index_result.value();
    REQUIRE(index->Build(base).has_value());
    auto allocated_bytes_before_remove = allocator->AllocatedBytes();
    auto memory_before_remove = index->GetMemoryUsage();

    allocator->SetAllocationLimit(allocator->AllocatedBytes());
    auto oom_remove = index->Remove(ids.front(), vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(not oom_remove.has_value());
    REQUIRE(index->GetNumElements() == count);
    REQUIRE(index->CheckIdExist(ids.front()));
    allocator->SetAllocationLimit(std::numeric_limits<uint64_t>::max());

    std::vector<int64_t> initial_removed(ids.begin(), ids.begin() + count / 2);
    auto remove_result = index->Remove(initial_removed, vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == initial_removed.size());
    REQUIRE(index->GetNumElements() == count / 2);
    REQUIRE(index->GetNumberRemoved() == 0);
    REQUIRE(index->GetMemoryUsage() < memory_before_remove);
    REQUIRE(allocator->AllocatedBytes() < allocated_bytes_before_remove);

    std::vector<int64_t> add_ids{count};
    std::vector<float> add_vectors(dim, static_cast<float>(count));
    auto readd = vsag::Dataset::Make();
    readd->NumElements(1)
        ->Dim(dim)
        ->Ids(add_ids.data())
        ->Float32Vectors(add_vectors.data())
        ->Owner(false);
    auto added = index->Add(readd);
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    REQUIRE(index->GetNumElements() == count / 2 + 1);
    auto remove_readded = index->Remove(add_ids, vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE(remove_readded.has_value());
    REQUIRE(remove_readded.value() == 1);

    const int64_t retained_id = ids.back();
    auto retained = index->GetDataByIds(&retained_id, 1);
    REQUIRE(retained.has_value());
    REQUIRE(retained.value()->GetNumElements() == 1);
    REQUIRE(retained.value()->GetIds()[0] == retained_id);
    REQUIRE(memcmp(retained.value()->GetFloat32Vectors(),
                   vectors.data() + (count - 1) * dim,
                   dim * sizeof(float)) == 0);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(vectors.data() + (count - 1) * dim)
        ->Owner(false);
    auto search_result = index->KnnSearch(query, 1, "");
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetIds()[0] == retained_id);

    std::atomic<bool> start{false};
    std::atomic<bool> search_failed{false};
    std::thread search_thread([&] {
        while (not start.load(std::memory_order_acquire)) {
        }
        for (int i = 0; i < 256; ++i) {
            auto result = index->KnnSearch(query, 1, "");
            if (not result.has_value() or result.value()->GetIds()[0] != retained_id) {
                search_failed.store(true, std::memory_order_relaxed);
                return;
            }
        }
    });

    start.store(true, std::memory_order_release);
    std::vector<int64_t> concurrent_removed(ids.begin() + count / 2, ids.end() - 1);
    auto concurrent_remove = index->Remove(concurrent_removed, vsag::RemoveMode::FORCE_REMOVE);
    search_thread.join();
    REQUIRE(concurrent_remove.has_value());
    REQUIRE(concurrent_remove.value() == concurrent_removed.size());
    REQUIRE(not search_failed.load(std::memory_order_relaxed));
    REQUIRE(index->GetNumElements() == 1);
    REQUIRE(index->GetNumberRemoved() == 0);
}

static void
TestBruteForceRemoveById(const fixtures::BruteForceResourcePtr& resource) {
    using namespace fixtures;
    const std::string metric = "l2";
    const std::string quantizer = "fp32";
    constexpr float recall = 0.99F;
    for (const auto dim : resource->dims) {
        const BlockSizeLimitGuard block_size(build_matrix_block_size);
        const BruteForceBuildConfig config{metric, dim, quantizer, recall};
        auto index = config.CreateIndex();
        auto dataset = config.MakeDataset();
        TestIndex::TestContinueAdd(index, dataset, true);
        BruteForceTestIndex::TestGeneral(index, dataset, bruteforce_search_param_tmp, recall);
        for (int i = 0; i < BruteForceTestIndex::base_count; ++i) {
            auto res = index->Remove(dataset->base_->GetIds()[i]);
            auto check_exist = index->CheckIdExist(dataset->base_->GetIds()[i]);
            REQUIRE(res.has_value());
            REQUIRE(res.value());
            REQUIRE(not check_exist);
            auto num = index->GetNumElements();
            REQUIRE(num == BruteForceTestIndex::base_count - i - 1);
        }
    }
}

TEST_CASE("(PR) BruteForce Remove By ID Test", "[ft][remove][bruteforce][pr]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(true, __FILE__);
    TestBruteForceRemoveById(resource);
}

TEST_CASE("(Daily) BruteForce Remove By ID Test", "[ft][remove][bruteforce][daily]") {
    auto resource = fixtures::BruteForceTestIndex::GetResource(false, __FILE__);
    TestBruteForceRemoveById(resource);
}
