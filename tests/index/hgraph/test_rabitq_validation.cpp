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

#include <fmt/format.h>

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <limits>
#include <vector>

#include "index/hgraph/rabitq_test_fixture.h"
#include "vsag/search_request.h"

TEST_CASE("HGraph RaBitQ Split validates dimension before optimized training",
          "[ft][rabitq_split][hgraph]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 32;
    const int64_t invalid_dim = GENERATE(dim - 1, dim + 1);
    CAPTURE(dim, invalid_dim);

    constexpr auto metric = "l2";
    auto param = HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, "memory_io", "");
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto invalid_dataset =
        HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(invalid_dim, base_count, metric);

    auto invalid_result = index->Build(invalid_dataset->base_);
    REQUIRE_FALSE(invalid_result.has_value());
    REQUIRE(index->GetNumElements() == 0);

    auto valid_dataset =
        HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto valid_result = index->Build(valid_dataset->base_);
    REQUIRE(valid_result.has_value());
    REQUIRE(valid_result.value().empty());
    REQUIRE(index->GetNumElements() == base_count);
}

TEST_CASE("HGraph fused RaBitQ split rejects non-finite one-bit queries",
          "[ft][rabitq_split][hgraph][fused][validation]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 64;
    constexpr int64_t topk = 10;
    const auto param_json = FusedSplitBuildConfig("l2", dim, 1, 7, 1);

    auto source = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param_json.Dump(), true);
    auto build_result = index->Build(source->base_);
    REQUIRE(build_result.has_value());

    const float invalid_values[] = {std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity()};
    for (const float invalid_value : invalid_values) {
        CAPTURE(invalid_value);
        std::vector<float> query_vector(source->query_->GetFloat32Vectors(),
                                        source->query_->GetFloat32Vectors() + dim);
        query_vector[0] = invalid_value;
        auto query = vsag::Dataset::Make();
        query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);
        auto result = index->KnnSearch(query, topk, kSplitSearchParam);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    uint64_t scored_count = 0;
    uint64_t largest_batch = 0;
    const auto score = [](int64_t label) { return static_cast<float>(label % 1000000); };
    vsag::SearchRequest request;
    request.topk_ = topk;
    request.params_str_ =
        fmt::format(R"({{"hgraph":{{"ef_search":{},"rabitq_one_bit_search":true}}}})", base_count);
    request.distance_batch_size_ = 3;
    request.distance_batch_func_ = [&](const int64_t* labels, uint64_t count, float* distances) {
        scored_count += count;
        largest_batch = std::max(largest_batch, count);
        for (uint64_t i = 0; i < count; ++i) {
            distances[i] = score(labels[i]);
        }
    };
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
    REQUIRE(scored_count > 0);
    REQUIRE(largest_batch <= request.distance_batch_size_);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] == score(result.value()->GetIds()[i]));
    }
}

TEST_CASE("HGraph fused RaBitQ split rejects non-finite base vectors",
          "[ft][rabitq_split][hgraph][fused][validation]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 64;

    auto param_json = FusedSplitBuildConfig("l2", dim, 1, 7, 1, "odescent");
    param_json["index_param"]["store_raw_vector"].SetBool(true);
    const auto param = param_json.Dump();

    auto source = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    const float invalid_values[] = {std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity()};
    for (const float invalid_value : invalid_values) {
        CAPTURE(invalid_value);
        std::vector<float> invalid_vectors(
            source->base_->GetFloat32Vectors(),
            source->base_->GetFloat32Vectors() + base_count * static_cast<uint64_t>(dim));
        invalid_vectors[0] = invalid_value;
        auto invalid_base = vsag::Dataset::Make();
        invalid_base->NumElements(base_count)
            ->Dim(dim)
            ->Ids(source->base_->GetIds())
            ->Float32Vectors(invalid_vectors.data())
            ->Owner(false);
        auto invalid_index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
        auto build_result = invalid_index->Build(invalid_base);
        REQUIRE_FALSE(build_result.has_value());
        REQUIRE(build_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(invalid_index->GetNumElements() == 0);
    }

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto build_result = index->Build(source->base_);
    REQUIRE(build_result.has_value());
    REQUIRE(index->GetNumElements() == base_count);

    const auto* base_ids = source->base_->GetIds();
    const int64_t existing_label = base_ids[0];
    const auto* existing_vector = source->base_->GetFloat32Vectors();
    auto original_distance = index->CalcDistanceById(existing_vector, existing_label);
    REQUIRE(original_distance.has_value());
    const int64_t max_label = *std::max_element(base_ids, base_ids + base_count);
    uint64_t invalid_value_index = 0;
    for (const float invalid_value : invalid_values) {
        CAPTURE(invalid_value_index);
        std::vector<float> invalid_vector(existing_vector, existing_vector + dim);
        invalid_vector[0] = invalid_value;

        const int64_t added_label = max_label + static_cast<int64_t>(invalid_value_index) + 1;
        auto invalid_add = vsag::Dataset::Make();
        invalid_add->NumElements(1)
            ->Dim(dim)
            ->Ids(&added_label)
            ->Float32Vectors(invalid_vector.data())
            ->Owner(false);
        const uint64_t count_before_add = index->GetNumElements();
        auto add_result = index->Add(invalid_add);
        REQUIRE_FALSE(add_result.has_value());
        REQUIRE(add_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index->GetNumElements() == count_before_add);
        REQUIRE_FALSE(index->CheckIdExist(added_label));

        auto invalid_update = vsag::Dataset::Make();
        invalid_update->NumElements(1)
            ->Dim(dim)
            ->Ids(&existing_label)
            ->Float32Vectors(invalid_vector.data())
            ->Owner(false);
        auto update_result = index->UpdateVector(existing_label, invalid_update, true);
        REQUIRE_FALSE(update_result.has_value());
        REQUIRE(update_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index->GetNumElements() == base_count);
        auto unchanged_distance = index->CalcDistanceById(existing_vector, existing_label);
        REQUIRE(unchanged_distance.has_value());
        REQUIRE(unchanged_distance.value() == original_distance.value());
        ++invalid_value_index;
    }

    std::vector<float> overflowing_vector(static_cast<uint64_t>(dim),
                                          std::numeric_limits<float>::max());
    const int64_t overflowing_label = max_label + 100;
    auto overflowing_add = vsag::Dataset::Make();
    overflowing_add->NumElements(1)
        ->Dim(dim)
        ->Ids(&overflowing_label)
        ->Float32Vectors(overflowing_vector.data())
        ->Owner(false);
    const uint64_t count_before_overflow = index->GetNumElements();
    auto overflow_result = index->Add(overflowing_add);
    REQUIRE_FALSE(overflow_result.has_value());
    REQUIRE(overflow_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(index->GetNumElements() == count_before_overflow);
    REQUIRE_FALSE(index->CheckIdExist(overflowing_label));

    auto overflowing_update = vsag::Dataset::Make();
    overflowing_update->NumElements(1)
        ->Dim(dim)
        ->Ids(&existing_label)
        ->Float32Vectors(overflowing_vector.data())
        ->Owner(false);
    auto overflow_update_result = index->UpdateVector(existing_label, overflowing_update, true);
    REQUIRE_FALSE(overflow_update_result.has_value());
    REQUIRE(overflow_update_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(index->GetNumElements() == base_count);
    auto distance_after_overflow_update = index->CalcDistanceById(existing_vector, existing_label);
    REQUIRE(distance_after_overflow_update.has_value());
    REQUIRE(distance_after_overflow_update.value() == original_distance.value());

    std::vector<float> short_vector(existing_vector, existing_vector + dim - 1);
    auto wrong_dim_update = vsag::Dataset::Make();
    wrong_dim_update->NumElements(1)
        ->Dim(dim - 1)
        ->Ids(&existing_label)
        ->Float32Vectors(short_vector.data())
        ->Owner(false);
    auto wrong_dim_result = index->UpdateVector(existing_label, wrong_dim_update, true);
    REQUIRE_FALSE(wrong_dim_result.has_value());
    REQUIRE(wrong_dim_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    auto unchanged_distance = index->CalcDistanceById(existing_vector, existing_label);
    REQUIRE(unchanged_distance.has_value());
    REQUIRE(unchanged_distance.value() == original_distance.value());
}
