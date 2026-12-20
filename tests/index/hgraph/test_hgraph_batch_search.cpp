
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
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "hgraph_scenario_helpers.h"
#include "impl/filter/iterator_filter.h"
#include "index/hgraph/hgraph_test_fixture.h"
#include "inner_string_params.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "typing.h"
#include "vsag/deserialize_reader.h"
#include "vsag/engine.h"
#include "vsag/filter.h"
#include "vsag/options.h"
#include "vsag/resource.h"
#include "vsag/search_request.h"
#include "vsag/serialize_writer.h"

using namespace fixtures::hgraph_scenario;

namespace {

// Own the repeated query rows for both the batch and its single-query oracle.
class HGraphMultiQueryInput {
public:
    HGraphMultiQueryInput(const vsag::DatasetPtr& source, int64_t count)
        : dim_(source->GetDim()), vectors_(count * dim_) {
        const auto available = source->GetNumElements();
        REQUIRE(available > 0);
        for (int64_t i = 0; i < count; ++i) {
            std::copy_n(source->GetFloat32Vectors() + (i % available) * dim_,
                        dim_,
                        vectors_.data() + i * dim_);
        }
    }

    vsag::DatasetPtr
    Rows(int64_t first, int64_t count) const {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim_)
            ->Float32Vectors(vectors_.data() + first * dim_)
            ->Owner(false);
    }

private:
    int64_t dim_;
    std::vector<float> vectors_;
};

}  // namespace

static void
test_hgraph_multi_query_knn_search(const fixtures::HGraphTestIndexPtr& test_index,
                                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param_str = fmt::format(search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& test_case : resource->test_cases) {
                auto dim = raw_dim;
                const auto& base_quantization_str = test_case.first;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestBuildIndex(index, dataset, true);

                const int64_t num_queries = 5;
                const int64_t k = 10;

                const HGraphMultiQueryInput queries(dataset->query_, num_queries);
                auto multi_query = queries.Rows(0, num_queries);

                auto multi_result = index->KnnSearch(multi_query, k, search_param_str);
                REQUIRE(multi_result.has_value());
                REQUIRE(multi_result.value()->GetNumElements() == num_queries);
                REQUIRE(multi_result.value()->GetDim() == k);

                const auto* multi_ids = multi_result.value()->GetIds();
                for (int64_t q_idx = 0; q_idx < num_queries; ++q_idx) {
                    auto single_query = queries.Rows(q_idx, 1);
                    auto single_result = index->KnnSearch(single_query, k, search_param_str);
                    REQUIRE(single_result.has_value());

                    int64_t single_count = single_result.value()->GetDim();
                    const auto* single_ids = single_result.value()->GetIds();
                    int64_t offset = q_idx * k;
                    // Without filter, all queries should return exactly k results.
                    REQUIRE(single_count == k);
                    for (int64_t i = 0; i < k; ++i) {
                        REQUIRE(multi_ids[offset + i] == single_ids[i]);
                    }
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Multi-Query Knn Search",
                     "[ft][search][hgraph]",
                     test_hgraph_multi_query_knn_search)

static void
test_hgraph_multi_query_range_search(const fixtures::HGraphTestIndexPtr& test_index,
                                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param_str = fmt::format(search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& test_case : resource->test_cases) {
                auto dim = raw_dim;
                const auto& base_quantization_str = test_case.first;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestBuildIndex(index, dataset, true);

                const int64_t num_queries = 3;
                const float radius = 0.5F;
                const int64_t limited_size = 10;

                const HGraphMultiQueryInput queries(dataset->query_, num_queries);
                auto multi_query = queries.Rows(0, num_queries);

                auto multi_result =
                    index->RangeSearch(multi_query, radius, search_param_str, limited_size);
                REQUIRE_FALSE(multi_result.has_value());
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Multi-Query Range Search",
                     "[ft][search][hgraph]",
                     test_hgraph_multi_query_range_search)

TEST_CASE("(PR) HGraph Batch SearchWithRequest layout and restore", "[ft][hgraph][pr][batch]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 128;
    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 5;
    constexpr int64_t padding_label = -1;
    constexpr auto metric = "l2";
    HGraphTestIndex::HGraphBuildParam build_param(metric, dim, "fp32");
    const auto params = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);
    // Batched queries are a public capability and must be discoverable by callers.
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));
    auto query = vsag::Dataset::Make();
    query->NumElements(query_count)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.query_ = query;
    request.topk_ = topk;
    request.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    const auto check_batch = [&](const vsag::IndexPtr& target) {
        auto result = target->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetNumElements() == query_count);
        REQUIRE(result.value()->GetDim() == topk);
        for (int64_t row = 0; row < query_count; ++row) {
            auto one_query = vsag::Dataset::Make();
            one_query->NumElements(1)
                ->Dim(dim)
                ->Float32Vectors(query->GetFloat32Vectors() + row * dim)
                ->Owner(false);
            auto one_request = request;
            one_request.query_ = one_query;
            auto one = target->SearchWithRequest(one_request);
            REQUIRE(one.has_value());
            REQUIRE(one.value()->GetDim() == topk);
            for (int64_t col = 0; col < topk; ++col) {
                REQUIRE(result.value()->GetIds()[row * topk + col] == one.value()->GetIds()[col]);
                REQUIRE(result.value()->GetDistances()[row * topk + col] ==
                        one.value()->GetDistances()[col]);
            }
        }
    };
    check_batch(index);
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    check_batch(restored);

    const auto check_padding = [&](const vsag::DatasetPtr& result) {
        REQUIRE(result->GetNumElements() == query_count);
        REQUIRE(result->GetDim() == topk);
        for (int64_t i = 0; i < query_count * topk; ++i) {
            REQUIRE(result->GetIds()[i] == padding_label);
            REQUIRE(std::isinf(result->GetDistances()[i]));
        }
    };

    class RelabelFilter : public vsag::Filter {
    public:
        RelabelFilter(vsag::IndexPtr index, int64_t old_label, int64_t new_label)
            : index_(std::move(index)), old_label_(old_label), new_label_(new_label) {
        }
        bool
        CheckValid(int64_t /*id*/) const override {
            if (not updated_) {
                updated_ = true;
                // Publish during the filter callback, before results are packed.
                auto result = index_->UpdateId(old_label_, new_label_);
                update_ok_ = result.has_value() and result.value();
            }
            return true;
        }
        bool
        CheckValid(const char* /*data*/) const override {
            return true;
        }
        float
        ValidRatio() const override {
            return 1.0F;
        }
        vsag::IndexPtr index_;
        int64_t old_label_;
        int64_t new_label_;
        mutable bool updated_ = false;
        mutable bool update_ok_ = false;
    };

    SECTION("filtered rows are padded") {
        request.enable_filter_ = true;
        request.filter_ = std::make_shared<RejectAllFilter>();
        auto result = restored->SearchWithRequest(request);
        REQUIRE(result.has_value());
        check_padding(result.value());
        const auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(statistics["batch_routes"]["hgraph"].GetUint64() +
                    statistics["batch_routes"]["mci"].GetUint64() +
                    statistics["batch_routes"]["hybrid"].GetUint64() +
                    statistics["batch_routes"]["brute_force"].GetUint64() ==
                query_count);
    }
    SECTION("empty index retains rectangular shape") {
        auto empty = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
        auto result = empty->SearchWithRequest(request);
        REQUIRE(result.has_value());
        check_padding(result.value());
    }
    SECTION("active padding label is rejected") {
        const auto old_label = dataset->base_->GetIds()[0];
        auto update = restored->UpdateId(old_label, padding_label);
        REQUIRE(update.has_value());
        REQUIRE(update.value());
        auto result = restored->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("label update during filtering cannot escape as padding") {
        auto filter =
            std::make_shared<RelabelFilter>(restored, dataset->base_->GetIds()[0], padding_label);
        request.enable_filter_ = true;
        request.filter_ = filter;
        auto result = restored->SearchWithRequest(request);
        REQUIRE(filter->updated_);
        REQUIRE(filter->update_ok_);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("ordinary callback relabel with a pinned deletion view") {
        const auto old_label = dataset->base_->GetIds()[0];
        const auto removed_label = dataset->base_->GetIds()[1];
        REQUIRE(restored->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE).value());
        auto filter = std::make_shared<RelabelFilter>(restored, old_label, 999999999);
        request.enable_filter_ = true;
        request.filter_ = filter;
        auto result = restored->SearchWithRequest(request);
        REQUIRE(filter->updated_);
        REQUIRE(filter->update_ok_);
        REQUIRE(result.has_value());
    }
    SECTION("callback relabel into a tombstoned label with a pinned deletion view") {
        const auto old_label = dataset->base_->GetIds()[0];
        const auto removed_label = dataset->base_->GetIds()[1];
        REQUIRE(restored->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE).value());
        auto filter = std::make_shared<RelabelFilter>(restored, old_label, removed_label);
        request.enable_filter_ = true;
        request.filter_ = filter;
        auto result = restored->SearchWithRequest(request);
        REQUIRE(filter->updated_);
        REQUIRE(filter->update_ok_);
        REQUIRE(result.has_value());
        REQUIRE(restored->CheckIdExist(removed_label));
        REQUIRE_FALSE(restored->CheckIdExist(old_label));
    }
    SECTION("null query on a populated index reports invalid argument") {
        request.query_ = nullptr;
        auto result = restored->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("(PR) HGraph Batch KNN preserves partially filtered rows",
          "[ft][hgraph][pr][batch][filter]") {
    constexpr int64_t dim = 4;
    constexpr int64_t base_count = 16;
    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 5;
    constexpr std::array<int64_t, 3> admitted_ids{101, 104, 109};
    constexpr auto admitted_count = static_cast<int64_t>(admitted_ids.size());
    class SelectiveFilter : public vsag::Filter {
    public:
        explicit SelectiveFilter(std::array<int64_t, admitted_count> ids) : ids_(ids) {
        }

        bool
        CheckValid(int64_t id) const override {
            return std::find(ids_.begin(), ids_.end(), id) != ids_.end();
        }
        float
        ValidRatio() const override {
            return static_cast<float>(ids_.size()) / base_count;
        }

    private:
        const std::array<int64_t, admitted_count> ids_;
    };

    std::array<int64_t, base_count> ids{};
    std::array<float, base_count * dim> vectors{};
    for (int64_t i = 0; i < base_count; ++i) {
        ids[i] = 100 + i;
        vectors[i * dim] = 4 * i;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(base_count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    const auto build_params = fmt::format(R"({{
        "dtype":"float32", "metric_type":"l2", "dim":{},
        "index_param":{{"base_quantization_type":"fp32","max_degree":8,"ef_construction":32}}
    }})",
                                          dim);
    const auto created = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(created.has_value());
    const auto& index = created.value();
    REQUIRE(index->CheckFeature(vsag::SUPPORT_BATCH_SEARCH));
    REQUIRE(index->Build(base).has_value());

    std::array<float, query_count * dim> queries{5, 0, 0, 0, 35, 0, 0, 0};
    const auto query_rows = [&](int64_t first_row, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Float32Vectors(queries.data() + first_row * dim)
            ->Owner(false);
    };
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.query_ = query_rows(0, query_count);
    request.topk_ = topk;
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<SelectiveFilter>(admitted_ids);
    // Force exact filtered search so this checks layout, not approximate recall.
    request.params_str_ = R"({"hgraph":{"ef_search":32,"brute_force_threshold":1.0}})";
    const auto batch = index->SearchWithRequest(request);
    REQUIRE(batch.has_value());
    REQUIRE(batch.value()->GetNumElements() == query_count);
    REQUIRE(batch.value()->GetDim() == topk);

    // The same eligible labels rank differently for each query row.
    constexpr int64_t expected_ids[query_count][admitted_count]{{101, 104, 109}, {109, 104, 101}};
    constexpr float expected_l2[query_count][admitted_count]{{1, 121, 961}, {1, 361, 961}};
    for (int64_t row = 0; row < query_count; ++row) {
        CAPTURE(row);
        auto single_request = request;
        single_request.query_ = query_rows(row, 1);
        const auto single = index->SearchWithRequest(single_request);
        REQUIRE(single.has_value());
        REQUIRE(single.value()->GetNumElements() == 1);
        REQUIRE(single.value()->GetDim() == admitted_count);
        for (int64_t col = 0; col < topk; ++col) {
            CAPTURE(col);
            const auto offset = row * topk + col;
            if (col < admitted_count) {
                REQUIRE(batch.value()->GetIds()[offset] == expected_ids[row][col]);
                REQUIRE(batch.value()->GetDistances()[offset] == expected_l2[row][col]);
                REQUIRE(batch.value()->GetIds()[offset] == single.value()->GetIds()[col]);
                REQUIRE(batch.value()->GetDistances()[offset] ==
                        single.value()->GetDistances()[col]);
            } else {
                REQUIRE(batch.value()->GetIds()[offset] == -1);
                REQUIRE(batch.value()->GetDistances()[offset] ==
                        std::numeric_limits<float>::infinity());
            }
        }
    }
}
