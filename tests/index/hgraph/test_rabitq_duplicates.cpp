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
#include <cmath>
#include <iterator>
#include <memory>
#include <sstream>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "index/hgraph/rabitq_test_fixture.h"
#include "vsag/filter.h"

namespace {

class OnlyLabelFilter final : public vsag::Filter {
public:
    explicit OnlyLabelFilter(int64_t label) : label_(label) {
    }

    bool
    CheckValid(int64_t label) const override {
        return label == label_;
    }

    float
    ValidRatio() const override {
        return 1.0F;
    }

private:
    int64_t label_;
};

}  // namespace

TEST_CASE("HGraph fused RaBitQ split trailing duplicate label round trip",
          "[ft][rabitq_split][hgraph][fused][duplicate][serialize]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 64;
    constexpr int64_t topk = 10;

    auto param_json = FusedSplitBuildConfig("l2", dim, 1, 7, 4);
    param_json["index_param"]["support_duplicate"].SetBool(true);
    const auto param = param_json.Dump();

    auto source = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    std::vector<int64_t> labels(source->base_->GetIds(), source->base_->GetIds() + base_count);
    const int64_t skipped_label = labels.back();
    const int64_t duplicate_label = labels[base_count - 2];
    labels.back() = duplicate_label;
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(labels.data())
        ->Float32Vectors(source->base_->GetFloat32Vectors())
        ->Owner(false);

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value() == std::vector<int64_t>{duplicate_label});
    const uint64_t graph_count = index->GetNumElements();
    REQUIRE(graph_count == base_count - 1);
    REQUIRE(graph_count <= base_count);
    REQUIRE(index->CheckIdExist(duplicate_label));
    REQUIRE_FALSE(index->CheckIdExist(skipped_label));

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(source->base_->GetFloat32Vectors() + (base_count - 2) * dim)
        ->Owner(false);
    auto expected = index->KnnSearch(query, topk, kSplitSearchParam);
    REQUIRE(expected.has_value());
    REQUIRE(expected.value()->GetDim() == topk);
    REQUIRE(expected.value()->GetIds()[0] == duplicate_label);

    auto require_same_semantics = [&](const TestIndex::IndexPtr& restored) {
        REQUIRE(restored->GetNumElements() == graph_count);
        REQUIRE(restored->CheckIdExist(duplicate_label));
        REQUIRE_FALSE(restored->CheckIdExist(skipped_label));
        auto actual = restored->KnnSearch(query, topk, kSplitSearchParam);
        REQUIRE(actual.has_value());
        REQUIRE(actual.value()->GetDim() == topk);
        REQUIRE(actual.value()->GetIds()[0] == duplicate_label);
        for (int64_t i = 0; i < topk; ++i) {
            REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
            REQUIRE(std::abs(actual.value()->GetDistances()[i] -
                             expected.value()->GetDistances()[i]) <= 2e-6F);
        }
    };

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto ordinary_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    REQUIRE(ordinary_restored->Deserialize(binary.value()).has_value());
    require_same_semantics(ordinary_restored);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto streaming_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    std::stringstream deserialize_stream(stream.str());
    REQUIRE(streaming_restored->DeserializeStreaming(deserialize_stream).has_value());
    require_same_semantics(streaming_restored);
}

TEST_CASE("HGraph fused RaBitQ split preserves trailing vector aliases",
          "[ft][rabitq_split][hgraph][fused][duplicate][serialize]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 64;
    constexpr int64_t duplicate_count = 3;

    auto param_json = FusedSplitBuildConfig("l2", dim, 1, 7, 1);
    param_json["index_param"]["support_duplicate"].SetBool(true);
    const auto param = param_json.Dump();

    auto source = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    std::vector<float> vectors(source->base_->GetFloat32Vectors(),
                               source->base_->GetFloat32Vectors() + base_count * dim);
    std::copy_n(vectors.data(), dim, vectors.data() + (base_count - 2) * dim);
    std::copy_n(vectors.data(), dim, vectors.data() + (base_count - 1) * dim);
    std::vector<int64_t> labels(source->base_->GetIds(), source->base_->GetIds() + base_count);
    const std::vector<int64_t> duplicate_labels = {
        labels.front(), labels[base_count - 2], labels.back()};
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(labels.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    REQUIRE(index->GetNumElements() == base_count);

    auto require_duplicate_semantics = [&](const TestIndex::IndexPtr& restored,
                                           uint32_t ef_search) {
        const auto search_param = fmt::format(
            R"({{"hgraph":{{"ef_search":{},"rabitq_one_bit_search":true}}}})", ef_search);
        auto result = restored->KnnSearch(query, duplicate_count, search_param);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == duplicate_count);
        std::vector<int64_t> result_labels(result.value()->GetIds(),
                                           result.value()->GetIds() + duplicate_count);
        for (const auto label : duplicate_labels) {
            REQUIRE(std::find(result_labels.begin(), result_labels.end(), label) !=
                    result_labels.end());
        }

        auto alias_only = std::make_shared<OnlyLabelFilter>(duplicate_labels.back());
        auto filtered = restored->KnnSearch(query, 1, search_param, alias_only);
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetDim() == 1);
        REQUIRE(filtered.value()->GetIds()[0] == duplicate_labels.back());

        auto alias_distance = restored->CalcDistanceById(vectors.data(), duplicate_labels.back());
        REQUIRE(alias_distance.has_value());
        REQUIRE(std::isfinite(alias_distance.value()));
        const float distance_tolerance = 2e-5F * std::max(1.0F, std::fabs(alias_distance.value()));
        for (int64_t i = 0; i < duplicate_count; ++i) {
            REQUIRE(std::fabs(result.value()->GetDistances()[i] - alias_distance.value()) <=
                    distance_tolerance);
        }
        REQUIRE(std::fabs(filtered.value()->GetDistances()[0] - alias_distance.value()) <=
                distance_tolerance);

        vsag::IteratorContext* iterator_context = nullptr;
        vsag::FilterPtr iterator_filter = nullptr;
        auto iterator_result = restored->KnnSearch(
            query, duplicate_count, search_param, iterator_filter, iterator_context, false);
        REQUIRE(iterator_result.has_value());
        REQUIRE(iterator_result.value()->GetDim() == duplicate_count);
        std::vector<int64_t> iterator_labels(iterator_result.value()->GetIds(),
                                             iterator_result.value()->GetIds() + duplicate_count);
        for (const auto label : duplicate_labels) {
            REQUIRE(std::find(iterator_labels.begin(), iterator_labels.end(), label) !=
                    iterator_labels.end());
        }
        delete iterator_context;
    };

    require_duplicate_semantics(index, 20);
    require_duplicate_semantics(index, 80);

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto ordinary_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    REQUIRE(ordinary_restored->Deserialize(binary.value()).has_value());
    require_duplicate_semantics(ordinary_restored, 20);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto streaming_restored = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    std::stringstream deserialize_stream(stream.str());
    REQUIRE(streaming_restored->DeserializeStreaming(deserialize_stream).has_value());
    require_duplicate_semantics(streaming_restored, 80);
}

TEST_CASE("HGraph fused RaBitQ split expands a sole representative and its aliases",
          "[ft][rabitq_split][hgraph][fused][duplicate][search]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 3;

    auto param_json = FusedSplitBuildConfig("l2", dim, 2, 6, 1);
    param_json["index_param"]["support_duplicate"].SetBool(true);
    param_json["index_param"]["duplicate_distance_threshold"].SetFloat(1.0F);
    const auto param = param_json.Dump();

    std::vector<float> vectors(base_count * dim);
    for (int64_t d = 0; d < dim; ++d) {
        vectors[d] = static_cast<float>((d * 17) % 29) * 0.125F;
    }
    for (int64_t d = 0; d < dim; ++d) {
        vectors[dim + d] = vectors[d] + static_cast<float>((d % 3) + 1) * 0.005F;
        vectors[2 * dim + d] = vectors[d] - static_cast<float>((d % 5) + 1) * 0.008F;
    }
    std::vector<int64_t> labels = {100, 200, 300};
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(labels.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);

    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto build_result = index->Build(base);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    REQUIRE(index->GetNumElements() == base_count);

    const auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["duplicate_ratio"].GetFloat() > 0.6F);

    std::vector<float> expected_distances;
    expected_distances.reserve(base_count);
    for (const auto label : labels) {
        auto distance = index->CalcDistanceById(vectors.data(), label);
        REQUIRE(distance.has_value());
        REQUIRE(std::isfinite(distance.value()));
        expected_distances.push_back(distance.value());
    }
    REQUIRE(std::fabs(expected_distances.front() - expected_distances.back()) > 1e-4F);
    const auto expected_distance = [&](int64_t label) {
        const auto found = std::find(labels.begin(), labels.end(), label);
        return expected_distances[static_cast<uint64_t>(std::distance(labels.begin(), found))];
    };

    auto require_result = [&](const vsag::DatasetPtr& result,
                              const std::vector<int64_t>& expected_labels) {
        REQUIRE(result != nullptr);
        REQUIRE(result->GetDim() == static_cast<int64_t>(expected_labels.size()));
        std::vector<int64_t> actual_labels(result->GetIds(), result->GetIds() + result->GetDim());
        std::sort(actual_labels.begin(), actual_labels.end());
        auto sorted_expected = expected_labels;
        std::sort(sorted_expected.begin(), sorted_expected.end());
        REQUIRE(actual_labels == sorted_expected);
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            const auto distance = expected_distance(result->GetIds()[i]);
            const float tolerance = 2e-5F * std::max(1.0F, std::fabs(distance));
            REQUIRE(std::fabs(result->GetDistances()[i] - distance) <= tolerance);
        }
    };

    const auto single_search_param = R"({"hgraph":{"ef_search":3,"rabitq_one_bit_search":true}})";
    const auto parallel_search_param = R"({
        "hgraph":{
            "ef_search":3,
            "rabitq_one_bit_search":true,
            "parallelism":2
        }
    })";
    auto alias_only = std::make_shared<OnlyLabelFilter>(labels.back());

    for (const auto* search_param : {single_search_param, parallel_search_param}) {
        auto knn = index->KnnSearch(query, base_count, search_param);
        REQUIRE(knn.has_value());
        require_result(knn.value(), labels);

        auto filtered_knn = index->KnnSearch(query, 1, search_param, alias_only);
        REQUIRE(filtered_knn.has_value());
        require_result(filtered_knn.value(), {labels.back()});

        const auto max_distance =
            *std::max_element(expected_distances.begin(), expected_distances.end());
        const float radius = max_distance + 2e-5F * std::max(1.0F, std::fabs(max_distance));
        auto range = index->RangeSearch(query, radius, search_param);
        REQUIRE(range.has_value());
        require_result(range.value(), labels);

        auto filtered_range = index->RangeSearch(query, radius, search_param, alias_only);
        REQUIRE(filtered_range.has_value());
        require_result(filtered_range.value(), {labels.back()});
    }

    for (const bool one_bit_search : {false, true}) {
        const auto iterator_search_param = fmt::format(
            R"({{"hgraph":{{"ef_search":3,"rabitq_one_bit_search":{}}}}})", one_bit_search);
        vsag::IteratorContext* iterator_context = nullptr;
        vsag::FilterPtr iterator_filter = nullptr;
        std::vector<int64_t> iterator_labels;
        for (uint64_t i = 0; i < base_count; ++i) {
            auto page = index->KnnSearch(query,
                                         1,
                                         iterator_search_param,
                                         iterator_filter,
                                         iterator_context,
                                         i + 1 == base_count);
            REQUIRE(page.has_value());
            REQUIRE(page.value()->GetDim() == 1);
            iterator_labels.push_back(page.value()->GetIds()[0]);
            const auto distance = expected_distance(page.value()->GetIds()[0]);
            const float tolerance = 2e-5F * std::max(1.0F, std::fabs(distance));
            REQUIRE(std::fabs(page.value()->GetDistances()[0] - distance) <= tolerance);
        }
        std::sort(iterator_labels.begin(), iterator_labels.end());
        REQUIRE(iterator_labels == labels);
        delete iterator_context;

        iterator_context = nullptr;
        auto filtered_page =
            index->KnnSearch(query, 1, iterator_search_param, alias_only, iterator_context, false);
        REQUIRE(filtered_page.has_value());
        require_result(filtered_page.value(), {labels.back()});
        delete iterator_context;
    }
}
