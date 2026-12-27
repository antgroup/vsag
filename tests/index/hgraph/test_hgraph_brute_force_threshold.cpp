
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
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "functest.h"
#include "index/hgraph/hgraph_test_fixture.h"

namespace {

class ModuloFilter : public vsag::Filter {
public:
    ModuloFilter(int64_t modulus, int64_t residue, float valid_ratio)
        : modulus_(modulus), residue_(residue), valid_ratio_(valid_ratio) {
    }

    bool
    CheckValid(int64_t id) const override {
        return (id % modulus_) == residue_;
    }

    float
    ValidRatio() const override {
        return valid_ratio_;
    }

private:
    int64_t modulus_;
    int64_t residue_;
    float valid_ratio_;
};

// Owns the buffers borrowed by both Dataset objects. Keep it alive through search.
struct FallbackInput {
    FallbackInput(int64_t dim, int64_t count, uint32_t seed)
        : dim(dim), count(count), vectors(count * dim), ids(count), query_vector(dim) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        for (int64_t i = 0; i < count; ++i) {
            ids[i] = i;
            for (int64_t j = 0; j < dim; ++j) {
                vectors[i * dim + j] = dist(rng);
            }
        }
        for (auto& value : query_vector) {
            value = dist(rng);
        }
    }

    vsag::DatasetPtr
    Base() const {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);
    }

    vsag::DatasetPtr
    Query() const {
        return vsag::Dataset::Make()
            ->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(query_vector.data())
            ->Owner(false);
    }

    vsag::IndexPtr
    CreateIndex(const std::string& graph_type, int64_t max_degree, int64_t ef_construction) const {
        const auto params = fmt::format(R"({{
            "dtype":"float32", "metric_type":"l2", "dim":{},
            "index_param":{{"base_quantization_type":"fp32", "max_degree":{},
            "ef_construction":{}, "use_reorder":false}}
        }})",
                                        dim,
                                        max_degree,
                                        ef_construction);
        auto result =
            vsag::Factory::CreateIndex("hgraph", fixtures::WithHGraphGraphType(params, graph_type));
        REQUIRE(result.has_value());
        return std::move(result.value());
    }

    int64_t dim;
    int64_t count;
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    std::vector<float> query_vector;
};

std::string
SearchParameters(int64_t ef_search, std::optional<float> threshold = std::nullopt) {
    if (threshold.has_value()) {
        return fmt::format(
            R"({{"hgraph":{{"ef_search":{},"brute_force_threshold":{}}}}})", ef_search, *threshold);
    }
    return fmt::format(R"({{"hgraph":{{"ef_search":{}}}}})", ef_search);
}

struct SelectiveFallback {
    static constexpr int64_t dim = 16;
    static constexpr int64_t count = 1000;
    static constexpr uint32_t seed = 20260528u;
    static constexpr int64_t modulus = 50;
    static constexpr int64_t residue = 7;
    static constexpr int64_t topk = 5;
    static constexpr int64_t ef_search = 200;

    const FallbackInput input{dim, count, seed};

    vsag::IndexPtr
    CreateIndex(const std::string& graph_type) const {
        return input.CreateIndex(graph_type, 32, 100);
    }

    std::shared_ptr<ModuloFilter>
    MakeFilter() const {
        return std::make_shared<ModuloFilter>(modulus, residue, 1.0F / modulus);
    }
};

}  // namespace

TEST_CASE("(PR) HGraph brute_force_threshold", "[ft][hgraph][pipnn][pr][brute_force_threshold]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const SelectiveFallback scenario;
    const auto& input = scenario.input;
    const auto index = scenario.CreateIndex(graph_type);
    REQUIRE(index->Build(input.Base()).has_value());
    const auto query = input.Query();
    const auto filter = scenario.MakeFilter();
    const auto topk = scenario.topk;

    auto search_param_graph = SearchParameters(scenario.ef_search);
    auto search_param_brute = SearchParameters(scenario.ef_search, 0.5F);

    auto res_graph = index->KnnSearch(query, topk, search_param_graph, filter);
    auto res_brute = index->KnnSearch(query, topk, search_param_brute, filter);

    REQUIRE(res_graph.has_value());
    REQUIRE(res_brute.has_value());
    REQUIRE(res_brute.value()->GetDim() == topk);

    // Independent reference: scan all base ids that pass the filter, compute L2.
    std::vector<std::pair<float, int64_t>> reference;
    for (int64_t i = 0; i < input.count; ++i) {
        if ((i % scenario.modulus) != scenario.residue) {
            continue;
        }
        float d = 0.0F;
        for (int64_t j = 0; j < input.dim; ++j) {
            float diff = input.vectors[i * input.dim + j] - input.query_vector[j];
            d += diff * diff;
        }
        reference.emplace_back(d, input.ids[i]);
    }
    std::sort(reference.begin(), reference.end());
    REQUIRE(static_cast<int64_t>(reference.size()) >= topk);

    const auto* brute_ids = res_brute.value()->GetIds();
    const auto* brute_dists = res_brute.value()->GetDistances();
    for (int64_t k = 0; k < topk; ++k) {
        REQUIRE(brute_ids[k] == reference[k].second);
        REQUIRE(std::abs(brute_dists[k] - reference[k].first) < 1e-5F);
    }
}

TEST_CASE("(PR) HGraph brute_force_threshold default is no-op",
          "[ft][hgraph][pipnn][pr][brute_force_threshold]") {
    constexpr int64_t dim = 8;
    constexpr int64_t base_count = 200;
    constexpr int64_t topk = 3;

    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const FallbackInput input(dim, base_count, 42);
    const auto index = input.CreateIndex(graph_type, 16, 64);
    REQUIRE(index->Build(input.Base()).has_value());
    const auto query = input.Query();

    auto baseline = index->KnnSearch(query, topk, SearchParameters(64));
    auto with_zero = index->KnnSearch(query, topk, SearchParameters(64, 0.0F));
    REQUIRE(baseline.has_value());
    REQUIRE(with_zero.has_value());
    REQUIRE(baseline.value()->GetDim() == topk);
    REQUIRE(baseline.value()->GetDim() == with_zero.value()->GetDim());
    for (int64_t k = 0; k < baseline.value()->GetDim(); ++k) {
        REQUIRE(baseline.value()->GetIds()[k] == with_zero.value()->GetIds()[k]);
        REQUIRE(std::abs(baseline.value()->GetDistances()[k] -
                         with_zero.value()->GetDistances()[k]) < 1e-6F);
    }

    auto large_ef = index->KnnSearch(query, topk, SearchParameters(1001));
    REQUIRE(large_ef.has_value());
    REQUIRE(large_ef.value()->GetDim() == topk);

    auto zero_ef = index->KnnSearch(query, topk, SearchParameters(0));
    auto negative_ef = index->KnnSearch(query, topk, SearchParameters(-1));
    REQUIRE_FALSE(zero_ef.has_value());
    REQUIRE_FALSE(negative_ef.has_value());
}

TEST_CASE("(PR) HGraph brute_force_threshold zero is no-op with selective filter",
          "[ft][hgraph][pipnn][pr][brute_force_threshold]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const SelectiveFallback scenario;
    const auto& input = scenario.input;
    const auto index = scenario.CreateIndex(graph_type);
    REQUIRE(index->Build(input.Base()).has_value());
    const auto query = input.Query();
    const auto filter = scenario.MakeFilter();
    const auto topk = scenario.topk;
    const auto ef_search = scenario.ef_search;
    const auto eligible = std::count_if(
        input.ids.begin(), input.ids.end(), [&](int64_t id) { return filter->CheckValid(id); });
    REQUIRE(eligible >= topk);
    REQUIRE(eligible < input.count);

    const auto omitted = index->KnnSearch(query, topk, SearchParameters(ef_search), filter);
    const auto zero = index->KnnSearch(query, topk, SearchParameters(ef_search, 0.0F), filter);
    REQUIRE(omitted.has_value());
    REQUIRE(zero.has_value());
    REQUIRE(omitted.value()->GetNumElements() == 1);
    REQUIRE(zero.value()->GetNumElements() == 1);
    REQUIRE(omitted.value()->GetDim() == topk);
    REQUIRE(zero.value()->GetDim() == topk);
    for (int64_t rank = 0; rank < topk; ++rank) {
        CAPTURE(rank);
        const auto id = omitted.value()->GetIds()[rank];
        REQUIRE(filter->CheckValid(id));
        REQUIRE(zero.value()->GetIds()[rank] == id);
        REQUIRE(zero.value()->GetDistances()[rank] == omitted.value()->GetDistances()[rank]);
    }
}
