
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
#include <array>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "algorithm/simq/simq_utils.h"
#include "simq_test_fixture.h"
#include "typing.h"
#include "vsag/vsag.h"

using namespace vsag;
using namespace fixtures::simq;

namespace {

struct SimqSearchStats {
    uint64_t dist_cmp{0};
    uint64_t coarse_dist_cmp{0};
    uint64_t coarse_probe_count{0};
    uint64_t coarse_candidate_count{0};
    uint64_t rerank_candidate_count{0};
    uint64_t filtered_candidate_count{0};
    uint64_t result_count{0};
    std::string limited_size_applied;
};

static uint64_t
parse_u64(const std::string& value) {
    REQUIRE(!value.empty());
    return std::strtoull(value.c_str(), nullptr, 10);
}

static SimqSearchStats
get_simq_search_stats(const vsag::DatasetPtr& result) {
    REQUIRE(result->GetStatistics() != "{}");
    auto values = result->GetStatistics({"dist_cmp",
                                         "simq_coarse_dist_cmp",
                                         "simq_coarse_probe_count",
                                         "simq_coarse_candidate_count",
                                         "simq_rerank_candidate_count",
                                         "simq_filtered_candidate_count",
                                         "simq_result_count",
                                         "simq_limited_size_applied"});
    REQUIRE(values.size() == 8);

    SimqSearchStats stats;
    stats.dist_cmp = parse_u64(values[0]);
    stats.coarse_dist_cmp = parse_u64(values[1]);
    stats.coarse_probe_count = parse_u64(values[2]);
    stats.coarse_candidate_count = parse_u64(values[3]);
    stats.rerank_candidate_count = parse_u64(values[4]);
    stats.filtered_candidate_count = parse_u64(values[5]);
    stats.result_count = parse_u64(values[6]);
    stats.limited_size_applied = values[7];
    return stats;
}

static void
require_simq_search_stats(const vsag::DatasetPtr& result) {
    auto stats = get_simq_search_stats(result);
    REQUIRE(stats.dist_cmp > 0);
    REQUIRE(stats.coarse_dist_cmp > 0);
    REQUIRE(stats.coarse_probe_count > 0);
    REQUIRE(stats.coarse_candidate_count >= stats.rerank_candidate_count);
    REQUIRE(stats.rerank_candidate_count >= stats.dist_cmp);
    REQUIRE(stats.result_count == static_cast<uint64_t>(result->GetDim()));
}

}  // namespace

TEST_CASE("SIMQ distance ordering places NaN after finite results", "[simq][threshold]") {
    std::vector<std::pair<float, InnerIdType>> results = {
        {2.0F, 0}, {0.0F, 1}, {std::numeric_limits<float>::quiet_NaN(), 2}, {1.0F, 3}};
    std::sort(results.begin(), results.end(), simq_distance_less);
    REQUIRE(results[0].first == 0.0F);
    REQUIRE(results[1].first == 1.0F);
    REQUIRE(results[2].first == 2.0F);
    REQUIRE(std::isnan(results[3].first));
}

TEST_CASE("SIMQ: one centroid counts nested HGraph entry point", "[simq][statistics]") {
    TempFile tmp;
    std::array<float, SIMQ_DIM> vector{};
    vector[0] = 1.0F;
    MultiVector base_mv{1, vector.data()};
    int64_t id = 7;
    auto base = borrow_multivector_rows(SIMQ_DIM, &base_mv, 1, &id);
    auto query = borrow_multivector_rows(SIMQ_DIM, &base_mv, 1);
    const auto search_param = make_search_param(1, 1);

    auto created = Factory::CreateIndex("simq", make_build_param(tmp.path, 1.0F, 4, 2, 1, 1));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(base).has_value());

    auto require_statistics = [](const DatasetPtr& result) {
        auto statistics = JsonType::Parse(result->GetStatistics());
        REQUIRE(statistics["simq_coarse_dist_cmp"].GetUint64() == 1);
        REQUIRE(statistics["distance_evaluations_by_phase"]["routing"].GetUint64() == 1);
        REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() == 1);
        REQUIRE(statistics["distance_evaluations"].GetUint64() == 2);
        REQUIRE(statistics["distance_evaluations_by_backend"]["fp32"].GetUint64() == 2);
        REQUIRE(statistics["complete"].GetBool());
    };

    auto searched = index->KnnSearch(query, 1, search_param, FilterPtr{});
    REQUIRE(searched.has_value());
    require_statistics(searched.value());

    auto ranged = index->RangeSearch(query, 1.0F, search_param, FilterPtr{});
    REQUIRE(ranged.has_value());
    require_statistics(ranged.value());
}

TEST_CASE("SIMQ: dataset generation stats", "[simq][dataset]") {
    auto ds = generate_dataset();
    INFO("Base docs    : " << BASE_DOCS);
    INFO("Doc tokens   : " << DOC_TOKENS);
    INFO("Total tokens : " << BASE_DOCS * DOC_TOKENS);
    INFO("Query docs   : " << QUERY_DOCS);
    INFO("Query tokens : " << QUERY_TOKENS);
    INFO("Dim          : " << SIMQ_DIM);

    REQUIRE(ds.base_mvs.size() == BASE_DOCS);
    REQUIRE(ds.query_mvs.size() == QUERY_DOCS);
    REQUIRE(ds.gt_ids.size() == QUERY_DOCS);
    REQUIRE(ds.gt_ids[0].size() == static_cast<size_t>(TOP_K));

    // Spot-check: ground-truth scores should be descending
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        for (int k = 1; k < TOP_K; ++k) {
            REQUIRE(ds.gt_scores[q][k - 1] >= ds.gt_scores[q][k] - 1e-5f);
        }
    }
    SUCCEED("Dataset generated and ground truth looks sane.");
}

TEST_CASE("SIMQ: build and knn search recall", "[simq][build][search]") {
    auto ds = generate_dataset();
    TempFile tmp;

    // ~80 clusters (sqrt(8000)); coarse_k=10 per token → 4×10=40 probes / 80 = 50% coverage
    auto build_param = make_build_param(tmp.path);
    auto search_param = make_search_param();

    // Create index
    auto result = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(result.has_value());
    auto index = result.value();
    REQUIRE(index->GetIndexType() == vsag::IndexType::SIMQ);

    // Build
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());
    REQUIRE(index->GetNumElements() == static_cast<int64_t>(BASE_DOCS));

    // KNN search
    float total_recall = 0.0f;
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        auto one_query = ds.QueryRows(q);

        auto search_result =
            index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(search_result.has_value());
        require_simq_search_stats(search_result.value());

        if (q == 0) {
            auto zero_result = index->KnnSearch(one_query, 0, search_param);
            REQUIRE(zero_result.has_value());
            REQUIRE(zero_result.value()->GetDim() == 0);
            REQUIRE(get_simq_search_stats(zero_result.value()).result_count == 0);

            auto threshold_result = index->KnnSearch(
                one_query, TOP_K, R"({"threshold": -1000000.0, "simq": {"coarse_k": 10}})");
            REQUIRE(threshold_result.has_value());
            REQUIRE(threshold_result.value()->GetDim() == 0);
            auto threshold_stats = get_simq_search_stats(threshold_result.value());
            REQUIRE(threshold_stats.result_count == 0);
        }

        REQUIRE(search_result.value()->GetDim() == TOP_K);
        auto* ret_ids = search_result.value()->GetIds();
        float r = recall_at_k(ret_ids, TOP_K, ds.gt_ids[q].data(), static_cast<int64_t>(TOP_K));
        total_recall += r;
    }

    float mean_recall = total_recall / static_cast<float>(QUERY_DOCS);
    std::cout << "\n[SIMQ] Mean Recall@" << TOP_K << " = " << mean_recall << "  (over "
              << QUERY_DOCS << " queries)\n";

    // SIMQ is an approximate method; 0.5 is a sanity floor for this small dataset
    REQUIRE(mean_recall >= 0.5f);
    SUCCEED("Build and search completed.");
}

TEST_CASE("SIMQ: range search", "[simq][range_search]") {
    auto ds = generate_dataset();
    TempFile tmp;

    auto build_param = make_build_param(tmp.path);
    auto search_param = make_search_param();

    auto r = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r.has_value());
    auto index = r.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    auto one_query = ds.QueryRows(0);

    // Use KNN distances to pick a sensible radius: the worst distance in top-k
    auto knn_result = index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
    REQUIRE(knn_result.has_value());
    require_simq_search_stats(knn_result.value());
    const float* knn_dists = knn_result.value()->GetDistances();
    int64_t knn_n = knn_result.value()->GetDim();
    REQUIRE(knn_n > 0);
    float radius = knn_dists[knn_n - 1];  // worst distance among top-k results

    SECTION("all returned distances are within radius") {
        auto rr = index->RangeSearch(one_query, radius, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(rr.has_value());
        require_simq_search_stats(rr.value());
        int64_t n = rr.value()->GetDim();
        const float* rdists = rr.value()->GetDistances();
        REQUIRE(n >= 1);
        for (int64_t i = 0; i < n; ++i) {
            REQUIRE(rdists[i] <= radius + 1e-5f);
        }
    }

    SECTION("limited_size truncates results") {
        int64_t limited = 3;
        auto rr =
            index->RangeSearch(one_query, radius, search_param, vsag::FilterPtr(nullptr), limited);
        REQUIRE(rr.has_value());
        require_simq_search_stats(rr.value());
        int64_t n = rr.value()->GetDim();
        REQUIRE(n <= limited);
        auto stats = get_simq_search_stats(rr.value());
        REQUIRE(stats.limited_size_applied == "true");
    }
}

TEST_CASE("SIMQ rejects multi-query batch search", "[simq][batch]") {
    auto ds = generate_dataset();
    TempFile tmp;

    auto build_param = make_build_param(tmp.path);
    auto search_param = make_search_param();

    auto r = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r.has_value());
    auto index = r.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    // A batch dataset carrying two distinct queries. SIMQ only evaluates the first
    // multi-vector, so accepting this silently would drop the remaining queries and
    // return a single-query sized result.
    auto batch_query = ds.QueryRows(0, 2);

    SECTION("knn search rejects a batch query") {
        auto result = index->KnnSearch(batch_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("range search rejects a batch query") {
        auto result = index->RangeSearch(batch_query, 1.0f, search_param, vsag::FilterPtr(nullptr));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("single query still works") {
        auto one_query = ds.QueryRows(0);

        auto knn_result =
            index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(knn_result.has_value());
        REQUIRE(knn_result.value()->GetDim() == TOP_K);

        auto range_result =
            index->RangeSearch(one_query, 1.0f, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(range_result.has_value());
    }
}

TEST_CASE("SIMQ: parameter sweep on coarse_k and rerank_k", "[simq][sweep]") {
    auto ds = generate_dataset();
    TempFile tmp;

    // ~80 clusters; each query token probes coarse_k centers; 4 tokens total
    auto build_param = make_build_param(tmp.path);

    auto r = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r.has_value());
    auto index = r.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    struct Combo {
        int64_t ck;
        int64_t rk;
        float floor;
    };
    // coarse_k=5  → 4×5=20/80 = 25% cluster coverage → modest recall
    // coarse_k=10 → 4×10=40/80 = 50% cluster coverage → good recall
    // coarse_k=20 → 4×20=80/80 = 100% cluster coverage → near-perfect
    std::vector<Combo> combos = {
        {5, 1000, 0.3f},
        {10, 1000, 0.5f},
        {20, 1000, 0.7f},
    };

    std::cout << "\n[SIMQ Sweep] coarse_k / rerank_k → Recall@" << TOP_K << "\n";
    for (auto& c : combos) {
        auto sp = make_search_param(c.ck, c.rk);
        float total = 0.0f;
        for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
            auto one_query = ds.QueryRows(q);

            auto sr = index->KnnSearch(one_query, TOP_K, sp, vsag::FilterPtr(nullptr));
            REQUIRE(sr.has_value());
            REQUIRE(sr.value()->GetDim() == TOP_K);
            total += recall_at_k(sr.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
        }
        float recall = total / static_cast<float>(QUERY_DOCS);
        std::cout << "  coarse_k=" << c.ck << " rerank_k=" << c.rk << "  recall=" << recall << "\n";
        REQUIRE(recall >= c.floor);
    }
}

TEST_CASE("SIMQ GetStats reports doc vector count distribution", "[simq][stats][analyzer]") {
    auto ds = generate_dataset();
    TempFile tmp;

    auto build_param = make_build_param(tmp.path);
    auto result = Factory::CreateIndex("simq", build_param);
    REQUIRE(result.has_value());
    auto index = result.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    auto stats_str = index->GetStats();
    REQUIRE_FALSE(stats_str.empty());
    auto stats = JsonType::Parse(stats_str);

    REQUIRE(stats.Contains("total_count"));
    REQUIRE(stats["total_count"].GetUint64() == BASE_DOCS);

    REQUIRE(stats.Contains("doc_vector_count_distribution"));
    const auto& dist = stats["doc_vector_count_distribution"];

    REQUIRE(dist.Contains("mean"));
    REQUIRE(dist.Contains("p90"));
    REQUIRE(dist.Contains("p99"));
    REQUIRE(dist.Contains("min"));
    REQUIRE(dist.Contains("max"));

    // All docs have DOC_TOKENS token vectors
    float expected = static_cast<float>(DOC_TOKENS);
    REQUIRE(dist["mean"].GetFloat() == expected);
    REQUIRE(dist["p90"].GetFloat() == expected);
    REQUIRE(dist["p99"].GetFloat() == expected);
    REQUIRE(dist["min"].GetInt() == static_cast<int64_t>(DOC_TOKENS));
    REQUIRE(dist["max"].GetInt() == static_cast<int64_t>(DOC_TOKENS));
}
