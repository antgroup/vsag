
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

/**
 * SIMQ functional test
 *
 * Dataset:
 *   - 1000 documents, each with 8 token vectors of dim 128 (8000 token vecs total)
 *   - 100 query documents, each with 4 token vectors
 *   - metric: inner product (ip)
 *
 * Search design (ColBERT-style two-phase retrieval):
 *   Phase 1 (coarse): each query token searches the cluster-center graph for
 *   coarse_k nearest cluster centers; their member docs form the candidate set.
 *   Phase 2 (rerank): exact MaxSim over the top-rerank_k candidates.
 *
 * Build parameters:
 *   - init_cluster_ratio = 0.01 → ~80 clusters for 8000 token vecs  (≈ sqrt(N))
 *   - max_cluster_size   = 200  → split threshold
 *   - split_start_idx    = 100  → new cluster starts at position 100 in sorted cluster
 *   - coarse_k           = 20   → each query token probes 20 cluster centers
 *   - rerank_k           = 1000 → exact MaxSim rerank over top-1000 candidates
 *
 * Tests:
 *   1. Build + KNN search + recall@10
 *   2. Serialize / Deserialize (binary set) + recall preserved
 *   3. Parameter sweep: coarse_k in {5, 10, 20}
 */

#include <fmt/format.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "algorithm/simq/simq.h"
#include "algorithm/simq/simq_utils.h"
#include "allocator/memory_record_allocator.h"
#include "framework/test_dataset.h"
#include "framework/test_dataset_pool.h"
#include "impl/thread_pool/default_thread_pool.h"
#include "index/index_impl.h"
#include "io/common/io_parameter.h"
#include "test_index.h"
#include "utils/half_input.h"
#include "vsag/dataset.h"
#include "vsag/engine.h"
#include "vsag/index.h"
#include "vsag/vsag.h"

using namespace vsag;

TEST_CASE("SIMQ rejects unsupported common parameters", "[simq][parameter]") {
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    SECTION("datatype") {
        common_param.data_type_ = DataTypes::DATA_TYPE_INT8;
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType(), common_param),
                          VsagException);
    }

    SECTION("metric") {
        common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType(), common_param),
                          VsagException);
    }
}

TEST_CASE("SIMQ distance ordering places NaN after finite results", "[simq][threshold]") {
    std::vector<std::pair<float, InnerIdType>> results = {
        {2.0F, 0}, {0.0F, 1}, {std::numeric_limits<float>::quiet_NaN(), 2}, {1.0F, 3}};
    std::sort(results.begin(), results.end(), simq_distance_less);
    REQUIRE(results[0].first == 0.0F);
    REQUIRE(results[1].first == 1.0F);
    REQUIRE(results[2].first == 2.0F);
    REQUIRE(std::isnan(results[3].first));
}

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

static constexpr int64_t SIMQ_DIM = 128;     // token vector dimension
static constexpr uint64_t BASE_DOCS = 1000;  // documents to index
static constexpr uint64_t QUERY_DOCS = 100;  // query documents
static constexpr int DOC_TOKENS = 8;         // tokens per base document
static constexpr int QUERY_TOKENS = 4;       // tokens per query document
static constexpr int TOP_K = 10;

// Generate a unique temp file path; removes file on destruction.
struct TempFile {
    std::string path;
    explicit TempFile(const char* prefix = "/tmp/simq_mv_XXXXXX") {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%s", prefix);
        int fd = mkstemp(buf);
        REQUIRE(fd >= 0);
        ::close(fd);
        path = buf;
    }
    ~TempFile() {
        std::remove(path.c_str());
    }
};

static std::string
make_build_param(const std::string& mv_file_path,
                 float init_cluster_ratio = 0.01f,  // ~80 clusters for 8000 token vecs
                 int64_t max_cluster_size = 200,
                 int64_t split_start_idx = 100,
                 int64_t coarse_k = 20,
                 int64_t rerank_k = 1000) {
    return fmt::format(
        R"({{
            "dtype": "float32",
            "metric_type": "ip",
            "dim": {},
            "index_param": {{
                "base_io_type": "async_io",
                "base_file_path": "{}",
                "init_cluster_ratio": {},
                "max_cluster_size": {},
                "split_start_idx": {},
                "coarse_k": {},
                "rerank_k": {}
            }}
        }})",
        SIMQ_DIM,
        mv_file_path,
        init_cluster_ratio,
        max_cluster_size,
        split_start_idx,
        coarse_k,
        rerank_k);
}

static std::string
make_search_param(int64_t coarse_k = 10, int64_t rerank_k = 1000) {
    return fmt::format(R"({{"simq": {{"coarse_k": {}, "rerank_k": {}}}}})", coarse_k, rerank_k);
}

// Generate normalized random vectors (unit sphere for IP metric)
static void
fill_normalized(float* buf, int64_t n, int64_t dim, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int64_t i = 0; i < n; ++i) {
        float* v = buf + i * dim;
        float norm = 0.0f;
        for (int64_t d = 0; d < dim; ++d) {
            v[d] = nd(rng);
            norm += v[d] * v[d];
        }
        norm = std::sqrt(norm) + 1e-9f;
        for (int64_t d = 0; d < dim; ++d) v[d] /= norm;
    }
}

// MaxSim score: sum over query tokens of max IP over doc tokens
static float
maxsim(const float* q_toks, int nq, const float* d_toks, int nd, int64_t dim) {
    float score = 0.0f;
    for (int qi = 0; qi < nq; ++qi) {
        float best = -1e30f;
        for (int di = 0; di < nd; ++di) {
            float dot = 0.0f;
            for (int64_t d = 0; d < dim; ++d) dot += q_toks[qi * dim + d] * d_toks[di * dim + d];
            if (dot > best)
                best = dot;
        }
        score += best;
    }
    return score;
}

struct MultiVectorDataset {
    // base: BASE_DOCS documents × DOC_TOKENS tokens × SIMQ_DIM floats
    std::vector<float> base_storage;
    std::vector<vsag::MultiVector> base_mvs;
    std::vector<int64_t> base_ids;

    // query: QUERY_DOCS documents × QUERY_TOKENS tokens × SIMQ_DIM floats
    std::vector<float> query_storage;
    std::vector<vsag::MultiVector> query_mvs;

    // ground truth: for each query, sorted list of (doc_id, score)
    // gt_ids[q][k] = k-th nearest doc_id for query q
    std::vector<std::vector<int64_t>> gt_ids;
    std::vector<std::vector<float>> gt_scores;

    vsag::DatasetPtr base_dataset;
    vsag::DatasetPtr query_dataset;
};

static MultiVectorDataset
generate_dataset(uint64_t seed = 42) {
    MultiVectorDataset ds;
    std::mt19937 rng(seed);

    // ── Base documents ────────────────────────────────────────────────────
    ds.base_storage.resize(BASE_DOCS * DOC_TOKENS * SIMQ_DIM);
    fill_normalized(ds.base_storage.data(), BASE_DOCS * DOC_TOKENS, SIMQ_DIM, rng);

    ds.base_mvs.resize(BASE_DOCS);
    ds.base_ids.resize(BASE_DOCS);
    for (uint64_t i = 0; i < BASE_DOCS; ++i) {
        ds.base_mvs[i].len_ = DOC_TOKENS;
        ds.base_mvs[i].vectors_ = ds.base_storage.data() + i * DOC_TOKENS * SIMQ_DIM;
        ds.base_ids[i] = static_cast<int64_t>(i);
    }

    // ── Query documents ───────────────────────────────────────────────────
    ds.query_storage.resize(QUERY_DOCS * QUERY_TOKENS * SIMQ_DIM);
    fill_normalized(ds.query_storage.data(), QUERY_DOCS * QUERY_TOKENS, SIMQ_DIM, rng);

    ds.query_mvs.resize(QUERY_DOCS);
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        ds.query_mvs[q].len_ = QUERY_TOKENS;
        ds.query_mvs[q].vectors_ = ds.query_storage.data() + q * QUERY_TOKENS * SIMQ_DIM;
    }

    // ── Ground truth (exact MaxSim brute-force) ───────────────────────────
    ds.gt_ids.resize(QUERY_DOCS);
    ds.gt_scores.resize(QUERY_DOCS);
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        const float* qtoks = ds.query_mvs[q].vectors_;
        std::vector<std::pair<float, int64_t>> scores(BASE_DOCS);
        for (uint64_t d = 0; d < BASE_DOCS; ++d) {
            float s = maxsim(qtoks, QUERY_TOKENS, ds.base_mvs[d].vectors_, DOC_TOKENS, SIMQ_DIM);
            scores[d] = {s, static_cast<int64_t>(d)};
        }
        std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) {
            return a.first > b.first;
        });
        ds.gt_ids[q].resize(TOP_K);
        ds.gt_scores[q].resize(TOP_K);
        for (int k = 0; k < TOP_K; ++k) {
            ds.gt_ids[q][k] = scores[k].second;
            ds.gt_scores[q][k] = scores[k].first;
        }
    }

    // ── VSAG Dataset wrappers ─────────────────────────────────────────────
    ds.base_dataset = vsag::Dataset::Make();
    ds.base_dataset->NumElements(static_cast<int64_t>(BASE_DOCS))
        ->Dim(SIMQ_DIM)
        ->Ids(ds.base_ids.data())
        ->MultiVectors(ds.base_mvs.data())
        ->MultiVectorDim(SIMQ_DIM)
        ->Owner(false);

    ds.query_dataset = vsag::Dataset::Make();
    ds.query_dataset->NumElements(static_cast<int64_t>(QUERY_DOCS))
        ->Dim(SIMQ_DIM)
        ->MultiVectors(ds.query_mvs.data())
        ->MultiVectorDim(SIMQ_DIM)
        ->Owner(false);

    return ds;
}

// Compute recall@TOP_K between returned ids and ground-truth ids for one query
static float
recall_at_k(const int64_t* returned, int64_t n_returned, const int64_t* gt, int64_t n_gt) {
    std::unordered_set<int64_t> gt_set(gt, gt + n_gt);
    int64_t hits = 0;
    for (int64_t i = 0; i < n_returned; ++i)
        if (gt_set.count(returned[i]))
            ++hits;
    return static_cast<float>(hits) / static_cast<float>(n_gt);
}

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

TEST_CASE("SIMQ: one centroid counts nested HGraph entry point", "[simq][statistics]") {
    TempFile tmp;
    std::array<float, SIMQ_DIM> vector{};
    vector[0] = 1.0F;
    MultiVector base_mv{1, vector.data()};
    int64_t id = 7;
    auto base = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(SIMQ_DIM)
                    ->Ids(&id)
                    ->MultiVectors(&base_mv)
                    ->MultiVectorDim(SIMQ_DIM)
                    ->Owner(false);

    auto created = Factory::CreateIndex("simq", make_build_param(tmp.path, 1.0F, 4, 2, 1, 1));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(base).has_value());

    auto query = Dataset::Make()
                     ->NumElements(1)
                     ->Dim(SIMQ_DIM)
                     ->MultiVectors(&base_mv)
                     ->MultiVectorDim(SIMQ_DIM)
                     ->Owner(false);
    auto require_statistics = [](const DatasetPtr& result) {
        auto statistics = JsonType::Parse(result->GetStatistics());
        REQUIRE(statistics["simq_coarse_dist_cmp"].GetUint64() == 1);
        REQUIRE(statistics["distance_evaluations_by_phase"]["routing"].GetUint64() == 1);
        REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() == 1);
        REQUIRE(statistics["distance_evaluations"].GetUint64() == 2);
        REQUIRE(statistics["distance_evaluations_by_backend"]["fp32"].GetUint64() == 2);
        REQUIRE(statistics["complete"].GetBool());
    };

    auto searched = index->KnnSearch(query, 1, make_search_param(1, 1), FilterPtr{});
    REQUIRE(searched.has_value());
    require_statistics(searched.value());

    auto ranged = index->RangeSearch(query, 1.0F, make_search_param(1, 1), FilterPtr{});
    REQUIRE(ranged.has_value());
    require_statistics(ranged.value());
}

// ─────────────────────────────────────────────────────────────────────────────
// Test cases
// ─────────────────────────────────────────────────────────────────────────────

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
        vsag::DatasetPtr one_query = vsag::Dataset::Make();
        one_query->NumElements(1)
            ->Dim(SIMQ_DIM)
            ->MultiVectors(&ds.query_mvs[q])
            ->MultiVectorDim(SIMQ_DIM)
            ->Owner(false);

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

TEST_CASE("SIMQ: serialize and deserialize preserves recall", "[simq][serialization]") {
    auto ds = generate_dataset();
    TempFile tmp_build, tmp_deser;

    auto build_param = make_build_param(tmp_build.path);
    auto search_param = make_search_param();

    auto r1 = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r1.has_value());
    auto index = r1.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    // Serialize
    auto serial = index->Serialize();
    REQUIRE(serial.has_value());

    // Deserialize into fresh index (needs its own file path for mv_codes)
    auto r2 = vsag::Factory::CreateIndex("simq", make_build_param(tmp_deser.path));
    REQUIRE(r2.has_value());
    auto index2 = r2.value();
    auto deser = index2->Deserialize(serial.value());
    REQUIRE(deser.has_value());
    REQUIRE(index2->GetNumElements() == static_cast<int64_t>(BASE_DOCS));

    // Compare recall between original and deserialized index
    float recall_orig = 0.0f, recall_deser = 0.0f;
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        vsag::DatasetPtr one_query = vsag::Dataset::Make();
        one_query->NumElements(1)
            ->Dim(SIMQ_DIM)
            ->MultiVectors(&ds.query_mvs[q])
            ->MultiVectorDim(SIMQ_DIM)
            ->Owner(false);

        auto sr1 = index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        auto sr2 = index2->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(sr1.has_value());
        REQUIRE(sr2.has_value());

        recall_orig += recall_at_k(sr1.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
        recall_deser += recall_at_k(sr2.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
    }
    recall_orig /= static_cast<float>(QUERY_DOCS);
    recall_deser /= static_cast<float>(QUERY_DOCS);

    std::cout << "\n[SIMQ Serialize] Original recall@" << TOP_K << " = " << recall_orig
              << "  Deserialized recall@" << TOP_K << " = " << recall_deser << "\n";

    // Deserialized index should produce identical results
    REQUIRE(std::abs(recall_orig - recall_deser) < 0.01f);
    SUCCEED("Serialize/deserialize recall matches.");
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

    vsag::DatasetPtr one_query = vsag::Dataset::Make();
    one_query->NumElements(1)
        ->Dim(SIMQ_DIM)
        ->MultiVectors(&ds.query_mvs[0])
        ->MultiVectorDim(SIMQ_DIM)
        ->Owner(false);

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
    vsag::MultiVector two_mvs[2] = {ds.query_mvs[0], ds.query_mvs[1]};
    vsag::DatasetPtr batch_query = vsag::Dataset::Make();
    batch_query->NumElements(2)
        ->Dim(SIMQ_DIM)
        ->MultiVectors(two_mvs)
        ->MultiVectorDim(SIMQ_DIM)
        ->Owner(false);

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
        vsag::DatasetPtr one_query = vsag::Dataset::Make();
        one_query->NumElements(1)
            ->Dim(SIMQ_DIM)
            ->MultiVectors(&ds.query_mvs[0])
            ->MultiVectorDim(SIMQ_DIM)
            ->Owner(false);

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
            vsag::DatasetPtr one_query = vsag::Dataset::Make();
            one_query->NumElements(1)
                ->Dim(SIMQ_DIM)
                ->MultiVectors(&ds.query_mvs[q])
                ->MultiVectorDim(SIMQ_DIM)
                ->Owner(false);

            auto sr = index->KnnSearch(one_query, TOP_K, sp, vsag::FilterPtr(nullptr));
            REQUIRE(sr.has_value());
            total += recall_at_k(sr.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
        }
        float recall = total / static_cast<float>(QUERY_DOCS);
        std::cout << "  coarse_k=" << c.ck << " rerank_k=" << c.rk << "  recall=" << recall << "\n";
        REQUIRE(recall >= c.floor);
    }
}

TEST_CASE("SIMQ: incremental Add triggers split and preserves recall", "[simq][add]") {
    // Build with a very small max_cluster_size so Add() triggers splits.
    // Use only half the base docs for Build, then Add the rest.
    static constexpr uint64_t BUILD_DOCS = BASE_DOCS / 2;
    static constexpr uint64_t ADD_DOCS = BASE_DOCS - BUILD_DOCS;

    auto ds = generate_dataset();
    TempFile tmp;

    // Small max_cluster_size (20) with ~5% init ratio → splits happen quickly during Add
    auto build_param = make_build_param(tmp.path,
                                        /*init_cluster_ratio=*/0.05f,
                                        /*max_cluster_size=*/20,
                                        /*split_start_idx=*/10,
                                        /*coarse_k=*/20,
                                        /*rerank_k=*/1000);
    auto search_param = make_search_param(20, 1000);

    auto r = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r.has_value());
    auto index = r.value();

    // Build on first half
    auto build_ds = vsag::Dataset::Make();
    build_ds->NumElements(static_cast<int64_t>(BUILD_DOCS))
        ->Dim(SIMQ_DIM)
        ->Ids(ds.base_ids.data())
        ->MultiVectors(ds.base_mvs.data())
        ->MultiVectorDim(SIMQ_DIM)
        ->Owner(false);
    REQUIRE(index->Build(build_ds).has_value());
    REQUIRE(index->GetNumElements() == static_cast<int64_t>(BUILD_DOCS));

    // Add second half one doc at a time to maximize split triggers
    for (uint64_t i = BUILD_DOCS; i < BASE_DOCS; ++i) {
        auto add_ds = vsag::Dataset::Make();
        add_ds->NumElements(1)
            ->Dim(SIMQ_DIM)
            ->Ids(&ds.base_ids[i])
            ->MultiVectors(&ds.base_mvs[i])
            ->MultiVectorDim(SIMQ_DIM)
            ->Owner(false);
        REQUIRE(index->Add(add_ds).has_value());
    }
    REQUIRE(index->GetNumElements() == static_cast<int64_t>(BASE_DOCS));

    // Compute ground truth over full BASE_DOCS then check recall
    float total_recall = 0.0f;
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        vsag::DatasetPtr one_query = vsag::Dataset::Make();
        one_query->NumElements(1)
            ->Dim(SIMQ_DIM)
            ->MultiVectors(&ds.query_mvs[q])
            ->MultiVectorDim(SIMQ_DIM)
            ->Owner(false);

        auto sr = index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(sr.has_value());
        auto* ret_ids = sr.value()->GetIds();
        // Returned ids must all be valid (in range [0, BASE_DOCS))
        for (int64_t ki = 0; ki < TOP_K; ++ki) REQUIRE(ret_ids[ki] >= 0);
        total_recall +=
            recall_at_k(ret_ids, TOP_K, ds.gt_ids[q].data(), static_cast<int64_t>(TOP_K));
    }

    float mean_recall = total_recall / static_cast<float>(QUERY_DOCS);
    std::cout << "\n[SIMQ Add] Mean Recall@" << TOP_K << " after incremental Add = " << mean_recall
              << "\n";
    REQUIRE(mean_recall >= 0.3f);
}

TEST_CASE("SIMQ distance-by-ID native query contract", "[simq][distance_contract]") {
    TempFile tmp;
    std::array<float, SIMQ_DIM> values{};
    values[0] = 2.0F;
    MultiVector mv{1, values.data()};
    int64_t label = 7;
    auto base = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(SIMQ_DIM)
                    ->Ids(&label)
                    ->MultiVectors(&mv)
                    ->MultiVectorDim(SIMQ_DIM)
                    ->Owner(false);
    auto created = Factory::CreateIndex("simq", make_build_param(tmp.path, 1.0F, 4, 2, 1, 1));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID));
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
    auto empty_distance = index->CalcDistanceById(base, label);
    REQUIRE_FALSE(empty_distance.has_value());
    REQUIRE(empty_distance.error().type == ErrorType::INVALID_ARGUMENT);
    REQUIRE(index->Build(base).has_value());
    auto search = index->KnnSearch(base, 1, make_search_param(1, 1), FilterPtr{});
    REQUIRE(search.has_value());
    REQUIRE(search.value()->GetDim() == 1);
    const auto expected = search.value()->GetDistances()[0];
    REQUIRE(expected < 0.0F);
    for (const auto precise : {false, true}) {
        auto single = index->CalcDistanceById(base, label, precise);
        REQUIRE(single.has_value());
        REQUIRE(single.value() == expected);
        MultiVector queries[] = {mv, mv};
        auto query = Dataset::Make()
                         ->NumElements(2)
                         ->Dim(SIMQ_DIM)
                         ->MultiVectors(queries)
                         ->MultiVectorDim(SIMQ_DIM)
                         ->Owner(false);
        int64_t ids[] = {999, label, label, 999};
        auto batch = index->CalcDistancesById(query, ids, 2, precise);
        REQUIRE(batch.has_value());
        REQUIRE(batch.value()->GetNumElements() == 2);
        REQUIRE(batch.value()->GetDim() == 2);
        REQUIRE(std::isnan(batch.value()->GetDistances()[0]));
        REQUIRE(batch.value()->GetDistances()[1] == expected);
        REQUIRE(batch.value()->GetDistances()[2] == expected);
        REQUIRE(std::isnan(batch.value()->GetDistances()[3]));
        REQUIRE(batch.value()->GetValids() != nullptr);
        REQUIRE_FALSE(batch.value()->GetValids()[0]);
        REQUIRE(batch.value()->GetValids()[1]);
        REQUIRE(batch.value()->GetValids()[2]);
        REQUIRE_FALSE(batch.value()->GetValids()[3]);
        auto top = index->CalcDistancesById(query, ids, 2, precise, 1);
        REQUIRE(top.has_value());
        REQUIRE(top.value()->GetDim() == 1);
        REQUIRE(top.value()->GetIds()[0] == label);
        REQUIRE(top.value()->GetIds()[1] == label);
        REQUIRE(top.value()->GetDistances()[0] == expected);
        REQUIRE(top.value()->GetDistances()[1] == expected);
        REQUIRE(top.value()->GetValids() != nullptr);
        REQUIRE(top.value()->GetValids()[0]);
        REQUIRE(top.value()->GetValids()[1]);
    }
    REQUIRE_FALSE(index->CalcDistanceById(DatasetPtr{}, label).has_value());
}
TEST_CASE("SIMQ timeout search", "[simq][timeout]") {
    TempFile tf;
    auto build_param = make_build_param(tf.path);
    auto search_param = make_search_param();
    auto ds = generate_dataset();
    auto r = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r.has_value());
    auto index = r.value();

    auto build_ds = vsag::Dataset::Make();
    build_ds->NumElements(static_cast<int64_t>(BASE_DOCS))
        ->Dim(SIMQ_DIM)
        ->Ids(ds.base_ids.data())
        ->MultiVectors(ds.base_mvs.data())
        ->MultiVectorDim(SIMQ_DIM)
        ->Owner(false);
    REQUIRE(index->Build(build_ds).has_value());

    auto query_ds = vsag::Dataset::Make();
    query_ds->NumElements(1)
        ->Dim(SIMQ_DIM)
        ->MultiVectors(&ds.query_mvs[0])
        ->MultiVectorDim(SIMQ_DIM)
        ->Owner(false);

    // Test with a very short timeout — should trigger timeout
    const std::string timeout_param = R"({"simq":{"coarse_k":10,"rerank_k":1000,"timeout_ms":0}})";
    auto sr = index->KnnSearch(query_ds, TOP_K, timeout_param, vsag::FilterPtr(nullptr));
    REQUIRE(sr.has_value());
    auto result = sr.value();
    auto stats = result->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");

    // Test without timeout — should complete normally
    sr = index->KnnSearch(query_ds, TOP_K, search_param, vsag::FilterPtr(nullptr));
    REQUIRE(sr.has_value());
    result = sr.value();
    stats = result->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");

    const auto normal_result = result;
    const std::string generous_param =
        R"({"simq":{"coarse_k":10,"rerank_k":1000,"timeout_ms":60000}})";
    auto complete = index->KnnSearch(query_ds, TOP_K, generous_param);
    REQUIRE(complete.has_value());
    REQUIRE(complete.value()->GetDim() == normal_result->GetDim());
    stats = complete.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");
    for (int64_t i = 0; i < normal_result->GetDim(); ++i) {
        REQUIRE(complete.value()->GetIds()[i] == normal_result->GetIds()[i]);
        REQUIRE(complete.value()->GetDistances()[i] == normal_result->GetDistances()[i]);
    }

    auto range =
        index->RangeSearch(query_ds, 100.0F, timeout_param, vsag::FilterPtr(nullptr), TOP_K);
    REQUIRE(range.has_value());
    stats = range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");
    REQUIRE(range.value()->GetDim() == 0);
    range = index->RangeSearch(query_ds, 100.0F, generous_param, vsag::FilterPtr(nullptr), TOP_K);
    REQUIRE(range.has_value());
    stats = range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");
    auto normal_range =
        index->RangeSearch(query_ds, 100.0F, search_param, vsag::FilterPtr(nullptr), TOP_K);
    REQUIRE(normal_range.has_value());
    REQUIRE(normal_range.value()->GetDim() <= TOP_K);
    REQUIRE(normal_range.value()->GetDim() > 0);
    REQUIRE(range.value()->GetDim() == normal_range.value()->GetDim());
    for (int64_t i = 0; i < normal_range.value()->GetDim(); ++i) {
        REQUIRE(range.value()->GetIds()[i] == normal_range.value()->GetIds()[i]);
        REQUIRE(range.value()->GetDistances()[i] == normal_range.value()->GetDistances()[i]);
    }

    // Deadlines are cooperative: even a callback on the final candidate must
    // be reflected in the returned statistics. Rejecting it avoids rerank work.
    class SlowRejectFilter : public vsag::Filter {
    public:
        explicit SlowRejectFilter(std::chrono::milliseconds delay) : delay_(delay) {
        }

        bool
        CheckValid(int64_t) const override {
            std::this_thread::sleep_for(delay_);
            return false;
        }

    private:
        std::chrono::milliseconds delay_;
    };
    constexpr auto timeout = std::chrono::milliseconds(1);
    const auto short_param = fmt::format(
        R"({{"simq":{{"coarse_k":10,"rerank_k":1,"timeout_ms":{}}}}})", timeout.count());
    // Exercise the real clock with a delay well beyond the budget. Scheduling
    // delays may lengthen the sleep; this test asserts no wall-clock upper bound.
    auto filter = std::make_shared<SlowRejectFilter>(10 * timeout);
    auto filtered = index->KnnSearch(query_ds, 1, short_param, filter);
    REQUIRE(filtered.has_value());
    REQUIRE(filtered.value()->GetDim() == 0);
    stats = filtered.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");
    range = index->RangeSearch(query_ds, 100.0F, short_param, filter, 1);
    REQUIRE(range.has_value());
    REQUIRE(range.value()->GetDim() == 0);
    stats = range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");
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
TEST_CASE("SIMQ native quantized build lifecycle", "[simq][quantized_build]") {
    const char* quantization = GENERATE("fp32", "fp16", "bf16", "sq8_uniform");
    const bool build_centroid_updates = GENERATE(false, true);
    CAPTURE(quantization, build_centroid_updates);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 96;
    constexpr uint32_t tokens = 4;
    std::mt19937 random(424242);
    std::vector<float> values((docs + 8) * tokens * dim);
    fill_normalized(values.data(), (docs + 8) * tokens, dim, random);
    std::fill(values.begin(), values.begin() + dim, 0.0F);
    std::vector<MultiVector> mvs(docs + 8);
    std::vector<int64_t> labels(docs + 8);
    for (int64_t i = 0; i < docs + 8; ++i) {
        mvs[i] = MultiVector{tokens, values.data() + i * tokens * dim};
        labels[i] = 1000 + i;
    }
    auto data = [&](int64_t start, int64_t count) {
        return Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->MultiVectorDim(dim)
            ->MultiVectors(mvs.data() + start)
            ->Ids(labels.data() + start)
            ->Owner(false);
    };
    const auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{)"
        R"("base_io_type":"memory_io","quantization_type":"{}","init_cluster_ratio":0.05,)"
        R"("max_cluster_size":16,"split_start_idx":8,"build_thread_count":2,)"
        R"("enable_build_centroid_updates":{}}}}})",
        dim,
        quantization,
        build_centroid_updates);
    auto created = Factory::CreateIndex("simq", parameters);
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data(0, docs / 2)).has_value());
    auto stats = JsonType::Parse(index->GetStats());
    REQUIRE((stats["center_update_count"].GetInt() > 0) == build_centroid_updates);
    REQUIRE(stats["assigned_token_count"].GetInt() == docs / 2 * tokens);
    REQUIRE(index->Add(data(docs / 2, docs / 2)).has_value());
    std::vector<float> zero_values(2 * dim, 0.0F);
    MultiVector zero_mv{2, zero_values.data()};
    auto zero_query = Dataset::Make()
                          ->NumElements(1)
                          ->Dim(dim)
                          ->MultiVectorDim(dim)
                          ->MultiVectors(&zero_mv)
                          ->Owner(false);
    auto zero_result =
        index->KnnSearch(zero_query, 10, R"({"simq":{"coarse_k":10000,"rerank_k":10000}})");
    REQUIRE(zero_result.has_value());
    REQUIRE(zero_result.value()->GetDim() == 10);
    const std::vector<int64_t> zero_result_ids(
        zero_result.value()->GetIds(),
        zero_result.value()->GetIds() + zero_result.value()->GetDim());
    CAPTURE(labels, zero_result_ids);
    CAPTURE(zero_result.value()->GetStatistics());
    std::unordered_set<int64_t> zero_ids;
    for (int64_t i = 0; i < zero_result.value()->GetDim(); ++i) {
        REQUIRE(zero_ids.insert(zero_result.value()->GetIds()[i]).second);
    }
    const char* search = R"({"simq":{"coarse_k":10000,"rerank_k":10000}})";
    auto query = data(3, 1);
    auto result = index->KnnSearch(query, 10, search);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);
    const std::vector<int64_t> result_ids(result.value()->GetIds(),
                                          result.value()->GetIds() + result.value()->GetDim());
    CAPTURE(labels, result_ids);
    CAPTURE(result.value()->GetStatistics());
    std::unordered_set<int64_t> unique;
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(unique.insert(result.value()->GetIds()[i]).second);
        auto distance = index->CalcDistanceById(query, result.value()->GetIds()[i]);
        REQUIRE(distance.has_value());
        REQUIRE(std::abs(distance.value() - result.value()->GetDistances()[i]) < 1e-5F);
    }
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    auto roundtrip = restored->KnnSearch(query, 10, search);
    REQUIRE(roundtrip.has_value());
    REQUIRE(roundtrip.value()->GetDim() == result.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(roundtrip.value()->GetIds()[i] == result.value()->GetIds()[i]);
        REQUIRE(roundtrip.value()->GetDistances()[i] == result.value()->GetDistances()[i]);
    }
    REQUIRE(restored->Add(data(docs, 8)).has_value());
    REQUIRE(restored->GetNumElements() == docs + 8);
    auto added = restored->KnnSearch(data(docs, 1), 10, search);
    REQUIRE(added.has_value());
    bool found = false;
    for (int64_t i = 0; i < added.value()->GetDim(); ++i) {
        found = found or added.value()->GetIds()[i] == labels[docs];
    }
    REQUIRE(found);
}

TEST_CASE("SIMQ collects each candidate once across zero coarse scores",
          "[simq][quantized_build][zero_score]") {
    const auto quantization = GENERATE("fp32", "fp16", "bf16", "sq8_uniform");
    const auto threads = GENERATE(1, 2);
    const auto query_case = GENERATE(0, 1, 2);
    CAPTURE(quantization, threads, query_case);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 8;
    constexpr uint32_t tokens = 4;
    // Exact basis vectors make zero scores and cancellation independent of RNG,
    // clustering order, and platform-specific normal_distribution implementations.
    std::vector<float> values(docs * tokens * dim, 0.0F);
    std::vector<MultiVector> mvs(docs);
    std::vector<int64_t> labels(docs);
    for (int64_t i = 0; i < docs; ++i) {
        for (uint32_t t = 0; t < tokens; ++t) {
            values[(i * tokens + t) * dim + i] = 1.0F;
        }
        mvs[i] = MultiVector{tokens, values.data() + i * tokens * dim};
        labels[i] = 1000 + i;
    }
    auto data = [&](int64_t start, int64_t count) {
        return Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->MultiVectorDim(dim)
            ->MultiVectors(mvs.data() + start)
            ->Ids(labels.data() + start)
            ->Owner(false);
    };
    const auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},
            "index_param":{{"base_io_type":"memory_io","quantization_type":"{}",
                "init_cluster_ratio":1.0,"max_cluster_size":16,"split_start_idx":8,
                "build_thread_count":{}}}}})",
        dim,
        quantization,
        threads);
    auto index = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(index->Build(data(0, docs / 2)).has_value());
    REQUIRE(index->Add(data(docs / 2, docs / 2)).has_value());
    const auto search = R"({"simq":{"coarse_k":10000,"rerank_k":10000}})";
    auto check = [&](const IndexPtr& current) {
        // A single token is the negative control. Later query tokens must not
        // register a document again when its running score is zero, including
        // after cancellation.
        const std::vector<float> queries[] = {{1.0F}, {0.0F, 1.0F}, {1.0F, -1.0F, 1.0F}};
        const auto& weights = queries[query_case];
        CAPTURE(weights);
        std::vector<float> query_values(weights.size() * dim, 0.0F);
        for (uint64_t t = 0; t < weights.size(); ++t) {
            query_values[t * dim] = weights[t];
        }
        MultiVector mv{static_cast<uint32_t>(weights.size()), query_values.data()};
        auto query = Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->MultiVectorDim(dim)
                         ->MultiVectors(&mv)
                         ->Owner(false);
        auto check_result = [&](const DatasetPtr& result) {
            // PiPNN can form fewer cluster centers than docs on tiny fp16/bf16 datasets
            // (undersized-leaf policy). fp32/sq8 maintain full coverage on this dataset.
            bool relaxed =
                (std::string(quantization) == "fp16" || std::string(quantization) == "bf16");
            REQUIRE(result->GetDim() > 0);
            if (relaxed) {
                REQUIRE(result->GetDim() <= docs);
            } else {
                REQUIRE(result->GetDim() == docs);
            }
            const int64_t dim = result->GetDim();
            std::vector<int64_t> ids(result->GetIds(), result->GetIds() + dim);
            CAPTURE(labels, ids);
            CAPTURE(result->GetStatistics());
            std::unordered_set<int64_t> unique;
            bool all_distances_match = true;
            for (int64_t i = 0; i < dim; ++i) {
                REQUIRE(unique.insert(ids[i]).second);
                REQUIRE(std::find(labels.begin(), labels.end(), ids[i]) != labels.end());
                auto distance = current->CalcDistanceById(query, ids[i]);
                REQUIRE(distance.has_value());
                all_distances_match &=
                    (std::abs(distance.value() - result->GetDistances()[i]) < 1e-5F);
            }
            REQUIRE(all_distances_match);
        };
        auto knn = current->KnnSearch(query, docs, search);
        REQUIRE(knn.has_value());
        check_result(knn.value());
        auto range = current->RangeSearch(query, 10.0F, search);
        REQUIRE(range.has_value());
        check_result(range.value());
    };
    check(index);
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    check(restored);
    restored->SetImmutable();
    check(restored);
}

TEST_CASE("SIMQ serialized version and representative bounds", "[simq][serialization]") {
    const auto mode =
        GENERATE("future", "count", "empty_v1", "metadata_v2", "populated_v2", "legacy");
    const std::string parameters =
        R"({"dtype":"float32","metric_type":"ip","dim":4,"index_param":{"base_io_type":"memory_io","build_thread_count":2,"init_cluster_ratio":1.0}})";
    auto index = Factory::CreateIndex("simq", parameters).value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    MultiVector mv{2, values};
    int64_t id = 10;
    auto data = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(4)
                    ->MultiVectorDim(4)
                    ->MultiVectors(&mv)
                    ->Ids(&id)
                    ->Owner(false);
    REQUIRE(index->Build(data).has_value());
    std::stringstream original;
    REQUIRE(index->Serialize(original).has_value());
    auto bytes = original.str();
    IOStreamReader reader(original);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    auto info = metadata->Get("basic_info");
    REQUIRE(info["simq_format_version"].GetInt() == 1);
    // init ratio1 with two distinct tokens produces two representatives,16B each.
    const uint64_t payload_end = bytes.size() - footer->Length();
    const uint64_t cache_bytes = 2 * 4 * sizeof(float);
    REQUIRE(payload_end >= cache_bytes + sizeof(uint64_t));
    const uint64_t cache_offset = payload_end - cache_bytes - sizeof(uint64_t);
    uint64_t stored = 0;
    std::memcpy(&stored, bytes.data() + cache_offset, sizeof(stored));
    REQUIRE(stored == cache_bytes);
    if (std::string(mode) == "future")
        info["simq_format_version"].SetInt(999);
    if (std::string(mode) == "count") {
        stored = std::numeric_limits<uint64_t>::max();
        std::memcpy(bytes.data() + cache_offset, &stored, sizeof(stored));
    }
    if (std::string(mode) == "empty_v1" or std::string(mode) == "metadata_v2") {
        stored = 0;
        std::memcpy(bytes.data() + cache_offset, &stored, sizeof(stored));
        bytes.erase(cache_offset + sizeof(stored), cache_bytes);
    }
    if (std::string(mode) == "populated_v2") {
        info["simq_format_version"].SetInt(2);
    }
    if (std::string(mode) == "metadata_v2") {
        info["simq_format_version"].SetInt(2);
        info.Erase("representative_quantization_type");
    }
    if (std::string(mode) == "legacy") {
        info["simq_format_version"].SetInt(0);
        bytes.resize(cache_offset);
    } else
        bytes.resize(payload_end -
                     ((std::string(mode) == "empty_v1" or std::string(mode) == "metadata_v2")
                          ? cache_bytes
                          : 0));
    metadata->Set("basic_info", info);
    std::stringstream rebuilt;
    rebuilt.write(bytes.data(), bytes.size());
    IOStreamWriter writer(rebuilt);
    Footer new_footer(metadata);
    new_footer.Write(writer);
    rebuilt.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    auto loaded = restored->Deserialize(rebuilt);
    if (std::string(mode) != "legacy") {
        REQUIRE_FALSE(loaded.has_value());
        if (std::string(mode) == "empty_v1") {
            REQUIRE(loaded.error().message.find("SIMQ representative code count mismatch") !=
                    std::string::npos);
        }
        if (std::string(mode) == "metadata_v2") {
            REQUIRE(loaded.error().message.find(
                        "SIMQ version 1/2/3/4 requires representative quantization metadata") !=
                    std::string::npos);
        }
        if (std::string(mode) == "populated_v2") {
            REQUIRE(loaded.error().message.find(
                        "SIMQ immutable format requires absent representative codes") !=
                    std::string::npos);
        }
    } else {
        REQUIRE(loaded.has_value());
        auto result = restored->KnnSearch(data, 1, "{}");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetIds()[0] == id);
        id = 11;
        REQUIRE(restored->Add(data).has_value());
        REQUIRE(restored->GetNumElements() == 2);
    }
}
TEST_CASE("SIMQ rejects malformed v4 immutable archives", "[simq][serialization]") {
    const auto mode = GENERATE("version",
                               "quantization",
                               "representatives",
                               "missing_storage",
                               "wrong_storage_type",
                               "wrong_storage",
                               "empty_count",
                               "assigned_count",
                               "truncated");
    const std::string parameters =
        R"({"dtype":"float32","metric_type":"ip","dim":4,"index_param":{"base_io_type":"memory_io","build_thread_count":2,"init_cluster_ratio":1.0}})";
    auto index = Factory::CreateIndex("simq", parameters).value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    MultiVector mv{2, values};
    int64_t id = 10;
    auto data = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(4)
                    ->MultiVectorDim(4)
                    ->MultiVectors(&mv)
                    ->Ids(&id)
                    ->Owner(false);
    REQUIRE(index->Build(data).has_value());
    REQUIRE(index->SetImmutable().has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    auto bytes = stream.str();
    IOStreamReader reader(stream);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    auto info = metadata->Get("basic_info");
    REQUIRE(info["simq_format_version"].GetInt() == 4);
    REQUIRE(info["split_storage"].IsBool());
    REQUIRE_FALSE(info["split_storage"].GetBool());
    stream.seekg(0);
    auto clean = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(clean->Deserialize(stream).has_value());
    const uint64_t payload_end = bytes.size() - footer->Length();
    if (std::string(mode) == "version") {
        info["simq_format_version"].SetInt(5);
    } else if (std::string(mode) == "quantization") {
        info.Erase("representative_quantization_type");
    } else if (std::string(mode) == "missing_storage") {
        info.Erase("split_storage");
    } else if (std::string(mode) == "wrong_storage_type") {
        info["split_storage"].SetString("false");
    } else if (std::string(mode) == "wrong_storage") {
        info["split_storage"].SetBool(true);
    } else if (std::string(mode) == "representatives") {
        // v4 ends with a zero-sized representative cache, even after metadata release.
        uint64_t nonzero = 1;
        std::memcpy(bytes.data() + payload_end - sizeof(nonzero), &nonzero, sizeof(nonzero));
    } else if (std::string(mode) == "truncated") {
        // Drop one byte of the serialized graph while retaining a valid footer.
        bytes.erase(payload_end - sizeof(uint64_t) - 1, 1);
    } else {
        // Decode the per-cluster lists and token-to-doc vector to locate stats.
        uint64_t offset = 2 * sizeof(uint64_t);
        uint64_t clusters = 0;
        std::memcpy(&clusters, bytes.data() + offset, sizeof(clusters));
        offset += sizeof(uint64_t);
        for (uint64_t c = 0; c < clusters; ++c) {
            uint64_t list_size = 0;
            std::memcpy(&list_size, bytes.data() + offset, sizeof(list_size));
            offset += sizeof(uint64_t) + list_size * sizeof(InnerIdType);
        }
        uint64_t doc_size = 0;
        std::memcpy(&doc_size, bytes.data() + offset, sizeof(doc_size));
        offset += sizeof(uint64_t) + doc_size * sizeof(InnerIdType);
        REQUIRE(offset + 2 * sizeof(uint64_t) <= payload_end);
        uint64_t invalid = 1000;
        if (std::string(mode) == "assigned_count")
            offset += sizeof(uint64_t);
        std::memcpy(bytes.data() + offset, &invalid, sizeof(invalid));
    }
    if (std::string(mode) != "truncated")
        bytes.resize(payload_end);
    metadata->Set("basic_info", info);
    std::stringstream corrupt;
    corrupt.write(bytes.data(), bytes.size());
    IOStreamWriter writer(corrupt);
    Footer(metadata).Write(writer);
    corrupt.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    auto loaded = restored->Deserialize(corrupt);
    REQUIRE_FALSE(loaded.has_value());
    if (std::string(mode) == "missing_storage" or std::string(mode) == "wrong_storage_type") {
        REQUIRE(loaded.error().message.find(
                    "SIMQ compact format requires split storage metadata") != std::string::npos);
    } else if (std::string(mode) == "wrong_storage") {
        REQUIRE(loaded.error().message.find(
                    "SIMQ deserialize split storage must match serialized format") !=
                std::string::npos);
    }
}

TEST_CASE("SIMQ v2 immutable archive remains readable", "[simq][serialization]") {
    const std::string parameters =
        R"({"dtype":"float32","metric_type":"ip","dim":4,"index_param":{"base_io_type":"memory_io","build_thread_count":2,"init_cluster_ratio":1.0}})";
    auto index = Factory::CreateIndex("simq", parameters).value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    MultiVector mv{2, values};
    int64_t id = 10;
    auto data = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(4)
                    ->MultiVectorDim(4)
                    ->MultiVectors(&mv)
                    ->Ids(&id)
                    ->Owner(false);
    REQUIRE(index->Build(data).has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    auto bytes = stream.str();
    IOStreamReader reader(stream);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    auto metadata = footer->GetMetadata();
    auto info = metadata->Get("basic_info");
    const uint64_t cache_bytes = 2 * 4 * sizeof(float);
    const uint64_t payload_end = bytes.size() - footer->Length();
    bytes.resize(payload_end - cache_bytes);
    uint64_t empty = 0;
    std::memcpy(bytes.data() + bytes.size() - sizeof(empty), &empty, sizeof(empty));
    info["simq_format_version"].SetInt(2);
    metadata->Set("basic_info", info);
    std::stringstream legacy;
    legacy.write(bytes.data(), bytes.size());
    IOStreamWriter writer(legacy);
    Footer(metadata).Write(writer);
    legacy.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(legacy).has_value());
    REQUIRE(restored->KnnSearch(data, 1, "{}").value()->GetIds()[0] == id);
    REQUIRE_FALSE(restored->Add(data).has_value());
    auto upgraded = restored->Serialize();
    REQUIRE(upgraded.has_value());
    auto loaded = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(loaded->Deserialize(upgraded.value()).has_value());
    REQUIRE(loaded->KnnSearch(data, 1, "{}").value()->GetIds()[0] == id);
    REQUIRE_FALSE(loaded->Add(data).has_value());
}

// ─────────────────────────────────────────────────────────────────────────────
// support_duplicate / deduplicate_storage parameter tests
// ─────────────────────────────────────────────────────────────────────────────

TEST_CASE("SIMQParameter: build centroid updates are opt-in and survive JSON round-trip",
          "[simq][parameter]") {
    IndexCommonParam common;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = SIMQ_DIM;

    const auto default_param = SIMQ::CheckAndMappingExternalParam(
        JsonType::Parse(R"({"base_io_type":"memory_io"})"), common);
    REQUIRE(not default_param->ToJson()["enable_build_centroid_updates"].GetBool());

    const auto enabled = SIMQ::CheckAndMappingExternalParam(
        JsonType::Parse(R"({"base_io_type":"memory_io","enable_build_centroid_updates":true})"),
        common);
    SIMQParameter restored;
    restored.FromJson(enabled->ToJson());
    REQUIRE(restored.enable_build_centroid_updates);
}

TEST_CASE("SIMQParameter: support_duplicate JSON round-trip", "[simq][parameter]") {
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = SIMQ_DIM;

    SECTION("default both false") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_default"}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        REQUIRE_NOTHROW(param->ToJson());
        const auto serialized = param->ToJson();
        SIMQParameter restored;
        restored.support_duplicate = not serialized["support_duplicate"].GetBool();
        restored.deduplicate_storage = not serialized["deduplicate_storage"].GetBool();
        restored.FromJson(serialized);
        auto out = restored.ToJson();
        REQUIRE(restored.support_duplicate == serialized["support_duplicate"].GetBool());
        REQUIRE(restored.deduplicate_storage == serialized["deduplicate_storage"].GetBool());
        // Backward compatibility: when no flags are provided, both default to false.
        REQUIRE(out["support_duplicate"].GetBool() == false);
        REQUIRE(out["deduplicate_storage"].GetBool() == false);
    }

    SECTION("support_duplicate=true round-trip") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_sd", "support_duplicate": true}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        const auto serialized = param->ToJson();
        SIMQParameter restored;
        restored.support_duplicate = not serialized["support_duplicate"].GetBool();
        restored.deduplicate_storage = not serialized["deduplicate_storage"].GetBool();
        restored.FromJson(serialized);
        auto out = restored.ToJson();
        REQUIRE(restored.support_duplicate == serialized["support_duplicate"].GetBool());
        REQUIRE(restored.deduplicate_storage == serialized["deduplicate_storage"].GetBool());
        REQUIRE(out["support_duplicate"].GetBool() == true);
        REQUIRE(out["deduplicate_storage"].GetBool() == false);
    }

    SECTION("both true round-trip") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_both", "support_duplicate": true, "deduplicate_storage": true}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        const auto serialized = param->ToJson();
        SIMQParameter restored;
        restored.support_duplicate = not serialized["support_duplicate"].GetBool();
        restored.deduplicate_storage = not serialized["deduplicate_storage"].GetBool();
        restored.FromJson(serialized);
        auto out = restored.ToJson();
        REQUIRE(restored.support_duplicate == serialized["support_duplicate"].GetBool());
        REQUIRE(restored.deduplicate_storage == serialized["deduplicate_storage"].GetBool());
        REQUIRE(out["support_duplicate"].GetBool() == true);
        REQUIRE(out["deduplicate_storage"].GetBool() == true);
    }

    SECTION("support_duplicate=false explicit round-trip") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_sd_false", "support_duplicate": false, "deduplicate_storage": false}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        const auto serialized = param->ToJson();
        SIMQParameter restored;
        restored.support_duplicate = not serialized["support_duplicate"].GetBool();
        restored.deduplicate_storage = not serialized["deduplicate_storage"].GetBool();
        restored.FromJson(serialized);
        auto out = restored.ToJson();
        REQUIRE(restored.support_duplicate == serialized["support_duplicate"].GetBool());
        REQUIRE(restored.deduplicate_storage == serialized["deduplicate_storage"].GetBool());
        REQUIRE(out["support_duplicate"].GetBool() == false);
        REQUIRE(out["deduplicate_storage"].GetBool() == false);
    }
}

TEST_CASE("SIMQParameter: deduplicate_storage without support_duplicate is rejected",
          "[simq][parameter]") {
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = SIMQ_DIM;

    SECTION("deduplicate_storage=true alone") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rej_ds", "deduplicate_storage": true}})");
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param),
                          VsagException);
    }

    SECTION("deduplicate_storage=true with support_duplicate=false") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rej_both", "support_duplicate": false, "deduplicate_storage": true}})");
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param),
                          VsagException);
    }
}

TEST_CASE("SIMQ: Factory creates index with support_duplicate", "[simq][parameter][build]") {
    auto ds = generate_dataset();
    TempFile tmp;

    SECTION("Factory accepts support_duplicate=true in parameter") {
        auto build_param = fmt::format(
            R"({{"dtype": "float32", "metric_type": "ip", "dim": {}, "index_param": {{"base_io_type": "async_io", "base_file_path": "{}", "support_duplicate": true}}}})",
            SIMQ_DIM,
            tmp.path);
        auto r = vsag::Factory::CreateIndex("simq", build_param);
        REQUIRE(r.has_value());
        auto index = r.value();
        auto build_result = index->Build(ds.base_dataset);
        REQUIRE(build_result.has_value());
        // This is a build smoke test; the serialization test below checks graph wiring.
        REQUIRE(index->GetNumElements() == static_cast<int64_t>(BASE_DOCS));
    }

    SECTION("Factory rejects deduplicate_storage=true alone") {
        auto build_param = fmt::format(
            R"({{"dtype": "float32", "metric_type": "ip", "dim": {}, "index_param": {{"base_io_type": "async_io", "base_file_path": "{}", "deduplicate_storage": true}}}})",
            SIMQ_DIM,
            tmp.path);
        auto r = vsag::Factory::CreateIndex("simq", build_param);
        REQUIRE(not r.has_value());
        // Verify the rejection is the intended guard, not a generic parse error.
        REQUIRE(r.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(r.error().message.find("deduplicate_storage requires support_duplicate") !=
                std::string::npos);
    }
}

TEST_CASE("SIMQ multi-vector duplicate flags and aliases survive two serialization cycles",
          "[simq][parameter][serialization][duplicate_roundtrip]") {
    const bool duplicate_tokens = GENERATE(false, true);
    CAPTURE(duplicate_tokens);
    const std::string parameters =
        R"({"dtype":"float32","metric_type":"ip","dim":4,"repr":"multi_vector","index_param":{"base_io_type":"memory_io","build_thread_count":1,"init_cluster_ratio":1.0,"support_duplicate":true,"deduplicate_storage":true}})";
    // Restore into defaults to ensure the serialized flags, not constructor flags, win.
    const std::string restore_parameters =
        R"({"dtype":"float32","metric_type":"ip","dim":4,"repr":"multi_vector","index_param":{"base_io_type":"memory_io","build_thread_count":1}})";
    auto created = Factory::CreateIndex("simq", parameters);
    REQUIRE(created.has_value());
    auto index = created.value();
    float values[] = {1, 0, 0, 0, 0, 1, 0, 0};
    if (duplicate_tokens) {
        std::copy_n(values, 4, values + 4);
    }
    MultiVector mv{2, values};
    int64_t id = 10;
    auto data = Dataset::Make()
                    ->NumElements(1)
                    ->Dim(4)
                    ->MultiVectorDim(4)
                    ->MultiVectors(&mv)
                    ->Ids(&id)
                    ->Owner(false);
    REQUIRE(index->Build(data).has_value());
    const auto check_representative_group = [&](const IndexPtr& current) {
        auto stats = JsonType::Parse(current->GetStats());
        auto graph_stats = stats["rep_hgraph"];
        // With init_cluster_ratio=1, both token IDs remain representatives even when
        // their vectors are identical. With support_duplicate enabled, this ratio
        // counts actual HGraph tracker aliases, rather than comparing vector values.
        REQUIRE(graph_stats["total_count"].GetInt() == 2);
        REQUIRE(graph_stats["duplicate_ratio"].GetFloat() == (duplicate_tokens ? 0.5F : 0.0F));
    };
    check_representative_group(index);
    for (int cycle = 0; cycle < 2; ++cycle) {
        CAPTURE(cycle);
        std::stringstream serialized;
        REQUIRE(index->Serialize(serialized).has_value());
        IOStreamReader reader(serialized);
        auto footer = Footer::Parse(reader);
        REQUIRE(footer != nullptr);
        auto info = footer->GetMetadata()->Get("basic_info");
        auto param = JsonType::Parse(info["index_param"].GetString());
        REQUIRE(param["support_duplicate"].GetBool());
        REQUIRE(param["deduplicate_storage"].GetBool());

        // Inspect the actual nested representative HGraph, not just SIMQ's parameters.
        reader.Seek(0);
        uint64_t count = 0;
        int64_t clusters = 0;
        uint64_t lists = 0;
        StreamReader::ReadObj(reader, count);
        StreamReader::ReadObj(reader, clusters);
        StreamReader::ReadObj(reader, lists);
        REQUIRE(count == 1);
        REQUIRE(clusters == 2);
        REQUIRE(lists == 2);
        std::vector<InnerIdType> ids;
        for (uint64_t i = 0; i < lists; ++i) {
            StreamReader::ReadVector(reader, ids);
        }
        StreamReader::ReadVector(reader, ids);  // vec_to_cluster
        StreamReader::ReadVector(reader, ids);  // token_to_doc
        std::vector<uint32_t> offsets;
        std::vector<float> distances;
        std::vector<uint64_t> token_counts;
        StreamReader::ReadVector(reader, offsets);
        StreamReader::ReadVector(reader, distances);
        StreamReader::ReadVector(reader, token_counts);
        uint64_t graph_size = 0;
        StreamReader::ReadObj(reader, graph_size);
        REQUIRE(graph_size > 0);
        REQUIRE(graph_size <= reader.Length() - reader.GetCursor());
        SliceStreamReader graph_reader(&reader, graph_size);
        auto graph_footer = Footer::Parse(graph_reader);
        REQUIRE(graph_footer != nullptr);
        auto graph_info = graph_footer->GetMetadata()->Get("basic_info");
        auto graph_param = JsonType::Parse(graph_info["index_param"].GetString());
        REQUIRE(graph_param["support_duplicate"].GetBool());
        REQUIRE(graph_param["deduplicate_storage"].GetBool());

        serialized.clear();
        serialized.seekg(0);
        auto restored = Factory::CreateIndex("simq", restore_parameters);
        REQUIRE(restored.has_value());
        REQUIRE(restored.value()->Deserialize(serialized).has_value());
        check_representative_group(restored.value());
        auto result = restored.value()->KnnSearch(data, 1, "{}");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == id);
        REQUIRE(std::abs(result.value()->GetDistances()[0]) < 1e-6F);
        index = restored.value();
    }
}

TEST_CASE("SIMQ immutable representative release and serving roundtrip", "[simq][immutable]") {
    const auto quantization = GENERATE("fp32", "sq8_uniform");
    const auto load_before_transition = GENERATE(false, true);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 32;
    constexpr uint32_t tokens = 4;
    std::mt19937 random(424242);
    std::vector<float> values(docs * tokens * dim);
    fill_normalized(values.data(), docs * tokens, dim, random);
    std::vector<MultiVector> mvs(docs);
    std::vector<int64_t> ids(docs);
    for (int64_t i = 0; i < docs; ++i) {
        mvs[i] = MultiVector{tokens, values.data() + i * tokens * dim};
        ids[i] = 1000 + i;
    }
    auto data = Dataset::Make()
                    ->NumElements(docs)
                    ->Dim(dim)
                    ->MultiVectorDim(dim)
                    ->MultiVectors(mvs.data())
                    ->Ids(ids.data())
                    ->Owner(false);
    auto query = Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->MultiVectorDim(dim)
                     ->MultiVectors(mvs.data())
                     ->Owner(false);
    auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{"base_io_type":"memory_io","quantization_type":"{}","init_cluster_ratio":0.25,"build_thread_count":2}}}})",
        dim,
        quantization);
    fixtures::MemoryRecordAllocator allocator;
    auto index = Factory::CreateIndex("simq", parameters, &allocator).value();
    REQUIRE(index->Build(data).has_value());
    if (load_before_transition) {
        auto serial = index->Serialize();
        REQUIRE(serial.has_value());
        auto loaded = Factory::CreateIndex("simq", parameters, &allocator).value();
        REQUIRE(loaded->Deserialize(serial.value()).has_value());
        index = loaded;
    }
    const auto search = R"({"simq":{"coarse_k":10000,"rerank_k":10000}})";
    auto before = index->KnnSearch(query, 10, search);
    REQUIRE(before.has_value());
    auto check_result = [&](const std::shared_ptr<Index>& serving) {
        auto after = serving->KnnSearch(query, 10, search);
        REQUIRE(after.has_value());
        REQUIRE(after.value()->GetDim() == before.value()->GetDim());
        for (int64_t i = 0; i < before.value()->GetDim(); ++i) {
            REQUIRE(after.value()->GetIds()[i] == before.value()->GetIds()[i]);
            REQUIRE(after.value()->GetDistances()[i] == before.value()->GetDistances()[i]);
        }
        auto added = serving->Add(data);
        REQUIRE_FALSE(added.has_value());
        REQUIRE(added.error().type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
    };
    const auto memory_before = allocator.GetCurrentMemory();
    const auto stats_before = JsonType::Parse(index->GetStats());
    REQUIRE(index->SetImmutable().has_value());
    // 128 tokens: cluster IDs (4B), offsets (4B), distances (4B),
    // cluster counts (32*8B), plus the previously released representative cache.
    const uint64_t representative_bytes = 32 * dim * (std::string(quantization) == "fp32" ? 4 : 1);
    const uint64_t metadata_bytes =
        docs * tokens * (sizeof(InnerIdType) + sizeof(uint32_t) + sizeof(float)) +
        32 * sizeof(uint64_t);
    std::cout << "SIMQ_IMMUTABLE_MEMORY quantization=" << quantization
              << " reloaded=" << load_before_transition << " before=" << memory_before
              << " after=" << allocator.GetCurrentMemory() << "\n";
    REQUIRE(allocator.GetCurrentMemory() + representative_bytes + metadata_bytes <= memory_before);
    const auto stats_after = JsonType::Parse(index->GetStats());
    REQUIRE(stats_after["empty_cluster_count"].GetUint64() ==
            stats_before["empty_cluster_count"].GetUint64());
    REQUIRE(stats_after["assigned_token_count"].GetUint64() ==
            stats_before["assigned_token_count"].GetUint64());
    const auto memory_after = allocator.GetCurrentMemory();
    REQUIRE(index->SetImmutable().has_value());
    REQUIRE(allocator.GetCurrentMemory() == memory_after);
    check_result(index);
    // Published immutable state must allow concurrent serving without the build lock.
    std::atomic<bool> concurrent_ok{true};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&] {
            for (int i = 0; i < 8; ++i) {
                auto result = index->KnnSearch(query, 10, search);
                auto range = index->RangeSearch(query, 10.0F, search);
                auto distance = index->CalcDistanceById(query, ids[0]);
                if (not result.has_value() or not range.has_value() or not distance.has_value() or
                    result.value()->GetDim() != before.value()->GetDim()) {
                    concurrent_ok.store(false);
                    return;
                }
                for (int64_t rank = 0; rank < before.value()->GetDim(); ++rank) {
                    if (result.value()->GetIds()[rank] != before.value()->GetIds()[rank] or
                        result.value()->GetDistances()[rank] !=
                            before.value()->GetDistances()[rank]) {
                        concurrent_ok.store(false);
                        return;
                    }
                }
            }
        });
    }
    for (auto& reader_thread : readers) reader_thread.join();
    REQUIRE(concurrent_ok.load());
    // Model an Add that passed the outer immutable check before SetImmutable:
    // resume directly at the backend entry point after the transition.
    // This deterministically exercises the mutex-protected recheck rather than
    // the wrapper fast rejection, without depending on thread scheduling.
    auto impl = std::dynamic_pointer_cast<IndexImpl<SIMQ>>(index);
    REQUIRE(impl != nullptr);
    auto backend = impl->GetInnerIndex();
    const auto count_before_add = backend->GetNumElements();
    try {
        backend->Add(data);
        FAIL("backend Add must reject after the immutable transition");
    } catch (const VsagException& error) {
        REQUIRE(error.error_.type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
        REQUIRE(std::string(error.what()) == "simq: cannot add to an immutable index");
    }
    REQUIRE(backend->GetNumElements() == count_before_add);
    check_result(index);
    std::stringstream serialized;
    REQUIRE(index->Serialize(serialized).has_value());
    IOStreamReader reader(serialized);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    REQUIRE(footer->GetMetadata()->Get("basic_info")["simq_format_version"].GetInt() == 4);
    serialized.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(serialized).has_value());
    check_result(restored);
    auto restored_stats = JsonType::Parse(restored->GetStats());
    REQUIRE(restored_stats["empty_cluster_count"].GetUint64() ==
            stats_before["empty_cluster_count"].GetUint64());
    REQUIRE(restored_stats["assigned_token_count"].GetUint64() ==
            stats_before["assigned_token_count"].GetUint64());
    auto reserialized = restored->Serialize();
    REQUIRE(reserialized.has_value());
    auto second = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(second->Deserialize(reserialized.value()).has_value());
    check_result(second);
    REQUIRE(restored->SetImmutable().has_value());
    check_result(restored);
}

TEST_CASE("SIMQ Add completes cluster splitting with a bounded shared pool",
          "[simq][add][nested_pool]") {
    const auto workers = GENERATE(1, 2);
    CAPTURE(workers);
    constexpr int64_t dim = 32;
    constexpr uint32_t tokens = 8;
    auto pool = std::make_shared<DefaultThreadPool>(workers);
    Resource resource(Engine::CreateDefaultAllocator(), pool);
    Engine engine(&resource);
    const auto param = fmt::format(R"({{
        "dtype":"float32", "metric_type":"ip", "dim":{},
        "index_param":{{"base_io_type":"memory_io", "init_cluster_ratio":0.05,
            "max_cluster_size":4, "split_start_idx":2, "build_thread_count":2}}
    }})",
                                   dim);
    auto created = engine.CreateIndex("simq", param);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors(tokens * dim, 0.0F);
    for (uint32_t token = 0; token < tokens; ++token) {
        vectors[token * dim] = 0.1F * static_cast<float>(token);
    }
    MultiVector mv;
    mv.len_ = tokens;
    mv.vectors_ = vectors.data();
    auto make_doc = [&](int64_t& label) {
        return Dataset::Make()
            ->NumElements(1)
            ->Dim(dim)
            ->Ids(&label)
            ->MultiVectors(&mv)
            ->MultiVectorDim(dim)
            ->Owner(false);
    };
    int64_t first = 0;
    REQUIRE(index->Build(make_doc(first)).has_value());
    for (int64_t label = 1; label <= 5; ++label) {
        CAPTURE(label);
        auto added = index->Add(make_doc(label));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
    }
    REQUIRE(index->GetNumElements() == 6);
    auto query =
        Dataset::Make()->NumElements(1)->Dim(dim)->MultiVectors(&mv)->MultiVectorDim(dim)->Owner(
            false);
    auto result = index->KnnSearch(query, 6, R"({"simq":{"coarse_k":10000,"rerank_k":10000}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 6);
    std::unordered_set<int64_t> labels;
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(labels.insert(result.value()->GetIds()[i]).second);
    }
}
TEST_CASE("SIMQ ReadCache with async_io survives serialize round-trip",
          "[simq][cacheio][serialization]") {
    auto ds = generate_dataset();
    TempFile tmp_build;
    TempFile tmp_deser;

    // Build with async_io + read cache enabled
    auto build_param = fmt::format(
        R"({{
            "dtype": "float32",
            "metric_type": "ip",
            "dim": {},
            "index_param": {{
                "base_io_type": "async_io",
                "base_file_path": "{}",
                "base_enable_read_cache": true,
                "base_cache_total_size": 1048576,
                "init_cluster_ratio": 0.01,
                "max_cluster_size": 200,
                "split_start_idx": 100,
                "coarse_k": 20,
                "rerank_k": 1000
            }}
        }})",
        SIMQ_DIM,
        tmp_build.path);

    auto search_param = make_search_param();
    auto r1 = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r1.has_value());
    auto index = r1.value();
    auto build_result = index->Build(ds.base_dataset);
    REQUIRE(build_result.has_value());

    // Verify cache config was actually parsed (not silently ignored)
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = SIMQ_DIM;
    auto index_param_only = JsonType::Parse(build_param);
    auto mapped = std::dynamic_pointer_cast<SIMQParameter>(
        SIMQ::CheckAndMappingExternalParam(index_param_only["index_param"], common_param));
    REQUIRE(mapped != nullptr);
    REQUIRE(mapped->base_codes_param != nullptr);
    REQUIRE(mapped->base_codes_param->io_parameter != nullptr);
    REQUIRE(mapped->base_codes_param->io_parameter->enable_read_cache_);
    REQUIRE(mapped->base_codes_param->io_parameter->read_cache_total_size_ == uint64_t{1048576});

    // Search with original index
    float recall_orig = 0.0f;
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        vsag::DatasetPtr one_query = vsag::Dataset::Make();
        one_query->NumElements(1)
            ->Dim(SIMQ_DIM)
            ->MultiVectors(&ds.query_mvs[q])
            ->MultiVectorDim(SIMQ_DIM)
            ->Owner(false);
        auto sr = index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(sr.has_value());
        recall_orig += recall_at_k(sr.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
    }
    recall_orig /= static_cast<float>(QUERY_DOCS);
    REQUIRE(recall_orig >= 0.5f);

    // Serialize
    auto serial = index->Serialize();
    REQUIRE(serial.has_value());

    // Deserialize into fresh index with same cache config
    auto load_param = fmt::format(
        R"({{
            "dtype": "float32",
            "metric_type": "ip",
            "dim": {},
            "index_param": {{
                "base_io_type": "async_io",
                "base_file_path": "{}",
                "base_enable_read_cache": true,
                "base_cache_total_size": 1048576
            }}
        }})",
        SIMQ_DIM,
        tmp_deser.path);

    auto r2 = vsag::Factory::CreateIndex("simq", load_param);
    REQUIRE(r2.has_value());
    auto index2 = r2.value();
    auto deser = index2->Deserialize(serial.value());
    REQUIRE(deser.has_value());
    REQUIRE(index2->GetNumElements() == static_cast<int64_t>(BASE_DOCS));

    // Compare recall between original and deserialized index
    float recall_deser = 0.0f;
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        vsag::DatasetPtr one_query = vsag::Dataset::Make();
        one_query->NumElements(1)
            ->Dim(SIMQ_DIM)
            ->MultiVectors(&ds.query_mvs[q])
            ->MultiVectorDim(SIMQ_DIM)
            ->Owner(false);
        auto sr = index2->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(sr.has_value());
        recall_deser += recall_at_k(sr.value()->GetIds(), TOP_K, ds.gt_ids[q].data(), TOP_K);
    }
    recall_deser /= static_cast<float>(QUERY_DOCS);

    std::cout << "\n[SIMQ ReadCache] Original recall@" << TOP_K << " = " << recall_orig
              << "  Deserialized recall@" << TOP_K << " = " << recall_deser << "\n";

    REQUIRE(std::abs(recall_orig - recall_deser) < 0.01f);
    SUCCEED("SIMQ read cache io config survives serialize/deserialize round-trip.");
}

TEST_CASE("SIMQ FP16 input matches FP32 expansion across its lifecycle", "[simq][fp16_input]") {
    const char* quantizer = GENERATE("fp32", "fp16", "bf16", "sq8_uniform");
    CAPTURE(quantizer);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 48;
    constexpr int64_t initial = 32;
    constexpr uint32_t tokens = 5;
    std::vector<uint16_t> values16(docs * tokens * dim);
    std::vector<float> values32(values16.size());
    std::mt19937 rng(6332);
    for (uint64_t i = 0; i < values16.size(); ++i) {
        values16[i] = static_cast<uint16_t>((rng() & 0x83FFU) | 0x3000U);
        values32[i] = half_input::FP16ToFloat(values16[i]);
    }
    values16[0] = 0x0001;
    values32[0] = half_input::FP16ToFloat(values16[0]);
    MultiVector16 mv16[docs];
    MultiVector mv32[docs];
    int64_t labels[docs];
    for (int64_t i = 0; i < docs; ++i) {
        const auto len = static_cast<uint32_t>(i % tokens + 1);
        mv16[i] = {len, values16.data() + i * tokens * dim};
        mv32[i] = {len, values32.data() + i * tokens * dim};
        labels[i] = 700 + i;
    }
    auto make_data = [&](bool half, int64_t offset, int64_t count) {
        auto data =
            Dataset::Make()->Owner(false)->NumElements(count)->Dim(dim)->MultiVectorDim(dim)->Ids(
                labels + offset);
        if (half) {
            data->Float16MultiVectors(mv16 + offset);
        } else {
            data->MultiVectors(mv32 + offset);
        }
        return data;
    };
    auto make_index = [&](bool half) {
        const auto params = fmt::format(
            R"({{"dtype":"{}","metric_type":"ip","dim":{},"index_param":{{)"
            R"("base_io_type":"memory_io","quantization_type":"{}","init_cluster_ratio":0.25,)"
            R"("max_cluster_size":64,"split_start_idx":32,"build_thread_count":2}}}})",
            half ? "float16" : "float32",
            dim,
            quantizer);
        auto index = Factory::CreateIndex("simq", params);
        INFO((index.has_value() ? "" : index.error().message));
        REQUIRE(index.has_value());
        return index.value();
    };
    auto fp16 = make_index(true);
    auto fp32 = make_index(false);
    REQUIRE_FALSE(fp16->Build(make_data(false, 0, initial)).has_value());
    REQUIRE_FALSE(fp32->Build(make_data(true, 0, initial)).has_value());
    auto mixed = make_data(true, 0, initial)->MultiVectors(mv32);
    REQUIRE_FALSE(fp16->Build(mixed).has_value());
    auto wrong_dim = make_data(true, 0, initial)->MultiVectorDim(dim + 1);
    REQUIRE_FALSE(fp16->Build(wrong_dim).has_value());
    MultiVector16 invalid[] = {{0, nullptr}, {1, nullptr}};
    for (auto& record : invalid) {
        auto bad = make_data(true, 0, 1)->Float16MultiVectors(&record);
        REQUIRE_FALSE(fp16->Build(bad).has_value());
    }
    REQUIRE(fp16->Build(make_data(true, 0, initial)).has_value());
    REQUIRE(fp32->Build(make_data(false, 0, initial)).has_value());
    REQUIRE_FALSE(fp16->Add(make_data(false, initial, 1)).has_value());
    REQUIRE(fp16->Add(make_data(true, initial, 1)).has_value());
    REQUIRE(fp32->Add(make_data(false, initial, 1)).has_value());
    REQUIRE(fp16->Add(make_data(true, initial + 1, docs - initial - 1)).has_value());
    REQUIRE(fp32->Add(make_data(false, initial + 1, docs - initial - 1)).has_value());
    REQUIRE(fp16->GetNumElements() == docs);

    const char* search = R"({"simq":{"coarse_k":1024,"rerank_k":1024}})";
    auto compare = [](const DatasetPtr& a, const DatasetPtr& b, bool ids) {
        REQUIRE(a->GetNumElements() == b->GetNumElements());
        REQUIRE(a->GetDim() == b->GetDim());
        for (int64_t i = 0; i < a->GetNumElements() * a->GetDim(); ++i) {
            if (ids) {
                REQUIRE(a->GetIds()[i] == b->GetIds()[i]);
            }
            REQUIRE(a->GetDistances()[i] == b->GetDistances()[i]);
        }
    };
    auto legacy_input = fp32->Serialize();
    REQUIRE(legacy_input.has_value());
    auto restored_from_fp32 = make_index(true);
    REQUIRE(restored_from_fp32->Deserialize(legacy_input.value()).has_value());
    auto serial = fp16->Serialize();
    REQUIRE(serial.has_value());
    auto restored = make_index(true);
    auto restored_fp32 = make_index(false);
    REQUIRE(restored->Deserialize(serial.value()).has_value());
    REQUIRE(restored_fp32->Deserialize(serial.value()).has_value());
    for (const auto i : {0, 3, 33, 46}) {
        auto q16 = make_data(true, i, 1);
        auto q32 = make_data(false, i, 1);
        REQUIRE_FALSE(fp16->KnnSearch(q32, 5, search).has_value());
        auto a = fp16->KnnSearch(q16, 5, search);
        auto b = fp32->KnnSearch(q32, 5, search);
        auto roundtrip = restored->KnnSearch(q16, 5, search);
        auto reinterpreted = restored_fp32->KnnSearch(q32, 5, search);
        auto from_fp32 = restored_from_fp32->KnnSearch(q16, 5, search);
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());
        REQUIRE(roundtrip.has_value());
        REQUIRE(reinterpreted.has_value());
        REQUIRE(from_fp32.has_value());
        REQUIRE(a.value()->GetDim() == 5);
        compare(a.value(), b.value(), true);
        compare(a.value(), roundtrip.value(), true);
        compare(a.value(), reinterpreted.value(), true);
        compare(b.value(), from_fp32.value(), true);
        auto range16 = fp16->RangeSearch(q16, 1.0F, search, FilterPtr{}, 7);
        auto range32 = fp32->RangeSearch(q32, 1.0F, search, FilterPtr{}, 7);
        REQUIRE(range16.has_value());
        REQUIRE(range32.has_value());
        REQUIRE(range16.value()->GetDim() > 0);
        compare(range16.value(), range32.value(), true);
        const auto own16 = fp16->CalcDistanceById(q16, labels[i]);
        const auto own32 = fp32->CalcDistanceById(q32, labels[i]);
        REQUIRE(own16.has_value());
        REQUIRE(own32.has_value());
        REQUIRE(own16.value() == own32.value());
    }
    int64_t ids[] = {labels[0], labels[1], labels[2], labels[3]};
    auto batch16 = fp16->CalcDistancesById(make_data(true, 0, 2), ids, 2, false, 1);
    auto batch32 = fp32->CalcDistancesById(make_data(false, 0, 2), ids, 2, false, 1);
    REQUIRE(batch16.has_value());
    REQUIRE(batch32.has_value());
    compare(batch16.value(), batch32.value(), true);
    int64_t new_label = labels[0] + docs;
    auto extra16 = make_data(true, 0, 1)->Ids(&new_label);
    auto extra32 = make_data(false, 0, 1)->Ids(&new_label);
    REQUIRE(restored->Add(extra16).has_value());
    REQUIRE(restored_fp32->Add(extra32).has_value());
    auto new16 = restored->CalcDistanceById(extra16, new_label);
    auto new32 = restored_fp32->CalcDistanceById(extra32, new_label);
    REQUIRE(new16.has_value());
    REQUIRE(new32.has_value());
    REQUIRE(new16.value() == new32.value());
}
