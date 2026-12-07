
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

#include "simq_test_fixture.h"

#include <fmt/format.h>
#include <unistd.h>

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <unordered_set>

namespace fixtures::simq {

using namespace vsag;

TempFile::TempFile(const char* prefix) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%s", prefix);
    int fd = mkstemp(buf);
    REQUIRE(fd >= 0);
    ::close(fd);
    path = buf;
}

TempFile::~TempFile() {
    std::remove(path.c_str());
}

std::string
make_build_param(const std::string& mv_file_path,
                 float init_cluster_ratio,
                 int64_t max_cluster_size,
                 int64_t split_start_idx,
                 int64_t coarse_k,
                 int64_t rerank_k) {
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

std::string
make_search_param(int64_t coarse_k, int64_t rerank_k) {
    return fmt::format(R"({{"simq": {{"coarse_k": {}, "rerank_k": {}}}}})", coarse_k, rerank_k);
}

// These lifecycle cases use the same wide candidate budget before and after restoring.
std::string
make_wide_search_param() {
    constexpr int64_t candidate_budget = 10000;
    return make_search_param(candidate_budget, candidate_budget);
}

// The caller keeps the row descriptors, token storage, and optional labels alive.
DatasetPtr
borrow_multivector_rows(int64_t dim,
                        const MultiVector* rows,
                        int64_t count,
                        const int64_t* labels) {
    auto data = Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->MultiVectorDim(dim)
                    ->MultiVectors(rows)
                    ->Owner(false);
    if (labels != nullptr) {
        data->Ids(labels);
    }
    return data;
}

// Generate normalized random vectors (unit sphere for IP metric)
void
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

MultiVectorDataset
generate_dataset(uint64_t seed) {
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

    ds.base_dataset = ds.BaseRows(0, BASE_DOCS);
    ds.query_dataset = ds.QueryRows(0, QUERY_DOCS);

    return ds;
}

// Compute recall@TOP_K between returned ids and ground-truth ids for one query
float
recall_at_k(const int64_t* returned, int64_t n_returned, const int64_t* gt, int64_t n_gt) {
    std::unordered_set<int64_t> gt_set(gt, gt + n_gt);
    int64_t hits = 0;
    for (int64_t i = 0; i < n_returned; ++i)
        if (gt_set.count(returned[i]))
            ++hits;
    return static_cast<float>(hits) / static_cast<float>(n_gt);
}

}  // namespace fixtures::simq
