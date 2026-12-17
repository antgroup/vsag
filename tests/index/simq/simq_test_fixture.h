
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

#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include "vsag/dataset.h"

namespace fixtures::simq {

inline constexpr int64_t SIMQ_DIM = 128;     // token vector dimension
inline constexpr uint64_t BASE_DOCS = 1000;  // documents to index
inline constexpr uint64_t QUERY_DOCS = 100;  // query documents
inline constexpr int DOC_TOKENS = 8;         // tokens per base document
inline constexpr int QUERY_TOKENS = 4;       // tokens per query document
inline constexpr int TOP_K = 10;

// Generate a unique temp file path; removes file on destruction.
struct TempFile {
    std::string path;
    explicit TempFile(const char* prefix = "/tmp/simq_mv_XXXXXX");
    ~TempFile();
};

std::string
make_build_param(const std::string& mv_file_path,
                 float init_cluster_ratio = 0.01f,  // ~80 clusters for 8000 token vecs
                 int64_t max_cluster_size = 200,
                 int64_t split_start_idx = 100,
                 int64_t coarse_k = 20,
                 int64_t rerank_k = 1000);

std::string
make_search_param(int64_t coarse_k = 10, int64_t rerank_k = 1000);

// These lifecycle cases use the same wide candidate budget before and after restoring.
std::string
make_wide_search_param();

// The caller keeps the row descriptors, token storage, and optional labels alive.
vsag::DatasetPtr
borrow_multivector_rows(int64_t dim,
                        const vsag::MultiVector* rows,
                        int64_t count,
                        const int64_t* labels = nullptr);

// Generate normalized random vectors (unit sphere for IP metric)
void
fill_normalized(float* buf, int64_t n, int64_t dim, std::mt19937& rng);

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

    // Query views borrow this fixture's MultiVector descriptors and token storage.
    vsag::DatasetPtr
    QueryRows(uint64_t first, int64_t count = 1) const {
        return borrow_multivector_rows(SIMQ_DIM, query_mvs.data() + first, count);
    }

    vsag::DatasetPtr
    BaseRows(uint64_t first, int64_t count) const {
        return borrow_multivector_rows(
            SIMQ_DIM, base_mvs.data() + first, count, base_ids.data() + first);
    }
};

MultiVectorDataset
generate_dataset(uint64_t seed = 42);

// Compute recall@TOP_K between returned ids and ground-truth ids for one query
float
recall_at_k(const int64_t* returned, int64_t n_returned, const int64_t* gt, int64_t n_gt);

}  // namespace fixtures::simq
