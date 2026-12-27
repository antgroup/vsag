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

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "analyzer/analyze_io.h"
#include "analyzer/analyze_options.h"
#include "typing.h"
#include "unittest.h"
#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/index.h"
#include "vsag/search_request.h"

namespace {

constexpr int64_t DIM = 8;
constexpr int64_t COUNT = 16;
constexpr int64_t QUERY_COUNT = 2;
constexpr int64_t TOPK = 2;
constexpr int64_t SPARSE_TERM_LIMIT = 64;
constexpr uint32_t SPARSE_TERMS_PER_DOC = 5;

std::string
make_temp_path(const std::string& name) {
    static uint64_t counter = 0;
    const auto dir = std::filesystem::temp_directory_path() / "vsag_analyze_skipped_test";
    std::filesystem::create_directories(dir);
    return (dir / (name + "_" + std::to_string(++counter))).string();
}

class TempFile {
public:
    explicit TempFile(const std::string& name) : path_(make_temp_path(name)) {
    }

    ~TempFile() {
        std::error_code error_code;
        std::filesystem::remove(path_, error_code);
    }

    TempFile(const TempFile&) = delete;
    TempFile&
    operator=(const TempFile&) = delete;

    const std::string&
    Path() const {
        return path_;
    }

private:
    std::string path_;
};

std::vector<float>
make_vectors(uint64_t count) {
    std::vector<float> vectors(count * static_cast<uint64_t>(DIM));
    uint64_t state = 0x9E3779B97F4A7C15ULL;
    for (auto& value : vectors) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        value = static_cast<float>((state >> 40) % 1000ULL) / 1000.0F + 0.001F;
    }
    return vectors;
}

std::vector<int64_t>
make_ids(uint64_t count) {
    std::vector<int64_t> ids(count);
    for (uint64_t i = 0; i < count; ++i) {
        ids[i] = static_cast<int64_t>(i);
    }
    return ids;
}

float
l2_sqr(const float* lhs, const float* rhs) {
    float distance = 0.0F;
    for (int64_t d = 0; d < DIM; ++d) {
        const float diff = lhs[d] - rhs[d];
        distance += diff * diff;
    }
    return distance;
}

void
write_dense_file(const std::string& path, const std::vector<float>& values) {
    const auto rows = static_cast<uint32_t>(COUNT);
    const auto dim = static_cast<uint32_t>(DIM);
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(sizeof(float) * values.size()));
    out.close();
}

/// Sparse documents in the CSR layout consumed by `LoadSparseCsrDataset()`.
struct SparseDocs {
    std::vector<std::vector<uint32_t>> ids;
    std::vector<std::vector<float>> vals;
    std::vector<vsag::SparseVector> vecs;
    std::vector<int64_t> labels;

    vsag::DatasetPtr
    MakeDataset() const {
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(static_cast<int64_t>(vecs.size()))
            ->SparseVectors(vecs.data())
            ->Ids(labels.data())
            ->Owner(false);
        return dataset;
    }

    vsag::DatasetPtr
    MakeQueryDataset() const {
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(static_cast<int64_t>(vecs.size()))
            ->SparseVectors(vecs.data())
            ->Owner(false);
        return dataset;
    }

    void
    WriteCsrFile(const std::string& path) const {
        const auto rows = static_cast<int64_t>(vecs.size());
        std::vector<int64_t> indptr(static_cast<uint64_t>(rows) + 1, 0);
        std::vector<int32_t> indices;
        std::vector<float> values;
        for (int64_t row = 0; row < rows; ++row) {
            const auto& vector = vecs[static_cast<uint64_t>(row)];
            indptr[static_cast<uint64_t>(row) + 1] =
                indptr[static_cast<uint64_t>(row)] + static_cast<int64_t>(vector.len_);
            for (uint32_t term = 0; term < vector.len_; ++term) {
                indices.push_back(static_cast<int32_t>(vector.ids_[term]));
                values.push_back(vector.vals_[term]);
            }
        }
        const auto cols = SPARSE_TERM_LIMIT;
        const auto nnz = static_cast<int64_t>(indices.size());
        std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        out.write(reinterpret_cast<const char*>(&nnz), sizeof(nnz));
        out.write(reinterpret_cast<const char*>(indptr.data()),
                  static_cast<std::streamsize>(indptr.size() * sizeof(int64_t)));
        out.write(reinterpret_cast<const char*>(indices.data()),
                  static_cast<std::streamsize>(indices.size() * sizeof(int32_t)));
        out.write(reinterpret_cast<const char*>(values.data()),
                  static_cast<std::streamsize>(values.size() * sizeof(float)));
        out.close();
    }
};

SparseDocs
make_sparse_docs(uint64_t count) {
    SparseDocs docs;
    docs.ids.resize(count);
    docs.vals.resize(count);
    docs.vecs.resize(count);
    docs.labels = make_ids(count);
    for (uint64_t i = 0; i < count; ++i) {
        const auto base_term = static_cast<uint32_t>(i % 8) + 1;
        docs.ids[i].reserve(SPARSE_TERMS_PER_DOC);
        docs.vals[i].reserve(SPARSE_TERMS_PER_DOC);
        for (uint32_t term = 0; term < SPARSE_TERMS_PER_DOC; ++term) {
            docs.ids[i].push_back((base_term + 7 * term) % SPARSE_TERM_LIMIT);
            docs.vals[i].push_back(0.25F + static_cast<float>((i + term) % 5) * 0.3F);
        }
        docs.vecs[i].len_ = SPARSE_TERMS_PER_DOC;
        docs.vecs[i].ids_ = docs.ids[i].data();
        docs.vecs[i].vals_ = docs.vals[i].data();
    }
    return docs;
}

void
build_index(const vsag::IndexPtr& index, const vsag::DatasetPtr& base) {
    if (index->CheckFeature(vsag::IndexFeature::NEED_TRAIN)) {
        REQUIRE(index->Train(base).has_value());
    }
    REQUIRE(index->Build(base).has_value());
}

}  // namespace

TEST_CASE("Analyze options are reported as skipped per index type",
          "[ut][analyzer][analyze-options]") {
    const auto index_type = GENERATE(std::string("hgraph"),
                                     std::string("pyramid"),
                                     std::string("sindi"),
                                     std::string("simq"),
                                     std::string("ivf"),
                                     std::string("brute_force"));
    INFO("index type: " << index_type);

    // HGraph consumes dense base vectors and SINDI consumes CSR sparse base vectors; those two
    // honour every analyze option. Pyramid and SIMQ have dedicated analyzers that never read
    // input files, and IVF/BruteForce fall back to the generic BasicIndexAnalyzer.
    const bool supports_options = index_type == "hgraph" or index_type == "sindi";
    const bool generic_analyzer = index_type == "ivf" or index_type == "brute_force";

    const auto expected_reason = [&](const std::string& option) {
        if (index_type == "pyramid" or index_type == "simq" or index_type == "ivf") {
            return fmt::format("{} analysis does not use {}", index_type, option);
        }
        return std::string("generic analyzer does not use analyze input files");
    };

    TempFile base_file("base");
    TempFile groundtruth_file("groundtruth");
    TempFile save_file("save");

    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto ids = make_ids(static_cast<uint64_t>(COUNT));
    std::vector<float> queries(vectors.begin(), vectors.begin() + QUERY_COUNT * DIM);

    vsag::IndexPtr index = nullptr;
    vsag::DatasetPtr query = nullptr;
    SparseDocs sparse_docs;
    SparseDocs sparse_queries;
    // Pyramid keeps a borrowed pointer to the path strings, so they must outlive the analysis.
    std::vector<std::string> base_paths(static_cast<uint64_t>(COUNT), "leaf");
    std::vector<std::string> query_paths(static_cast<uint64_t>(QUERY_COUNT), "leaf");

    if (index_type == "hgraph") {
        const std::string params =
            fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},"index_param":{{)"
                        R"("max_degree":16,"ef_construction":32,"base_quantization_type":"fp32",)"
                        R"("build_thread_count":1}}}})",
                        DIM);
        auto created = vsag::Factory::CreateIndex(index_type, params);
        REQUIRE(created.has_value());
        index = created.value();
        auto base = vsag::Dataset::Make()
                        ->NumElements(COUNT)
                        ->Dim(DIM)
                        ->Ids(ids.data())
                        ->Float32Vectors(vectors.data())
                        ->Owner(false);
        build_index(index, base);
        query = vsag::Dataset::Make()
                    ->NumElements(QUERY_COUNT)
                    ->Dim(DIM)
                    ->Float32Vectors(queries.data())
                    ->Owner(false);
        write_dense_file(base_file.Path(), vectors);
    } else if (index_type == "pyramid") {
        const std::string params =
            fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},"index_param":{{)"
                        R"("base_quantization_type":"fp32","max_degree":8,"ef_construction":16,)"
                        R"("no_build_levels":[],"index_min_size":4,"build_thread_count":1}}}})",
                        DIM);
        auto created = vsag::Factory::CreateIndex(index_type, params);
        REQUIRE(created.has_value());
        index = created.value();
        auto base = vsag::Dataset::Make()
                        ->NumElements(COUNT)
                        ->Dim(DIM)
                        ->Ids(ids.data())
                        ->Float32Vectors(vectors.data())
                        ->Paths(base_paths.data())
                        ->Owner(false);
        build_index(index, base);
        query = vsag::Dataset::Make()
                    ->NumElements(QUERY_COUNT)
                    ->Dim(DIM)
                    ->Float32Vectors(queries.data())
                    ->Paths(query_paths.data())
                    ->Owner(false);
        write_dense_file(base_file.Path(), vectors);
    } else if (index_type == "sindi") {
        const std::string params =
            fmt::format(R"({{"dtype":"sparse","metric_type":"ip","dim":{},"index_param":{{)"
                        R"("term_id_limit":{},"window_size":10000,"doc_prune_ratio":0.0,)"
                        R"("use_quantization":false,"use_reorder":false}}}})",
                        SPARSE_TERM_LIMIT,
                        SPARSE_TERM_LIMIT);
        auto created = vsag::Factory::CreateIndex(index_type, params);
        REQUIRE(created.has_value());
        index = created.value();
        sparse_docs = make_sparse_docs(static_cast<uint64_t>(COUNT));
        build_index(index, sparse_docs.MakeDataset());
        sparse_queries = make_sparse_docs(static_cast<uint64_t>(QUERY_COUNT));
        query = sparse_queries.MakeQueryDataset();
        sparse_docs.WriteCsrFile(base_file.Path());
    } else {
        // SIMQ, IVF and BruteForce analyses only inspect the analyze options for this test, so an
        // unbuilt index and a trivial dense query are enough.
        std::string params;
        if (index_type == "simq") {
            params = fmt::format(
                R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{)"
                R"("base_io_type":"memory_io","init_cluster_ratio":0.5,"max_cluster_size":8,)"
                R"("split_start_idx":4,"coarse_k":2,"rerank_k":4,"build_thread_count":1}}}})",
                DIM);
        } else if (index_type == "ivf") {
            params = fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},)"
                                 R"("index_param":{{"buckets_count":4,)"
                                 R"("base_quantization_type":"fp32"}}}})",
                                 DIM);
        } else {
            params =
                fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},"index_param":{{)"
                            R"("base_quantization_type":"fp32"}}}})",
                            DIM);
        }
        auto created = vsag::Factory::CreateIndex(index_type, params);
        REQUIRE(created.has_value());
        index = created.value();
        query = vsag::Dataset::Make()
                    ->NumElements(1)
                    ->Dim(DIM)
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
        write_dense_file(base_file.Path(), vectors);
    }

    std::vector<int64_t> groundtruth_ids;
    std::vector<float> groundtruth_distances;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const auto* query_vector = queries.data() + q * DIM;
        for (int64_t rank = 0; rank < TOPK; ++rank) {
            const auto id = (q + rank) % COUNT;
            groundtruth_ids.push_back(id);
            groundtruth_distances.push_back(l2_sqr(vectors.data() + id * DIM, query_vector));
        }
    }
    auto groundtruth = vsag::Dataset::Make()
                           ->NumElements(QUERY_COUNT)
                           ->Dim(TOPK)
                           ->Ids(groundtruth_ids.data())
                           ->Distances(groundtruth_distances.data())
                           ->Owner(false);
    REQUIRE(vsag::SaveGroundTruth(groundtruth_file.Path(), groundtruth).has_value());

    const auto analyze_json = fmt::format(
        R"("analyze":{{"base_path":"{}","groundtruth_path":"{}","save_groundtruth_path":"{}",)"
        R"("missed_recall":{{"enable":true}}}})",
        base_file.Path(),
        groundtruth_file.Path(),
        save_file.Path());

    // The dedicated analyzers require their own search parameters section.
    std::string search_section;
    if (index_type == "hgraph") {
        search_section = R"("hgraph":{"ef_search":16},)";
    } else if (index_type == "pyramid") {
        search_section = R"("pyramid":{"ef_search":16},)";
    } else if (index_type == "ivf") {
        search_section = R"("ivf":{"scan_buckets_count":4},)";
    }
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = TOPK;
    request.params_str_ = fmt::format("{{{}{}}}", search_section, analyze_json);

    const auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    INFO("stats: " << stats.Dump(2));

    const auto reference = stats["_analysis"]["reference"].GetString();
    INFO("reference: " << reference);
    REQUIRE(stats["_analysis"]["schema_version"].GetInt() == 1);
    if (generic_analyzer or index_type == "simq") {
        // Neither the generic analyzer nor SIMQ computes a recall reference.
        REQUIRE(reference == "none");
    } else {
        REQUIRE((reference == "exact" or reference == "approximate" or reference == "none"));
    }

    for (const std::string& option : {"base_path", "groundtruth_path", "save_groundtruth_path"}) {
        INFO("option: " << option);
        const bool reported = stats["_analysis"]["skipped"].Contains(option);
        if (supports_options) {
            REQUIRE_FALSE(reported);
        } else {
            REQUIRE(reported);
            REQUIRE(stats["_analysis"]["skipped"][option].GetString() == expected_reason(option));
        }
    }

    // Missed-recall attribution is implemented for HGraph only.
    {
        const bool reported = stats["_analysis"]["skipped"].Contains("missed_recall");
        if (index_type == "hgraph") {
            REQUIRE_FALSE(reported);
        } else {
            REQUIRE(reported);
            REQUIRE(stats["_analysis"]["skipped"]["missed_recall"].GetString() ==
                    vsag::MISSED_RECALL_UNSUPPORTED_REASON);
        }
    }

    const auto status = stats["_analysis"]["status"].GetString();
    INFO("status: " << status);
    if (generic_analyzer or index_type == "simq") {
        // Unbuilt indexes only report the option-level skips, so no metric is applicable.
        REQUIRE(status == "not_applicable");
    } else {
        // Metrics unrelated to the analyze options may legitimately be skipped as well.
        REQUIRE((status == "complete" or status == "partial"));
    }
}
