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
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <nlohmann/json.hpp>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "analyzer/analyze_io.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "typing.h"
#include "unittest.h"
#include "vsag/dataset.h"
#include "vsag/errors.h"
#include "vsag/factory.h"
#include "vsag/filter.h"
#include "vsag/index.h"
#include "vsag/search_request.h"
#include "vsag_exception.h"

namespace {

constexpr int64_t DIM = 16;
constexpr int64_t COUNT = 120;
constexpr int64_t TOPK = 5;
constexpr int64_t QUERY_COUNT = 3;
constexpr const char* SEARCH_PARAMS = R"({"hgraph":{"ef_search":64}})";

std::string
make_temp_path(const std::string& name) {
    static uint64_t counter = 0;
    const auto dir = std::filesystem::temp_directory_path() / "vsag_hgraph_analyzer_test";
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
        value = static_cast<float>((state >> 40) % 1000ULL) / 1000.0F;
    }
    return vectors;
}

std::vector<float>
make_queries() {
    return make_vectors(static_cast<uint64_t>(QUERY_COUNT) * 7ULL);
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

/// Exact top-k labels of `query` over `vectors`, restricted to labels accepted by `keep`.
std::vector<int64_t>
brute_force_groundtruth(const std::vector<float>& vectors,
                        const float* query,
                        int64_t topk,
                        const std::function<bool(int64_t)>& keep = nullptr) {
    std::vector<std::pair<float, int64_t>> scored;
    for (int64_t id = 0; id < COUNT; ++id) {
        if (keep != nullptr and not keep(id)) {
            continue;
        }
        scored.emplace_back(l2_sqr(vectors.data() + id * DIM, query), id);
    }
    std::sort(scored.begin(), scored.end());
    std::vector<int64_t> labels;
    const auto result_size = std::min<int64_t>(topk, static_cast<int64_t>(scored.size()));
    labels.reserve(static_cast<uint64_t>(result_size));
    for (int64_t rank = 0; rank < result_size; ++rank) {
        labels.push_back(scored[static_cast<uint64_t>(rank)].second);
    }
    return labels;
}

class EvenLabelFilter : public vsag::Filter {
public:
    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return id % 2 == 0;
    }
};

/// Rejects every label, leaving each sampled query without any reference neighbor.
class RejectAllFilter : public vsag::Filter {
public:
    [[nodiscard]] bool
    CheckValid(int64_t /*id*/) const override {
        return false;
    }
};

float
recall_of(const vsag::DatasetPtr& result, const std::vector<int64_t>& groundtruth) {
    if (result == nullptr or groundtruth.empty()) {
        return 0.0F;
    }
    const std::unordered_set<int64_t> reference(groundtruth.begin(), groundtruth.end());
    const auto* ids = result->GetIds();
    int64_t hits = 0;
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        if (ids[i] >= 0 and reference.count(ids[i]) != 0) {
            hits++;
        }
    }
    return static_cast<float>(hits) / static_cast<float>(groundtruth.size());
}

vsag::IndexPtr
make_index(const std::string& base_quantization_type, const std::string& metric = "l2") {
    const auto params = fmt::format(R"({{"dtype":"float32","metric_type":"{}","dim":{},)"
                                    R"("index_param":{{"max_degree":16,"ef_construction":64,)"
                                    R"("base_quantization_type":"{}","build_thread_count":1}}}})",
                                    metric,
                                    DIM,
                                    base_quantization_type);
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    return created.value();
}

/// Writes `vectors` as a dense float32 file (uint32 rows, uint32 dim, then the values).
void
write_base_file(const std::string& path, const std::vector<float>& vectors) {
    const auto rows = static_cast<uint32_t>(vectors.size() / static_cast<uint64_t>(DIM));
    const auto dim = static_cast<uint32_t>(DIM);
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
    out.write(reinterpret_cast<const char*>(vectors.data()),
              static_cast<std::streamsize>(sizeof(float) * vectors.size()));
}

vsag::DatasetPtr
make_base_dataset(const std::vector<float>& vectors) {
    static std::vector<int64_t> ids = [] {
        std::vector<int64_t> labels(static_cast<uint64_t>(COUNT));
        for (int64_t i = 0; i < COUNT; ++i) {
            labels[static_cast<uint64_t>(i)] = i;
        }
        return labels;
    }();
    return vsag::Dataset::Make()
        ->NumElements(COUNT)
        ->Dim(DIM)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
}

/// Builds (and trains when required) the index for the test data.
void
build_index(const vsag::IndexPtr& index, const std::vector<float>& vectors) {
    auto base = make_base_dataset(vectors);
    if (index->CheckFeature(vsag::IndexFeature::NEED_TRAIN)) {
        REQUIRE(index->Train(base).has_value());
    }
    REQUIRE(index->Build(base).has_value());
}

vsag::DatasetPtr
make_query_dataset(const std::vector<float>& queries) {
    return vsag::Dataset::Make()
        ->NumElements(QUERY_COUNT)
        ->Dim(DIM)
        ->Float32Vectors(queries.data())
        ->Owner(false);
}

vsag::DatasetPtr
knn_search(const vsag::IndexPtr& index,
           const float* query,
           const vsag::FilterPtr& filter = nullptr) {
    auto query_dataset =
        vsag::Dataset::Make()->NumElements(1)->Dim(DIM)->Float32Vectors(query)->Owner(false);
    auto result = index->KnnSearch(query_dataset, TOPK, SEARCH_PARAMS, filter);
    REQUIRE(result.has_value());
    return result.value();
}

vsag::JsonType
analyze(const vsag::IndexPtr& index,
        const std::vector<float>& queries,
        const std::string& params_str,
        const vsag::FilterPtr& filter) {
    vsag::SearchRequest request;
    request.query_ = make_query_dataset(queries);
    request.topk_ = TOPK;
    request.params_str_ = params_str;
    request.filter_ = filter;
    request.enable_filter_ = filter != nullptr;
    return vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
}

std::vector<float>
make_uniform_vectors(uint64_t count, int64_t dim, uint64_t seed) {
    std::vector<float> vectors(count * static_cast<uint64_t>(dim));
    uint64_t state = seed * 0x9E3779B97F4A7C15ULL + 1;
    for (auto& value : vectors) {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        value = static_cast<float>((state >> 40) % 1000ULL) / 1000.0F;
    }
    return vectors;
}

vsag::IndexPtr
make_param_index(int64_t dim, const std::string& index_param) {
    const auto params =
        fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},"index_param":{{{}}}}})",
                    dim,
                    index_param);
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    return created.value();
}

vsag::DatasetPtr
make_dataset(const std::vector<float>& data,
             int64_t count,
             int64_t dim,
             std::vector<int64_t>& ids) {
    ids.resize(static_cast<uint64_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        ids[static_cast<uint64_t>(i)] = i;
    }
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(data.data())
        ->Owner(false);
}

void
write_base_file(const std::string& path,
                const std::vector<float>& data,
                int64_t count,
                int64_t dim) {
    const auto rows = static_cast<uint32_t>(count);
    const auto d = static_cast<uint32_t>(dim);
    std::ofstream out(path, std::ios::binary | std::ios::out | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&d), sizeof(d));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(sizeof(float) * data.size()));
}

float
distance_to_label(const std::vector<float>& data, int64_t dim, int64_t label, const float* query) {
    float distance = 0.0F;
    for (int64_t d = 0; d < dim; ++d) {
        const float diff = data[static_cast<uint64_t>(label * dim + d)] - query[d];
        distance += diff * diff;
    }
    return distance;
}

std::vector<std::pair<float, int64_t>>
brute_force_all(const std::vector<float>& data, int64_t count, int64_t dim, const float* query) {
    std::vector<std::pair<float, int64_t>> scored;
    scored.reserve(static_cast<uint64_t>(count));
    for (int64_t id = 0; id < count; ++id) {
        scored.emplace_back(distance_to_label(data, dim, id, query), id);
    }
    std::sort(scored.begin(), scored.end());
    return scored;
}

void
save_groundtruth(const std::string& path,
                 int64_t rows,
                 int64_t dim,
                 const std::vector<int64_t>& ids,
                 const std::vector<float>& distances) {
    auto groundtruth = vsag::Dataset::Make()
                           ->NumElements(rows)
                           ->Dim(dim)
                           ->Ids(const_cast<int64_t*>(ids.data()))
                           ->Distances(const_cast<float*>(distances.data()))
                           ->Owner(false);
    REQUIRE(vsag::SaveGroundTruth(path, groundtruth).has_value());
}

vsag::JsonType
analyze_full(const vsag::IndexPtr& index,
             const std::vector<float>& queries,
             int64_t query_count,
             int64_t dim,
             int64_t topk,
             const std::string& params,
             const vsag::FilterPtr& filter = nullptr) {
    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(query_count)
                         ->Dim(dim)
                         ->Float32Vectors(const_cast<float*>(queries.data()))
                         ->Owner(false);
    request.topk_ = topk;
    request.params_str_ = params;
    request.filter_ = filter;
    request.enable_filter_ = filter != nullptr;
    return vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
}

/// Labels returned by one single-query search. Called with the candidate-pool width and reorder
/// disabled this is the pre-reorder pool an analyzed search works from.
std::unordered_set<int64_t>
search_labels(const vsag::IndexPtr& index,
              const float* query,
              int64_t topk,
              const std::string& params_str,
              int64_t dim) {
    auto query_dataset =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(query)->Owner(false);
    auto result = index->KnnSearch(query_dataset, topk, params_str, vsag::FilterPtr{});
    REQUIRE(result.has_value());
    std::unordered_set<int64_t> labels;
    const auto* ids = result.value()->GetIds();
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        if (ids[i] >= 0) {
            labels.insert(ids[i]);
        }
    }
    return labels;
}

/// Sum of the five cause buckets of one `missed_recall` object.
uint64_t
missed_cause_total(const vsag::JsonType& missed) {
    uint64_t total = 0;
    for (const auto* name :
         {"never_reached", "evicted_from_candidates", "lost_in_reorder", "topk_cut", "unknown"}) {
        total += missed["summary"][name]["count"].GetUint64();
    }
    return total;
}

}  // namespace

TEST_CASE("HGraph analysis honours the request filter", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    auto index = make_index("fp32");
    build_index(index, vectors);

    auto filter = std::make_shared<EvenLabelFilter>();
    const auto keep = [](int64_t id) { return id % 2 == 0; };

    float expected_recall = 0.0F;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const auto* query = queries.data() + q * DIM;
        const auto groundtruth = brute_force_groundtruth(vectors, query, TOPK, keep);
        auto result = knn_search(index, query, filter);
        // The filter must restrict the result set to valid labels.
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            const auto label = result->GetIds()[i];
            REQUIRE((label < 0 or label % 2 == 0));
        }
        expected_recall += recall_of(result, groundtruth);
    }
    expected_recall /= static_cast<float>(QUERY_COUNT);

    const auto stats = analyze(index, queries, SEARCH_PARAMS, filter);
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
    REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(expected_recall).epsilon(0.0001));
}

TEST_CASE("HGraph analysis consumes supplied ground truth", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    auto index = make_index("fp32");
    build_index(index, vectors);

    std::vector<int64_t> gt_ids;
    std::vector<float> gt_distances;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const auto labels = brute_force_groundtruth(vectors, queries.data() + q * DIM, TOPK);
        for (const auto label : labels) {
            gt_ids.push_back(label);
            gt_distances.push_back(l2_sqr(vectors.data() + label * DIM, queries.data() + q * DIM));
        }
    }

    SECTION("Supplied ground truth is the recall reference") {
        TempFile groundtruth_file("groundtruth");
        auto groundtruth = vsag::Dataset::Make()
                               ->NumElements(QUERY_COUNT)
                               ->Dim(TOPK)
                               ->Ids(gt_ids.data())
                               ->Distances(gt_distances.data())
                               ->Owner(false);
        REQUIRE(vsag::SaveGroundTruth(groundtruth_file.Path(), groundtruth).has_value());

        float expected_recall = 0.0F;
        for (int64_t q = 0; q < QUERY_COUNT; ++q) {
            auto result = knn_search(index, queries.data() + q * DIM);
            const std::vector<int64_t> reference(gt_ids.begin() + q * TOPK,
                                                 gt_ids.begin() + (q + 1) * TOPK);
            expected_recall += recall_of(result, reference);
        }
        expected_recall /= static_cast<float>(QUERY_COUNT);

        const auto params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                        R"("groundtruth_path":"{}"}}}})",
                                        groundtruth_file.Path());
        const auto stats = analyze(index, queries, params, nullptr);
        REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
        REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(expected_recall).epsilon(0.0001));
    }

    SECTION("The filter also applies to supplied ground truth") {
        TempFile groundtruth_file("groundtruth_filtered");
        auto groundtruth = vsag::Dataset::Make()
                               ->NumElements(QUERY_COUNT)
                               ->Dim(TOPK)
                               ->Ids(gt_ids.data())
                               ->Distances(gt_distances.data())
                               ->Owner(false);
        REQUIRE(vsag::SaveGroundTruth(groundtruth_file.Path(), groundtruth).has_value());

        auto filter = std::make_shared<EvenLabelFilter>();
        float expected_recall = 0.0F;
        int64_t counted_queries = 0;
        for (int64_t q = 0; q < QUERY_COUNT; ++q) {
            std::vector<int64_t> reference;
            for (int64_t rank = 0; rank < TOPK; ++rank) {
                const auto label = gt_ids[static_cast<uint64_t>(q * TOPK + rank)];
                if (label % 2 == 0) {
                    reference.push_back(label);
                }
            }
            if (reference.empty()) {
                continue;
            }
            auto result = knn_search(index, queries.data() + q * DIM, filter);
            expected_recall += recall_of(result, reference);
            counted_queries++;
        }
        REQUIRE(counted_queries > 0);
        expected_recall /= static_cast<float>(counted_queries);

        const auto params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                        R"("groundtruth_path":"{}"}}}})",
                                        groundtruth_file.Path());
        const auto stats = analyze(index, queries, params, filter);
        REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
        REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(expected_recall).epsilon(0.0001));
    }
}

TEST_CASE("HGraph analysis consumes supplied base vectors", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    TempFile base_file("base");
    {
        const auto rows = static_cast<uint32_t>(COUNT);
        const auto dim = static_cast<uint32_t>(DIM);
        std::ofstream out(base_file.Path(), std::ios::binary | std::ios::out | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        out.write(reinterpret_cast<const char*>(vectors.data()),
                  static_cast<std::streamsize>(sizeof(float) * vectors.size()));
    }

    std::vector<std::vector<int64_t>> groundtruth(static_cast<uint64_t>(QUERY_COUNT));
    float expected_recall = 0.0F;

    auto index = make_index("fp32");
    build_index(index, vectors);
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        groundtruth[static_cast<uint64_t>(q)] =
            brute_force_groundtruth(vectors, queries.data() + q * DIM, TOPK);
        expected_recall += recall_of(knn_search(index, queries.data() + q * DIM),
                                     groundtruth[static_cast<uint64_t>(q)]);
    }
    expected_recall /= static_cast<float>(QUERY_COUNT);

    const auto base_params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                         R"("base_path":"{}"}}}})",
                                         base_file.Path());

    SECTION("Original base vectors give an exact reference") {
        const auto stats = analyze(index, queries, base_params, nullptr);
        REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
        REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(expected_recall).epsilon(0.0001));
    }

    SECTION("An fp32 index is exact without any supplied input") {
        const auto stats = analyze(index, queries, SEARCH_PARAMS, nullptr);
        REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
    }

    SECTION("A quantized index is approximate without supplied input") {
        auto sq8_index = make_index("sq8");
        build_index(sq8_index, vectors);
        const auto stats = analyze(sq8_index, queries, SEARCH_PARAMS, nullptr);
        REQUIRE(stats["_analysis"]["reference"].GetString() == "approximate");
        REQUIRE(stats["recall_query"].GetFloat() >= 0.0F);
        REQUIRE(stats["recall_query"].GetFloat() <= 1.0F);

        const auto with_base = analyze(sq8_index, queries, base_params, nullptr);
        REQUIRE(with_base["_analysis"]["reference"].GetString() == "exact");

        const auto static_stats = vsag::JsonType::Parse(sq8_index->GetStats());
        REQUIRE(static_stats["_analysis"]["reference"].GetString() == "approximate");
    }
}

TEST_CASE("HGraph analysis saves generated ground truth", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    auto index = make_index("fp32");
    build_index(index, vectors);

    TempFile groundtruth_file("saved_groundtruth");
    const auto params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                    R"("save_groundtruth_path":"{}"}}}})",
                                    groundtruth_file.Path());
    const auto stats = analyze(index, queries, params, nullptr);
    REQUIRE(stats["recall_query"].IsNumber());

    auto loaded = vsag::LoadGroundTruth(groundtruth_file.Path());
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->GetNumElements() == QUERY_COUNT);
    REQUIRE(loaded.value()->GetDim() == TOPK);
    const auto* ids = loaded.value()->GetIds();
    const auto* distances = loaded.value()->GetDistances();
    for (int64_t i = 0; i < QUERY_COUNT * TOPK; ++i) {
        REQUIRE(ids[i] >= 0);
        REQUIRE(ids[i] < COUNT);
    }
    // Rows are written nearest-first and carry the exact L2 distance of the saved label.
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const auto* query = queries.data() + q * DIM;
        for (int64_t rank = 0; rank < TOPK; ++rank) {
            const int64_t offset = q * TOPK + rank;
            const auto expected_distance = l2_sqr(vectors.data() + ids[offset] * DIM, query);
            REQUIRE(distances[offset] == Catch::Approx(expected_distance).epsilon(0.005));
            if (rank > 0) {
                REQUIRE(distances[offset - 1] <= distances[offset]);
            }
        }
    }
}

TEST_CASE("HGraph analysis limits supplied ground truth to topk", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    auto index = make_index("fp32");
    build_index(index, vectors);

    // Per query: the exact nearest TOPK labels followed by three farther labels.
    constexpr int64_t WIDE_DIM = TOPK + 3;
    std::vector<int64_t> wide_ids;
    std::vector<float> wide_distances;
    std::vector<int64_t> exact_ids;
    std::vector<float> exact_distances;
    std::vector<int64_t> narrow_ids;
    std::vector<float> narrow_distances;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const auto* query = queries.data() + q * DIM;
        std::vector<std::pair<float, int64_t>> scored;
        for (int64_t id = 0; id < COUNT; ++id) {
            scored.emplace_back(l2_sqr(vectors.data() + id * DIM, query), id);
        }
        std::sort(scored.begin(), scored.end());
        for (int64_t rank = 0; rank < WIDE_DIM; ++rank) {
            wide_ids.push_back(scored[rank].second);
            wide_distances.push_back(scored[rank].first);
            if (rank < TOPK) {
                exact_ids.push_back(scored[rank].second);
                exact_distances.push_back(scored[rank].first);
                if (rank < TOPK - 1) {
                    narrow_ids.push_back(scored[rank].second);
                    narrow_distances.push_back(scored[rank].first);
                }
            }
        }
    }

    TempFile wide_file("wide_groundtruth");
    TempFile exact_file("exact_groundtruth");
    TempFile narrow_file("narrow_groundtruth");
    const auto save = [](const std::string& path,
                         int64_t dim,
                         std::vector<int64_t>& ids,
                         std::vector<float>& distances) {
        auto groundtruth = vsag::Dataset::Make()
                               ->NumElements(QUERY_COUNT)
                               ->Dim(dim)
                               ->Ids(ids.data())
                               ->Distances(distances.data())
                               ->Owner(false);
        REQUIRE(vsag::SaveGroundTruth(path, groundtruth).has_value());
    };
    save(wide_file.Path(), WIDE_DIM, wide_ids, wide_distances);
    save(exact_file.Path(), TOPK, exact_ids, exact_distances);
    save(narrow_file.Path(), TOPK - 1, narrow_ids, narrow_distances);

    const auto make_params = [](const std::string& path) {
        return fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                           R"("groundtruth_path":"{}"}}}})",
                           path);
    };

    SECTION("A wider ground truth scores like an exact-width one") {
        float expected_recall = 0.0F;
        for (int64_t q = 0; q < QUERY_COUNT; ++q) {
            const std::vector<int64_t> reference(exact_ids.begin() + q * TOPK,
                                                 exact_ids.begin() + (q + 1) * TOPK);
            expected_recall += recall_of(knn_search(index, queries.data() + q * DIM), reference);
        }
        expected_recall /= static_cast<float>(QUERY_COUNT);

        const auto exact_stats = analyze(index, queries, make_params(exact_file.Path()), nullptr);
        const auto wide_stats = analyze(index, queries, make_params(wide_file.Path()), nullptr);
        REQUIRE(exact_stats["recall_query"].IsNumber());
        REQUIRE(wide_stats["recall_query"].IsNumber());
        REQUIRE(exact_stats["recall_query"].GetFloat() ==
                Catch::Approx(expected_recall).epsilon(0.0001));
        REQUIRE(wide_stats["recall_query"].GetFloat() ==
                Catch::Approx(expected_recall).epsilon(0.0001));
        REQUIRE(wide_stats["_analysis"]["reference"].GetString() == "exact");
    }

    SECTION("A narrower ground truth is rejected") {
        REQUIRE_THROWS_AS(analyze(index, queries, make_params(narrow_file.Path()), nullptr),
                          vsag::VsagException);
        try {
            analyze(index, queries, make_params(narrow_file.Path()), nullptr);
            FAIL("expected VsagException");
        } catch (const vsag::VsagException& exception) {
            REQUIRE(exception.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            const std::string message = exception.what();
            REQUIRE(message.find("must be at least topk") != std::string::npos);
        }
    }
}

TEST_CASE("HGraph analysis skips empty recall references", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    auto index = make_index("fp32");
    build_index(index, vectors);
    auto filter = std::make_shared<RejectAllFilter>();

    const auto check_skipped = [](const vsag::JsonType& stats) {
        REQUIRE(stats["recall_query"]["skipped_reason"].GetString() ==
                "no ground-truth neighbors pass the filter");
        REQUIRE(stats["avg_distance_query"]["skipped_reason"].GetString() ==
                "no ground-truth neighbors pass the filter");
        REQUIRE(stats["_analysis"]["skipped"].Contains("recall_query"));
        REQUIRE(stats["_analysis"]["skipped"].Contains("avg_distance_query"));
        REQUIRE(stats["_analysis"]["status"].GetString() == "partial");
        REQUIRE(stats["time_cost_query"].IsNumber());
        REQUIRE(std::isfinite(stats["time_cost_query"].GetFloat()));
    };

    SECTION("Computed ground truth with a rejecting filter") {
        check_skipped(analyze(index, queries, SEARCH_PARAMS, filter));
    }

    SECTION("Supplied ground truth with a rejecting filter") {
        std::vector<int64_t> gt_ids;
        std::vector<float> gt_distances;
        for (int64_t q = 0; q < QUERY_COUNT; ++q) {
            const auto* query = queries.data() + q * DIM;
            for (const auto label : brute_force_groundtruth(vectors, query, TOPK)) {
                gt_ids.push_back(label);
                gt_distances.push_back(l2_sqr(vectors.data() + label * DIM, query));
            }
        }
        TempFile groundtruth_file("rejected_groundtruth");
        auto groundtruth = vsag::Dataset::Make()
                               ->NumElements(QUERY_COUNT)
                               ->Dim(TOPK)
                               ->Ids(gt_ids.data())
                               ->Distances(gt_distances.data())
                               ->Owner(false);
        REQUIRE(vsag::SaveGroundTruth(groundtruth_file.Path(), groundtruth).has_value());
        const auto params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                        R"("groundtruth_path":"{}"}}}})",
                                        groundtruth_file.Path());
        check_skipped(analyze(index, queries, params, filter));
    }
}

namespace {

/// Accepts every label but only vectors whose one-byte extra info is 'k'.
class ExtraInfoKeepFilter : public vsag::Filter {
public:
    [[nodiscard]] bool
    CheckValid(int64_t /*id*/) const override {
        return true;
    }

    [[nodiscard]] bool
    CheckValid(const char* data) const override {
        return data[0] == 'k';
    }
};

}  // namespace

TEST_CASE("HGraph analysis applies the extra-info filter like the search",
          "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    const auto params =
        fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},"extra_info_size":1,)"
                    R"("index_param":{{"max_degree":16,"ef_construction":64,)"
                    R"("base_quantization_type":"fp32","build_thread_count":1}}}})",
                    DIM);
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<char> extra_infos(static_cast<uint64_t>(COUNT));
    for (int64_t i = 0; i < COUNT; ++i) {
        extra_infos[static_cast<uint64_t>(i)] = i % 3 == 0 ? 'k' : 'r';
    }
    auto base = make_base_dataset(vectors);
    base->ExtraInfos(extra_infos.data());
    REQUIRE(index->Build(base).has_value());

    constexpr const char* extra_info_search = R"({"hgraph":{"ef_search":64,)"
                                              R"("use_extra_info_filter":true}})";
    auto filter = std::make_shared<ExtraInfoKeepFilter>();
    const auto keep = [](int64_t id) { return id % 3 == 0; };
    float expected_recall = 0.0F;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const auto* query = queries.data() + q * DIM;
        auto query_dataset =
            vsag::Dataset::Make()->NumElements(1)->Dim(DIM)->Float32Vectors(query)->Owner(false);
        auto result = index->KnnSearch(query_dataset, TOPK, extra_info_search, filter);
        REQUIRE(result.has_value());
        expected_recall +=
            recall_of(result.value(), brute_force_groundtruth(vectors, query, TOPK, keep));
    }
    expected_recall /= static_cast<float>(QUERY_COUNT);

    const auto stats = analyze(index, queries, extra_info_search, filter);
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
    REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(expected_recall).epsilon(0.0001));
}

TEST_CASE("HGraph analysis keeps deleted vectors out of the reference", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    auto index = make_index("fp32");
    build_index(index, vectors);

    // Remove each query's nearest neighbor; the search can never return them again.
    std::unordered_set<int64_t> removed;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        removed.insert(brute_force_groundtruth(vectors, queries.data() + q * DIM, 1).front());
    }
    for (const auto label : removed) {
        REQUIRE(index->Remove(label).has_value());
    }
    const auto keep = [&removed](int64_t id) { return removed.count(id) == 0; };

    float expected_recall = 0.0F;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const auto* query = queries.data() + q * DIM;
        expected_recall += recall_of(knn_search(index, query),
                                     brute_force_groundtruth(vectors, query, TOPK, keep));
    }
    expected_recall /= static_cast<float>(QUERY_COUNT);

    TempFile groundtruth_file("deleted_groundtruth");
    const auto params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                    R"("save_groundtruth_path":"{}"}}}})",
                                    groundtruth_file.Path());
    const auto stats = analyze(index, queries, params, nullptr);
    REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(expected_recall).epsilon(0.0001));

    auto loaded = vsag::LoadGroundTruth(groundtruth_file.Path());
    REQUIRE(loaded.has_value());
    const auto* ids = loaded.value()->GetIds();
    for (int64_t i = 0; i < QUERY_COUNT * TOPK; ++i) {
        REQUIRE(removed.count(ids[i]) == 0);
    }
}

TEST_CASE("HGraph analysis saves a loadable ground truth for empty references",
          "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    const auto queries = make_queries();
    auto index = make_index("fp32");
    build_index(index, vectors);

    TempFile groundtruth_file("empty_groundtruth");
    const auto save_params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                         R"("save_groundtruth_path":"{}"}}}})",
                                         groundtruth_file.Path());
    const auto stats = analyze(index, queries, save_params, std::make_shared<RejectAllFilter>());
    // Nothing was scored, so there is no recall reference.
    REQUIRE(stats["_analysis"]["reference"].GetString() == "none");

    // The file is still written, padded with -1 up to topk.
    auto loaded = vsag::LoadGroundTruth(groundtruth_file.Path());
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->GetNumElements() == QUERY_COUNT);
    REQUIRE(loaded.value()->GetDim() == TOPK);
    for (int64_t i = 0; i < QUERY_COUNT * TOPK; ++i) {
        REQUIRE(loaded.value()->GetIds()[i] == -1);
    }

    // Loading it back for the same topk is accepted, and the padding is not scored.
    const auto load_params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                         R"("groundtruth_path":"{}"}}}})",
                                         groundtruth_file.Path());
    const auto reloaded = analyze(index, queries, load_params, nullptr);
    REQUIRE(reloaded["recall_query"].Contains("skipped_reason"));
    REQUIRE(reloaded["_analysis"]["reference"].GetString() == "none");
}

namespace {

/// Builds an fp32 HGraph whose first vector carries the live label -1.
vsag::IndexPtr
make_index_with_negative_label(const std::vector<float>& vectors, std::vector<int64_t>& labels) {
    labels.resize(static_cast<uint64_t>(COUNT));
    for (int64_t i = 0; i < COUNT; ++i) {
        labels[static_cast<uint64_t>(i)] = i == 0 ? -1 : i;
    }
    auto index = make_index("fp32");
    auto base = vsag::Dataset::Make()
                    ->NumElements(COUNT)
                    ->Dim(DIM)
                    ->Ids(labels.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    return index;
}

}  // namespace

TEST_CASE("HGraph analysis keeps a live label -1 in the reference", "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    std::vector<int64_t> labels;
    auto index = make_index_with_negative_label(vectors, labels);

    // The query is the vector labelled -1, so it is its own nearest neighbor.
    const std::vector<int64_t> gt_ids{-1};
    const std::vector<float> gt_distances{0.0F};
    TempFile groundtruth_file("negative_label_groundtruth");
    auto groundtruth = vsag::Dataset::Make()
                           ->NumElements(1)
                           ->Dim(1)
                           ->Ids(gt_ids.data())
                           ->Distances(gt_distances.data())
                           ->Owner(false);
    REQUIRE(vsag::SaveGroundTruth(groundtruth_file.Path(), groundtruth).has_value());

    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(DIM)
                         ->Float32Vectors(vectors.data())
                         ->Owner(false);
    request.topk_ = 1;
    request.params_str_ = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                      R"("groundtruth_path":"{}"}}}})",
                                      groundtruth_file.Path());
    const auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
    REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(1.0F));
}

TEST_CASE("HGraph analysis does not save padding that collides with a live label",
          "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    std::vector<int64_t> labels;
    auto index = make_index_with_negative_label(vectors, labels);
    const auto queries = make_queries();

    TempFile groundtruth_file("colliding_padding");
    const auto params = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                    R"("save_groundtruth_path":"{}"}}}})",
                                    groundtruth_file.Path());
    // Every row is empty and would need -1 padding, which would read back as the live label.
    const auto stats = analyze(index, queries, params, std::make_shared<RejectAllFilter>());
    REQUIRE(stats["_analysis"]["reference"].GetString() == "none");
    REQUIRE_FALSE(std::filesystem::exists(groundtruth_file.Path()));
}

TEST_CASE("HGraph analysis reports fp32 storage of half-precision input as exact",
          "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    std::vector<uint16_t> half_vectors(vectors.size());
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        half_vectors[i] = vsag::generic::FloatToFP16(vectors[i]);
    }
    const auto params = fmt::format(R"({{"dtype":"float16","metric_type":"l2","dim":{},)"
                                    R"("index_param":{{"max_degree":16,"ef_construction":64,)"
                                    R"("base_quantization_type":"fp32","build_thread_count":1}}}})",
                                    DIM);
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto base = make_base_dataset(vectors);
    base->Float16Vectors(half_vectors.data());
    REQUIRE(index->Build(base).has_value());

    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(DIM)
                         ->Float16Vectors(half_vectors.data())
                         ->Owner(false);
    request.topk_ = TOPK;
    request.params_str_ = SEARCH_PARAMS;
    const auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
}

TEST_CASE("HGraph analysis leaves search parameter errors to the search",
          "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    auto index = make_index("fp32");
    build_index(index, vectors);

    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(DIM)
                         ->Float32Vectors(vectors.data())
                         ->Owner(false);
    request.topk_ = TOPK;
    // A mistyped flag is rejected by the search parameter parsing, as it is for KnnSearch.
    request.params_str_ = R"({"hgraph":{"ef_search":64,"use_extra_info_filter":1}})";
    REQUIRE_THROWS_WITH(index->AnalyzeIndexBySearch(request),
                        Catch::Matchers::ContainsSubstring("use_extra_info_filter"));
}

TEST_CASE("HGraph analysis reports native int8 storage as exact", "[ut][analyzer][hgraph]") {
    std::vector<int8_t> vectors(static_cast<uint64_t>(COUNT * DIM));
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = static_cast<int8_t>(static_cast<int64_t>((i * 37) % 255) - 127);
    }
    std::vector<int64_t> labels(static_cast<uint64_t>(COUNT));
    for (int64_t i = 0; i < COUNT; ++i) {
        labels[static_cast<uint64_t>(i)] = i;
    }
    const auto params = fmt::format(R"({{"dtype":"int8","metric_type":"l2","dim":{},)"
                                    R"("index_param":{{"max_degree":16,"ef_construction":64,)"
                                    R"("base_quantization_type":"int8","build_thread_count":1}}}})",
                                    DIM);
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto base = vsag::Dataset::Make()
                    ->NumElements(COUNT)
                    ->Dim(DIM)
                    ->Ids(labels.data())
                    ->Int8Vectors(vectors.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    // The int8 quantizer copies int8 input unchanged, so its reference has no quantization loss.
    const auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");

    vsag::SearchRequest request;
    request.query_ =
        vsag::Dataset::Make()->NumElements(1)->Dim(DIM)->Int8Vectors(vectors.data())->Owner(false);
    request.topk_ = TOPK;
    request.params_str_ = SEARCH_PARAMS;
    const auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(analysis["_analysis"]["reference"].GetString() == "exact");
}

TEST_CASE("HGraph analysis reports matching half-precision storage as exact",
          "[ut][analyzer][hgraph]") {
    const auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    std::vector<uint16_t> half_vectors(vectors.size());
    struct Case {
        const char* dtype;
        const char* quantization;
        const char* metric;
        const char* reference;
    };
    const auto test_case = GENERATE(Case{"float16", "fp16", "l2", "exact"},
                                    Case{"bfloat16", "bf16", "ip", "exact"},
                                    Case{"float16", "fp16", "cosine", "approximate"},
                                    Case{"float16", "bf16", "l2", "approximate"});
    const bool bf16_input = std::string(test_case.dtype) == "bfloat16";
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        half_vectors[i] = bf16_input ? vsag::generic::FloatToBF16(vectors[i])
                                     : vsag::generic::FloatToFP16(vectors[i]);
    }
    const auto params = fmt::format(R"({{"dtype":"{}","metric_type":"{}","dim":{},)"
                                    R"("index_param":{{"max_degree":16,"ef_construction":64,)"
                                    R"("base_quantization_type":"{}","build_thread_count":1}}}})",
                                    test_case.dtype,
                                    test_case.metric,
                                    DIM,
                                    test_case.quantization);
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto base = make_base_dataset(vectors);
    // Dataset carries both fp16 and bf16 input through Float16Vectors.
    base->Float16Vectors(half_vectors.data());
    REQUIRE(index->Build(base).has_value());

    const auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["_analysis"]["reference"].GetString() == test_case.reference);
}

TEST_CASE("HGraph analysis decodes fp16 queries like the search", "[ut][analyzer][hgraph]") {
    // Two vectors: all zeros and all 2^-15 (an fp16 subnormal). A zero query must match the first.
    constexpr int64_t count = 2;
    constexpr uint16_t fp16_two_pow_minus_15 = 0x0200;
    std::vector<uint16_t> half_vectors(static_cast<uint64_t>(count * DIM), 0);
    std::vector<float> float_vectors(half_vectors.size(), 0.0F);
    for (int64_t d = 0; d < DIM; ++d) {
        half_vectors[static_cast<uint64_t>(DIM + d)] = fp16_two_pow_minus_15;
        float_vectors[static_cast<uint64_t>(DIM + d)] = std::ldexp(1.0F, -15);
    }
    std::vector<int64_t> labels = {0, 1};
    const auto params = fmt::format(R"({{"dtype":"float16","metric_type":"l2","dim":{},)"
                                    R"("index_param":{{"max_degree":16,"ef_construction":64,)"
                                    R"("base_quantization_type":"fp32","build_thread_count":1}}}})",
                                    DIM);
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(DIM)
                    ->Ids(labels.data())
                    ->Float16Vectors(half_vectors.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    TempFile base_file("half_base");
    write_base_file(base_file.Path(), float_vectors);

    std::vector<uint16_t> zero_query(static_cast<uint64_t>(DIM), 0);
    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(DIM)
                         ->Float16Vectors(zero_query.data())
                         ->Owner(false);
    request.topk_ = 1;
    request.params_str_ = fmt::format(
        R"({{"hgraph":{{"ef_search":64}},"analyze":{{"base_path":"{}"}}}})", base_file.Path());
    const auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
    REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(1.0F));
}

TEST_CASE("HGraph analysis uses an exact cosine reference for supplied base vectors",
          "[ut][analyzer][hgraph]") {
    auto vectors = make_vectors(static_cast<uint64_t>(COUNT));
    // A zero row has no direction; Normalize keeps it at zero, so its cosine distance is 1.
    std::fill(vectors.begin(), vectors.begin() + DIM, 0.0F);
    const auto queries = make_queries();
    TempFile base_file("cosine_base");
    write_base_file(base_file.Path(), vectors);

    auto index = make_index("sq8", "cosine");
    build_index(index, vectors);

    auto cosine_distance = [](const float* lhs, const float* rhs) {
        float dot = 0.0F;
        float lhs_norm = 0.0F;
        float rhs_norm = 0.0F;
        for (int64_t d = 0; d < DIM; ++d) {
            dot += lhs[d] * rhs[d];
            lhs_norm += lhs[d] * lhs[d];
            rhs_norm += rhs[d] * rhs[d];
        }
        const float denominator = std::sqrt(lhs_norm) * std::sqrt(rhs_norm);
        return 1.0F - (denominator == 0.0F ? 0.0F : dot / denominator);
    };
    float expected_recall = 0.0F;
    for (int64_t q = 0; q < QUERY_COUNT; ++q) {
        const float* query = queries.data() + q * DIM;
        std::vector<std::pair<float, int64_t>> scored;
        for (int64_t id = 0; id < COUNT; ++id) {
            scored.emplace_back(cosine_distance(vectors.data() + id * DIM, query), id);
        }
        std::sort(scored.begin(), scored.end());
        std::vector<int64_t> groundtruth;
        for (int64_t rank = 0; rank < TOPK; ++rank) {
            groundtruth.push_back(scored[static_cast<uint64_t>(rank)].second);
        }
        expected_recall += recall_of(knn_search(index, query), groundtruth);
    }
    expected_recall /= static_cast<float>(QUERY_COUNT);

    const auto stats =
        analyze(index,
                queries,
                fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{"base_path":"{}"}}}})",
                            base_file.Path()),
                nullptr);
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
    REQUIRE(stats["recall_query"].GetFloat() == Catch::Approx(expected_recall).epsilon(0.0001));
}

TEST_CASE("HGraph missed-recall analysis reports the documented schema", "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 300;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 10;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 3);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    TempFile base_file("missed_recall_base");
    write_base_file(base_file.Path(), vectors, count, dim);
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq8",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Train(base).has_value());
    REQUIRE(index->Build(base).has_value());

    const auto params = [&base_file](const std::string& search, const std::string& missed) {
        return fmt::format(R"({{"hgraph":{{"ef_search":{}}},"analyze":{{"base_path":"{}",)"
                           R"("missed_recall":{{{}}}}}}})",
                           search,
                           base_file.Path(),
                           missed);
    };

    SECTION("Disabled by default") {
        const auto stats =
            analyze_full(index, queries, query_count, dim, topk, params("8", R"("enable":false)"));
        REQUIRE_FALSE(stats.Contains("missed_recall"));
        REQUIRE_FALSE(stats["_analysis"]["skipped"].Contains("missed_recall"));
    }

    SECTION("Enabled with the defaults") {
        const auto stats =
            analyze_full(index, queries, query_count, dim, topk, params("1", R"("enable":true)"));
        REQUIRE(stats.Contains("missed_recall"));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["reference"]["type"].GetString() == "exact");
        REQUIRE(missed["reference"]["source"].GetString() == "base");
        REQUIRE(missed["queries_analyzed"].GetUint64() == static_cast<uint64_t>(query_count));
        REQUIRE(missed["expected_total"].GetUint64() == static_cast<uint64_t>(query_count * topk));
        REQUIRE(missed["missed_total"].GetUint64() > 0);
        REQUIRE(missed["excluded"]["removed"].GetUint64() == 0);
        REQUIRE(missed["excluded"]["filtered_out"].GetUint64() == 0);

        float ratio_sum = 0.0F;
        uint64_t count_sum = 0;
        for (const auto* name : {"never_reached",
                                 "evicted_from_candidates",
                                 "lost_in_reorder",
                                 "topk_cut",
                                 "unknown"}) {
            INFO("cause: " << name);
            REQUIRE(missed["summary"].Contains(name));
            count_sum += missed["summary"][name]["count"].GetUint64();
            ratio_sum += missed["summary"][name]["ratio"].GetFloat();
        }
        REQUIRE(count_sum == missed["missed_total"].GetUint64());
        REQUIRE(ratio_sum == Catch::Approx(1.0F).epsilon(0.0001));
        REQUIRE(missed["samples"].IsArray());
        REQUIRE(missed["samples"].GetInnerJson()->size() <= 20);
        REQUIRE_FALSE(missed["samples"].GetInnerJson()->empty());
        REQUIRE_FALSE(missed["quantization"]["evaluated"].GetBool());
        REQUIRE(missed["quantization"]["reason"].GetString() ==
                "hgraph keeps no lossless precise copy separate from its search codes");
        for (const auto& sample : *missed["samples"].GetInnerJson()) {
            REQUIRE(sample.contains("query_index"));
            REQUIRE(sample.contains("label"));
            REQUIRE(sample.contains("cause"));
            REQUIRE(sample.contains("true_distance"));
            REQUIRE(sample.contains("quantized_distance"));
            REQUIRE(sample.contains("visited"));
            REQUIRE(sample.contains("visited_at_hop"));
            REQUIRE_FALSE(sample.contains("quantization_contributor"));
        }
    }

    SECTION("Misses match the measured recall") {
        const auto stats =
            analyze_full(index, queries, query_count, dim, topk, params("1", R"("enable":true)"));
        const auto missed = stats["missed_recall"];
        const auto expected = missed["expected_total"].GetUint64();
        REQUIRE(missed["missed_total"].GetUint64() > 0);
        REQUIRE(static_cast<float>(expected - missed["missed_total"].GetUint64()) /
                    static_cast<float>(expected) ==
                Catch::Approx(stats["recall_query"].GetFloat()).epsilon(0.0001));
    }

    SECTION("Parallel search leaves every miss unknown") {
        const auto stats = analyze_full(index,
                                        queries,
                                        query_count,
                                        dim,
                                        topk,
                                        params(R"(1,"parallelism":4)", R"("enable":true)"));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["missed_total"].GetUint64() > 0);
        REQUIRE(missed["summary"]["unknown"]["count"].GetUint64() ==
                missed["missed_total"].GetUint64());
    }

    SECTION("max_queries limits the analyzed queries") {
        const auto stats = analyze_full(index,
                                        queries,
                                        query_count,
                                        dim,
                                        topk,
                                        params("1", R"("enable":true,"max_queries":1)"));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["queries_analyzed"].GetUint64() == 1);
        REQUIRE(missed["expected_total"].GetUint64() <= static_cast<uint64_t>(topk));
        REQUIRE(missed["samples"].GetInnerJson()->size() <= missed["missed_total"].GetUint64());
    }

    SECTION("max_details caps the samples") {
        const auto no_samples = analyze_full(index,
                                             queries,
                                             query_count,
                                             dim,
                                             topk,
                                             params("1", R"("enable":true,"max_details":0)"));
        REQUIRE(no_samples["missed_recall"]["missed_total"].GetUint64() > 0);
        REQUIRE(no_samples["missed_recall"]["samples"].GetInnerJson()->empty());

        const auto two_samples = analyze_full(index,
                                              queries,
                                              query_count,
                                              dim,
                                              topk,
                                              params("1", R"("enable":true,"max_details":2)"));
        REQUIRE(two_samples["missed_recall"]["samples"].GetInnerJson()->size() <= 2);
    }
}

TEST_CASE("HGraph missed-recall analysis excludes removed reference labels",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 120;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 5;
    constexpr int64_t removed_label = 0;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp32",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Build(base).has_value());

    // Every ground truth row starts with the label that is about to be removed.
    std::vector<int64_t> gt_ids;
    std::vector<float> gt_distances;
    for (int64_t q = 0; q < query_count; ++q) {
        const auto* query = queries.data() + q * dim;
        gt_ids.push_back(removed_label);
        gt_distances.push_back(distance_to_label(vectors, dim, removed_label, query));
        int64_t kept = 0;
        for (const auto& entry : brute_force_all(vectors, count, dim, query)) {
            if (entry.second == removed_label) {
                continue;
            }
            gt_ids.push_back(entry.second);
            gt_distances.push_back(entry.first);
            if (++kept == topk - 1) {
                break;
            }
        }
    }
    TempFile groundtruth_file("missed_recall_removed");
    save_groundtruth(groundtruth_file.Path(), query_count, topk, gt_ids, gt_distances);
    REQUIRE(index->Remove(removed_label).has_value());

    const auto stats = analyze_full(
        index,
        queries,
        query_count,
        dim,
        topk,
        fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{"groundtruth_path":"{}",)"
                    R"("missed_recall":{{"enable":true}}}}}})",
                    groundtruth_file.Path()));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["reference"]["source"].GetString() == "groundtruth");
    REQUIRE(missed["excluded"]["removed"].GetUint64() == static_cast<uint64_t>(query_count));
    REQUIRE(missed["excluded"]["filtered_out"].GetUint64() == 0);
    REQUIRE(missed["expected_total"].GetUint64() ==
            static_cast<uint64_t>(query_count * (topk - 1)));
}

TEST_CASE("HGraph missed-recall analysis does not count ground truth padding as removed",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 120;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp32",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Build(base).has_value());

    // Every row is short by one entry and padded with -1, as save_query_groundtruth writes it.
    std::vector<int64_t> gt_ids;
    std::vector<float> gt_distances;
    for (int64_t q = 0; q < query_count; ++q) {
        const auto* query = queries.data() + q * dim;
        int64_t kept = 0;
        for (const auto& entry : brute_force_all(vectors, count, dim, query)) {
            gt_ids.push_back(entry.second);
            gt_distances.push_back(entry.first);
            if (++kept == topk - 1) {
                break;
            }
        }
        gt_ids.push_back(-1);
        gt_distances.push_back(0.0F);
    }
    TempFile groundtruth_file("missed_recall_padding");
    save_groundtruth(groundtruth_file.Path(), query_count, topk, gt_ids, gt_distances);

    const auto stats = analyze_full(
        index,
        queries,
        query_count,
        dim,
        topk,
        fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{"groundtruth_path":"{}",)"
                    R"("missed_recall":{{"enable":true}}}}}})",
                    groundtruth_file.Path()));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["excluded"]["removed"].GetUint64() == 0);
    REQUIRE(missed["expected_total"].GetUint64() ==
            static_cast<uint64_t>(query_count * (topk - 1)));
}

TEST_CASE("HGraph missed-recall analysis excludes filtered reference labels",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 120;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp32",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Build(base).has_value());

    // Every row starts with an odd label (rejected by the filter) followed by even neighbors.
    std::vector<int64_t> gt_ids;
    std::vector<float> gt_distances;
    for (int64_t q = 0; q < query_count; ++q) {
        const auto* query = queries.data() + q * dim;
        const auto odd_label = 2 * q + 1;
        gt_ids.push_back(odd_label);
        gt_distances.push_back(distance_to_label(vectors, dim, odd_label, query));
        int64_t kept = 0;
        for (const auto& entry : brute_force_all(vectors, count, dim, query)) {
            if (entry.second % 2 != 0) {
                continue;
            }
            gt_ids.push_back(entry.second);
            gt_distances.push_back(entry.first);
            if (++kept == topk - 1) {
                break;
            }
        }
    }
    TempFile groundtruth_file("missed_recall_filtered");
    save_groundtruth(groundtruth_file.Path(), query_count, topk, gt_ids, gt_distances);

    auto filter = std::make_shared<EvenLabelFilter>();
    const auto stats = analyze_full(
        index,
        queries,
        query_count,
        dim,
        topk,
        fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{"groundtruth_path":"{}",)"
                    R"("missed_recall":{{"enable":true}}}}}})",
                    groundtruth_file.Path()),
        filter);
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["reference"]["source"].GetString() == "groundtruth");
    REQUIRE(missed["excluded"]["filtered_out"].GetUint64() == static_cast<uint64_t>(query_count));
    REQUIRE(missed["excluded"]["removed"].GetUint64() == 0);
    REQUIRE(missed["expected_total"].GetUint64() ==
            static_cast<uint64_t>(query_count * (topk - 1)));
}

TEST_CASE("HGraph missed-recall analysis attributes never-reached targets",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 300;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 10;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 3);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    TempFile base_file("missed_recall_never_reached");
    write_base_file(base_file.Path(), vectors, count, dim);
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq8",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Train(base).has_value());
    REQUIRE(index->Build(base).has_value());

    // A search width of one expands a single node, so far reference neighbors stay unvisited.
    const auto stats =
        analyze_full(index,
                     queries,
                     query_count,
                     dim,
                     topk,
                     fmt::format(R"({{"hgraph":{{"ef_search":1}},"analyze":{{"base_path":"{}",)"
                                 R"("missed_recall":{{"enable":true}}}}}})",
                                 base_file.Path()));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["reference"]["type"].GetString() == "exact");
    REQUIRE(missed["summary"]["never_reached"]["count"].GetUint64() > 0);
    REQUIRE(missed["summary"]["never_reached"]["ratio"].GetFloat() > 0.0F);
    for (const auto& sample : *missed["samples"].GetInnerJson()) {
        if (sample["cause"] == "never_reached") {
            REQUIRE_FALSE(sample["visited"].get<bool>());
            REQUIRE(sample["visited_at_hop"].get<int64_t>() < 0);
        }
    }

    // SQ8 keeps no precise copy, so the true distance must come from the exact reference rather
    // than from the search codes.
    bool distances_differ = false;
    for (const auto& sample : *missed["samples"].GetInnerJson()) {
        const auto label = sample["label"].get<int64_t>();
        const auto row = sample["query_index"].get<uint64_t>();
        REQUIRE(label >= 0);
        REQUIRE(row < static_cast<uint64_t>(query_count));
        distances_differ = distances_differ or sample["true_distance"].get<float>() !=
                                                   sample["quantized_distance"].get<float>();
    }
    REQUIRE(distances_differ);

    const auto approximate_stats =
        analyze_full(index,
                     queries,
                     query_count,
                     dim,
                     topk,
                     R"({"hgraph":{"ef_search":1},"analyze":{"missed_recall":{"enable":true}}})");
    const auto approximate = approximate_stats["missed_recall"];
    REQUIRE(approximate["reference"]["type"].GetString() == "approximate");
    REQUIRE(approximate["missed_total"].GetUint64() > 0);
    for (const auto& sample : *approximate["samples"].GetInnerJson()) {
        REQUIRE_FALSE(sample.contains("true_distance"));
    }

    // A duplicate-capable index pushes duplicate labels without recording a visit, so an unvisited
    // target is no evidence that it was never reached.
    auto duplicate_index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq8",)"
                         R"("support_duplicate":true,"build_thread_count":1)");
    REQUIRE(duplicate_index->Train(base).has_value());
    REQUIRE(duplicate_index->Build(base).has_value());
    const auto duplicate_stats =
        analyze_full(duplicate_index,
                     queries,
                     query_count,
                     dim,
                     topk,
                     fmt::format(R"({{"hgraph":{{"ef_search":1}},"analyze":{{"base_path":"{}",)"
                                 R"("missed_recall":{{"enable":true}}}}}})",
                                 base_file.Path()));
    const auto duplicate_missed = duplicate_stats["missed_recall"];
    REQUIRE(duplicate_missed["missed_total"].GetUint64() > 0);
    REQUIRE(duplicate_missed["summary"]["unknown"]["count"].GetUint64() ==
            duplicate_missed["missed_total"].GetUint64());
}

TEST_CASE("HGraph missed-recall analysis attributes evicted candidates", "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 300;
    constexpr int64_t query_count = 30;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    TempFile base_file("missed_recall_evicted");
    write_base_file(base_file.Path(), vectors, count, dim);
    // Coarse search codes push reference neighbors out of a narrow candidate pool.
    auto index = make_param_index(
        dim,
        R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq4",)"
        R"("use_reorder":true,"precise_quantization_type":"fp32","build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Train(base).has_value());
    REQUIRE(index->Build(base).has_value());

    const auto stats =
        analyze_full(index,
                     queries,
                     query_count,
                     dim,
                     topk,
                     fmt::format(R"({{"hgraph":{{"ef_search":3}},"analyze":{{"base_path":"{}",)"
                                 R"("missed_recall":{{"enable":true}}}}}})",
                                 base_file.Path()));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["reference"]["type"].GetString() == "exact");
    REQUIRE(missed["summary"]["evicted_from_candidates"]["count"].GetUint64() > 0);
    REQUIRE(missed["missed_total"].GetUint64() >=
            missed["summary"]["evicted_from_candidates"]["count"].GetUint64());

    // A timeout makes each traversal differ, so the pool probe is skipped and no pool-based cause
    // is reported.
    const auto timed_stats =
        analyze_full(index,
                     queries,
                     query_count,
                     dim,
                     topk,
                     fmt::format(R"({{"hgraph":{{"ef_search":3,"timeout_ms":100000}},"analyze":{{)"
                                 R"("base_path":"{}","missed_recall":{{"enable":true}}}}}})",
                                 base_file.Path()));
    const auto timed = timed_stats["missed_recall"];
    REQUIRE(timed["missed_total"].GetUint64() > 0);
    for (const auto* name : {"evicted_from_candidates", "lost_in_reorder", "topk_cut"}) {
        INFO("cause: " << name);
        REQUIRE(timed["summary"][name]["count"].GetUint64() == 0);
    }
}

TEST_CASE("HGraph missed-recall analysis attributes reorder losses", "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 120;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    TempFile base_file("missed_recall_reorder");
    write_base_file(base_file.Path(), vectors, count, dim);
    // The reorder stage ranks the candidate pool with the coarse codes, so the exact reference
    // neighbors it drops are recorded as reorder evictions.
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq4",)"
                         R"("use_reorder":true,"reorder_source":"base","build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Train(base).has_value());
    REQUIRE(index->Build(base).has_value());

    const auto stats =
        analyze_full(index,
                     queries,
                     query_count,
                     dim,
                     topk,
                     fmt::format(R"({{"hgraph":{{"ef_search":100}},"analyze":{{"base_path":"{}",)"
                                 R"("missed_recall":{{"enable":true}}}}}})",
                                 base_file.Path()));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["reference"]["type"].GetString() == "exact");
    REQUIRE(missed["summary"]["lost_in_reorder"]["count"].GetUint64() > 0);
    REQUIRE(missed["summary"]["lost_in_reorder"]["ratio"].GetFloat() > 0.0F);
    for (const auto& sample : *missed["samples"].GetInnerJson()) {
        if (sample["cause"] == "lost_in_reorder") {
            REQUIRE(sample["visited"].get<bool>());
        }
    }
}

TEST_CASE("HGraph missed-recall analysis attributes the top-k cut", "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 120;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    TempFile base_file("missed_recall_topk_cut");
    write_base_file(base_file.Path(), vectors, count, dim);
    // A wide search pool keeps every reference neighbor, but the result is cut to topk.
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq4",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Train(base).has_value());
    REQUIRE(index->Build(base).has_value());

    const auto stats =
        analyze_full(index,
                     queries,
                     query_count,
                     dim,
                     topk,
                     fmt::format(R"({{"hgraph":{{"ef_search":100}},"analyze":{{"base_path":"{}",)"
                                 R"("missed_recall":{{"enable":true}}}}}})",
                                 base_file.Path()));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["reference"]["type"].GetString() == "exact");
    REQUIRE(missed["summary"]["topk_cut"]["count"].GetUint64() > 0);
    REQUIRE(missed["summary"]["topk_cut"]["ratio"].GetFloat() > 0.0F);
    for (const auto& sample : *missed["samples"].GetInnerJson()) {
        if (sample["cause"] == "topk_cut") {
            REQUIRE(sample["visited"].get<bool>());
        }
    }

    SECTION("A distance threshold keeps the cut unattributed") {
        // Threshold pruning happens after the traversal without recording why a candidate left,
        // so the eviction record no longer explains every miss.
        const auto stats = analyze_full(
            index,
            queries,
            query_count,
            dim,
            topk,
            fmt::format(R"({{"hgraph":{{"ef_search":100}},"threshold":1000.0,"analyze":{{)"
                        R"("base_path":"{}","missed_recall":{{"enable":true}}}}}})",
                        base_file.Path()));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["missed_total"].GetUint64() > 0);
        REQUIRE(missed["summary"]["topk_cut"]["count"].GetUint64() == 0);
        REQUIRE(missed["summary"]["unknown"]["count"].GetUint64() > 0);
    }
}

TEST_CASE("HGraph missed-recall analysis evaluates quantization", "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 300;
    constexpr int64_t query_count = 30;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    TempFile base_file("missed_recall_quantization");
    write_base_file(base_file.Path(), vectors, count, dim);
    std::vector<int64_t> ids;

    const auto params_with_base = [&base_file](int64_t ef_search) {
        return fmt::format(
            R"({{"hgraph":{{"ef_search":{}}},"analyze":{{)"
            R"("base_path":"{}","missed_recall":{{"enable":true,"max_details":10000}}}}}})",
            ef_search,
            base_file.Path());
    };

    SECTION("Evaluated for an exact reference and a lossless precise copy") {
        auto index = make_param_index(
            dim,
            R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq4",)"
            R"("use_reorder":true,"precise_quantization_type":"fp32","build_thread_count":1)");
        auto base = make_dataset(vectors, count, dim, ids);
        REQUIRE(index->Train(base).has_value());
        REQUIRE(index->Build(base).has_value());
        const auto stats =
            analyze_full(index, queries, query_count, dim, topk, params_with_base(3));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["reference"]["type"].GetString() == "exact");
        REQUIRE(missed["quantization"]["evaluated"].GetBool());
        REQUIRE_FALSE(missed["quantization"].Contains("reason"));
        REQUIRE(missed["quantization"]["contributor_count"].GetUint64() > 0);
        REQUIRE_FALSE(missed["samples"].GetInnerJson()->empty());
        uint64_t contributors = 0;
        for (const auto& sample : *missed["samples"].GetInnerJson()) {
            REQUIRE(sample.contains("quantization_contributor"));
            if (sample["quantization_contributor"].get<bool>()) {
                contributors++;
            }
        }
        REQUIRE(contributors > 0);
        REQUIRE(contributors <= missed["quantization"]["contributor_count"].GetUint64());
    }

    SECTION("Evaluated for an exact reference and a stored raw vector") {
        auto index = make_param_index(
            dim,
            R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq4",)"
            R"("store_raw_vector":true,"build_thread_count":1)");
        auto base = make_dataset(vectors, count, dim, ids);
        REQUIRE(index->Train(base).has_value());
        REQUIRE(index->Build(base).has_value());
        const auto stats =
            analyze_full(index, queries, query_count, dim, topk, params_with_base(3));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["reference"]["type"].GetString() == "exact");
        REQUIRE(missed["quantization"]["evaluated"].GetBool());
        REQUIRE_FALSE(missed["quantization"].Contains("reason"));
    }

    SECTION("Skipped without a separate precise copy") {
        auto index = make_param_index(
            dim,
            R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq4",)"
            R"("build_thread_count":1)");
        auto base = make_dataset(vectors, count, dim, ids);
        REQUIRE(index->Train(base).has_value());
        REQUIRE(index->Build(base).has_value());
        const auto stats =
            analyze_full(index, queries, query_count, dim, topk, params_with_base(100));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["reference"]["type"].GetString() == "exact");
        REQUIRE_FALSE(missed["quantization"]["evaluated"].GetBool());
        REQUIRE(missed["quantization"]["reason"].GetString() ==
                "hgraph keeps no lossless precise copy separate from its search codes");
        for (const auto& sample : *missed["samples"].GetInnerJson()) {
            REQUIRE_FALSE(sample.contains("quantization_contributor"));
        }
    }

    SECTION("Skipped when the search codes are lossless") {
        auto index = make_param_index(
            dim,
            R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp32",)"
            R"("use_reorder":true,"precise_quantization_type":"fp32","build_thread_count":1)");
        auto base = make_dataset(vectors, count, dim, ids);
        REQUIRE(index->Build(base).has_value());
        const auto stats =
            analyze_full(index, queries, query_count, dim, topk, params_with_base(1));
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["reference"]["type"].GetString() == "exact");
        REQUIRE_FALSE(missed["quantization"]["evaluated"].GetBool());
        REQUIRE(missed["quantization"]["reason"].GetString() == "the search codes are lossless");
    }

    SECTION("Skipped for an approximate reference") {
        auto index = make_param_index(
            dim,
            R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq8",)"
            R"("build_thread_count":1)");
        auto base = make_dataset(vectors, count, dim, ids);
        REQUIRE(index->Train(base).has_value());
        REQUIRE(index->Build(base).has_value());
        const auto stats = analyze_full(
            index,
            queries,
            query_count,
            dim,
            topk,
            R"({"hgraph":{"ef_search":1},"analyze":{"missed_recall":{"enable":true}}})");
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["reference"]["type"].GetString() == "approximate");
        REQUIRE(missed["reference"]["source"].GetString() == "index");
        REQUIRE_FALSE(missed["quantization"]["evaluated"].GetBool());
        REQUIRE(missed["quantization"]["reason"].GetString() ==
                "the recall reference is not exact");
    }
}

TEST_CASE("HGraph missed-recall analysis attributes pool rejections to evicted candidates",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 120;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp32",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Build(base).has_value());

    // The reference neighbors are the nearest one plus labels just outside the candidate pool: the
    // traversal scores them, but a pool that is already full of closer candidates never admits
    // them, so they are evicted from the candidates without ever being recorded as evicted.
    std::vector<int64_t> gt_ids;
    std::vector<float> gt_distances;
    for (int64_t q = 0; q < query_count; ++q) {
        const auto* query = queries.data() + q * dim;
        const auto ranked = brute_force_all(vectors, count, dim, query);
        for (const int64_t rank : {0, 5, 6, 7, 8}) {
            gt_ids.push_back(ranked[static_cast<uint64_t>(rank)].second);
            gt_distances.push_back(ranked[static_cast<uint64_t>(rank)].first);
        }
    }
    TempFile groundtruth_file("missed_recall_pool_rejection");
    save_groundtruth(groundtruth_file.Path(), query_count, topk, gt_ids, gt_distances);

    // The pool is exactly as wide as the result and reorder is off, so a neighbor inside the pool
    // is always returned: the only way to miss one is to be rejected by a full pool.
    const auto stats = analyze_full(
        index,
        queries,
        query_count,
        dim,
        topk,
        fmt::format(R"({{"hgraph":{{"ef_search":{}}},"analyze":{{"groundtruth_path":"{}",)"
                    R"("missed_recall":{{"enable":true}}}}}})",
                    topk,
                    groundtruth_file.Path()));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["missed_total"].GetUint64() > 0);
    REQUIRE(missed_cause_total(missed) == missed["missed_total"].GetUint64());
    REQUIRE(missed["summary"]["topk_cut"]["count"].GetUint64() == 0);
    REQUIRE(missed["summary"]["unknown"]["count"].GetUint64() == 0);
    REQUIRE(missed["summary"]["evicted_from_candidates"]["count"].GetUint64() > 0);
    for (const auto& sample : *missed["samples"].GetInnerJson()) {
        const auto cause = sample["cause"].get<std::string>();
        if (cause == "evicted_from_candidates") {
            REQUIRE(sample["visited"].get<bool>());
        } else if (cause == "never_reached") {
            REQUIRE_FALSE(sample["visited"].get<bool>());
        }
    }
}

TEST_CASE("HGraph missed-recall analysis never reports a top-k cut when reorder runs",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 120;
    constexpr int64_t query_count = 3;
    constexpr int64_t topk = 5;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 7);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 11);
    std::vector<int64_t> ids;

    // Reorder ranks the candidate pool with the precise codes and keeps topk, so a pool member it
    // drops is ranked out by reorder, never cut by the search codes.
    auto index = make_param_index(
        dim,
        R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq4",)"
        R"("use_reorder":true,"precise_quantization_type":"fp32","build_thread_count":1)");
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Train(base).has_value());
    REQUIRE(index->Build(base).has_value());

    // The reference neighbors are the labels just below the exact top-k: a wide pool keeps them,
    // and the precise reorder stage ranks them out of the result.
    std::vector<int64_t> gt_ids;
    std::vector<float> gt_distances;
    for (int64_t q = 0; q < query_count; ++q) {
        const auto ranked = brute_force_all(vectors, count, dim, queries.data() + q * dim);
        for (int64_t rank = topk; rank < 2 * topk; ++rank) {
            gt_ids.push_back(ranked[static_cast<uint64_t>(rank)].second);
            gt_distances.push_back(ranked[static_cast<uint64_t>(rank)].first);
        }
    }
    TempFile groundtruth_file("missed_recall_reorder_pool");
    save_groundtruth(groundtruth_file.Path(), query_count, topk, gt_ids, gt_distances);

    const auto analyze_with_ef = [&](int64_t ef_search) {
        return analyze_full(index,
                            queries,
                            query_count,
                            dim,
                            topk,
                            fmt::format(R"({{"hgraph":{{"ef_search":{}}},"analyze":{{)"
                                        R"("groundtruth_path":"{}",)"
                                        R"("missed_recall":{{"enable":true}}}}}})",
                                        ef_search,
                                        groundtruth_file.Path()));
    };

    SECTION("A wide pool loses candidates in reorder only") {
        const auto stats = analyze_with_ef(100);
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["missed_total"].GetUint64() > 0);
        REQUIRE(missed["summary"]["lost_in_reorder"]["count"].GetUint64() > 0);
        REQUIRE(missed["summary"]["topk_cut"]["count"].GetUint64() == 0);
        REQUIRE(missed_cause_total(missed) == missed["missed_total"].GetUint64());
        for (const auto& sample : *missed["samples"].GetInnerJson()) {
            const auto cause = sample["cause"].get<std::string>();
            if (cause == "lost_in_reorder") {
                REQUIRE(sample["visited"].get<bool>());
            }
            REQUIRE(cause != "topk_cut");
        }
    }

    SECTION("A narrow pool still never reports a top-k cut") {
        const auto stats = analyze_with_ef(3);
        const auto missed = stats["missed_recall"];
        REQUIRE(missed["missed_total"].GetUint64() > 0);
        REQUIRE(missed["summary"]["topk_cut"]["count"].GetUint64() == 0);
        REQUIRE(missed_cause_total(missed) == missed["missed_total"].GetUint64());
    }
}

TEST_CASE("HGraph missed-recall analysis reads causes from the bottom-layer pool",
          "[ut][analyzer][hgraph]") {
    // The default level sampler puts roughly six percent of the nodes on a route level, so an
    // index of this size carries route graphs above the bottom graph. Those layers descend
    // greedily with ef = 1 and record visits and evictions of labels the bottom graph never treats
    // as candidates, which used to leak into the attribution as a top-k cut.
    constexpr int64_t dim = 16;
    constexpr int64_t count = 2000;
    constexpr int64_t query_count = 20;
    constexpr int64_t topk = 10;
    const auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 23);
    const auto queries = make_uniform_vectors(static_cast<uint64_t>(query_count), dim, 29);
    auto index =
        make_param_index(dim,
                         R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq8",)"
                         R"("build_thread_count":1)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Train(base).has_value());
    REQUIRE(index->Build(base).has_value());

    // The reference neighbors sit just outside the candidate pool, so the traversal scores them
    // and the full pool rejects most of them.
    std::vector<int64_t> gt_ids;
    std::vector<float> gt_distances;
    for (int64_t q = 0; q < query_count; ++q) {
        const auto ranked = brute_force_all(vectors, count, dim, queries.data() + q * dim);
        for (int64_t rank = 8; rank < 8 + topk; ++rank) {
            gt_ids.push_back(ranked[static_cast<uint64_t>(rank)].second);
            gt_distances.push_back(ranked[static_cast<uint64_t>(rank)].first);
        }
    }
    TempFile groundtruth_file("missed_recall_bottom_pool");
    save_groundtruth(groundtruth_file.Path(), query_count, topk, gt_ids, gt_distances);

    const auto stats = analyze_full(
        index,
        queries,
        query_count,
        dim,
        topk,
        fmt::format(R"({{"hgraph":{{"ef_search":{}}},"analyze":{{"groundtruth_path":"{}",)"
                    R"("missed_recall":{{"enable":true,"max_queries":{},"max_details":1000}}}}}})",
                    topk,
                    groundtruth_file.Path(),
                    query_count));
    const auto missed = stats["missed_recall"];
    REQUIRE(missed["reference"]["source"].GetString() == "groundtruth");
    REQUIRE(missed["queries_analyzed"].GetUint64() == static_cast<uint64_t>(query_count));
    REQUIRE(missed["missed_total"].GetUint64() > 0);
    REQUIRE(missed_cause_total(missed) == missed["missed_total"].GetUint64());
    // The pool is exactly as wide as the result and reorder is off, so a pool member is always
    // returned and nothing can be cut by the search codes.
    REQUIRE(missed["summary"]["topk_cut"]["count"].GetUint64() == 0);
    REQUIRE(missed["summary"]["unknown"]["count"].GetUint64() == 0);
    REQUIRE(missed["summary"]["evicted_from_candidates"]["count"].GetUint64() > 0);

    // Reproduce the pool the analyzer probes through the public search API and check that every
    // attributed miss is classified by its membership, not by an upper-layer visit or eviction.
    const auto pool_params =
        fmt::format(R"({{"hgraph":{{"ef_search":{},"enable_reorder":false}}}})", topk);
    std::unordered_map<int64_t, std::unordered_set<int64_t>> pools;
    for (const auto& sample : *missed["samples"].GetInnerJson()) {
        const auto row = sample["query_index"].get<int64_t>();
        auto found = pools.find(row);
        if (found == pools.end()) {
            auto pool = search_labels(index, queries.data() + row * dim, topk, pool_params, dim);
            found = pools.emplace(row, std::move(pool)).first;
        }
        const auto label = sample["label"].get<int64_t>();
        const auto cause = sample["cause"].get<std::string>();
        const auto in_pool = found->second.count(label) != 0;
        INFO("cause: " << cause << " label: " << label);
        if (cause == "evicted_from_candidates" or cause == "never_reached") {
            REQUIRE_FALSE(in_pool);
        } else {
            REQUIRE(in_pool);
        }
    }
}

TEST_CASE("HGraph GetStats preserves structural parity across single and multi-thread execution",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t unique_count = 35500;
    constexpr int64_t dup_count = 500;
    constexpr int64_t total_count = unique_count + dup_count;
    constexpr int64_t delete_count = 500;

    // Use >32,768 vectors to exercise parallel BFS frontiers, parallel candidate-block
    // groundtruth, and parallel sample sort in GetDuplicateRatio().
    auto vectors = make_uniform_vectors(static_cast<uint64_t>(unique_count), dim, 101);
    vectors.resize(static_cast<uint64_t>(total_count) * static_cast<uint64_t>(dim));
    for (int64_t i = 0; i < dup_count; ++i) {
        const auto src_offset = static_cast<uint64_t>(i * 17) * static_cast<uint64_t>(dim);
        const auto dst_offset =
            static_cast<uint64_t>(unique_count + i) * static_cast<uint64_t>(dim);
        std::copy_n(vectors.data() + src_offset, dim, vectors.data() + dst_offset);
    }

    const std::string base_cfg =
        R"("max_degree":16,"ef_construction":64,"base_quantization_type":"sq8",)"
        R"("precise_quantization_type":"fp32","use_reorder":true,"graph_type":"pipnn")";

    auto index_mt = make_param_index(dim, base_cfg + R"(,"build_thread_count":8)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, total_count, dim, ids);
    REQUIRE(index_mt->Train(base).has_value());
    REQUIRE(index_mt->Build(base).has_value());

    // Serialize into an identical topology backed by a 1-thread index, then apply identical
    // removals to both so single-thread and multi-thread GetStats() run on the exact same state.
    auto serialized = index_mt->Serialize();
    REQUIRE(serialized.has_value());
    auto index_st = make_param_index(dim, base_cfg + R"(,"build_thread_count":1)");
    REQUIRE(index_st->Deserialize(serialized.value()).has_value());

    for (int64_t i = 0; i < delete_count; ++i) {
        REQUIRE(index_mt->Remove(i * 5).has_value());
        REQUIRE(index_st->Remove(i * 5).has_value());
    }

    const auto stats_st = nlohmann::json::parse(index_st->GetStats());
    const auto stats_mt = nlohmann::json::parse(index_mt->GetStats());
    const auto stats_mt_repeat = nlohmann::json::parse(index_mt->GetStats());

    for (const auto& stats : {stats_st, stats_mt, stats_mt_repeat}) {
        REQUIRE(stats["total_count"].get<int64_t>() == total_count);
        REQUIRE(stats["deleted_count"].get<int64_t>() == delete_count);
        REQUIRE(stats["connect_components"].get<uint64_t>() >= 1);
        REQUIRE(stats["maximal_component_size"].get<int64_t>() > 0);
        REQUIRE(stats["average_degree"].get<float>() > 0.0F);
        REQUIRE(stats["duplicate_ratio"].get<float>() ==
                Catch::Approx(static_cast<float>(dup_count) / static_cast<float>(total_count))
                    .margin(1e-4F));
        REQUIRE(std::isfinite(stats["avg_distance_base"].get<float>()));
        REQUIRE(stats["recall_base"].get<float>() >= 0.0F);
        REQUIRE(stats["recall_base"].get<float>() <= 1.0F);
        REQUIRE(stats["proximity_recall_neighbor"].get<float>() >= 0.0F);
        REQUIRE(stats["proximity_recall_neighbor"].get<float>() <= 1.0F);
        REQUIRE(stats["quantization_bias_ratio"].get<float>() >= 0.0F);
        REQUIRE(stats["quantization_inversion_count_rate"].get<float>() >= 0.0F);
        REQUIRE(stats["quantization_inversion_count_rate"].get<float>() <= 1.0F);
    }

    REQUIRE(stats_mt["connect_components"] == stats_st["connect_components"]);
    REQUIRE(stats_mt["maximal_component_size"] == stats_st["maximal_component_size"]);
    REQUIRE(stats_mt["in_degree_distribution"] == stats_st["in_degree_distribution"]);
    REQUIRE(stats_mt["out_degree_distribution"] == stats_st["out_degree_distribution"]);
    REQUIRE(stats_mt["average_degree"].get<float>() ==
            Catch::Approx(stats_st["average_degree"].get<float>()).epsilon(1e-6F));
    REQUIRE(stats_mt["duplicate_ratio"].get<float>() ==
            Catch::Approx(stats_st["duplicate_ratio"].get<float>()).margin(1e-5F));

    // Mutate after GetStats() and verify no stale analysis state persists.
    for (int64_t i = delete_count; i < delete_count + 50; ++i) {
        REQUIRE(index_mt->Remove(i * 5).has_value());
    }
    const auto extra_vec = make_uniform_vectors(4, dim, 202);
    std::vector<int64_t> extra_ids = {
        total_count + 100, total_count + 101, total_count + 102, total_count + 103};
    auto extra_ds = vsag::Dataset::Make();
    extra_ds->NumElements(4)
        ->Dim(dim)
        ->Ids(extra_ids.data())
        ->Float32Vectors(extra_vec.data())
        ->Owner(false);
    REQUIRE(index_mt->Add(extra_ds).has_value());

    const auto stats_after = nlohmann::json::parse(index_mt->GetStats());
    REQUIRE(stats_after["total_count"].get<int64_t>() == total_count + 4);
    REQUIRE(stats_after["deleted_count"].get<int64_t>() == delete_count + 50);
}

TEST_CASE("HGraph GetStats handles support_duplicate with overlapping deletions across threads",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 16;
    constexpr int64_t unique_count = 3500;
    constexpr int64_t dup_count = 300;
    constexpr int64_t total_count = unique_count + dup_count;

    auto vectors = make_uniform_vectors(static_cast<uint64_t>(unique_count), dim, 303);
    vectors.resize(static_cast<uint64_t>(total_count) * static_cast<uint64_t>(dim));
    for (int64_t i = 0; i < dup_count; ++i) {
        const auto src_offset = static_cast<uint64_t>(i * 7) * static_cast<uint64_t>(dim);
        const auto dst_offset =
            static_cast<uint64_t>(unique_count + i) * static_cast<uint64_t>(dim);
        std::copy_n(vectors.data() + src_offset, dim, vectors.data() + dst_offset);
    }

    const std::string cfg =
        R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp16",)"
        R"("precise_quantization_type":"fp32","use_reorder":true,"support_duplicate":true)";

    auto index_mt = make_param_index(dim, cfg + R"(,"build_thread_count":4)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, total_count, dim, ids);
    REQUIRE(index_mt->Build(base).has_value());

    auto serialized = index_mt->Serialize();
    REQUIRE(serialized.has_value());
    auto index_st = make_param_index(dim, cfg + R"(,"build_thread_count":1)");
    REQUIRE(index_st->Deserialize(serialized.value()).has_value());
    auto index_mt_copy = make_param_index(dim, cfg + R"(,"build_thread_count":4)");
    REQUIRE(index_mt_copy->Deserialize(serialized.value()).has_value());

    // Delete both unique nodes and duplicate nodes so the state mask covers overlapping bits.
    for (int64_t i = 0; i < 40; ++i) {
        REQUIRE(index_mt_copy->Remove(i * 3).has_value());
        REQUIRE(index_mt_copy->Remove(unique_count + i).has_value());
        REQUIRE(index_st->Remove(i * 3).has_value());
        REQUIRE(index_st->Remove(unique_count + i).has_value());
    }

    const auto stats_st = nlohmann::json::parse(index_st->GetStats());
    const auto stats_mt = nlohmann::json::parse(index_mt_copy->GetStats());

    REQUIRE(stats_mt["total_count"] == stats_st["total_count"]);
    REQUIRE(stats_mt["deleted_count"] == stats_st["deleted_count"]);
    REQUIRE(stats_mt["connect_components"] == stats_st["connect_components"]);
    REQUIRE(stats_mt["maximal_component_size"] == stats_st["maximal_component_size"]);
    REQUIRE(stats_mt["in_degree_distribution"] == stats_st["in_degree_distribution"]);
    REQUIRE(stats_mt["out_degree_distribution"] == stats_st["out_degree_distribution"]);
    REQUIRE(stats_mt["average_degree"].get<float>() ==
            Catch::Approx(stats_st["average_degree"].get<float>()).epsilon(1e-6F));
    REQUIRE(stats_mt["duplicate_ratio"].get<float>() ==
            Catch::Approx(stats_st["duplicate_ratio"].get<float>()).epsilon(1e-6F));
    REQUIRE(stats_mt["duplicate_ratio"].get<float>() > 0.0F);
}

TEST_CASE("HGraph parallel groundtruth selects nearest neighbors and breaks ties deterministically",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 16500;
    constexpr int64_t topk = 16;

    // Construct 16,500 points so the parallel groundtruth path (>= 16,384) activates, with
    // deliberate distance ties across worker blocks and clear neighborhoods for neighbor recall.
    auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 909);
    for (int64_t i = 0; i < count; ++i) {
        if (i % 100 == 0) {
            for (int64_t d = 0; d < dim; ++d) {
                vectors[static_cast<uint64_t>(i * dim + d)] = static_cast<float>(d) * 0.25F;
            }
        }
    }

    const std::string cfg =
        R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp32")";
    auto index_build = make_param_index(dim, cfg + R"(,"build_thread_count":4)");
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index_build->Build(base).has_value());

    auto serialized = index_build->Serialize();
    REQUIRE(serialized.has_value());
    auto index_st = make_param_index(dim, cfg + R"(,"build_thread_count":1)");
    REQUIRE(index_st->Deserialize(serialized.value()).has_value());
    auto index_mt = make_param_index(dim, cfg + R"(,"build_thread_count":4)");
    REQUIRE(index_mt->Deserialize(serialized.value()).has_value());

    // Nearest-neighbor selection in GetNeighborRecall must reflect actual proximity rather than
    // the farthest prefix of the max-heap backing storage.
    const auto stats_st = nlohmann::json::parse(index_st->GetStats());
    const auto stats_mt = nlohmann::json::parse(index_mt->GetStats());
    const float recall_st = stats_st["proximity_recall_neighbor"].get<float>();
    const float recall_mt = stats_mt["proximity_recall_neighbor"].get<float>();
    REQUIRE(std::isfinite(recall_st));
    REQUIRE(std::isfinite(recall_mt));
    // On a 16,500-point graph with topk=100, selecting the nearest degree neighbors yields
    // ~0.5 recall, whereas reading the farthest max-heap prefix would drop near 0.
    REQUIRE(recall_st > 0.35F);
    REQUIRE(recall_mt > 0.35F);
    REQUIRE(std::abs(recall_mt - recall_st) < 0.15F);

    // Tied queries must produce identical ground truth IDs and distances across 1 and 4 workers.
    std::vector<float> queries(static_cast<uint64_t>(2 * dim), 0.0F);
    for (int64_t d = 0; d < dim; ++d) {
        queries[static_cast<uint64_t>(d)] = static_cast<float>(d) * 0.25F;
        queries[static_cast<uint64_t>(dim + d)] = 0.5F;
    }
    auto query_ds = vsag::Dataset::Make()
                        ->NumElements(2)
                        ->Dim(dim)
                        ->Float32Vectors(queries.data())
                        ->Owner(false);

    TempFile gt_st_file("parallel_ties_gt_st");
    TempFile gt_mt_file("parallel_ties_gt_mt");
    vsag::SearchRequest req_st;
    req_st.query_ = query_ds;
    req_st.mode_ = vsag::SearchMode::KNN_SEARCH;
    req_st.topk_ = topk;
    req_st.params_str_ =
        fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{"save_groundtruth_path":"{}"}}}})",
                    gt_st_file.Path());

    vsag::SearchRequest req_mt = req_st;
    req_mt.params_str_ =
        fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{"save_groundtruth_path":"{}"}}}})",
                    gt_mt_file.Path());

    REQUIRE_FALSE(index_st->AnalyzeIndexBySearch(req_st).empty());
    REQUIRE_FALSE(index_mt->AnalyzeIndexBySearch(req_mt).empty());

    auto loaded_st = vsag::LoadGroundTruth(gt_st_file.Path());
    auto loaded_mt = vsag::LoadGroundTruth(gt_mt_file.Path());
    REQUIRE(loaded_st.has_value());
    REQUIRE(loaded_mt.has_value());
    REQUIRE(loaded_st.value()->GetNumElements() == 2);
    REQUIRE(loaded_mt.value()->GetNumElements() == 2);
    REQUIRE(loaded_st.value()->GetDim() == topk);
    REQUIRE(loaded_mt.value()->GetDim() == topk);
    const auto* st_ids = loaded_st.value()->GetIds();
    const auto* mt_ids = loaded_mt.value()->GetIds();
    const auto* st_dists = loaded_st.value()->GetDistances();
    const auto* mt_dists = loaded_mt.value()->GetDistances();
    for (int64_t i = 0; i < 2 * topk; ++i) {
        REQUIRE(mt_ids[i] == st_ids[i]);
        REQUIRE(mt_dists[i] == Catch::Approx(st_dists[i]).margin(1e-6F));
    }
    // First query ties with all multiples of 100 at distance 0; deterministic tie-break keeps
    // lowest IDs (0, 100, 200, ...).
    for (int64_t i = 0; i < topk; ++i) {
        REQUIRE(mt_ids[i] == i * 100);
    }
}

TEST_CASE("HGraph parallel groundtruth excludes NaN candidates and empty NaN rows safely",
          "[ut][analyzer][hgraph]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 16500;
    const float nan_val = std::numeric_limits<float>::quiet_NaN();

    // Build a finite index and supply an exact base file containing leading-block NaNs at 4096
    // and 8192 plus an exact match at 4097 right after the leading NaN.
    auto vectors = make_uniform_vectors(static_cast<uint64_t>(count), dim, 707);
    for (int64_t d = 0; d < dim; ++d) {
        vectors[static_cast<uint64_t>(4097 * dim + d)] = 10.0F;
    }
    const std::string cfg =
        R"("max_degree":16,"ef_construction":64,"base_quantization_type":"fp32",)"
        R"("build_thread_count":4)";
    auto index = make_param_index(dim, cfg);
    std::vector<int64_t> ids;
    auto base = make_dataset(vectors, count, dim, ids);
    REQUIRE(index->Build(base).has_value());

    auto exact_base = vectors;
    exact_base[static_cast<uint64_t>(4096 * dim)] = nan_val;
    exact_base[static_cast<uint64_t>(8192 * dim)] = nan_val;
    TempFile base_file("parallel_nan_base");
    write_base_file(base_file.Path(), exact_base, count, dim);

    // Query 0 matches row 4097 (distance 0) right after the leading NaN at block start 4096.
    // Query 1 contains NaN so every candidate distance is NaN and its groundtruth row is empty.
    std::vector<float> queries = {
        10.0F,
        10.0F,
        10.0F,
        10.0F,
        nan_val,
        0.0F,
        0.0F,
        0.0F,
    };
    auto query_ds = vsag::Dataset::Make()
                        ->NumElements(2)
                        ->Dim(dim)
                        ->Float32Vectors(queries.data())
                        ->Owner(false);

    TempFile gt_file("parallel_nan_gt");
    vsag::SearchRequest req;
    req.query_ = query_ds;
    req.mode_ = vsag::SearchMode::KNN_SEARCH;
    req.topk_ = 1;
    req.params_str_ = fmt::format(R"({{"hgraph":{{"ef_search":64}},"analyze":{{)"
                                  R"("base_path":"{}","save_groundtruth_path":"{}"}}}})",
                                  base_file.Path(),
                                  gt_file.Path());

    const auto analysis = index->AnalyzeIndexBySearch(req);
    const auto stats = nlohmann::json::parse(analysis);
    REQUIRE(stats["recall_query"].is_number());
    const float query_recall = stats["recall_query"].get<float>();
    REQUIRE(std::isfinite(query_recall));

    auto loaded = vsag::LoadGroundTruth(gt_file.Path());
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->GetNumElements() == 2);
    REQUIRE(loaded.value()->GetDim() == 1);
    const auto* gt_ids = loaded.value()->GetIds();
    const auto* gt_dists = loaded.value()->GetDistances();
    REQUIRE(gt_ids[0] == 4097);
    REQUIRE(gt_dists[0] == Catch::Approx(0.0F).margin(1e-6F));
    REQUIRE(gt_ids[1] == -1);

    // An index whose base vectors are all NaN produces empty base groundtruth rows;
    // GetNeighborRecall() must skip those rows rather than dividing 0/0 into NaN.
    constexpr int64_t nan_count = 32;
    std::vector<float> all_nan(static_cast<uint64_t>(nan_count * dim), nan_val);
    std::vector<int64_t> nan_ids;
    auto nan_ds = make_dataset(all_nan, nan_count, dim, nan_ids);
    auto nan_index = make_param_index(dim, cfg);
    REQUIRE(nan_index->Build(nan_ds).has_value());
    const auto nan_stats = nlohmann::json::parse(nan_index->GetStats());
    const float nan_recall = nan_stats["proximity_recall_neighbor"].get<float>();
    REQUIRE(std::isfinite(nan_recall));
    REQUIRE(nan_recall == Catch::Approx(0.0F).margin(1e-6F));
}
