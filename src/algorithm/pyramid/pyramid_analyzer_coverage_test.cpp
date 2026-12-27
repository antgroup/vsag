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

#include <cmath>
#include <cstdint>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "algorithm/pyramid/pyramid.h"
#include "analyzer/analyzer.h"
#include "analyzer/pyramid_analyzer.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace {

constexpr int64_t PYR_DIM = 8;

std::shared_ptr<vsag::Pyramid>
MakePyramid(const std::shared_ptr<vsag::Allocator>& allocator,
            const vsag::JsonType& external_param,
            vsag::DataTypes dtype = vsag::DataTypes::DATA_TYPE_FLOAT,
            int64_t dim = PYR_DIM) {
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = dtype;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = allocator;

    auto mapped = vsag::Pyramid::CheckAndMappingExternalParam(external_param, common);
    auto index = std::make_shared<vsag::Pyramid>(mapped, common);
    index->InitFeatures();
    return index;
}

std::vector<float>
MakeDenseRows(uint64_t count, int64_t dim, float scale = 1.0F) {
    std::vector<float> rows(count * static_cast<uint64_t>(dim));
    for (uint64_t i = 0; i < count; ++i) {
        for (int64_t d = 0; d < dim; ++d) {
            const float val = static_cast<float>((static_cast<int64_t>(i) * 7 + d * 13) % 29 - 14) *
                              0.25F * scale;
            rows[i * static_cast<uint64_t>(dim) + static_cast<uint64_t>(d)] = val;
        }
    }
    return rows;
}

std::vector<uint16_t>
EncodeHalfRows(const std::vector<float>& fp32, bool bf16) {
    std::vector<uint16_t> out(fp32.size());
    for (uint64_t i = 0; i < fp32.size(); ++i) {
        out[i] = bf16 ? vsag::generic::FloatToBF16(fp32[i]) : vsag::generic::FloatToFP16(fp32[i]);
    }
    return out;
}

}  // namespace

TEST_CASE("PyramidAnalyzer Leaf Distribution and Single vs Multi Hierarchy Stats",
          "[ut][analyzer][pyramid]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    SECTION("Empty index stats via PyramidAnalyzer directly") {
        auto external = vsag::JsonType::Parse(R"({
            "base_quantization_type": "fp32",
            "max_degree": 8,
            "ef_construction": 16,
            "no_build_levels": [0],
            "index_min_size": 4,
            "build_thread_count": 1
        })");
        auto index = MakePyramid(allocator, external);
        // Pyramid::GetStats() empty shortcut
        auto idx_stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(idx_stats["total_count"].GetInt() == 0);
        REQUIRE(idx_stats["_analysis"]["status"].GetString() == "partial");

        // Direct PyramidAnalyzer::GetStats() hits empty sample_global / empty leaf_sizes /
        // GetDuplicateRatio early returns.
        vsag::AnalyzerParam ap(allocator.get());
        ap.topk = 5;
        ap.base_sample_size = 4;
        ap.search_params = R"({"pyramid":{"ef_search":16}})";
        vsag::PyramidAnalyzer analyzer(index.get(), ap);
        auto stats = analyzer.GetStats();
        REQUIRE(stats["total_count"].GetInt() == 0);
        REQUIRE(stats["leaf_node_size_distribution"]["total_leaf_nodes"].GetInt() == 0);
        REQUIRE(stats["duplicate_ratio"].GetFloat() == 0.0F);
        REQUIRE(stats["subindex_quality"]["summary"]["vectors_in_graph_ratio"].GetFloat() == 0.0F);
    }

    SECTION("Single unnamed hierarchy: FLAT + GRAPH + NO_INDEX, odd and even leaf counts") {
        auto external = vsag::JsonType::Parse(R"({
            "base_quantization_type": "fp32",
            "max_degree": 8,
            "ef_construction": 16,
            "graph_type": "nsw",
            "no_build_levels": [0],
            "index_min_size": 4,
            "build_thread_count": 1
        })");
        auto index = MakePyramid(allocator, external);

        // 3 leaves (odd count): leaf_a=2 (FLAT), leaf_b=3 (FLAT), leaf_c=6 (GRAPH).
        // Total = 11 vectors. Sorted leaf sizes = {2, 3, 6} -> median = 3.0.
        constexpr uint64_t initial_count = 11;
        auto vecs = MakeDenseRows(initial_count, PYR_DIM);
        std::vector<int64_t> ids(initial_count);
        std::vector<std::string> paths;
        paths.reserve(initial_count);
        for (uint64_t i = 0; i < initial_count; ++i) {
            ids[i] = static_cast<int64_t>(100 + i);
            if (i < 2) {
                paths.emplace_back("leaf_a");
            } else if (i < 5) {
                paths.emplace_back("leaf_b");
            } else {
                paths.emplace_back("leaf_c");
            }
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(static_cast<int64_t>(initial_count))
                        ->Dim(PYR_DIM)
                        ->Ids(ids.data())
                        ->Float32Vectors(vecs.data())
                        ->Paths(paths.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).empty());

        auto odd_stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(odd_stats["total_count"].GetInt() == static_cast<int64_t>(initial_count));
        REQUIRE(odd_stats["sample_metrics_available"].GetBool());
        REQUIRE_FALSE(odd_stats.Contains("hierarchies"));
        REQUIRE(odd_stats["index_node_structure"]["status_distribution"]["NO_INDEX"].GetInt() == 1);
        REQUIRE(odd_stats["index_node_structure"]["status_distribution"]["FLAT"].GetInt() == 2);
        REQUIRE(odd_stats["index_node_structure"]["status_distribution"]["GRAPH"].GetInt() == 1);
        REQUIRE(odd_stats["leaf_node_size_distribution"]["total_leaf_nodes"].GetInt() == 3);
        REQUIRE(odd_stats["leaf_node_size_distribution"]["min_size"].GetInt() == 2);
        REQUIRE(odd_stats["leaf_node_size_distribution"]["max_size"].GetInt() == 6);
        REQUIRE(std::abs(odd_stats["leaf_node_size_distribution"]["median_size"].GetFloat() -
                         3.0F) < 1e-5F);
        REQUIRE(odd_stats["leaf_node_size_distribution"]["size_histogram"]["0-10000"].GetInt() ==
                3);
        REQUIRE(odd_stats["subindex_quality"]["graph_subindexes"].GetInt() == 1);
        REQUIRE(odd_stats["subindex_quality"]["flat_subindexes"].GetInt() == 2);
        REQUIRE(odd_stats["skipped_node_count"].GetInt() == 1);
        REQUIRE(odd_stats["duplicate_ratio"].GetFloat() >= 0.0F);

        // Add 4th leaf (even count): leaf_d=5 (GRAPH).
        // Sorted leaf sizes = {2, 3, 5, 6} -> median = (3 + 5) / 2 = 4.0.
        constexpr uint64_t add_count = 5;
        auto more_vecs = MakeDenseRows(add_count, PYR_DIM, 2.0F);
        std::vector<int64_t> more_ids = {200, 201, 202, 203, 204};
        std::vector<std::string> more_paths(add_count, "leaf_d");
        auto extra = vsag::Dataset::Make()
                         ->NumElements(static_cast<int64_t>(add_count))
                         ->Dim(PYR_DIM)
                         ->Ids(more_ids.data())
                         ->Float32Vectors(more_vecs.data())
                         ->Paths(more_paths.data())
                         ->Owner(false);
        REQUIRE(index->Add(extra).empty());

        auto even_stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(even_stats["leaf_node_size_distribution"]["total_leaf_nodes"].GetInt() == 4);
        REQUIRE(std::abs(even_stats["leaf_node_size_distribution"]["median_size"].GetFloat() -
                         4.0F) < 1e-5F);
        REQUIRE(even_stats["leaf_node_size_distribution"]["percentiles"]["p50"].GetInt() >= 2);
        REQUIRE(even_stats["subindex_quality"]["graph_subindexes"].GetInt() == 2);
        REQUIRE(even_stats["subindex_quality"]["flat_subindexes"].GetInt() == 2);
        REQUIRE(even_stats["skipped_node_count"].GetInt() == 2);
    }

    SECTION("Named multi-hierarchy GetStats populates hierarchies map") {
        auto external = vsag::JsonType::Parse(R"({
            "base_quantization_type": "fp32",
            "max_degree": 8,
            "ef_construction": 16,
            "graph_type": "nsw",
            "index_min_size": 3,
            "build_thread_count": 1,
            "hierarchies": [
                {"name": "site", "no_build_levels": [0]},
                {"name": "cat", "no_build_levels": [0, 1]}
            ]
        })");
        auto index = MakePyramid(allocator, external);

        constexpr uint64_t count = 8;
        auto vecs = MakeDenseRows(count, PYR_DIM);
        std::vector<int64_t> ids = {1, 2, 3, 4, 5, 6, 7, 8};
        std::vector<std::string> site_paths = {"us", "us", "us", "us", "eu", "eu", "ap", "ap"};
        std::vector<std::vector<std::string>> cat_paths = {
            {"tech/ai"},
            {"tech/ai"},
            {"tech/ai"},
            {"tech/db"},
            {"news/world"},
            {"news/world"},
            {"news/local"},
            {"tech/ai", "news/local"},
        };
        auto base = vsag::Dataset::Make()
                        ->NumElements(static_cast<int64_t>(count))
                        ->Dim(PYR_DIM)
                        ->Ids(ids.data())
                        ->Float32Vectors(vecs.data())
                        ->Paths("site", site_paths.data())
                        ->Paths("cat", cat_paths)
                        ->Owner(false);
        REQUIRE(index->Build(base).empty());

        auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(stats["total_count"].GetInt() == static_cast<int64_t>(count));
        REQUIRE(stats["hierarchy_count"].GetInt() == 2);
        REQUIRE(stats["hierarchies"].Contains("site"));
        REQUIRE(stats["hierarchies"].Contains("cat"));
        REQUIRE(stats["hierarchies"]["site"].Contains("index_node_structure"));
        REQUIRE(stats["hierarchies"]["site"].Contains("leaf_node_size_distribution"));
        REQUIRE(stats["hierarchies"]["site"].Contains("subindex_quality"));
        REQUIRE(stats["hierarchies"]["site"].Contains("duplicate_ratio"));
        REQUIRE(stats["hierarchies"]["cat"].Contains("index_node_structure"));
        REQUIRE(stats["hierarchies"]["cat"]["subindex_quality"]["graph_subindexes"].GetInt() >= 1);
    }
}

TEST_CASE("PyramidAnalyzer RaBitQ Non-Decodable QueryById and Reorder Dtypes",
          "[ut][analyzer][pyramid]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    SECTION("Split RaBitQ without raw_vector: sample_metrics_available=false and QueryById dupes") {
        auto external = vsag::JsonType::Parse(R"({
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 3,
            "rabitq_bits_per_dim_precise": 5,
            "use_reorder": true,
            "store_raw_vector": false,
            "base_io_type": "memory_io",
            "max_degree": 8,
            "ef_construction": 16,
            "graph_type": "nsw",
            "no_build_levels": [0],
            "index_min_size": 4,
            "build_thread_count": 1
        })");
        auto index = MakePyramid(allocator, external);

        // Include exact duplicate vectors alongside distinct vectors so QueryById grouping
        // exercises both duplicate clusters (sub.size() > 1) and singletons.
        constexpr uint64_t count = 12;
        auto vecs = MakeDenseRows(count, PYR_DIM);
        for (int64_t d = 0; d < PYR_DIM; ++d) {
            vecs[1 * PYR_DIM + d] = vecs[0 * PYR_DIM + d];
            vecs[2 * PYR_DIM + d] = vecs[0 * PYR_DIM + d];
            vecs[4 * PYR_DIM + d] = vecs[3 * PYR_DIM + d];
        }
        std::vector<int64_t> ids(count);
        std::vector<std::string> paths(count, "bucket_a");
        for (uint64_t i = 0; i < count; ++i) {
            ids[i] = static_cast<int64_t>(i + 1);
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(static_cast<int64_t>(count))
                        ->Dim(PYR_DIM)
                        ->Ids(ids.data())
                        ->Float32Vectors(vecs.data())
                        ->Paths(paths.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).empty());

        auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE_FALSE(stats["sample_metrics_available"].GetBool());
        REQUIRE(stats.Contains("sample_metrics_unavailable_reason"));
        REQUIRE(stats["duplicate_ratio"].GetFloat() > 0.0F);
        REQUIRE_FALSE(stats.Contains("recall_base"));

        // Also run AnalyzeIndexBySearch on split RaBitQ.
        std::string qpath = "bucket_a";
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(PYR_DIM)
                         ->Float32Vectors(vecs.data())
                         ->Paths(&qpath)
                         ->Owner(false);
        vsag::SearchRequest req;
        req.query_ = query;
        req.topk_ = 4;
        req.params_str_ = R"({"pyramid":{"ef_search":32}})";
        auto search_stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(std::isfinite(search_stats["recall_query"].GetFloat()));
        REQUIRE(std::isfinite(search_stats["quantization_error_query"].GetFloat()));
        REQUIRE(std::isfinite(search_stats["quantization_inversion_ratio_query"].GetFloat()));
    }

    SECTION("Plain RaBitQ without reorder") {
        auto external = vsag::JsonType::Parse(R"({
            "base_quantization_type": "rabitq",
            "base_io_type": "block_memory_io",
            "use_reorder": false,
            "max_degree": 8,
            "ef_construction": 16,
            "graph_type": "nsw",
            "no_build_levels": [0],
            "index_min_size": 4,
            "build_thread_count": 1
        })");
        auto index = MakePyramid(allocator, external);
        constexpr uint64_t count = 10;
        auto vecs = MakeDenseRows(count, PYR_DIM);
        std::vector<int64_t> ids(count);
        std::vector<std::string> paths(count, "rabitq_leaf");
        for (uint64_t i = 0; i < count; ++i) {
            ids[i] = static_cast<int64_t>(i);
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(static_cast<int64_t>(count))
                        ->Dim(PYR_DIM)
                        ->Ids(ids.data())
                        ->Float32Vectors(vecs.data())
                        ->Paths(paths.data())
                        ->Owner(false);
        REQUIRE_THROWS_AS(index->Build(base), vsag::VsagException);
    }

    SECTION("use_reorder=true with sq8+fp32 across FP32, FP16, and BF16 dtypes") {
        const auto dtype = GENERATE(vsag::DataTypes::DATA_TYPE_FLOAT,
                                    vsag::DataTypes::DATA_TYPE_FP16,
                                    vsag::DataTypes::DATA_TYPE_BF16);
        CAPTURE(static_cast<int>(dtype));

        auto external = vsag::JsonType::Parse(R"({
            "base_quantization_type": "sq8",
            "precise_quantization_type": "fp32",
            "use_reorder": true,
            "max_degree": 8,
            "ef_construction": 32,
            "graph_type": "nsw",
            "no_build_levels": [0],
            "index_min_size": 4,
            "build_thread_count": 1
        })");
        auto index = MakePyramid(allocator, external, dtype);

        constexpr uint64_t count = 16;
        auto fp32 = MakeDenseRows(count, PYR_DIM);
        const bool is_bf16 = (dtype == vsag::DataTypes::DATA_TYPE_BF16);
        auto half = EncodeHalfRows(fp32, is_bf16);
        std::vector<int64_t> ids(count);
        std::vector<std::string> paths(count, "reorder_leaf");
        for (uint64_t i = 0; i < count; ++i) {
            ids[i] = static_cast<int64_t>(500 + i);
        }

        auto make_ds = [&](uint64_t n, bool with_ids) {
            auto ds = vsag::Dataset::Make()
                          ->NumElements(static_cast<int64_t>(n))
                          ->Dim(PYR_DIM)
                          ->Paths(paths.data())
                          ->Owner(false);
            if (with_ids) {
                ds->Ids(ids.data());
            }
            if (dtype == vsag::DataTypes::DATA_TYPE_FLOAT) {
                ds->Float32Vectors(fp32.data());
            } else {
                ds->Float16Vectors(half.data());
            }
            return ds;
        };

        REQUIRE(index->Build(make_ds(count, true)).empty());

        auto stats = vsag::JsonType::Parse(index->GetStats());
        REQUIRE(stats["sample_metrics_available"].GetBool());
        REQUIRE(stats["total_count"].GetInt() == static_cast<int64_t>(count));

        // topk = 4 exercises pairwise quantization error & inversion rate (kept_count > 1)
        vsag::SearchRequest req;
        req.query_ = make_ds(3, false);
        req.topk_ = 4;
        req.params_str_ = R"({"pyramid":{"ef_search":32}})";
        auto search_k4 = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(std::isfinite(search_k4["recall_query"].GetFloat()));
        REQUIRE(std::isfinite(search_k4["quantization_error_query"].GetFloat()));
        REQUIRE(std::isfinite(search_k4["quantization_inversion_ratio_query"].GetFloat()));

        // topk = 1 exercises kept_count == 1 (valid_inversion_sample_count == 0 -> 0.0)
        req.topk_ = 1;
        auto search_k1 = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(search_k1["quantization_inversion_ratio_query"].GetFloat() == 0.0F);
    }
}

TEST_CASE("PyramidAnalyzer AnalyzeIndexBySearch Paths Ties Removals and Errors",
          "[ut][analyzer][pyramid]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    SECTION("Named hierarchy structured paths, legacy fallback, missing path, and removals") {
        auto external = vsag::JsonType::Parse(R"({
            "base_quantization_type": "fp32",
            "use_reorder": false,
            "max_degree": 8,
            "ef_construction": 32,
            "graph_type": "nsw",
            "index_min_size": 3,
            "support_duplicate": true,
            "build_thread_count": 1,
            "hierarchies": [
                {"name": "site", "no_build_levels": [0]},
                {"name": "cat", "no_build_levels": []}
            ]
        })");
        auto index = MakePyramid(allocator, external, vsag::DataTypes::DATA_TYPE_FLOAT, 4);

        // 6 vectors; vectors 0 and 1 are identical (exercises GetDuplicateIds in GRAPH node).
        std::vector<float> vecs = {
            1.0F,  0.0F,  0.0F, 0.0F,  // id 10 (dup of 11)
            1.0F,  0.0F,  0.0F, 0.0F,  // id 11
            -1.0F, 0.0F,  0.0F, 0.0F,  // id 12 (equidistant to origin!)
            0.0F,  1.0F,  0.0F, 0.0F,  // id 13 (equidistant to origin!)
            0.0F,  -1.0F, 0.0F, 0.0F,  // id 14 (equidistant to origin!)
            10.0F, 0.0F,  0.0F, 0.0F,  // id 15
        };
        std::vector<int64_t> ids = {10, 11, 12, 13, 14, 15};
        std::vector<std::string> site_paths = {"us", "us", "us", "us", "us", "eu"};
        std::vector<std::vector<std::string>> cat_paths = {
            {"a/x"}, {"a/x"}, {"a/x"}, {"a/x"}, {"a/x"}, {"b/y"}};

        auto base = vsag::Dataset::Make()
                        ->NumElements(6)
                        ->Dim(4)
                        ->Ids(ids.data())
                        ->Float32Vectors(vecs.data())
                        ->Paths("site", site_paths.data())
                        ->Paths("cat", cat_paths)
                        ->Owner(false);
        REQUIRE(index->Build(base).empty());

        // 1. Named hierarchy fallback: query provides unnamed legacy Paths(""), search uses "site".
        std::vector<float> origin_q = {0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F};
        std::vector<std::string> unnamed_paths = {"us", "us"};
        auto fallback_query = vsag::Dataset::Make()
                                  ->NumElements(2)
                                  ->Dim(4)
                                  ->Float32Vectors(origin_q.data())
                                  ->Paths(unnamed_paths.data())
                                  ->Owner(false);
        vsag::SearchRequest req;
        req.query_ = fallback_query;
        req.topk_ = 2;
        req.params_str_ = R"({"pyramid":{"ef_search":32,"hierarchies":["site"]}})";
        auto fallback_stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        // Origin query has 5 equidistant neighbors at dist=1.0 -> exercises tie tolerance.
        REQUIRE(std::abs(fallback_stats["recall_query"].GetFloat() - 1.0F) <= 1e-5F);

        // 2. Structured DatasetPaths with an unknown path branch (nonexistent) -> empty scope.
        auto missing_path_query =
            vsag::Dataset::Make()
                ->NumElements(2)
                ->Dim(4)
                ->Float32Vectors(origin_q.data())
                ->Paths("cat", std::vector<std::vector<std::string>>{{"a/x"}, {"does/not/exist"}})
                ->Owner(false);
        req.query_ = missing_path_query;
        req.topk_ = 2;
        req.params_str_ = R"({"pyramid":{"ef_search":32,"hierarchies":["cat"]}})";
        auto structured_stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(std::isfinite(structured_stats["recall_query"].GetFloat()));

        // 3. Built root ("cat" has no_build_levels=[]) queried WITHOUT any paths -> query_paths == nullptr.
        auto no_path_query = vsag::Dataset::Make()
                                 ->NumElements(1)
                                 ->Dim(4)
                                 ->Float32Vectors(origin_q.data())
                                 ->Owner(false);
        req.query_ = no_path_query;
        req.topk_ = 2;
        req.params_str_ = R"({"pyramid":{"ef_search":32,"hierarchies":["cat"]}})";
        auto root_stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(std::abs(root_stats["recall_query"].GetFloat() - 1.0F) <= 1e-5F);

        // 4. Mark-remove one label and re-run AnalyzeIndexBySearch -> deleted_ids filtered cleanly.
        REQUIRE(index->Remove({10}, vsag::RemoveMode::MARK_REMOVE) == 1);
        req.query_ = fallback_query;
        req.topk_ = 2;
        req.params_str_ = R"({"pyramid":{"ef_search":32,"hierarchies":["site"]}})";
        auto after_remove = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(std::abs(after_remove["recall_query"].GetFloat() - 1.0F) <= 1e-5F);

        // 5. Validation errors on PyramidAnalyzer::AnalyzeIndexBySearch directly.
        vsag::AnalyzerParam ap(allocator.get());
        ap.topk = 2;
        vsag::PyramidAnalyzer analyzer(index.get(), ap);

        // Null query returns empty JSON on PyramidAnalyzer directly, throws on Pyramid wrapper.
        vsag::SearchRequest err_req;
        err_req.query_ = nullptr;
        err_req.topk_ = 2;
        err_req.params_str_ = R"({"pyramid":{"ef_search":16,"hierarchies":["site"]}})";
        REQUIRE(analyzer.AnalyzeIndexBySearch(err_req).GetInnerJson()->empty());
        REQUIRE_THROWS_AS(index->AnalyzeIndexBySearch(err_req), vsag::VsagException);

        // Zero queries returns empty JSON.
        auto zero_q = vsag::Dataset::Make()
                          ->NumElements(0)
                          ->Dim(4)
                          ->Float32Vectors(origin_q.data())
                          ->Owner(false);
        err_req.query_ = zero_q;
        REQUIRE(analyzer.AnalyzeIndexBySearch(err_req).GetInnerJson()->empty());

        // Dim mismatch throws.
        auto bad_dim_q = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(8)
                             ->Float32Vectors(origin_q.data())
                             ->Owner(false);
        err_req.query_ = bad_dim_q;
        REQUIRE_THROWS_AS(analyzer.AnalyzeIndexBySearch(err_req), vsag::VsagException);

        // Dtype mismatch (FP32 index queried with FP16 vectors) throws.
        std::vector<uint16_t> fp16_q(4, 0x3C00U);
        auto bad_dtype_q = vsag::Dataset::Make()
                               ->NumElements(1)
                               ->Dim(4)
                               ->Float16Vectors(fp16_q.data())
                               ->Owner(false);
        err_req.query_ = bad_dtype_q;
        REQUIRE_THROWS_AS(analyzer.AnalyzeIndexBySearch(err_req), vsag::VsagException);

        // HierarchyOp != SINGLE throws.
        err_req.query_ = fallback_query;
        err_req.params_str_ =
            R"({"pyramid":{"ef_search":16,"hierarchies":["site","cat"],"hierarchy_op":"union"}})";
        REQUIRE_THROWS_AS(analyzer.AnalyzeIndexBySearch(err_req), vsag::VsagException);

        // Unknown hierarchy throws.
        err_req.params_str_ = R"({"pyramid":{"ef_search":16,"hierarchies":["nonexistent"]}})";
        REQUIRE_THROWS_AS(analyzer.AnalyzeIndexBySearch(err_req), vsag::VsagException);

        // Missing query_path when root is NO_INDEX ("site" has no_build_levels=[0]) throws.
        err_req.query_ = no_path_query;
        err_req.params_str_ = R"({"pyramid":{"ef_search":16,"hierarchies":["site"]}})";
        REQUIRE_THROWS_AS(analyzer.AnalyzeIndexBySearch(err_req), vsag::VsagException);
    }
}

TEST_CASE("PyramidAnalyzer static reference follows the codes used for node ground truth",
          "[ut][analyzer][pyramid]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    // Raw fp32 vectors are retained, but node ground truth is computed from the SQ8 base codes.
    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type": "sq8",
        "use_reorder": false,
        "store_raw_vector": true,
        "max_degree": 8,
        "ef_construction": 16,
        "no_build_levels": [0],
        "index_min_size": 4,
        "build_thread_count": 4
    })");
    auto build = [&](uint64_t count) {
        auto index = MakePyramid(allocator, external);
        std::vector<float> vecs(count * static_cast<uint64_t>(PYR_DIM));
        uint64_t state = 0x9E3779B97F4A7C15ULL;
        for (auto& value : vecs) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            value = static_cast<float>((state >> 40) % 1000ULL) / 1000.0F;
        }
        std::vector<int64_t> ids(count);
        std::vector<std::string> paths(count, "bucket_a");
        for (uint64_t i = 0; i < count; ++i) {
            ids[i] = static_cast<int64_t>(i + 1);
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(static_cast<int64_t>(count))
                        ->Dim(PYR_DIM)
                        ->Ids(ids.data())
                        ->Float32Vectors(vecs.data())
                        ->Paths(paths.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).empty());
        return index;
    };
    vsag::AnalyzerParam ap(allocator.get());
    ap.topk = 5;
    ap.base_sample_size = 4;
    ap.search_params = R"({"pyramid":{"ef_search":16}})";

    SECTION("A leaf graph large enough to be evaluated gives an approximate reference") {
        auto index = build(10000);
        vsag::PyramidAnalyzer analyzer(index.get(), ap);
        auto stats = analyzer.GetStats();
        REQUIRE(stats["sample_metrics_available"].GetBool());
        REQUIRE(stats["graph_node_count"].GetInt() > 0);
        REQUIRE(stats["_analysis"]["reference"].GetString() == "approximate");
    }

    SECTION("No evaluated leaf graph means no reference") {
        auto index = build(16);
        vsag::PyramidAnalyzer analyzer(index.get(), ap);
        auto stats = analyzer.GetStats();
        REQUIRE(stats["sample_metrics_available"].GetBool());
        REQUIRE(stats["_analysis"]["reference"].GetString() == "none");
    }
}

TEST_CASE("Pyramid analysis of an empty index still reports unsupported options",
          "[ut][analyzer][pyramid]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external = vsag::JsonType::Parse(R"({"base_quantization_type": "fp32"})");
    auto index = MakePyramid(allocator, external);
    std::vector<float> query(static_cast<uint64_t>(PYR_DIM), 0.0F);
    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(PYR_DIM)
                         ->Float32Vectors(query.data())
                         ->Owner(false);
    request.topk_ = 5;
    request.params_str_ =
        R"({"pyramid":{"ef_search":16},"analyze":{"base_path":"/nonexistent/base"}})";
    auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(stats["_analysis"]["skipped"]["search"].GetString() == "index is empty");
    REQUIRE(stats["_analysis"]["skipped"].Contains("base_path"));

    request.params_str_ = R"({"pyramid":{"ef_search":16},"analyze":{"base_path":1}})";
    REQUIRE_THROWS_AS(index->AnalyzeIndexBySearch(request), vsag::VsagException);
}

TEST_CASE("Pyramid analysis of an empty query set still reports unsupported options",
          "[ut][analyzer][pyramid]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external = vsag::JsonType::Parse(R"({"base_quantization_type": "fp32"})");
    auto index = MakePyramid(allocator, external);
    constexpr uint64_t count = 8;
    std::vector<float> vecs(count * static_cast<uint64_t>(PYR_DIM), 0.5F);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "bucket_a");
    for (uint64_t i = 0; i < count; ++i) {
        ids[i] = static_cast<int64_t>(i + 1);
        vecs[i * static_cast<uint64_t>(PYR_DIM)] = static_cast<float>(i);
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(count))
                    ->Dim(PYR_DIM)
                    ->Ids(ids.data())
                    ->Float32Vectors(vecs.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).empty());

    vsag::AnalyzerParam ap(allocator.get());
    ap.topk = 5;
    vsag::PyramidAnalyzer analyzer(index.get(), ap);
    std::vector<float> no_query(static_cast<uint64_t>(PYR_DIM), 0.0F);
    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(0)
                         ->Dim(PYR_DIM)
                         ->Float32Vectors(no_query.data())
                         ->Owner(false);
    request.topk_ = 5;
    request.params_str_ =
        R"({"pyramid":{"ef_search":16},"analyze":{"base_path":"/nonexistent/base"}})";
    auto stats = analyzer.AnalyzeIndexBySearch(request);
    REQUIRE(stats["_analysis"]["skipped"].Contains("base_path"));

    request.params_str_ = R"({"pyramid":{"ef_search":16},"analyze":{"base_path":1}})";
    REQUIRE_THROWS_AS(analyzer.AnalyzeIndexBySearch(request), vsag::VsagException);
}

TEST_CASE("Pyramid query analysis reports no reference when no path has candidates",
          "[ut][analyzer][pyramid]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "max_degree": 8,
        "ef_construction": 16,
        "no_build_levels": [0],
        "index_min_size": 4,
        "build_thread_count": 1
    })");
    auto index = MakePyramid(allocator, external);
    constexpr uint64_t count = 16;
    auto vecs = MakeDenseRows(count, PYR_DIM);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "bucket_a");
    for (uint64_t i = 0; i < count; ++i) {
        ids[i] = static_cast<int64_t>(i + 1);
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(count))
                    ->Dim(PYR_DIM)
                    ->Ids(ids.data())
                    ->Float32Vectors(vecs.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).empty());

    std::vector<std::string> query_paths{"bucket_missing"};
    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(PYR_DIM)
                         ->Float32Vectors(vecs.data())
                         ->Paths(query_paths.data())
                         ->Owner(false);
    request.topk_ = 5;
    request.params_str_ = R"({"pyramid":{"ef_search":16}})";
    auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(stats["_analysis"]["reference"].GetString() == "none");

    query_paths[0] = "bucket_a";
    stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(stats["_analysis"]["reference"].GetString() == "exact");
}
