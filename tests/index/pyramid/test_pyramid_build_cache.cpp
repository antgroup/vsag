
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
#include <fmt/ranges.h>

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <utility>

#include "algorithm/pyramid/pyramid_build_cache.h"
#include "framework/daily_test_plan.h"
#include "functest.h"
#include "impl/allocator/safe_allocator.h"
#include "index/pyramid/pyramid_cache_test_helpers.h"
#include "index/pyramid/pyramid_test_fixture.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/vsag.h"

using pyramid_test::MakePyramidCacheDataset;
using pyramid_test::MakePyramidCacheQuery;

TEST_CASE("Pyramid ExportCache + ImportCache + Build acceleration smoke test",
          "[ft][pyramid][cache][pr]") {
    // End-to-end smoke test mirroring the HGraph cache test, adapted for the
    // Pyramid tree-of-graphs structure: every inserted vector shares a deep
    // primary path, and half also use a second path. The primary leaf becomes
    // a GRAPH that fulfill_cache() walks while structured paths exercise the
    // warm-start tree population path.
    //   (1) Build a baseline Pyramid with N points carrying source_id.
    //   (2) ExportCache to an in-memory stream.
    //   (3) Fresh Pyramid, ImportCache, then Build the same dataset — Build
    //       should automatically take the build_with_cache() warm-start path.
    //   (4) Verify the warmed index is searchable and the first inserted
    //       vector (query == vectors[0]) is returned with ~0 distance.
    constexpr int64_t TEST_DIM = 32;
    constexpr int64_t TEST_COUNT = 200;
    constexpr int64_t TOPK = 10;
    constexpr auto primary_path = "a/b/c";
    constexpr auto alternate_path = "alternate/cache/leaf";
    constexpr int64_t query_row = 0;  // Has both memberships.
    constexpr int64_t primary_only_row = 1;
    const auto graph_storage_type = DAILY_GENERATE(std::string("flat"), std::string("compressed"));
    CAPTURE(graph_storage_type);

    // params must include persist_source_id: true so ExportCache produces a
    // usable cache after a Build that recorded source_ids. ef_construction equals
    // max_degree to match the HGraph cache-hit refinement eligibility.
    const auto param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 16,
            "build_thread_count": 8,
            "root_graph_type": "multi_layer",
            "graph_storage_type": "{}",
            "no_build_levels": [1, 2],
            "index_min_size": 28,
            "persist_source_id": true,
            "store_paths": true
        }}
    }}
    )",
                                   TEST_DIM,
                                   graph_storage_type);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(TEST_DIM * TEST_COUNT);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        ids[i] = i + 1;
    }
    // All vectors share a deep path. Levels 1 and 2 remain NO_INDEX, while the root and the
    // depth-3 leaf exceed index_min_size and become GRAPH nodes that fulfill_cache() walks.
    std::vector<std::string> paths(TEST_COUNT, primary_path);
    std::vector<std::string> source_ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        source_ids[i] = fmt::format("pyr_sid_{}", i);
    }

    auto make_dataset = [&]() {
        auto dataset =
            MakePyramidCacheDataset(TEST_COUNT, TEST_DIM, vectors, ids, paths, source_ids);
        std::vector<std::vector<std::string>> structured_paths(TEST_COUNT);
        for (int64_t i = 0; i < TEST_COUNT; ++i) {
            structured_paths[i].push_back(paths[i]);
            if (i % 2 == 0) {
                structured_paths[i].push_back(alternate_path);
            }
        }
        dataset->Paths("", std::move(structured_paths));
        return dataset;
    };

    // ---- (1) baseline build ----
    const auto split_rabitq = DAILY_GENERATE(false, true);
    CAPTURE(split_rabitq);
    auto build_params = vsag::JsonType::Parse(param);
    if (split_rabitq) {
        build_params["index_param"]["base_quantization_type"].SetString("rabitq");
        build_params["index_param"]["precise_quantization_type"].SetString("rabitq");
        build_params["index_param"]["rabitq_bits_per_dim_base"].SetInt(3);
        build_params["index_param"]["rabitq_bits_per_dim_precise"].SetInt(5);
        build_params["index_param"]["use_reorder"].SetBool(true);
    }
    const auto cache_param = build_params.Dump();
    auto baseline = vsag::Factory::CreateIndex("pyramid", cache_param).value();
    auto baseline_build = baseline->Build(make_dataset());
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == TEST_COUNT);

    // ---- (2) preserve SourceID in the all-in-one module section ----
    auto binary = baseline->Serialize();
    REQUIRE(binary.has_value());
    auto all_in_one = vsag::Factory::CreateIndex("pyramid", cache_param).value();
    REQUIRE(all_in_one->Deserialize(binary.value()).has_value());

    // ---- (3) export cache from the footer-deserialized index ----
    std::stringstream cache_buf;
    auto export_result = all_in_one->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (4) fresh index, import cache, build again ----
    cache_buf.seekg(0);
    auto warmed = vsag::Factory::CreateIndex("pyramid", cache_param).value();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    auto warmed_build = warmed->Build(make_dataset());
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == TEST_COUNT);
    // Neither variant has a separate reorder store: FP32 disables reorder, while split
    // RaBitQ keeps both code parts in base even with use_reorder enabled.
    REQUIRE(warmed->GetMemoryUsageDetail().count("precise_codes") == 0);
    auto restored_data = warmed->GetDataByIdsWithFlag(
        ids.data() + primary_only_row, 1, DATA_FLAG_ID | DATA_FLAG_PATH);
    REQUIRE(restored_data.has_value());
    REQUIRE(restored_data.value()->GetPaths() != nullptr);
    REQUIRE(restored_data.value()->GetPaths()[0] == primary_path);
    auto warm_stats = vsag::JsonType::Parse(warmed->GetStats());
    REQUIRE(warm_stats["build_cache_hit_nodes"].GetInt() > 0);
    REQUIRE(warm_stats["build_cache_hit_memberships"].GetInt() > 0);
    REQUIRE(warm_stats["build_cache_restored_edges"].GetInt() > 0);
    REQUIRE(warm_stats["root_graphs"]["default"]["route_graph_count"].GetInt() > 0);
    std::vector<float> query_vec(TEST_DIM);
    std::copy_n(vectors.data() + query_row * TEST_DIM, TEST_DIM, query_vec.data());
    const auto* search_param = R"({"pyramid": {"ef_search": 50}})";
    const auto require_self_at_path = [&](const std::string& path) {
        CAPTURE(path);
        auto query = MakePyramidCacheQuery(TEST_DIM, query_vec, path);
        auto search_result = warmed->KnnSearch(query, TOPK, search_param);
        REQUIRE(search_result.has_value());
        auto knn = search_result.value();
        REQUIRE(knn->GetNumElements() == 1);
        REQUIRE(knn->GetDim() > 0);
        REQUIRE(knn->GetDim() <= TOPK);
        bool found_self = false;
        for (int64_t i = 0; i < knn->GetDim(); ++i) {
            if (knn->GetIds()[i] == ids[query_row]) {
                found_self = true;
                REQUIRE(knn->GetDistances()[i] < 1e-4F);
                break;
            }
        }
        REQUIRE(found_self);
    };
    // Verify both memberships survive cache import and warm-start tree population.
    require_self_at_path(primary_path);
    require_self_at_path(alternate_path);
}

TEST_CASE("Pyramid Build Cache clamps rows to the current maximum degree",
          "[ft][pyramid][cache][pr]") {
    constexpr int64_t test_dim = 32;
    constexpr int64_t test_count = 200;
    constexpr auto leaf_path = "a/b/c";
    const auto build_parameters = [=](int max_degree, int ef_construction) {
        return fmt::format(R"({{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "fp32",
                "max_degree": {},
                "ef_construction": {},
                "no_build_levels": [0, 1, 2],
                "index_min_size": 28,
                "persist_source_id": true
            }}
        }})",
                           test_dim,
                           max_degree,
                           ef_construction);
    };
    const auto source_param = build_parameters(/*max_degree=*/32, /*ef_construction=*/64);
    const auto target_param = build_parameters(/*max_degree=*/8, /*ef_construction=*/32);

    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(test_dim * test_count);
    for (auto& value : vectors) {
        value = dist(rng);
    }
    std::vector<int64_t> ids(test_count);
    std::vector<std::string> paths(test_count, leaf_path);
    std::vector<std::string> source_ids(test_count);
    for (int64_t i = 0; i < test_count; ++i) {
        ids[i] = i + 1;
        source_ids[i] = fmt::format("pyr_degree_sid_{}", i);
    }
    auto make_dataset = [&]() {
        return MakePyramidCacheDataset(test_count, test_dim, vectors, ids, paths, source_ids);
    };

    auto source = vsag::Factory::CreateIndex("pyramid", source_param).value();
    REQUIRE(source->Build(make_dataset()).has_value());
    std::stringstream cache;
    REQUIRE(source->ExportCache(cache).has_value());

    cache.seekg(0);
    auto warmed = vsag::Factory::CreateIndex("pyramid", target_param).value();
    REQUIRE(warmed->ImportCache(cache).has_value());
    REQUIRE(warmed->Build(make_dataset()).has_value());
    auto stats = vsag::JsonType::Parse(warmed->GetStats());
    REQUIRE(stats["build_cache_hit_nodes"].GetInt() > 0);

    std::vector<float> query_vector(test_dim);
    std::copy_n(vectors.data(), test_dim, query_vector.data());
    auto query = MakePyramidCacheQuery(test_dim, query_vector, leaf_path);
    auto result = warmed->KnnSearch(query, 10, R"({"pyramid":{"ef_search":50}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
}

namespace {

// These scenarios differ in source-ID overlap, not index topology or vector shape.
struct PyramidCacheStatsInput {
    static constexpr int64_t dim = 32;
    static constexpr int64_t count = 200;

    explicit PyramidCacheStatsInput(uint32_t seed)
        : vectors(dim * count), ids(count), paths(count, "a/b/c") {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        for (auto& value : vectors) {
            value = dist(rng);
        }
        for (int64_t i = 0; i < count; ++i) {
            ids[i] = i + 1;
        }
    }

    static std::string
    BuildParameters() {
        return fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 50,
            "no_build_levels": [0, 1, 2],
            "index_min_size": 28,
            "persist_source_id": true
        }}
    }}
    )",
                           dim);
    }

    vsag::DatasetPtr
    Dataset(const char* source_prefix) const {
        std::vector<std::string> source_ids(count);
        for (int64_t i = 0; i < count; ++i) {
            source_ids[i] = fmt::format("{}{}", source_prefix, i);
        }
        return MakePyramidCacheDataset(count, dim, vectors, ids, paths, source_ids);
    }

private:
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    std::vector<std::string> paths;
};

}  // namespace

TEST_CASE("Pyramid ExportCache + ImportCache + Build miss-only path", "[ft][pyramid][cache][pr]") {
    // Force every node to take the *missed* branch of build_with_cache by
    // using a disjoint source_id set on the warmed build. The cache is skipped.
    const PyramidCacheStatsInput input(7);
    const auto param = input.BuildParameters();

    // ---- (1) baseline build with source_id "pyr_A_*" ----
    auto baseline = vsag::Factory::CreateIndex("pyramid", param).value();
    auto baseline_build = baseline->Build(input.Dataset("pyr_A_"));
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == input.count);

    // ---- (2) export cache (only contains "pyr_A_*" source_ids) ----
    std::stringstream cache_buf;
    auto export_result = baseline->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (3) fresh index, import cache, build with disjoint source_ids ----
    cache_buf.seekg(0);
    auto warmed = vsag::Factory::CreateIndex("pyramid", param).value();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    auto warmed_build = warmed->Build(input.Dataset("pyr_B_"));
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == input.count);

    // The cold baseline has no imported cache to match.
    auto baseline_stats_str = baseline->GetStats();
    auto baseline_parsed = vsag::JsonType::Parse(baseline_stats_str);
    // baseline was built cold -> skipped_reason
    REQUIRE(baseline_parsed.Contains("build_cache_hit_rate"));
    REQUIRE(baseline_parsed["build_cache_hit_rate"].Contains("skipped_reason"));

    // Disjoint source IDs fall back to the regular cold builder before cache restoration.
    auto warmed_stats_str = warmed->GetStats();
    INFO(warmed_stats_str);
    auto warmed_parsed = vsag::JsonType::Parse(warmed_stats_str);
    REQUIRE(warmed_parsed.Contains("build_cache_hit_rate"));
    REQUIRE(warmed_parsed["build_cache_hit_rate"].Contains("skipped_reason"));
}

TEST_CASE("Pyramid GetStats reports build cache hit-rate", "[ft][pyramid][cache][pr]") {
    // Verify that the build-time warm-start hit-rate computed during
    // build_with_cache() is surfaced through GetStats():
    //   (1) A normal Build() (no imported cache) reports a skipped_reason.
    //   (2) A Build() after ImportCache() reports a numeric hit-rate plus
    //       the hit / missed node counts, and miss + hit equals the warm
    //       build's vector count for this single-hierarchy setup.
    const PyramidCacheStatsInput input(42);
    const auto param = input.BuildParameters();

    // ---- (1) no cache -> skipped_reason in stats ----
    auto no_cache = vsag::Factory::CreateIndex("pyramid", param).value();
    auto cold_build = no_cache->Build(input.Dataset("pyr_stat_"));
    REQUIRE(cold_build.has_value());
    auto cold_stats_str = no_cache->GetStats();
    auto cold_parsed = vsag::JsonType::Parse(cold_stats_str);
    REQUIRE(cold_parsed.Contains("build_cache_hit_rate"));
    REQUIRE(cold_parsed["build_cache_hit_rate"].Contains("skipped_reason"));

    // ---- (2) with cache -> numeric hit-rate + hit/missed counts ----
    std::stringstream cache_buf;
    REQUIRE(no_cache->ExportCache(cache_buf).has_value());
    cache_buf.seekg(0);
    auto warmed = vsag::Factory::CreateIndex("pyramid", param).value();
    REQUIRE(warmed->ImportCache(cache_buf).has_value());
    REQUIRE(warmed->Build(input.Dataset("pyr_stat_")).has_value());

    auto warm_stats_str = warmed->GetStats();
    INFO(warm_stats_str);
    auto warm_parsed = vsag::JsonType::Parse(warm_stats_str);
    REQUIRE(warm_parsed.Contains("build_cache_hit_rate"));
    REQUIRE(warm_parsed.Contains("build_cache_hit_nodes"));
    REQUIRE(warm_parsed.Contains("build_cache_missed_nodes"));
    REQUIRE(warm_parsed.Contains("build_cache_hit_memberships"));
    REQUIRE(warm_parsed.Contains("build_cache_missed_memberships"));
    REQUIRE(warm_parsed.Contains("build_cache_restored_edges"));
    REQUIRE(warm_parsed["build_cache_hit_memberships"].GetInt() > 0);
    REQUIRE(warm_parsed["build_cache_restored_edges"].GetInt() > 0);
    const float hit_rate = warm_parsed["build_cache_hit_rate"].GetFloat();
    REQUIRE(hit_rate > 0.0F);
    REQUIRE(hit_rate <= 1.0F);
    const auto hit_nodes = warm_parsed["build_cache_hit_nodes"].GetInt();
    const auto missed_nodes = warm_parsed["build_cache_missed_nodes"].GetInt();
    REQUIRE(hit_nodes + missed_nodes == input.count);
}
