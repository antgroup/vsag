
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
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "impl/filter/iterator_filter.h"
#include "index/hgraph/hgraph_test_fixture.h"
#include "inner_string_params.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "typing.h"
#include "vsag/deserialize_reader.h"
#include "vsag/engine.h"
#include "vsag/filter.h"
#include "vsag/options.h"
#include "vsag/resource.h"
#include "vsag/search_request.h"
#include "vsag/serialize_writer.h"

namespace {

// Shared inputs for the three cache tests. Source IDs, not vector values,
// determine whether the second build can reuse entries from the export.
struct HGraphCacheInput {
    static constexpr int64_t dim = 32;
    static constexpr int64_t count = 200;

    explicit HGraphCacheInput(uint32_t seed) : vectors(dim * count), ids(count) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        for (auto& v : vectors) {
            v = dist(rng);
        }
        for (int64_t i = 0; i < count; ++i) {
            ids[i] = i + 1;
        }
    }

    static std::vector<std::string>
    SourceIds(const char* prefix) {
        std::vector<std::string> source_ids(count);
        for (int64_t i = 0; i < count; ++i) {
            source_ids[i] = fmt::format("{}{}", prefix, i);
        }
        return source_ids;
    }

    vsag::DatasetPtr
    Base(const std::vector<std::string>& source_ids) const {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(source_ids.data())
            ->Owner(false);
    }

    static vsag::IndexPtr
    CreateIndex() {
        const auto param = fmt::format(R"({{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "fp32",
                "max_degree": 16,
                "ef_construction": 50
            }}
        }})",
                                       dim);
        auto result = vsag::Factory::CreateIndex("hgraph", param);
        REQUIRE(result.has_value());
        return result.value();
    }

    vsag::DatasetPtr
    FirstRowQuery() const {
        return vsag::Dataset::Make()
            ->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(vectors.data())
            ->Owner(false);
    }

    std::vector<float> vectors;
    std::vector<int64_t> ids;
};

}  // namespace

TEST_CASE("HGraph ExportCache + ImportCache + Build acceleration smoke test",
          "[ft][hgraph][cache][concurrent][pr]") {
    // End-to-end smoke test for the cache-accelerated Build path:
    //   (1) Build a baseline HGraph with N points carrying source_id.
    //   (2) ExportCache to an in-memory stream.
    //   (3) Create a fresh HGraph, ImportCache, then Build the same dataset.
    //       Build() should automatically take the warm-start + two-phase
    //       refine path because cache_ has been populated.
    //   (4) Verify the warmed index reports full reuse and remains searchable. Run two
    //       checks: matching source IDs are all hits, and the first inserted
    //       row is searchable by its own vector. No timing claim is made.
    constexpr int64_t TOPK = 10;
    const HGraphCacheInput input(42);
    const auto source_ids = input.SourceIds("sid_");

    // ---- (1) baseline build ----
    auto baseline = input.CreateIndex();
    auto baseline_build = baseline->Build(input.Base(source_ids));
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == input.count);

    // ---- (2) export cache ----
    std::stringstream cache_buf;
    auto export_result = baseline->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (3) fresh index, import cache, build again ----
    auto warmed = input.CreateIndex();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    auto warmed_build = warmed->Build(input.Base(source_ids));
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == input.count);
    const auto cache_stats = vsag::JsonType::Parse(warmed->GetStats());
    REQUIRE(cache_stats["build_cache_hit_nodes"].GetInt() == input.count);
    REQUIRE(cache_stats["build_cache_missed_nodes"].GetInt() == 0);

    // ---- (4) sanity-check knn search on the warmed index ----
    const auto query = input.FirstRowQuery();

    const auto* search_param = R"({"hgraph": {"ef_search": 50}})";
    auto search_result = warmed->KnnSearch(query, TOPK, search_param);
    REQUIRE(search_result.has_value());
    auto knn = search_result.value();
    REQUIRE(knn->GetNumElements() == 1);
    REQUIRE(knn->GetDim() > 0);
    REQUIRE(knn->GetDim() <= TOPK);
    // The first inserted vector (id=1) is identical to the query: it must be
    // returned and its distance must be (approximately) zero.
    bool found_self = false;
    for (int64_t i = 0; i < knn->GetDim(); ++i) {
        if (knn->GetIds()[i] == input.ids[0]) {
            found_self = true;
            REQUIRE(knn->GetDistances()[i] < 1e-4F);
            break;
        }
    }
    REQUIRE(found_self);
}

TEST_CASE("HGraph ExportCache + ImportCache + Build miss-only path",
          "[ft][hgraph][cache][concurrent][pr]") {
    // Force every node to take the *missed* branch of build_with_cache:
    //   (1) Build baseline with source IDs prefixed with `A_` and ExportCache.
    //   (2) Fresh index, ImportCache (so cache_->neighbors_ has the `A_` IDs),
    //       then Build with a DIFFERENT source ID prefix `B_`. Every inserted
    //       node will fail the warm_start lookup and go through the
    //       missed-refine loop. Verifies the missed path does not crash and
    //       still produces a searchable index.
    constexpr int64_t TOPK = 10;
    const HGraphCacheInput input(7);
    const auto exported_ids = input.SourceIds("A_");
    const auto missed_ids = input.SourceIds("B_");

    // ---- (1) baseline build with source ID prefix `A_` ----
    auto baseline = input.CreateIndex();
    auto baseline_build = baseline->Build(input.Base(exported_ids));
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == input.count);

    // ---- (2) export cache (contains only `A_` IDs) ----
    std::stringstream cache_buf;
    auto export_result = baseline->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (3) fresh index, import cache, build with DIFFERENT source_id ----
    auto warmed = input.CreateIndex();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    // No `B_` ID is present in cache_->neighbors_ => 100% missed nodes.
    auto warmed_build = warmed->Build(input.Base(missed_ids));
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == input.count);
    const auto cache_stats = vsag::JsonType::Parse(warmed->GetStats());
    REQUIRE(cache_stats["build_cache_hit_nodes"].GetInt() == 0);
    REQUIRE(cache_stats["build_cache_missed_nodes"].GetInt() == input.count);

    // ---- (4) sanity-check knn search on the warmed index ----
    const auto query = input.FirstRowQuery();

    const auto* search_param = R"({"hgraph": {"ef_search": 50}})";
    auto search_result = warmed->KnnSearch(query, TOPK, search_param);
    REQUIRE(search_result.has_value());
    auto knn = search_result.value();
    REQUIRE(knn->GetNumElements() == 1);
    REQUIRE(knn->GetDim() > 0);
    REQUIRE(knn->GetDim() <= TOPK);
    // The first inserted vector (id=1) is identical to the query: it must be
    // returned and its distance must be (approximately) zero. This exercises
    // the all-missed code path end-to-end.
    bool found_self = false;
    for (int64_t i = 0; i < knn->GetDim(); ++i) {
        if (knn->GetIds()[i] == input.ids[0]) {
            found_self = true;
            REQUIRE(knn->GetDistances()[i] < 1e-4F);
            break;
        }
    }
    REQUIRE(found_self);
}

TEST_CASE("HGraph GetStats reports build cache hit-rate", "[ft][hgraph][cache][pr]") {
    // Verify that the build-time warm-start hit-rate computed during
    // build_with_cache() is surfaced through GetStats():
    //   (1) A normal Build() (no imported cache) reports a skipped_reason.
    //   (2) A Build() after ImportCache() reports a numeric hit-rate plus the
    //       hit / missed node counts, and the counts sum to the index size.
    const HGraphCacheInput input(42);
    const auto source_ids = input.SourceIds("sid_");

    // ---- (1) normal build: hit-rate is skipped ----
    auto baseline = input.CreateIndex();
    REQUIRE(baseline->Build(input.Base(source_ids)).has_value());
    auto baseline_stats = baseline->GetStats();
    INFO(baseline_stats);
    auto baseline_parsed = vsag::JsonType::Parse(baseline_stats);
    REQUIRE(baseline_parsed.Contains("build_cache_hit_rate"));
    // Without an imported cache the rate is not a number but a skipped_reason
    // object nested under the build_cache_hit_rate key.
    REQUIRE(baseline_parsed["build_cache_hit_rate"].Contains("skipped_reason"));
    REQUIRE(baseline_parsed["build_cache_hit_rate"]["skipped_reason"].GetString() ==
            std::string("index was not built from an imported cache"));
    REQUIRE_FALSE(baseline_parsed.Contains("build_cache_hit_nodes"));
    REQUIRE_FALSE(baseline_parsed.Contains("build_cache_missed_nodes"));

    // ---- (2) cache-accelerated build: hit-rate is reported ----
    std::stringstream cache_buf;
    REQUIRE(baseline->ExportCache(cache_buf).has_value());

    auto warmed = input.CreateIndex();
    REQUIRE(warmed->ImportCache(cache_buf).has_value());
    REQUIRE(warmed->Build(input.Base(source_ids)).has_value());
    REQUIRE(warmed->GetNumElements() == input.count);

    auto warmed_stats = warmed->GetStats();
    INFO(warmed_stats);
    auto parsed = vsag::JsonType::Parse(warmed_stats);
    REQUIRE(parsed.Contains("build_cache_hit_rate"));
    REQUIRE(parsed.Contains("build_cache_hit_nodes"));
    REQUIRE(parsed.Contains("build_cache_missed_nodes"));
    const float hit_rate = parsed["build_cache_hit_rate"].GetFloat();
    REQUIRE(hit_rate >= 0.0F);
    REQUIRE(hit_rate <= 1.0F);
    const auto hit_nodes = parsed["build_cache_hit_nodes"].GetInt();
    const auto missed_nodes = parsed["build_cache_missed_nodes"].GetInt();
    REQUIRE(hit_nodes + missed_nodes == input.count);
    REQUIRE(hit_rate == static_cast<float>(hit_nodes) / input.count);
}
