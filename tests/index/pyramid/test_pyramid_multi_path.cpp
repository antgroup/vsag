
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
#include "index/pyramid/pyramid_test_fixture.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/vsag.h"

namespace {

struct MultiPathFixture {
    static constexpr int64_t NUM = 4;
    static constexpr int64_t DIM = 4;

    static vsag::DatasetPtr
    make_base() {
        auto* vectors = new float[NUM * DIM]{1.0F,
                                             0.0F,
                                             0.0F,
                                             0.0F,
                                             0.0F,
                                             1.0F,
                                             0.0F,
                                             0.0F,
                                             0.0F,
                                             0.0F,
                                             1.0F,
                                             0.0F,
                                             0.0F,
                                             0.0F,
                                             0.0F,
                                             1.0F};
        auto* ids = new int64_t[NUM]{10, 11, 12, 13};
        auto* host_paths = new std::string[NUM]{"host/one", "host/two", "host/three", "host/four"};
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(NUM)
            ->Dim(DIM)
            ->Float32Vectors(vectors)
            ->Ids(ids)
            ->Paths("host", host_paths)
            ->Paths("tag",
                    std::vector<std::vector<std::string>>{
                        {"a/x", "a/y", "a/x", "literal|pipe"}, {"a/x"}, {"other"}, {""}})
            ->Owner(true);
        return dataset;
    }

    static std::vector<int64_t>
    search_legacy(const vsag::IndexPtr& index,
                  const std::string& hierarchy_name,
                  const std::string& path,
                  int64_t parallelism = 1) {
        CAPTURE(hierarchy_name, path, parallelism);
        return search(index, make_legacy_query(hierarchy_name, path), hierarchy_name, parallelism);
    }

    static std::vector<int64_t>
    search_structured_tags(const vsag::IndexPtr& index, const std::vector<std::string>& paths) {
        CAPTURE(paths);
        return search(index, make_structured_query(paths), "tag");
    }

    static vsag::DatasetPtr
    make_legacy_query(const std::string& hierarchy_name, const std::string& path) {
        auto* vector = new float[DIM]{1.0F, 0.0F, 0.0F, 0.0F};
        auto* paths = new std::string[1]{path};
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(DIM)
            ->Float32Vectors(vector)
            ->Paths(hierarchy_name, paths)
            ->Owner(true);
        return query;
    }

    static vsag::DatasetPtr
    make_structured_query(std::vector<std::string> paths) {
        auto* vector = new float[DIM]{1.0F, 0.0F, 0.0F, 0.0F};
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(DIM)
            ->Float32Vectors(vector)
            ->Paths("tag", std::vector<std::vector<std::string>>{std::move(paths)})
            ->Owner(true);
        return query;
    }

    static std::vector<int64_t>
    search(const std::shared_ptr<vsag::Index>& index,
           const vsag::DatasetPtr& query,
           const std::string& hierarchy_name,
           int64_t parallelism = 1) {
        auto search_param = fmt::format(
            R"({{"pyramid": {{"ef_search": 100, "parallelism": {}, "hierarchies": ["{}"]}}}})",
            parallelism,
            hierarchy_name);
        auto result = index->KnnSearch(query, NUM, search_param);
        REQUIRE(result.has_value());
        std::vector<int64_t> ids;
        const auto count = result.value()->GetDim();
        if (count > 0) {
            ids.assign(result.value()->GetIds(), result.value()->GetIds() + count);
        }
        std::sort(ids.begin(), ids.end());
        return ids;
    }

    static std::string
    build_param(const std::string& graph_type, bool skip_tag_prefix = false) {
        const std::string tag_no_build_levels = skip_tag_prefix ? "[0, 1]" : "[]";
        return R"({
            "dtype": "float32", "metric_type": "l2", "dim": 4,
            "index_param": {
                "max_degree": 16, "alpha": 1.2,
                "graph_type": ")" +
               graph_type + R"(",
                "graph_iter_turn": 15, "neighbor_sample_rate": 0.2,
                "base_quantization_type": "fp32", "use_reorder": false,
                "index_min_size": 0, "support_duplicate": false,
                "hierarchies": [
                    {"name": "tag", "no_build_levels": )" +
               tag_no_build_levels + R"(},
                    {"name": "host", "no_build_levels": []}
                ]
            }
        })";
    }
};

}  // namespace

TEST_CASE("Multi-Hierarchy: Multiple paths per vector",
          "[ft][pyramid][multi_hierarchy][multi_path]") {
    const std::string graph_type = DAILY_GENERATE("nsw", "odescent", "pipnn");
    CAPTURE(graph_type);
    auto index = vsag::Factory::CreateIndex("pyramid", MultiPathFixture::build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(MultiPathFixture::make_base()).has_value());
    REQUIRE(index.value()->GetNumElements() == MultiPathFixture::NUM);

    REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "a/x") ==
            std::vector<int64_t>{10, 11});
    REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "a/y") ==
            std::vector<int64_t>{10});
    REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "a") ==
            std::vector<int64_t>{10, 11});

    for (const auto parallelism : {1, 2}) {
        CAPTURE(parallelism);
        REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "a/x|a/y", parallelism) ==
                std::vector<int64_t>{10, 11});
    }
    REQUIRE(MultiPathFixture::search_structured_tags(index.value(), {"a/x", "a/y"}) ==
            std::vector<int64_t>{10, 11});
    REQUIRE(MultiPathFixture::search_structured_tags(index.value(), {"literal|pipe"}) ==
            std::vector<int64_t>{10});

    REQUIRE(MultiPathFixture::search_structured_tags(index.value(), {""}) ==
            std::vector<int64_t>{10, 11, 12, 13});

    REQUIRE(MultiPathFixture::search_legacy(index.value(), "host", "host/three") ==
            std::vector<int64_t>{12});
}

TEST_CASE("Multi-Hierarchy: Multiple paths survive serialization",
          "[ft][pyramid][multi_hierarchy][multi_path][serialization]") {
    const std::string graph_type = DAILY_GENERATE("nsw", "pipnn");
    CAPTURE(graph_type);
    const auto param = MultiPathFixture::build_param(graph_type);
    auto index = vsag::Factory::CreateIndex("pyramid", param);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(MultiPathFixture::make_base()).has_value());

    auto binary_set = index.value()->Serialize();
    REQUIRE(binary_set.has_value());
    auto restored = vsag::Factory::CreateIndex("pyramid", param);
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(binary_set.value()).has_value());

    REQUIRE(MultiPathFixture::search_legacy(restored.value(), "tag", "a/x") ==
            std::vector<int64_t>{10, 11});
    REQUIRE(MultiPathFixture::search_structured_tags(restored.value(), {"literal|pipe"}) ==
            std::vector<int64_t>{10});
}

TEST_CASE("Multi-Hierarchy: Multiple paths below an unbuilt prefix are deduplicated",
          "[ft][pyramid][multi_hierarchy][multi_path]") {
    const std::string graph_type = DAILY_GENERATE("nsw", "odescent", "pipnn");
    CAPTURE(graph_type);
    auto index =
        vsag::Factory::CreateIndex("pyramid", MultiPathFixture::build_param(graph_type, true));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(MultiPathFixture::make_base()).has_value());

    for (const auto parallelism : {1, 2}) {
        CAPTURE(parallelism);
        REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "a", parallelism) ==
                std::vector<int64_t>{10, 11});
    }
}

TEST_CASE("Multi-Hierarchy: Add accepts multiple paths per vector",
          "[ft][pyramid][multi_hierarchy][multi_path]") {
    const std::string graph_type = DAILY_GENERATE("nsw", "pipnn");
    CAPTURE(graph_type);
    auto index = vsag::Factory::CreateIndex("pyramid", MultiPathFixture::build_param(graph_type));
    REQUIRE(index.has_value());

    auto* base_vector = new float[4]{1.0F, 0.0F, 0.0F, 0.0F};
    auto* base_id = new int64_t[1]{10};
    auto* base_path = new std::string[1]{"seed"};
    auto base = vsag::Dataset::Make();
    base->NumElements(1)
        ->Dim(4)
        ->Float32Vectors(base_vector)
        ->Ids(base_id)
        ->Paths("tag", base_path)
        ->Owner(true);
    REQUIRE(index.value()->Build(base).has_value());

    auto* add_vectors = new float[8]{0.9F, 0.1F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F};
    auto* add_ids = new int64_t[2]{10, 20};
    auto add = vsag::Dataset::Make();
    add->NumElements(2)
        ->Dim(4)
        ->Float32Vectors(add_vectors)
        ->Ids(add_ids)
        ->Paths("tag", std::vector<std::vector<std::string>>{{"ignored"}, {"b/x", "b/y"}})
        ->Owner(true);
    auto add_result = index.value()->Add(add);
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value() == std::vector<int64_t>{10});

    REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "b/x") ==
            std::vector<int64_t>{20});
    REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "b/y") ==
            std::vector<int64_t>{20});
    REQUIRE(MultiPathFixture::search_legacy(index.value(), "tag", "ignored").empty());
    REQUIRE(MultiPathFixture::search_structured_tags(index.value(), {""}) ==
            std::vector<int64_t>{10, 20});
}
