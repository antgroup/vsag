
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
struct DuplicateMultiPathFixture {
    static constexpr int64_t DIM = 2;
    static constexpr int64_t COUNT = 120;
    static constexpr auto HIERARCHY = "tag";
    static constexpr auto SHARED_PATH = "a/x";
    static constexpr auto SIBLING_PATH = "a/y";
    std::vector<int64_t> ids;
    std::vector<float> vectors;
    std::vector<std::string> sources;
    std::vector<std::vector<std::string>> paths;

    DuplicateMultiPathFixture() {
        for (int64_t i = 0; i < COUNT; ++i) {
            ids.push_back(1000 + i);
            const auto group = i / 2;
            vectors.push_back(static_cast<float>(group));
            vectors.push_back(static_cast<float>(group * 2));
            sources.push_back("multipath-source-" + std::to_string(i));
            paths.push_back(i % 2 == 0 ? std::vector<std::string>{SHARED_PATH,
                                                                  SIBLING_PATH,
                                                                  SHARED_PATH,
                                                                  "literal|pipe"}
                                       : std::vector<std::string>{SHARED_PATH, "b/z"});
        }
    }

    auto
    Dataset() -> vsag::DatasetPtr {
        return vsag::Dataset::Make()
            ->NumElements(static_cast<int64_t>(ids.size()))
            ->Dim(DIM)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(sources.data())
            ->Paths(HIERARCHY, paths)
            ->Owner(false);
    }

    void
    Reverse() {
        std::reverse(ids.begin(), ids.end());
        std::reverse(sources.begin(), sources.end());
        std::reverse(paths.begin(), paths.end());
        for (uint64_t left = 0; left < ids.size() / 2; ++left) {
            const auto right = ids.size() - 1 - left;
            for (int64_t d = 0; d < DIM; ++d) {
                std::swap(vectors[left * DIM + d], vectors[right * DIM + d]);
            }
        }
    }

    void
    Check(const vsag::IndexPtr& index) const {
        const std::vector<std::vector<std::string>> queries{
            {""},
            {"a"},
            {SHARED_PATH},
            {SIBLING_PATH},
            {"b/z"},
            {SHARED_PATH, SIBLING_PATH, SHARED_PATH},
            {"literal|pipe"}};
        const float query_vector[DIM]{0.0F, 0.0F};
        for (const auto& query_paths : queries) {
            CAPTURE(query_paths);
            std::vector<int64_t> expected;
            for (uint64_t row = 0; row < ids.size(); ++row) {
                bool matches = false;
                for (const auto& prefix : query_paths) {
                    for (const auto& path : paths[row]) {
                        matches = matches || prefix.empty() || path == prefix ||
                                  path.rfind(prefix + "/", 0) == 0;
                    }
                }
                if (matches) {
                    expected.push_back(ids[row]);
                }
            }
            auto query = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(DIM)
                             ->Float32Vectors(query_vector)
                             ->Paths(HIERARCHY, std::vector<std::vector<std::string>>{query_paths})
                             ->Owner(false);
            auto result = index->KnnSearch(
                query,
                static_cast<int64_t>(ids.size()),
                fmt::format(R"({{"pyramid":{{"ef_search":512,"hierarchies":["{}"]}}}})",
                            HIERARCHY));
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == static_cast<int64_t>(expected.size()));
            std::vector<int64_t> actual;
            for (int64_t offset = 0; offset < result.value()->GetDim(); ++offset) {
                const auto label = result.value()->GetIds()[offset];
                const auto found = std::find(ids.begin(), ids.end(), label);
                REQUIRE(found != ids.end());
                const auto row = static_cast<uint64_t>(found - ids.begin());
                const auto x = vectors[row * DIM];
                const auto y = vectors[row * DIM + 1];
                REQUIRE(result.value()->GetDistances()[offset] == x * x + y * y);
                actual.push_back(label);
            }
            std::sort(actual.begin(), actual.end());
            std::sort(expected.begin(), expected.end());
            REQUIRE(actual == expected);  // Includes duplicate-label exclusion in path unions.
        }
    }
};
}  // namespace

TEST_CASE("Pyramid duplicate cache preserves multipath memberships",
          "[ft][pyramid][cache][duplicate_multipath_cache][concurrent][pr]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto threads = DAILY_GENERATE(4, 32);
    const auto move_owner = DAILY_GENERATE(false, true);
    CAPTURE(root, threads, move_owner);
    using Fixture = DuplicateMultiPathFixture;
    auto params = vsag::JsonType::Parse(fmt::format(R"({{
        "dtype":"float32", "metric_type":"l2", "dim":{},
        "index_param":{{"graph_type":"nsw", "base_quantization_type":"fp32",
            "use_reorder":false, "index_min_size":8, "max_degree":16,
            "ef_construction":64, "support_duplicate":true,
            "persist_source_id":true, "store_paths":true,
            "hierarchies":[{{"name":"{}", "no_build_levels":[]}}]}}}})",
                                                    Fixture::DIM,
                                                    Fixture::HIERARCHY));
    params["index_param"]["build_thread_count"].SetInt(threads);
    // Match established root_graph_type handling in existing duplicate-cache fixtures.
    params["index_param"]["root_graph_type"].SetString(root);
    const auto build_params = params.Dump();
    Fixture fixture;
    auto day1 = vsag::Factory::CreateIndex("pyramid", build_params).value();
    REQUIRE(day1->Build(fixture.Dataset()).has_value());
    fixture.Check(day1);
    std::stringstream exported;
    REQUIRE(day1->ExportCache(exported).has_value());
    const auto cache_bytes = exported.str();
    if (move_owner) {
        auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
        vsag::PyramidBuildCache metadata(allocator.get());
        std::stringstream input(cache_bytes);
        vsag::IOStreamReader reader(input);
        metadata.Deserialize(reader);
        const auto* graph = metadata.GetGraphCache(Fixture::HIERARCHY, Fixture::SHARED_PATH);
        const auto* owners = metadata.GetGroupOwners(Fixture::HIERARCHY, Fixture::SHARED_PATH);
        REQUIRE(graph != nullptr);
        REQUIRE(owners != nullptr);
        uint64_t owner = 0;
        while (owner < owners->size() && (*owners)[owner] != owner) {
            ++owner;
        }
        REQUIRE(owner < owners->size());
        const auto found =
            std::find(fixture.sources.begin(), fixture.sources.end(), graph->source_ids_[owner]);
        REQUIRE(found != fixture.sources.end());
        const auto row = static_cast<uint64_t>(found - fixture.sources.begin());
        // Drop only this actual owner's a/x membership, retaining its other paths and SourceID.
        auto& paths = fixture.paths[row];
        paths.erase(std::remove(paths.begin(), paths.end(), Fixture::SHARED_PATH), paths.end());
        REQUIRE(not paths.empty());
    }
    fixture.Reverse();
    auto cold = vsag::Factory::CreateIndex("pyramid", build_params).value();
    REQUIRE(cold->Build(fixture.Dataset()).has_value());
    fixture.Check(cold);
    auto warm = vsag::Factory::CreateIndex("pyramid", build_params).value();
    std::stringstream cache_input(cache_bytes);
    REQUIRE(warm->ImportCache(cache_input).has_value());
    REQUIRE(warm->Build(fixture.Dataset()).has_value());
    fixture.Check(warm);
    const auto stats = vsag::JsonType::Parse(warm->GetStats());
    REQUIRE(stats["build_cache_hit_nodes"].GetInt() > 0);
    REQUIRE(stats["build_cache_restored_edges"].GetInt() > 0);
    if (not move_owner) {
        REQUIRE(stats["build_cache_hit_nodes"].GetInt() == Fixture::COUNT);
    }
    auto serialized = warm->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = vsag::Factory::CreateIndex("pyramid", build_params).value();
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    fixture.Check(restored);
    float added_vector[Fixture::DIM]{0.0F, 0.0F};
    int64_t added_id = 9999;
    std::string added_source = "multipath-added";
    const std::vector<std::string> added_paths{
        Fixture::SHARED_PATH, Fixture::SIBLING_PATH, Fixture::SHARED_PATH};
    auto added = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(Fixture::DIM)
                     ->Float32Vectors(added_vector)
                     ->Ids(&added_id)
                     ->SourceID(&added_source)
                     ->Paths(Fixture::HIERARCHY, std::vector<std::vector<std::string>>{added_paths})
                     ->Owner(false);
    REQUIRE(restored->Add(added).has_value());
    fixture.ids.push_back(added_id);
    fixture.sources.push_back(added_source);
    fixture.vectors.insert(fixture.vectors.end(), std::begin(added_vector), std::end(added_vector));
    fixture.paths.push_back(added_paths);
    fixture.Check(restored);
    auto after_add = restored->Serialize();
    REQUIRE(after_add.has_value());
    auto roundtrip = vsag::Factory::CreateIndex("pyramid", build_params).value();
    REQUIRE(roundtrip->Deserialize(after_add.value()).has_value());
    fixture.Check(roundtrip);
}
