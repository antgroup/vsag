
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

TEST_CASE("Pyramid duplicate cache roundtrips and membership changes",
          "[ft][pyramid][cache][duplicate_cache][pr][nightly_matrix]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto change = DAILY_GENERATE(std::string("reorder"),
                                       std::string("remove-representative"),
                                       std::string("remove-alias"),
                                       std::string("move-path"),
                                       std::string("all-identical"),
                                       std::string("no-edges"),
                                       std::string("repeated-label"));
    const auto use_cache = DAILY_GENERATE(false, true);
    const auto serialized = DAILY_GENERATE(false, true);
    CAPTURE(root, change, use_cache, serialized);
    constexpr int64_t dim = 8;
    constexpr int64_t class_size = 10;
    constexpr int64_t class_count = 12;
    constexpr int64_t count = class_size * class_count;
    const std::string original_path = "a/b";
    const std::string moved_path = "other/path";
    const std::string root_path;
    const auto param = fmt::format(R"({{
        "dtype":"float32", "metric_type":"l2", "dim":{},
        "index_param":{{"base_quantization_type":"fp32", "max_degree":16,
        "ef_construction":64, "build_thread_count":1, "root_graph_type":"{}",
        "index_min_size":8, "persist_source_id":true, "store_paths":true,
        "support_duplicate":true}} }})",
                                   dim,
                                   root);
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, original_path);
    std::vector<std::string> sources(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = 1000 + i;
        sources[i] = "duplicate-source-" + std::to_string(i);
        const auto group = change == "all-identical" ? 0 : i / class_size;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>(group * (d + 1));
        }
    }
    auto dataset = [&]() {
        return MakePyramidCacheDataset(ids.size(), dim, vectors, ids, paths, sources);
    };
    auto baseline = vsag::Factory::CreateIndex("pyramid", param).value();
    REQUIRE(baseline->Build(dataset()).has_value());
    std::stringstream cache;
    REQUIRE(baseline->ExportCache(cache).has_value());
    if (change == "remove-representative" || change == "remove-alias") {
        const uint64_t offset = change == "remove-representative" ? 0 : 1;
        ids.erase(ids.begin() + offset);
        paths.erase(paths.begin() + offset);
        sources.erase(sources.begin() + offset);
        vectors.erase(vectors.begin() + offset * dim, vectors.begin() + (offset + 1) * dim);
    } else if (change == "move-path") {
        paths.front() = moved_path;
    } else if (change == "no-edges") {
        ids.resize(class_size);
        paths.resize(class_size);
        sources.resize(class_size);
        vectors.resize(class_size * dim);
    } else if (change == "repeated-label") {
        ids[1] = ids[0];
    }
    // Reverse input IDs without changing SourceID/vector identity; the actual
    // representative is now not necessarily the minimum inner ID in its group.
    std::reverse(ids.begin(), ids.end());
    std::reverse(paths.begin(), paths.end());
    std::reverse(sources.begin(), sources.end());
    for (uint64_t i = 0; i < ids.size() / 2; ++i) {
        for (int64_t d = 0; d < dim; ++d) {
            std::swap(vectors[i * dim + d], vectors[(ids.size() - i - 1) * dim + d]);
        }
    }
    for (int round = 0; round < 2; ++round) {
        CAPTURE(round);
        auto warm = vsag::Factory::CreateIndex("pyramid", param).value();
        if (use_cache) {
            cache.seekg(0);
            REQUIRE(warm->ImportCache(cache).has_value());
        }
        auto built = warm->Build(dataset());
        REQUIRE(built.has_value());
        if (change == "repeated-label") {
            REQUIRE_FALSE(built.value().empty());
            return;
        }
        REQUIRE(built.value().empty());
        REQUIRE(warm->GetNumElements() == static_cast<int64_t>(ids.size()));
        if (use_cache && change == "remove-representative" && round == 0) {
            const auto stats = vsag::JsonType::Parse(warm->GetStats());
            // Only the affected ten-member class loses reuse; its nine survivors
            // are inserted normally. The other eleven classes keep their cache rows.
            REQUIRE(stats["build_cache_hit_nodes"].GetInt() == count - class_size);
            REQUIRE(stats["build_cache_missed_nodes"].GetInt() == class_size - 1);
            REQUIRE(stats["build_cache_restored_edges"].GetInt() > 0);
        }
        if (use_cache && change == "reorder") {
            auto stats = vsag::JsonType::Parse(warm->GetStats());
            REQUIRE(stats["build_cache_hit_nodes"].GetInt() == static_cast<int64_t>(ids.size()));
            REQUIRE(stats["build_cache_restored_edges"].GetInt() > 0);
        }
        auto binary = warm->Serialize();
        REQUIRE(binary.has_value());
        auto restored = vsag::Factory::CreateIndex("pyramid", param).value();
        REQUIRE(restored->Deserialize(binary.value()).has_value());
        if (!serialized) {
            restored = warm;
        }
        for (uint64_t i = 0; i < ids.size(); ++i) {
            std::vector<float> vector(vectors.begin() + i * dim, vectors.begin() + (i + 1) * dim);
            for (const auto& path : {paths[i], root_path}) {
                auto query = MakePyramidCacheQuery(dim, vector, path);
                auto result =
                    restored->KnnSearch(query, ids.size(), R"({"pyramid":{"ef_search":256}})");
                REQUIRE(result.has_value());
                std::vector<int64_t> expected;
                for (uint64_t j = 0; j < ids.size(); ++j) {
                    if (path.empty() || paths[j] == path) {
                        expected.push_back(ids[j]);
                    }
                }
                REQUIRE(result.value()->GetDim() == static_cast<int64_t>(expected.size()));
                std::vector<int64_t> actual;
                for (int64_t j = 0; j < result.value()->GetDim(); ++j) {
                    const auto label = result.value()->GetIds()[j];
                    actual.push_back(label);
                    auto found = std::find(ids.begin(), ids.end(), label);
                    REQUIRE(found != ids.end());
                    const uint64_t offset = std::distance(ids.begin(), found);
                    float distance = 0;
                    for (int64_t d = 0; d < dim; ++d) {
                        const auto delta = vector[d] - vectors[offset * dim + d];
                        distance += delta * delta;
                    }
                    REQUIRE(std::abs(result.value()->GetDistances()[j] - distance) < 0.01F);
                }
                std::sort(expected.begin(), expected.end());
                std::sort(actual.begin(), actual.end());
                REQUIRE(actual == expected);
            }
        }
        cache.str("");
        cache.clear();
        REQUIRE(restored->ExportCache(cache).has_value());
    }
}

namespace {

struct DuplicateCacheConstruction {
    int max_degree;
    int ef_construction;
};

constexpr DuplicateCacheConstruction compact_duplicate_cache{16, 32};
constexpr DuplicateCacheConstruction production_duplicate_cache{64, 500};

void
CheckLargePyramidDuplicateCache(const std::string& root,
                                const std::string& storage,
                                int cold_threads,
                                int warm_threads,
                                DuplicateCacheConstruction construction) {
    CAPTURE(root,
            storage,
            cold_threads,
            warm_threads,
            construction.max_degree,
            construction.ef_construction);
    constexpr int64_t copies = 2;
    constexpr int64_t first_label = 10000;
    constexpr int64_t added_alias = 900000;
    const std::string parent_path = "a";
    const std::string leaf_path = parent_path + "/b";
    const std::string root_path;
    constexpr int64_t groups = 1050;
    const int64_t count = groups * copies;
    constexpr int64_t dim = 2;
    const auto build_parameters = [&](int threads) {
        return fmt::format(R"({{
            "dtype":"float32", "metric_type":"l2", "dim":{},
            "index_param":{{"base_quantization_type":"fp32", "max_degree":{},
            "ef_construction":{}, "build_thread_count":{}, "root_graph_type":"{}",
            "graph_storage_type":"{}", "index_min_size":8,
            "persist_source_id":true, "store_paths":true, "support_duplicate":true}} }})",
                           dim,
                           construction.max_degree,
                           construction.ef_construction,
                           threads,
                           root,
                           storage);
    };
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, leaf_path);
    std::vector<std::string> sources(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = first_label + i;
        sources[i] = "large-duplicate-" + std::to_string(i);
        vectors[i * dim] = static_cast<float>(i / copies);
        vectors[i * dim + 1] = static_cast<float>((i / copies) % 17);
    }
    auto dataset = MakePyramidCacheDataset(count, dim, vectors, ids, paths, sources);
    auto cold = vsag::Factory::CreateIndex("pyramid", build_parameters(cold_threads)).value();
    REQUIRE(cold->Build(dataset).has_value());
    std::stringstream cache;
    REQUIRE(cold->ExportCache(cache).has_value());
    // Inspect the interchange representation, not private dense storage high-water IDs.
    // Every group has exactly one physical row and every edge targets another owner.
    {
        auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
        vsag::PyramidBuildCache exported(allocator.get());
        std::stringstream snapshot(cache.str());
        vsag::IOStreamReader reader(snapshot);
        exported.Deserialize(reader);
        for (const auto& path : {root_path, parent_path, leaf_path}) {
            CAPTURE(path);
            auto* graph = exported.GetGraphCache("", path);
            const auto* owners = exported.GetGroupOwners("", path);
            REQUIRE(graph != nullptr);
            REQUIRE(owners != nullptr);
            REQUIRE(owners->size() == static_cast<uint64_t>(count));
            uint64_t representatives = 0;
            for (uint64_t member = 0; member < owners->size(); ++member) {
                const auto owner = (*owners)[member];
                REQUIRE(owner < owners->size());
                REQUIRE((*owners)[owner] == owner);
                if (owner != member) {
                    continue;
                }
                ++representatives;
                const auto* row = graph->FindNeighborInnerIds(graph->source_ids_[member]);
                REQUIRE(row != nullptr);
                REQUIRE(row->size() <= static_cast<uint64_t>(construction.max_degree + 1));
                REQUIRE(row->front() == member);
                for (uint64_t edge = 1; edge < row->size(); ++edge) {
                    REQUIRE((*row)[edge] < owners->size());
                    REQUIRE((*owners)[(*row)[edge]] == (*row)[edge]);
                }
            }
            REQUIRE(representatives == static_cast<uint64_t>(groups));
        }
    }
    const auto warm_param = build_parameters(warm_threads);
    auto warm = vsag::Factory::CreateIndex("pyramid", warm_param).value();
    REQUIRE(warm->ImportCache(cache).has_value());
    REQUIRE(warm->Build(dataset).has_value());
    const auto stats = vsag::JsonType::Parse(warm->GetStats());
    const auto& root_stats = stats["root_graphs"]["default"];
    REQUIRE(stats["build_cache_hit_nodes"].GetInt() == count);
    REQUIRE(stats["build_cache_restored_edges"].GetInt() > 0);
    if (cold_threads == 1) {
        // Dense routed roots report the high-water ID, not occupied row count.
        REQUIRE(root_stats["bottom_graph_node_count"].GetInt() ==
                (root == "multi_layer" ? count - 1 : groups));
    }
    if (root == "multi_layer") {
        REQUIRE(root_stats["route_graph_count"].GetInt() > 0);
    } else {
        REQUIRE(root_stats["route_graph_count"].GetInt() == 0);
    }
    auto binary = warm->Serialize();
    REQUIRE(binary.has_value());
    auto restored = vsag::Factory::CreateIndex("pyramid", warm_param).value();
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    for (const auto& index : {cold, warm, restored}) {
        CAPTURE(index == cold ? "cold" : (index == warm ? "warm" : "restored"));
        for (const auto offset : {int64_t{0}, int64_t{1024}, count - 2}) {
            for (const auto& path : {leaf_path, root_path}) {
                CAPTURE(offset, path);
                std::vector<float> vector(vectors.begin() + offset * dim,
                                          vectors.begin() + (offset + 1) * dim);
                auto query = MakePyramidCacheQuery(dim, vector, path);
                auto result = index->KnnSearch(query, count, R"({"pyramid":{"ef_search":4096}})");
                REQUIRE(result.has_value());
                if (result.value()->GetDim() != count) {
                    std::vector<bool> found(count, false);
                    for (int64_t j = 0; j < result.value()->GetDim(); ++j) {
                        found[result.value()->GetIds()[j] - first_label] = true;
                    }
                    uint64_t partial_groups = 0;
                    std::string missing;
                    for (int64_t j = 0; j < count; ++j) {
                        if (!found[j]) {
                            missing += std::to_string(j) + ",";
                        }
                        if (j % copies == 0 && found[j] != found[j + 1]) {
                            ++partial_groups;
                        }
                    }
                    WARN("missing IDs=" << missing << " partial_groups=" << partial_groups);
                    auto range =
                        index->RangeSearch(query, 1e12F, R"({"pyramid":{"ef_search":4096}})");
                    REQUIRE(range.has_value());
                    WARN("Range count=" << range.value()->GetDim());
                }
                REQUIRE(result.value()->GetDim() == count);
                std::vector<int64_t> actual;
                for (int64_t j = 0; j < count; ++j) {
                    const auto label = result.value()->GetIds()[j];
                    REQUIRE(label >= first_label);
                    REQUIRE(label < first_label + count);
                    actual.push_back(label);
                    const auto id = label - first_label;
                    float distance = 0.0F;
                    for (int64_t d = 0; d < dim; ++d) {
                        const auto delta = vector[d] - vectors[id * dim + d];
                        distance += delta * delta;
                    }
                    REQUIRE(result.value()->GetDistances()[j] == distance);
                }
                std::sort(actual.begin(), actual.end());
                REQUIRE(actual == ids);
            }
        }
    }
    // Rehydrate transient admission from physical representatives after deserialize.
    // Also exercise the existing cold and cache-restored registries with incremental Add.
    std::vector<float> extra_vector(vectors.begin(), vectors.begin() + dim);
    std::vector<int64_t> extra_ids{added_alias};
    std::vector<std::string> extra_paths{leaf_path};
    std::vector<std::string> extra_sources{"incremental-alias"};
    auto extra =
        MakePyramidCacheDataset(1, dim, extra_vector, extra_ids, extra_paths, extra_sources);
    for (const auto& index : {cold, warm, restored}) {
        REQUIRE(index->Add(extra).has_value());
        auto query = MakePyramidCacheQuery(dim, extra_vector, leaf_path);
        auto result = index->KnnSearch(query, 3, R"({"pyramid":{"ef_search":256}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        std::vector<int64_t> actual(result.value()->GetIds(), result.value()->GetIds() + 3);
        std::sort(actual.begin(), actual.end());
        REQUIRE(actual == std::vector<int64_t>{first_label, first_label + 1, added_alias});
    }
}

}  // namespace

TEST_CASE("Pyramid duplicate cache restores more than 1024 representatives",
          "[ft][pyramid][cache][duplicate_cache_large][pr]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto storage = DAILY_GENERATE(std::string("flat"), std::string("compressed"));
    CheckLargePyramidDuplicateCache(
        root, storage, /*cold_threads=*/1, /*warm_threads=*/4, compact_duplicate_cache);
}

TEST_CASE("Pyramid parallel duplicate admission preserves connectivity and cache hits",
          "[ft][pyramid][cache][duplicate_connectivity][pr][concurrent]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto storage = DAILY_GENERATE(std::string("flat"), std::string("compressed"));
    const auto threads = DAILY_GENERATE(4, 32);
    CheckLargePyramidDuplicateCache(root, storage, threads, threads, compact_duplicate_cache);
}

TEST_CASE("Pyramid production construction duplicate connectivity diagnostic",
          "[ft][pyramid][cache][duplicate_connectivity_production][pr][concurrent]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto storage = DAILY_GENERATE(std::string("flat"), std::string("compressed"));
    CheckLargePyramidDuplicateCache(
        root, storage, /*cold_threads=*/32, /*warm_threads=*/32, production_duplicate_cache);
}
