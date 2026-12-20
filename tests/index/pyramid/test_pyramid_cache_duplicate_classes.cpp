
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

namespace {

struct DuplicateClassFixture {
    static constexpr int64_t class_size = 10;
    static constexpr int64_t class_count = 10;
    static constexpr int64_t count = class_size * class_count;
    static constexpr int max_degree = 16;
    const std::string parent_path = "a";
    const std::string leaf_path = parent_path + "/b";

    static constexpr uint64_t
    MemberRow(uint64_t group, uint64_t member = 0) {
        return group * class_size + member;
    }

    static constexpr int64_t dim = 2;
    std::vector<int64_t> ids;
    std::vector<float> vectors;
    std::vector<std::string> paths;
    std::vector<std::string> sources;
    std::string params;

    explicit DuplicateClassFixture(const std::string& root) {
        params = fmt::format(R"({{
            "dtype":"float32", "metric_type":"l2", "dim":{},
            "index_param":{{"base_quantization_type":"fp32", "max_degree":{},
            "ef_construction":64, "build_thread_count":1, "root_graph_type":"{}",
            "index_min_size":8, "persist_source_id":true, "store_paths":true,
            "support_duplicate":true}} }})",
                             dim,
                             max_degree,
                             root);
        for (int64_t i = 0; i < count; ++i) {
            ids.push_back(1000 + i);
            sources.push_back("focused-class-" + std::to_string(i));
            paths.push_back(leaf_path);
            vectors.push_back(static_cast<float>(i / class_size));
            vectors.push_back(static_cast<float>((i / class_size) * 2));
        }
    }

    auto
    CachePaths() const {
        return std::array<std::string, 3>{"", parent_path, leaf_path};
    }

    void
    CopyVector(uint64_t target, uint64_t source) {
        for (int64_t d = 0; d < dim; ++d) {
            vectors[target * dim + d] = vectors[source * dim + d];
        }
    }

    auto
    Dataset() const {
        return MakePyramidCacheDataset(ids.size(), dim, vectors, ids, paths, sources);
    }

    void
    Check(const vsag::IndexPtr& index) const {
        // Full population, not top-k tie order: enforce every unique label and exact FP32 L2.
        for (const auto& path : {std::string{}, leaf_path}) {
            for (const auto offset : {MemberRow(0), MemberRow(1), MemberRow(2)}) {
                CAPTURE(path, offset);
                std::vector<float> vector(vectors.begin() + offset * dim,
                                          vectors.begin() + (offset + 1) * dim);
                auto query = MakePyramidCacheQuery(dim, vector, path);
                auto result =
                    index->KnnSearch(query, ids.size(), R"({"pyramid":{"ef_search":256}})");
                REQUIRE(result.has_value());
                REQUIRE(result.value()->GetDim() == static_cast<int64_t>(ids.size()));
                std::vector<int64_t> actual;
                for (int64_t j = 0; j < result.value()->GetDim(); ++j) {
                    const auto label = result.value()->GetIds()[j];
                    const auto found = std::find(ids.begin(), ids.end(), label);
                    REQUIRE(found != ids.end());
                    const auto row = static_cast<uint64_t>(found - ids.begin());
                    float distance = 0.0F;
                    for (int64_t d = 0; d < dim; ++d) {
                        const auto delta = vector[d] - vectors[row * dim + d];
                        distance += delta * delta;
                    }
                    REQUIRE(result.value()->GetDistances()[j] == distance);
                    actual.push_back(label);
                }
                std::sort(actual.begin(), actual.end());
                auto expected = ids;
                std::sort(expected.begin(), expected.end());
                REQUIRE(actual == expected);
            }
        }
    }
};

}  // namespace

TEST_CASE("Pyramid cache class demotion and membership threshold",
          "[ft][pyramid][cache][duplicate_class_validation][pr]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto change = DAILY_GENERATE(std::string("three-merged-classes"),
                                       std::string("split-matches-stable"),
                                       std::string("exactly-80-percent"),
                                       std::string("79-percent"));
    CAPTURE(root, change);
    DuplicateClassFixture fixture(root);
    // For threshold cases: classes 0/1/2 have sizes 10/11/9; all others have size 10.
    // This allows 80 and 79 surviving memberships with all 100 SourceIDs retained.
    if (change == "exactly-80-percent" || change == "79-percent") {
        fixture.CopyVector(fixture.MemberRow(2), fixture.MemberRow(1));
    }
    auto cold = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(cold->Build(fixture.Dataset()).has_value());
    std::stringstream cache;
    REQUIRE(cold->ExportCache(cache).has_value());
    const auto old_sources = fixture.sources;
    const auto old_ids = fixture.ids;
    int64_t expected_hits = 0;
    if (change == "three-merged-classes") {
        // A third collision must also demote: retaining it incorrectly reaches the 80% gate.
        for (uint64_t i = fixture.MemberRow(1); i < fixture.MemberRow(3); ++i) {
            fixture.CopyVector(i, fixture.MemberRow(0));
        }
    } else if (change == "split-matches-stable") {
        fixture.CopyVector(fixture.MemberRow(0, 1), fixture.MemberRow(1));
        expected_hits = fixture.count - fixture.class_size;
    } else {
        // Split entire classes by changing one alias, not their physical representative.
        fixture.vectors[fixture.MemberRow(0, 1) * fixture.dim] = 100.0F;
        const uint64_t second_alias =
            change == "exactly-80-percent" ? fixture.MemberRow(3, 1) : fixture.MemberRow(1, 1);
        fixture.vectors[second_alias * fixture.dim] = 101.0F;
        expected_hits = change == "exactly-80-percent" ? 80 : 0;
    }
    REQUIRE(fixture.sources == old_sources);
    REQUIRE(fixture.ids == old_ids);
    auto warm = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(warm->ImportCache(cache).has_value());
    REQUIRE(warm->Build(fixture.Dataset()).has_value());
    const auto stats = vsag::JsonType::Parse(warm->GetStats());
    REQUIRE(stats["build_cache_hit_nodes"].GetInt() == expected_hits);
    REQUIRE(stats["build_cache_missed_nodes"].GetInt() == fixture.count - expected_hits);
    if (expected_hits != 0) {
        REQUIRE(stats["build_cache_restored_edges"].GetInt() > 0);
    } else {
        REQUIRE(stats["build_cache_restored_edges"].GetInt() == 0);
    }
    fixture.Check(warm);
    auto serialized = warm->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    fixture.Check(restored);
}

TEST_CASE("Pyramid cached owner survives filtered empty row and equal misses",
          "[ft][pyramid][cache][duplicate_class_validation][pr]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    CAPTURE(root);
    DuplicateClassFixture fixture(root);
    auto cold = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(cold->Build(fixture.Dataset()).has_value());
    std::stringstream exported;
    REQUIRE(cold->ExportCache(exported).has_value());
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::PyramidBuildCache cache(allocator.get());
    vsag::IOStreamReader reader(exported);
    cache.Deserialize(reader);
    for (const auto& path : fixture.CachePaths()) {
        CAPTURE(path);
        auto* graph = cache.GetGraphCache("", path);
        const auto* owners = cache.GetGroupOwners("", path);
        REQUIRE(graph != nullptr);
        REQUIRE(owners != nullptr);
        auto owner_of = [&](const std::string& source) {
            const auto found =
                std::find(graph->source_ids_.begin(), graph->source_ids_.end(), source);
            REQUIRE(found != graph->source_ids_.end());
            return (*owners)[static_cast<uint64_t>(found - graph->source_ids_.begin())];
        };
        const auto invalid_owner = owner_of(fixture.sources[fixture.MemberRow(0)]);
        const auto stable_owner = owner_of(fixture.sources[fixture.MemberRow(1)]);
        REQUIRE(invalid_owner != stable_owner);
        // Valid wire row, but its sole edge will be filtered when class 0 is demoted.
        auto& row = graph->neighbors_.at(graph->source_ids_[stable_owner]);
        row.clear();
        row.push_back(stable_owner);
        row.push_back(invalid_owner);
    }
    std::stringstream modified;
    vsag::IOStreamWriter writer(modified);
    cache.Serialize(writer);
    fixture.CopyVector(
        fixture.MemberRow(0, 1),
        fixture.MemberRow(1));  // Demote class 0; its miss must join retained class 1.
    auto warm = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(warm->ImportCache(modified).has_value());
    REQUIRE(warm->Build(fixture.Dataset()).has_value());
    const auto stats = vsag::JsonType::Parse(warm->GetStats());
    REQUIRE(stats["build_cache_hit_nodes"].GetInt() == fixture.count - fixture.class_size);
    REQUIRE(stats["build_cache_missed_nodes"].GetInt() == fixture.class_size);
    fixture.Check(warm);
    auto binary = warm->Serialize();
    REQUIRE(binary.has_value());
    auto restored = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    fixture.Check(restored);
    constexpr int64_t added_label = 2000;
    const std::string added_source = "focused-added";
    const auto* stable_vector = fixture.vectors.data() + fixture.MemberRow(1) * fixture.dim;
    const std::vector<float> added(stable_vector, stable_vector + fixture.dim);
    auto one = MakePyramidCacheDataset(
        1, fixture.dim, added, {added_label}, {fixture.leaf_path}, {added_source});
    REQUIRE(warm->Add(one).has_value());
    REQUIRE(restored->Add(one).has_value());
    fixture.ids.push_back(added_label);
    fixture.sources.push_back(added_source);
    fixture.paths.push_back(fixture.leaf_path);
    fixture.vectors.insert(fixture.vectors.end(), added.begin(), added.end());
    fixture.Check(warm);
    fixture.Check(restored);
    auto after_add = restored->Serialize();
    REQUIRE(after_add.has_value());
    auto final_index = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(final_index->Deserialize(after_add.value()).has_value());
    fixture.Check(final_index);
}

TEST_CASE("Pyramid cached source component remains reachable from routed entries",
          "[ft][pyramid][cache][duplicate_class_validation][duplicate_return_connectivity][pr]") {
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto storage = DAILY_GENERATE(std::string("flat"), std::string("compressed"));
    CAPTURE(root, storage);
    DuplicateClassFixture fixture(root);
    auto params = vsag::JsonType::Parse(fixture.params);
    params["index_param"]["graph_storage_type"].SetString(storage);
    fixture.params = params.Dump();
    auto cold = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(cold->Build(fixture.Dataset()).has_value());
    std::stringstream exported;
    REQUIRE(cold->ExportCache(exported).has_value());
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::PyramidBuildCache cache(allocator.get());
    vsag::IOStreamReader reader(exported);
    cache.Deserialize(reader);
    for (const auto& path : fixture.CachePaths()) {
        CAPTURE(path);
        auto* graph = cache.GetGraphCache("", path);
        const auto* owners = cache.GetGroupOwners("", path);
        REQUIRE(graph != nullptr);
        REQUIRE(owners != nullptr);
        std::vector<vsag::InnerIdType> representatives;
        for (vsag::InnerIdType id = 0; id < owners->size(); ++id) {
            if ((*owners)[id] == id) {
                representatives.push_back(id);
            }
        }
        REQUIRE(representatives.size() == fixture.class_count);
        // The first cached owner can reach every other owner, but nothing can return
        // to it. This passes a forward-only repair and fails routed-entry reachability.
        for (uint64_t i = 0; i < representatives.size(); ++i) {
            const auto id = representatives[i];
            auto& row = graph->neighbors_.at(graph->source_ids_[id]);
            row.clear();
            row.push_back(id);
            row.push_back(
                representatives[i == 0 ? 1 : (i + 1 == representatives.size() ? 1 : i + 1)]);
        }
    }
    std::stringstream modified;
    vsag::IOStreamWriter writer(modified);
    cache.Serialize(writer);
    auto warm = vsag::Factory::CreateIndex("pyramid", fixture.params).value();
    REQUIRE(warm->ImportCache(modified).has_value());
    REQUIRE(warm->Build(fixture.Dataset()).has_value());
    REQUIRE(vsag::JsonType::Parse(warm->GetStats())["build_cache_hit_nodes"].GetInt() ==
            fixture.count);
    fixture.Check(warm);
    std::stringstream checked;
    REQUIRE(warm->ExportCache(checked).has_value());
    vsag::PyramidBuildCache restored(allocator.get());
    vsag::IOStreamReader checked_reader(checked);
    restored.Deserialize(checked_reader);
    for (const auto& path : fixture.CachePaths()) {
        CAPTURE(path);
        const auto* graph = restored.GetGraphCache("", path);
        const auto* owners = restored.GetGroupOwners("", path);
        REQUIRE(graph != nullptr);
        REQUIRE(owners != nullptr);
        for (vsag::InnerIdType start = 0; start < owners->size(); ++start) {
            if ((*owners)[start] != start) {
                continue;
            }
            std::vector<bool> seen(owners->size());
            std::vector<vsag::InnerIdType> queue{start};
            seen[start] = true;
            for (uint64_t offset = 0; offset < queue.size(); ++offset) {
                const auto id = queue[offset];
                const auto* row = graph->FindNeighborInnerIds(graph->source_ids_[id]);
                REQUIRE(row != nullptr);
                REQUIRE(row->size() <= fixture.max_degree + 1);
                for (uint64_t edge = 1; edge < row->size(); ++edge) {
                    const auto target = (*row)[edge];
                    REQUIRE(target < owners->size());
                    REQUIRE((*owners)[target] == target);
                    if (not seen[target]) {
                        seen[target] = true;
                        queue.push_back(target);
                    }
                }
            }
            REQUIRE(queue.size() == fixture.class_count);
        }
    }
}

namespace {

struct PyramidCacheRoundTrip {
    vsag::IndexPtr cold;
    vsag::IndexPtr warm;
    vsag::IndexPtr restored;
};

PyramidCacheRoundTrip
BuildWarmCacheAndRestore(const DuplicateClassFixture& fixture, const std::string& build_params) {
    auto cold = vsag::Factory::CreateIndex("pyramid", build_params).value();
    REQUIRE(cold->Build(fixture.Dataset()).has_value());
    std::stringstream cache;
    REQUIRE(cold->ExportCache(cache).has_value());
    auto warm = vsag::Factory::CreateIndex("pyramid", build_params).value();
    REQUIRE(warm->ImportCache(cache).has_value());
    REQUIRE(warm->Build(fixture.Dataset()).has_value());
    REQUIRE(vsag::JsonType::Parse(warm->GetStats())["build_cache_hit_nodes"].GetInt() > 0);
    auto binary = warm->Serialize();
    REQUIRE(binary.has_value());
    auto restored = vsag::Factory::CreateIndex("pyramid", build_params).value();
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    return {std::move(cold), std::move(warm), std::move(restored)};
}

}  // namespace

TEST_CASE("Pyramid warm cache preserves separate precise codes without raw vectors",
          "[ft][pyramid][cache][precise_codes][pr]") {
    DuplicateClassFixture fixture(
        DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer")));
    auto params = vsag::JsonType::Parse(fixture.params);
    params["index_param"]["base_quantization_type"].SetString("sq8");
    params["index_param"]["precise_quantization_type"].SetString("fp32");
    params["index_param"]["use_reorder"].SetBool(true);
    params["index_param"]["store_raw_vector"].SetBool(false);
    const auto round_trip = BuildWarmCacheAndRestore(fixture, params.Dump());
    for (const auto& index : {round_trip.warm, round_trip.restored}) {
        const auto memory = index->GetMemoryUsageDetail();
        REQUIRE(memory.count("precise_codes") == 1);
        REQUIRE(memory.count("raw_vector") == 0);
        // An off-grid query avoids SQ8 quantization accidentally matching exact FP32 results.
        const float query[2]{0.3F, 0.7F};
        for (uint64_t row = 0; row < fixture.ids.size(); ++row) {
            const auto distance = index->CalcDistanceById(query, fixture.ids[row], true);
            REQUIRE(distance.has_value());
            float expected = 0.0F;
            for (int64_t d = 0; d < fixture.dim; ++d) {
                const auto delta = query[d] - fixture.vectors[row * fixture.dim + d];
                expected += delta * delta;
            }
            REQUIRE(distance.value() == Catch::Approx(expected));
        }
    }
}

TEST_CASE("Pyramid warm cache preserves raw vectors and raw-backed exact distances",
          "[ft][pyramid][cache][raw_vector][duplicate_raw_cache][pr]") {
    const auto duplicate = DAILY_GENERATE(false, true);
    const auto root = DAILY_GENERATE(std::string("single_layer"), std::string("multi_layer"));
    DuplicateClassFixture fixture(root);
    auto params = vsag::JsonType::Parse(fixture.params);
    params["index_param"]["support_duplicate"].SetBool(duplicate);
    const auto split_rabitq = DAILY_GENERATE(false, true);
    CAPTURE(duplicate, root, split_rabitq);
    // Split RaBitQ uses one representation for both stages; SQ8/FP32 stores separate codes.
    const auto base_quantization = split_rabitq ? "rabitq" : "sq8";
    const auto precise_quantization = split_rabitq ? "rabitq" : "fp32";
    params["index_param"]["base_quantization_type"].SetString(base_quantization);
    params["index_param"]["precise_quantization_type"].SetString(precise_quantization);
    params["index_param"]["use_reorder"].SetBool(true);
    if (split_rabitq) {
        params["index_param"]["rabitq_bits_per_dim_base"].SetInt(3);
        params["index_param"]["rabitq_bits_per_dim_precise"].SetInt(5);
    }
    params["index_param"]["store_raw_vector"].SetBool(true);
    const auto round_trip = BuildWarmCacheAndRestore(fixture, params.Dump());
    const std::pair<const char*, vsag::IndexPtr> stages[] = {{"cold build", round_trip.cold},
                                                             {"cache warm build", round_trip.warm},
                                                             {"restored", round_trip.restored}};
    for (const auto& [stage, index] : stages) {
        CAPTURE(stage);
        const auto memory = index->GetMemoryUsageDetail();
        REQUIRE(memory.count("precise_codes") == (split_rabitq ? 0 : 1));
        REQUIRE(memory.count("raw_vector") == 1);
        // CalcDistanceById(..., true) prefers raw vectors over either reorder representation.
        auto raw = index->GetRawVectorByIds(fixture.ids.data(), fixture.ids.size(), nullptr);
        REQUIRE(raw.has_value());
        REQUIRE(std::equal(
            fixture.vectors.begin(), fixture.vectors.end(), raw.value()->GetFloat32Vectors()));
        for (uint64_t row = 0; row < fixture.ids.size(); ++row) {
            auto distance = index->CalcDistanceById(fixture.vectors.data(), fixture.ids[row], true);
            REQUIRE(distance.has_value());
            float expected = 0;
            for (int64_t d = 0; d < fixture.dim; ++d) {
                const auto delta = fixture.vectors[d] - fixture.vectors[row * fixture.dim + d];
                expected += delta * delta;
            }
            REQUIRE(distance.value() == expected);
        }
    }
}
