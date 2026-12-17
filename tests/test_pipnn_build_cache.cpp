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
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#include "algorithm/build_cache.h"
#include "algorithm/pyramid/pyramid_build_cache.h"
#include "allocator/memory_record_allocator.h"
#include "impl/allocator/safe_allocator.h"
#include "json_wrapper.h"
#include "vsag/vsag.h"

TEST_CASE("PiPNN public cache round trip", "[ft][pipnn_cache]") {
    const std::string index_type = GENERATE("hgraph", "pyramid");
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const auto threads = GENERATE(1, 4);
    CAPTURE(index_type, metric, threads);
    constexpr uint64_t count = 384;
    constexpr uint64_t dim = 16;
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32", "metric_type":"l2", "dim":16,
        "index_param":{"graph_type":"pipnn", "max_degree":8,
            "ef_construction":32,"build_thread_count":1,
            "base_quantization_type":"fp32","persist_source_id":true}
    })");
    if (index_type == "pyramid") {
        config["index_param"]["index_min_size"].SetInt(24);
        config["index_param"]["root_graph_type"].SetString(threads == 1 ? "single_layer"
                                                                        : "multi_layer");
    }
    config["index_param"]["pipnn_max_leaf_size"].SetInt(128);
    config["index_param"]["pipnn_min_leaf_size"].SetInt(16);
    config["index_param"]["pipnn_leaf_neighbor_count"].SetInt(16);
    config["metric_type"].SetString(metric);
    config["index_param"]["build_thread_count"].SetInt(threads);
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution;
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> labels(count);
    std::vector<std::string> sources(count);
    std::vector<std::vector<std::string>> paths(count);
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = static_cast<int64_t>(i);
        sources[i] = "source-" + std::to_string(i);
        paths[i] = {i % 2 == 0 ? "a/leaf" : "b/leaf"};
        for (uint64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = distribution(generator);
        }
    }
    auto dataset = [&]() {
        auto result = vsag::Dataset::Make();
        result->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(sources.data())
            ->Owner(false);
        if (index_type == "pyramid") {
            result->Paths("", paths);
        }
        return result;
    };
    auto create = [&]() {
        auto created = vsag::Factory::CreateIndex(index_type, config.Dump());
        REQUIRE(created.has_value());
        return created.value();
    };
    auto original = create();
    REQUIRE(original->Build(dataset()).has_value());
    const auto retained_memory = original->GetMemoryUsageDetail().at("pipnn_build_cache");
    REQUIRE(retained_memory > count * sizeof(vsag::InnerIdType));
    REQUIRE(original->GetMemoryUsage() >= retained_memory);
    std::stringstream buffer;
    REQUIRE(original->ExportCache(buffer).has_value());
    const auto bytes = buffer.str();
    REQUIRE_FALSE(bytes.empty());
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    std::stringstream inspect(bytes);
    vsag::IOStreamReader reader(inspect);
    if (index_type == "hgraph") {
        vsag::BuildCache cache(allocator.get());
        cache.Deserialize(reader);
        REQUIRE(cache.pipnn != nullptr);
        REQUIRE(cache.pipnn->SourceIdCount() == count);
        REQUIRE(cache.source_ids_.empty());
        REQUIRE(cache.neighbors_.empty());
    } else {
        vsag::PyramidBuildCache cache(allocator.get());
        cache.Deserialize(reader);
        const auto* root = cache.GetGraphCache("", "");
        REQUIRE(root != nullptr);
        REQUIRE(root->pipnn != nullptr);
        REQUIRE(root->source_ids_.empty());
        REQUIRE(root->neighbors_.empty());
        const auto* leaf = cache.GetGraphCache("", "a/leaf");
        REQUIRE(leaf != nullptr);
        REQUIRE(leaf->pipnn != nullptr);
        REQUIRE(leaf->source_ids_.empty());
        REQUIRE(leaf->neighbors_.empty());
    }
    SECTION("unchanged data reuses all rows") {
        auto warmed = create();
        const auto empty_memory = warmed->GetMemoryUsage();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        const auto imported_memory = warmed->GetMemoryUsageDetail().at("pipnn_build_cache");
        REQUIRE(imported_memory > 0);
        REQUIRE(warmed->GetMemoryUsage() >= empty_memory + imported_memory);
        REQUIRE(warmed->Build(dataset()).has_value());
        const auto stats = vsag::JsonType::Parse(warmed->GetStats());
        INFO(warmed->GetStats());
        REQUIRE(stats["build_cache_hit_rate"].GetFloat() == 1.0F);
        REQUIRE(stats["pipnn_build"]["reused_graph_rows"].GetUint64() >= count);
        std::stringstream next;
        REQUIRE(warmed->ExportCache(next).has_value());
        auto next_index = create();
        REQUIRE(next_index->ImportCache(next).has_value());
        REQUIRE(next_index->Build(dataset()).has_value());
    }
    SECTION("reordered replaced and modified sources remain searchable") {
        std::reverse(labels.begin(), labels.end());
        std::reverse(sources.begin(), sources.end());
        std::reverse(paths.begin(), paths.end());
        for (uint64_t i = 0; i < count / 2; ++i) {
            std::swap_ranges(vectors.data() + i * dim,
                             vectors.data() + (i + 1) * dim,
                             vectors.data() + (count - 1 - i) * dim);
        }
        for (uint64_t i = 0; i < count / 20; ++i) {
            sources[i] = "new-" + std::to_string(i);
            labels[i] += count;
            vectors[i * dim] += 0.25F;
        }
        // Same source identity with different content must miss too.
        vectors[(count - 1) * dim] += 0.5F;
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        REQUIRE(warmed->Build(dataset()).has_value());
        const auto stats = vsag::JsonType::Parse(warmed->GetStats());
        REQUIRE(stats["build_cache_hit_rate"].GetFloat() > 0.0F);
        REQUIRE(stats["build_cache_hit_rate"].GetFloat() < 1.0F);
        for (uint64_t i : {uint64_t{0}, count - 1}) {
            auto query = vsag::Dataset::Make();
            query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data() + i * dim)->Owner(false);
            if (index_type == "pyramid") {
                query->Paths("", std::vector<std::vector<std::string>>{paths[i]});
            }
            const auto* search = index_type == "hgraph" ? R"({"hgraph":{"ef_search":384}})"
                                                        : R"({"pyramid":{"ef_search":384}})";
            auto result = warmed->KnnSearch(query, 10, search);
            REQUIRE(result.has_value());
            const auto* found = result.value()->GetIds();
            REQUIRE(result.value()->GetDim() > 0);
            if (metric != "ip") {
                REQUIRE(std::find(found, found + result.value()->GetDim(), labels[i]) !=
                        found + result.value()->GetDim());
            } else {
                REQUIRE(std::find(labels.begin(), labels.end(), found[0]) != labels.end());
            }
        }
    }
    SECTION("incompatible policies and missing identities fall back to cold build") {
        config["index_param"]["max_degree"].SetInt(24);
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        REQUIRE(warmed->Build(dataset()).has_value());
        REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                0.0F);
        auto anonymous = create();
        std::stringstream second(bytes);
        REQUIRE(anonymous->ImportCache(second).has_value());
        auto base = dataset();
        base->SourceID(nullptr);
        REQUIRE(anonymous->Build(base).has_value());
        REQUIRE(vsag::JsonType::Parse(anonymous->GetStats())["build_cache_hit_rate"].GetFloat() ==
                0.0F);
    }
    SECTION("SQ8 storage reuses the FP32 construction snapshot") {
        config["index_param"]["base_quantization_type"].SetString("sq8");
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        REQUIRE(warmed->Build(dataset()).has_value());
        REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                1.0F);
    }
    SECTION("low eligible overlap uses the ordinary cold kernel") {
        for (uint64_t i = count * 3 / 4; i < count; ++i) {
            sources[i] = "replacement-" + std::to_string(i);
        }
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        REQUIRE(warmed->Build(dataset()).has_value());
        REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                0.0F);
    }
    SECTION("alpha changes invalidate the policy") {
        config["index_param"]["alpha"].SetFloat(1.4F);
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        REQUIRE(warmed->Build(dataset()).has_value());
        REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                0.0F);
    }
    SECTION("Pyramid isolates named hierarchies and moved memberships") {
        if (index_type == "pyramid") {
            config["index_param"]["hierarchies"].SetJson(vsag::JsonType::Parse(R"([
                {"name":"single", "no_build_levels":[], "root_graph_type":"single_layer"},
                {"name":"multi", "no_build_levels":[], "root_graph_type":"multi_layer"}
            ])"));
            auto make_named = [&]() {
                auto input = dataset();
                input->Paths("single", paths)->Paths("multi", paths);
                return input;
            };
            auto first = create();
            REQUIRE(first->Build(make_named()).has_value());
            std::stringstream named;
            REQUIRE(first->ExportCache(named).has_value());
            auto warmed = create();
            REQUIRE(warmed->ImportCache(named).has_value());
            auto moved = make_named();
            moved->Paths("multi", std::vector<std::vector<std::string>>(count, {"fresh/leaf"}));
            REQUIRE(warmed->Build(moved).has_value());
            const auto stats = vsag::JsonType::Parse(warmed->GetStats());
            REQUIRE(stats["build_cache_hit_nodes"].GetUint64() == count);
            REQUIRE(stats["build_cache_hit_memberships"].GetUint64() > count);
            REQUIRE(stats["build_cache_missed_memberships"].GetUint64() > 0);
        }
    }
    SECTION("duplicate groups fall back without exporting an ordinary reservoir") {
        config["index_param"]["support_duplicate"].SetBool(true);
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        REQUIRE(warmed->Build(dataset()).has_value());
        REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                0.0F);
    }
    SECTION("adaptive pruning matches only an identical policy") {
        if (metric == "l2") {
            config["index_param"]["pipnn_adaptive_pruning"].SetBool(true);
            auto first = create();
            REQUIRE(first->Build(dataset()).has_value());
            std::stringstream adaptive;
            REQUIRE(first->ExportCache(adaptive).has_value());
            auto warmed = create();
            REQUIRE(warmed->ImportCache(adaptive).has_value());
            REQUIRE(warmed->Build(dataset()).has_value());
            REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                    1.0F);
        }
    }
    SECTION("replacing a snapshot updates the memory charge") {
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        const auto first_memory = warmed->GetMemoryUsage();
        std::stringstream repeated(bytes);
        REQUIRE(warmed->ImportCache(repeated).has_value());
        REQUIRE(warmed->GetMemoryUsage() == first_memory);
        std::stringstream legacy;
        vsag::IOStreamWriter writer(legacy);
        auto alloc = vsag::SafeAllocator::FactoryDefaultAllocator();
        if (index_type == "hgraph") {
            vsag::BuildCache empty(alloc.get());
            empty.Serialize(writer);
        } else {
            vsag::PyramidBuildCache empty(alloc.get());
            empty.Serialize(writer);
        }
        REQUIRE(warmed->ImportCache(legacy).has_value());
        REQUIRE(warmed->GetMemoryUsageDetail().at("pipnn_build_cache") == 0);
        REQUIRE(warmed->GetMemoryUsage() < first_memory);
    }
    SECTION("truncated import preserves an already imported cache") {
        auto warmed = create();
        std::stringstream input(bytes);
        REQUIRE(warmed->ImportCache(input).has_value());
        const auto memory = warmed->GetMemoryUsage();
        std::stringstream corrupt(bytes.substr(0, bytes.size() - 1));
        REQUIRE_FALSE(warmed->ImportCache(corrupt).has_value());
        REQUIRE(warmed->GetMemoryUsage() == memory);
        REQUIRE(warmed->Build(dataset()).has_value());
        REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                1.0F);
    }
    SECTION("legacy NSW-only cache falls back cleanly in PiPNN") {
        auto nsw_config = config;
        nsw_config["index_param"]["graph_type"].SetString("nsw");
        auto nsw_index = vsag::Factory::CreateIndex(index_type, nsw_config.Dump());
        REQUIRE(nsw_index.has_value());
        REQUIRE(nsw_index.value()->Build(dataset()).has_value());
        std::stringstream legacy_stream;
        REQUIRE(nsw_index.value()->ExportCache(legacy_stream).has_value());

        auto warmed = create();
        REQUIRE(warmed->ImportCache(legacy_stream).has_value());
        REQUIRE(warmed->GetMemoryUsageDetail().at("pipnn_build_cache") == 0);
        REQUIRE(warmed->Build(dataset()).has_value());
        const auto stats = vsag::JsonType::Parse(warmed->GetStats());
        REQUIRE(stats["build_cache_hit_rate"].GetFloat() == 0.0F);
        REQUIRE(stats["build_cache_hit_nodes"].GetUint64() == 0);
        REQUIRE(stats["build_cache_missed_nodes"].GetUint64() == count);
    }
}

TEST_CASE("PiPNN cache version and structural validation", "[ft][pipnn_cache]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::BuildCache original(allocator.get());
    original.source_ids_.emplace_back("a");
    original.pipnn = std::make_shared<vsag::PiPNNBuildCache>(allocator.get());
    original.pipnn->policy = "policy";
    original.pipnn->SetSourceIds({"a", "b", "c"});
    original.pipnn->fingerprints = {123, 456, 789};
    original.pipnn->offsets = {0, 1, 2, 2};
    original.pipnn->targets = {1, 0};
    original.pipnn->distances = {42, 42};
    original.pipnn->hashes = {0, 0};
    original.pipnn->inner_ids = {0, 1, 2};
    original.pipnn->graph_offsets = {0, 1, 2, 2};
    original.pipnn->graph_targets = {1, 0};
    original.pipnn->graph_distances = {42, 42};
    original.pipnn->has_route = true;
    original.pipnn->route.fanout = 1;
    original.pipnn->route.leaf = 0;
    original.pipnn->leaf_offsets = {0, 3};
    original.pipnn->leaf_members = {0, 1, 2};
    original.pipnn->leaf_reuse_age = {1};
    original.pipnn->has_cng_final = true;
    original.pipnn->cng_final_offsets = {0, 1, 2, 2};
    original.pipnn->cng_final_targets = {1, 0};
    std::stringstream encoded;
    vsag::IOStreamWriter writer(encoded);
    original.Serialize(writer);
    vsag::BuildCache restored(allocator.get());
    vsag::IOStreamReader reader(encoded);
    restored.Deserialize(reader);
    REQUIRE(restored.pipnn->targets == original.pipnn->targets);
    REQUIRE(restored.pipnn->targets.get_allocator().allocator_ == allocator.get());
    REQUIRE(restored.pipnn->distances.get_allocator().allocator_ == allocator.get());
    REQUIRE(restored.pipnn->source_id_bytes.get_allocator().allocator_ == allocator.get());
    REQUIRE(restored.pipnn->source_id_offsets.get_allocator().allocator_ == allocator.get());
    REQUIRE(restored.pipnn->SourceIdCount() == 3);
    REQUIRE(restored.pipnn->SourceId(0) == "a");
    REQUIRE(restored.pipnn->SourceId(1) == "b");
    REQUIRE(restored.pipnn->SourceId(2) == "c");
    REQUIRE(restored.pipnn->fingerprints == original.pipnn->fingerprints);
    REQUIRE(restored.pipnn->has_route);
    REQUIRE(restored.pipnn->leaf_members == original.pipnn->leaf_members);
    REQUIRE(restored.pipnn->leaf_reuse_age == original.pipnn->leaf_reuse_age);
    REQUIRE(restored.pipnn->has_cng_final);
    REQUIRE(restored.pipnn->cng_final_targets == original.pipnn->cng_final_targets);
    SECTION("unknown version is rejected without changing state") {
        auto bytes = encoded.str();
        const uint64_t version = 99;
        std::memcpy(bytes.data() + sizeof(uint64_t), &version, sizeof(version));
        std::stringstream input(bytes);
        vsag::IOStreamReader bad(input);
        REQUIRE_THROWS(restored.Deserialize(bad));
        REQUIRE(restored.pipnn->policy == "policy");
    }
    SECTION("nonmonotonic offsets are rejected") {
        original.pipnn->offsets = {0, 3, 2, 2};
        std::stringstream input;
        vsag::IOStreamWriter output(input);
        REQUIRE_THROWS(original.Serialize(output));
    }
    SECTION("out of range target is rejected") {
        original.pipnn->targets[0] = 3;
        std::stringstream input;
        vsag::IOStreamWriter output(input);
        original.Serialize(output);
        vsag::IOStreamReader bad(input);
        REQUIRE_THROWS(restored.Deserialize(bad));
    }
    SECTION("in-range graph targets must match their candidate row") {
        const auto invalid = GENERATE(0, 1, 2, 3, 4);
        if (invalid == 0) {
            original.pipnn->graph_targets[0] = 2;  // In range, absent from this reservoir.
        } else if (invalid == 1) {
            original.pipnn->graph_targets[0] = 0;
        } else if (invalid == 2) {
            original.pipnn->graph_distances[0] = 43;
        } else if (invalid == 3) {
            original.pipnn->targets[0] = 0;
        } else {
            original.pipnn->graph_offsets = {0, 2, 3, 3};
            original.pipnn->graph_targets = {1, 1, 0};
            original.pipnn->graph_distances = {42, 42, 42};
        }
        const auto previous = restored.pipnn;
        std::stringstream input;
        vsag::IOStreamWriter output(input);
        original.Serialize(output);
        vsag::IOStreamReader bad(input);
        REQUIRE_THROWS(restored.Deserialize(bad));
        REQUIRE(restored.pipnn == previous);
        REQUIRE(restored.pipnn->graph_targets[0] == 1);
    }
    SECTION("invalid route and CNG final metadata are rejected") {
        const auto bad_case = GENERATE(0, 1, 2);
        if (bad_case == 0) {
            original.pipnn->leaf_members[0] = 3;  // Out of range leaf member.
        } else if (bad_case == 1) {
            original.pipnn->route.leaf = 5;  // Out of range leaf index.
        } else {
            original.pipnn->cng_final_targets[0] = 0;  // Self-edge in CNG final.
        }
        std::stringstream input;
        vsag::IOStreamWriter output(input);
        original.Serialize(output);
        vsag::IOStreamReader bad(input);
        REQUIRE_THROWS(restored.Deserialize(bad));
    }
    SECTION("legacy payload retains its format") {
        original.pipnn.reset();
        std::stringstream input;
        vsag::IOStreamWriter output(input);
        original.Serialize(output);
        uint64_t count = 0;
        const auto bytes = input.str();
        std::memcpy(&count, bytes.data(), sizeof(count));
        REQUIRE(count == 1);
        vsag::IOStreamReader legacy(input);
        restored.Deserialize(legacy);
        REQUIRE(restored.pipnn == nullptr);
        REQUIRE(restored.source_ids_[0] == "a");
    }
}

namespace {

// Mirrors PiPNNBuildCache::GetMemoryUsage: only out-of-object (heap) string data is charged, so
// the result does not depend on whether the standard library implements a small string
// optimization.
uint64_t
HeapStringBytes(const std::string& value) {
    const auto data = reinterpret_cast<std::uintptr_t>(value.data());
    const auto object = reinterpret_cast<std::uintptr_t>(&value);
    return data >= object and data - object < sizeof(value) ? 0 : value.capacity() + 1;
}

}  // namespace

TEST_CASE("PiPNN snapshot buffers use the supplied allocator and charge capacity",
          "[ft][pipnn_cache]") {
    fixtures::MemoryRecordAllocator allocator;
    {
        vsag::PiPNNBuildCache snapshot(&allocator);
        snapshot.SetSourceIds({"a", "b"});
        snapshot.targets.reserve(4096);
        snapshot.distances.reserve(4096);
        snapshot.hashes.reserve(4096);
        snapshot.graph_targets.reserve(2048);
        snapshot.graph_distances.reserve(2048);
        snapshot.offsets.reserve(128);
        snapshot.graph_offsets.reserve(128);
        snapshot.fingerprints.reserve(128);
        snapshot.inner_ids.reserve(128);
        snapshot.leaf_offsets.reserve(32);
        snapshot.leaf_members.reserve(128);
        snapshot.leaf_reuse_age.reserve(32);
        snapshot.cng_final_offsets.reserve(128);
        snapshot.cng_final_targets.reserve(2048);
        snapshot.reuse_mask.reserve(128);
        const uint64_t snapshot_string_bytes = HeapStringBytes(snapshot.policy);
        REQUIRE(allocator.GetCurrentMemory() >= 4096 * 8 + 2048 * 6);
        REQUIRE(snapshot.GetMemoryUsage() ==
                sizeof(snapshot) + allocator.GetCurrentMemory() + snapshot_string_bytes);
        snapshot.AppendSourceId(std::string(256, 'x'));
        REQUIRE(snapshot.GetMemoryUsage() ==
                sizeof(snapshot) + allocator.GetCurrentMemory() + snapshot_string_bytes);
    }
    REQUIRE(allocator.GetCurrentMemory() == 0);
}

TEST_CASE("PiPNN rejects invalid public imports before publishing index state",
          "[ft][pipnn_cache]") {
    const std::string index_type = GENERATE("hgraph", "pyramid");
    const auto threads = GENERATE(1, 4);
    constexpr uint64_t count = 32;
    constexpr uint64_t dim = 8;
    auto config = vsag::JsonType::Parse(R"({"dtype":"float32","metric_type":"l2","dim":8,
        "index_param":{"graph_type":"pipnn","max_degree":8,
            "base_quantization_type":"fp32"}})");
    config["index_param"]["build_thread_count"].SetInt(threads);
    if (index_type == "pyramid") {
        config["index_param"]["root_graph_type"].SetString("single_layer");
        config["index_param"]["no_build_levels"].SetJson(vsag::JsonType::Parse("[1]"));
    }
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> labels(count);
    std::vector<std::string> sources(count);
    std::vector<std::string> paths(count, "shared");
    std::mt19937 random(42);
    std::normal_distribution<float> normal;
    for (auto& value : vectors) {
        value = normal(random);
    }
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = static_cast<int64_t>(i);
        sources[i] = "source-" + std::to_string(i);
    }
    auto dataset = [&]() {
        auto data = vsag::Dataset::Make()
                        ->NumElements(count)
                        ->Dim(dim)
                        ->Ids(labels.data())
                        ->Float32Vectors(vectors.data())
                        ->SourceID(sources.data())
                        ->Owner(false);
        if (index_type == "pyramid") {
            data->Paths(paths.data());
        }
        return data;
    };
    auto create = [&]() {
        auto result = vsag::Factory::CreateIndex(index_type, config.Dump());
        REQUIRE(result.has_value());
        return result.value();
    };
    auto original = create();
    REQUIRE(original->Build(dataset()).has_value());
    std::stringstream buffer;
    REQUIRE(original->ExportCache(buffer).has_value());
    const auto bytes = buffer.str();
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    SECTION("invalid adjacency import leaves the previous cache usable") {
        auto warmed = create();
        std::stringstream valid(bytes);
        REQUIRE(warmed->ImportCache(valid).has_value());
        const auto memory = warmed->GetMemoryUsage();
        std::stringstream input(bytes);
        vsag::IOStreamReader reader(input);
        std::stringstream corrupt;
        vsag::IOStreamWriter writer(corrupt);
        if (index_type == "hgraph") {
            vsag::BuildCache cache(allocator.get());
            cache.Deserialize(reader);
            REQUIRE(cache.pipnn->graph_offsets[1] > 0);
            cache.pipnn->graph_targets[0] = 0;
            cache.Serialize(writer);
        } else {
            vsag::PyramidBuildCache cache(allocator.get());
            cache.Deserialize(reader);
            auto* root = cache.GetGraphCache("", "");
            REQUIRE(root->pipnn->graph_offsets[1] > 0);
            root->pipnn->graph_targets[0] = 0;
            cache.Serialize(writer);
        }
        REQUIRE_FALSE(warmed->ImportCache(corrupt).has_value());
        REQUIRE(warmed->GetMemoryUsage() == memory);
        REQUIRE(warmed->Build(dataset()).has_value());
        REQUIRE(vsag::JsonType::Parse(warmed->GetStats())["build_cache_hit_rate"].GetFloat() ==
                1.0F);
    }
}

TEST_CASE("PiPNN public cache supports native FP16 and BF16 inputs", "[ft][pipnn_cache]") {
    const std::string index_type = GENERATE("hgraph", "pyramid");
    const std::string dtype = GENERATE("float16", "bfloat16");
    CAPTURE(index_type, dtype);
    constexpr uint64_t count = 128;
    constexpr uint64_t dim = 16;
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float16", "metric_type":"l2", "dim":16,
        "index_param":{"graph_type":"pipnn", "max_degree":8,
            "ef_construction":32, "build_thread_count":2,
            "base_quantization_type":"fp16"}
    })");
    config["dtype"].SetString(dtype);
    config["index_param"]["base_quantization_type"].SetString(dtype == "float16" ? "fp16" : "bf16");
    config["index_param"]["pipnn_max_leaf_size"].SetInt(64);
    config["index_param"]["pipnn_min_leaf_size"].SetInt(8);
    config["index_param"]["pipnn_leaf_neighbor_count"].SetInt(8);
    if (index_type == "pyramid") {
        config["index_param"]["root_graph_type"].SetString("single_layer");
        config["index_param"]["no_build_levels"].SetJson(vsag::JsonType::Parse("[1]"));
    }
    std::mt19937 generator(91);
    std::uniform_int_distribution<uint16_t> bits(0x3800, 0x4200);
    std::vector<uint16_t> raw_half(count * dim);
    std::vector<int64_t> labels(count);
    std::vector<std::string> sources(count);
    std::vector<std::vector<std::string>> paths(count, {"shared"});
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = static_cast<int64_t>(i);
        sources[i] = "half-" + std::to_string(i);
        for (uint64_t j = 0; j < dim; ++j) {
            raw_half[i * dim + j] = bits(generator);
        }
    }
    auto make_ds = [&]() {
        auto ds = vsag::Dataset::Make();
        ds->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data())
            ->Float16Vectors(raw_half.data())
            ->SourceID(sources.data())
            ->Owner(false);
        if (index_type == "pyramid") {
            ds->Paths("", paths);
        }
        return ds;
    };
    auto create = [&]() {
        auto created = vsag::Factory::CreateIndex(index_type, config.Dump());
        REQUIRE(created.has_value());
        return created.value();
    };
    auto first = create();
    REQUIRE(first->Build(make_ds()).has_value());
    std::stringstream wire;
    REQUIRE(first->ExportCache(wire).has_value());
    auto second = create();
    REQUIRE(second->ImportCache(wire).has_value());
    REQUIRE(second->Build(make_ds()).has_value());
    const auto stats = vsag::JsonType::Parse(second->GetStats());
    REQUIRE(stats["build_cache_hit_rate"].GetFloat() == 1.0F);
    REQUIRE(stats["pipnn_build"]["reused_graph_rows"].GetUint64() >= count);
}

TEST_CASE("PiPNN cache serialization rejects invalid or overflowing u16 offsets",
          "[ft][pipnn_cache]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto make_valid = [&]() {
        vsag::BuildCache cache(allocator.get());
        cache.pipnn = std::make_shared<vsag::PiPNNBuildCache>(allocator.get());
        cache.pipnn->policy = "policy";
        cache.pipnn->SetSourceIds({"a", "b"});
        cache.pipnn->fingerprints = {1, 2};
        cache.pipnn->offsets = {0, 1, 2};
        cache.pipnn->targets = {1, 0};
        cache.pipnn->distances = {10, 10};
        cache.pipnn->hashes = {1, 2};
        cache.pipnn->inner_ids = {0, 1};
        cache.pipnn->graph_offsets = {0, 1, 2};
        cache.pipnn->graph_targets = {1, 0};
        cache.pipnn->graph_distances = {10, 10};
        return cache;
    };

    SECTION("candidate offsets exceeding uint16_t or non-monotonic throw") {
        auto cache = make_valid();
        cache.pipnn->offsets = {0, 65536, 65536};
        std::stringstream out;
        vsag::IOStreamWriter writer(out);
        REQUIRE_THROWS(cache.Serialize(writer));

        cache.pipnn->offsets = {0, 5, 3};
        std::stringstream out2;
        vsag::IOStreamWriter writer2(out2);
        REQUIRE_THROWS(cache.Serialize(writer2));
    }
    SECTION("graph offsets exceeding uint16_t throw") {
        auto cache = make_valid();
        cache.pipnn->graph_offsets = {0, 70000, 70000};
        std::stringstream out;
        vsag::IOStreamWriter writer(out);
        REQUIRE_THROWS(cache.Serialize(writer));
    }
    SECTION("CNG final offsets exceeding uint16_t throw") {
        auto cache = make_valid();
        cache.pipnn->has_cng_final = true;
        cache.pipnn->cng_final_offsets = {0, 65536, 65536};
        std::stringstream out;
        vsag::IOStreamWriter writer(out);
        REQUIRE_THROWS(cache.Serialize(writer));
    }
}

TEST_CASE("PiPNN slim export degrades to zero hits on NSW and ignores post-build mutations",
          "[ft][pipnn_cache]") {
    constexpr uint64_t count = 128;
    constexpr uint64_t dim = 16;
    auto pipnn_config = vsag::JsonType::Parse(R"({
        "dtype":"float32", "metric_type":"l2", "dim":16,
        "index_param":{"graph_type":"pipnn", "max_degree":8,
            "ef_construction":32, "build_thread_count":2,
            "base_quantization_type":"fp32", "persist_source_id":true}
    })");
    pipnn_config["index_param"]["pipnn_max_leaf_size"].SetInt(64);
    pipnn_config["index_param"]["pipnn_min_leaf_size"].SetInt(8);
    pipnn_config["index_param"]["pipnn_leaf_neighbor_count"].SetInt(8);

    std::mt19937 rng(1024);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> vectors((count + 1) * dim);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> labels(count);
    std::vector<std::string> sources(count);
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = static_cast<int64_t>(i);
        sources[i] = "slim-" + std::to_string(i);
    }
    auto make_ds = [&]() {
        auto ds = vsag::Dataset::Make();
        ds->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(sources.data())
            ->Owner(false);
        return ds;
    };

    auto pipnn_idx = vsag::Factory::CreateIndex("hgraph", pipnn_config.Dump());
    REQUIRE(pipnn_idx.has_value());
    REQUIRE(pipnn_idx.value()->Build(make_ds()).has_value());

    std::stringstream slim_wire;
    REQUIRE(pipnn_idx.value()->ExportCache(slim_wire).has_value());
    const auto slim_bytes = slim_wire.str();

    // Importing a slim PiPNN cache into an NSW index falls back cleanly to a cold build.
    auto nsw_config = pipnn_config;
    nsw_config["index_param"]["graph_type"].SetString("nsw");
    auto nsw_idx = vsag::Factory::CreateIndex("hgraph", nsw_config.Dump());
    REQUIRE(nsw_idx.has_value());
    std::stringstream nsw_in(slim_bytes);
    REQUIRE(nsw_idx.value()->ImportCache(nsw_in).has_value());
    REQUIRE(nsw_idx.value()->Build(make_ds()).has_value());
    const auto nsw_stats = vsag::JsonType::Parse(nsw_idx.value()->GetStats());
    REQUIRE(nsw_stats["build_cache_hit_rate"].Contains("skipped_reason"));

    // Post-build Add/Remove mutations do not alter the exported PiPNN batch-build snapshot.
    int64_t extra_label = static_cast<int64_t>(count);
    std::string extra_source = "slim-extra";
    auto extra = vsag::Dataset::Make();
    extra->NumElements(1)
        ->Dim(dim)
        ->Ids(&extra_label)
        ->Float32Vectors(vectors.data() + count * dim)
        ->SourceID(&extra_source)
        ->Owner(false);
    REQUIRE(pipnn_idx.value()->Add(extra).has_value());
    REQUIRE(pipnn_idx.value()->Remove(labels[0]).has_value());

    std::stringstream after_mut;
    REQUIRE(pipnn_idx.value()->ExportCache(after_mut).has_value());
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::IOStreamReader reader(after_mut);
    vsag::BuildCache parsed(allocator.get());
    parsed.Deserialize(reader);
    REQUIRE(parsed.pipnn != nullptr);
    REQUIRE(parsed.pipnn->SourceIdCount() == count);
    REQUIRE(parsed.source_ids_.empty());
    REQUIRE(parsed.neighbors_.empty());
}
