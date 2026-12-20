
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
#include "index/pyramid/pyramid_multi_hierarchy_fixture.h"
#include "index/pyramid/pyramid_scenario_helpers.h"
#include "index/pyramid/pyramid_test_fixture.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/vsag.h"

using pyramid_test::MakeDenseDataset;
using pyramid_test::MakeSingleQuery;
using pyramid_test::MultiHierarchyFixture;

TEST_CASE("Pyramid applies root graph type per hierarchy",
          "[ft][pyramid][root_graph][multi_hierarchy][pipnn]") {
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    constexpr int64_t dim = 16;
    constexpr int64_t count = 1000;
    constexpr int64_t topk = 10;
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "");
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
        vectors[i * dim] = static_cast<float>(i);
    }
    const std::string params = R"({
        "dtype":"float32","metric_type":"l2",
        "index_param":{
            "base_quantization_type":"fp32","use_reorder":false,
            "graph_type":"nsw","max_degree":32,"ef_construction":100,
            "build_thread_count":4,"index_min_size":1,"no_build_levels":[],
            "hierarchies":[
                {"name":"single","root_graph_type":"single_layer"},
                {"name":"multi","root_graph_type":"multi_layer"}
            ]
        }
    })";
    auto params_json = nlohmann::json::parse(params);
    params_json["dim"] = dim;
    params_json["index_param"]["graph_type"] = graph_type;
    auto index = vsag::Factory::CreateIndex("pyramid", params_json.dump());
    REQUIRE(index.has_value());
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths("single", paths.data())
                    ->Paths("multi", paths.data())
                    ->Owner(false);
    REQUIRE(index.value()->Build(base).has_value());

    const auto stats = nlohmann::json::parse(index.value()->GetStats());
    REQUIRE(stats["root_graphs"]["single"]["root_graph_type"] == "single_layer");
    REQUIRE(stats["root_graphs"]["single"]["route_graph_count"] == 0);
    REQUIRE(stats["root_graphs"]["multi"]["root_graph_type"] == "multi_layer");
    REQUIRE(stats["root_graphs"]["multi"]["bottom_graph_node_count"] == count);
    REQUIRE(stats["root_graphs"]["multi"]["route_graph_count"].get<uint64_t>() > 0);

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data() + 321 * dim)
                     ->Owner(false);
    auto result = index.value()->KnnSearch(
        query, topk, R"({"pyramid":{"ef_search":100,"hierarchies":["multi"]}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
}

TEST_CASE("Multi-Hierarchy: Graph Build and Search", "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());

    auto build_result = index.value()->Build(f.make_base());
    REQUIRE(build_result.has_value());

    // site hierarchy: "www/news" -> ids 100, 102
    auto site_news = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);
    REQUIRE(site_news.count(101) == 0);
    REQUIRE(site_news.count(103) == 0);

    // site hierarchy: "www/sports" -> ids 101, 103
    auto site_sports = f.search_ids(index.value(), "site", "www/sports");
    REQUIRE(site_sports.count(101) == 1);
    REQUIRE(site_sports.count(103) == 1);
    REQUIRE(site_sports.count(100) == 0);

    // cat hierarchy: "tech" -> ids 100, 101
    auto cat_tech = f.search_ids(index.value(), "cat", "tech");
    REQUIRE(cat_tech.count(100) == 1);
    REQUIRE(cat_tech.count(101) == 1);
    REQUIRE(cat_tech.count(102) == 0);

    // cat hierarchy: "science" -> ids 102, 103
    auto cat_science = f.search_ids(index.value(), "cat", "science");
    REQUIRE(cat_science.count(102) == 1);
    REQUIRE(cat_science.count(103) == 1);
    REQUIRE(cat_science.count(100) == 0);
}

TEST_CASE("Multi-Hierarchy: ODescent Build and Search", "[ft][pyramid][multi_hierarchy]") {
    MultiHierarchyFixture f;
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param("odescent"));
    REQUIRE(index.has_value());

    auto build_result = index.value()->Build(f.make_base());
    REQUIRE(build_result.has_value());

    auto site_news = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);

    auto cat_tech = f.search_ids(index.value(), "cat", "tech");
    REQUIRE(cat_tech.count(100) == 1);
    REQUIRE(cat_tech.count(101) == 1);
}

TEST_CASE("Multi-Hierarchy: Add after Build", "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());

    constexpr int64_t initial_rows = 2;
    auto base1 = f.make_base(0, initial_rows);
    REQUIRE(index.value()->Build(base1).has_value());

    auto base2 = f.make_base(initial_rows, MultiHierarchyFixture::NUM - initial_rows);
    REQUIRE(index.value()->Add(base2).has_value());

    // Verify all 4 vectors are searchable
    auto site_news = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);

    auto cat_science = f.search_ids(index.value(), "cat", "science");
    REQUIRE(cat_science.count(102) == 1);
    REQUIRE(cat_science.count(103) == 1);
}

TEST_CASE("Pyramid parallel ODescent build isolates hierarchy parameters",
          "[ft][pyramid][multi_hierarchy][odescent_parameter_isolation][concurrent][pr]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 96;
    constexpr auto site = "site";
    constexpr auto category = "category";
    auto params = vsag::JsonType::Parse(MultiHierarchyFixture::build_param("odescent"));
    params["dim"].SetInt(dim);
    auto external = params["index_param"];
    external["base_quantization_type"].SetString("rabitq");
    external["precise_quantization_type"].SetString("rabitq");
    external["rabitq_bits_per_dim_base"].SetInt(3);
    external["rabitq_bits_per_dim_precise"].SetInt(5);
    external["rabitq_bits_per_dim_query"].SetInt(32);
    external["use_reorder"].SetBool(true);
    external["fast_encode_rabitq"].SetBool(true);
    external["store_raw_vector"].SetBool(false);
    external["max_degree"].SetInt(16);
    external["index_min_size"].SetInt(8);
    external["build_thread_count"].SetInt(4);
    external["hierarchies"].SetJson(
        vsag::JsonType::Parse(nlohmann::json::array({site, category}).dump()));
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<std::string> sites(count, "tenant/leaf");
    std::vector<std::string> categories(count, "group");
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution;
    for (int64_t i = 0; i < count; ++i) {
        float norm = 0.0F;
        for (int64_t d = 0; d < dim; ++d) {
            const auto value = distribution(generator);
            vectors[i * dim + d] = value;
            norm += value * value;
        }
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] /= std::sqrt(norm);
        }
    }
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths(site, sites.data())
                    ->Paths(category, categories.data())
                    ->Owner(false);
    auto created = vsag::Factory::CreateIndex("pyramid", params.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data).has_value());
    REQUIRE(index->GetNumElements() == count);
    for (const auto* hierarchy : {site, category}) {
        for (int64_t id : {0, 37, 95}) {
            CAPTURE(hierarchy, id);
            auto query = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(dim)
                             ->Float32Vectors(vectors.data() + id * dim)
                             ->Owner(false);
            const auto search = fmt::format(
                R"({{"pyramid":{{"ef_search":96,"hierarchies":["{}"],"rabitq_one_bit_search":true}}}})",
                hierarchy);
            auto result = index->KnnSearch(query, 1, search);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == 1);
            CHECK(result.value()->GetIds()[0] == ids[id]);
            CHECK(std::isfinite(result.value()->GetDistances()[0]));
        }
    }
}

TEST_CASE("Multi-Hierarchy: Add after Build", "[ft][pyramid][multi_hierarchy]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());

    constexpr int64_t initial_rows = 2;
    auto base1 = f.make_base(0, initial_rows);
    REQUIRE(index.value()->Build(base1).has_value());

    auto base2 = f.make_base(initial_rows, MultiHierarchyFixture::NUM - initial_rows);
    REQUIRE(index.value()->Add(base2).has_value());

    // Verify all 4 vectors are searchable
    auto site_news = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);

    auto cat_science = f.search_ids(index.value(), "cat", "science");
    REQUIRE(cat_science.count(102) == 1);
    REQUIRE(cat_science.count(103) == 1);
}

TEST_CASE("Multi-Hierarchy: Serialize and Deserialize", "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto param_str = f.build_param(graph_type);
    auto index = vsag::Factory::CreateIndex("pyramid", param_str);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    // Serialize
    auto bs = index.value()->Serialize();
    REQUIRE(bs.has_value());

    // Deserialize into new index
    auto index2 = vsag::Factory::CreateIndex("pyramid", param_str);
    REQUIRE(index2.has_value());
    REQUIRE(index2.value()->Deserialize(bs.value()).has_value());

    // Search deserialized index
    auto site_news = f.search_ids(index2.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);
    REQUIRE(site_news.count(101) == 0);

    auto cat_tech = f.search_ids(index2.value(), "cat", "tech");
    REQUIRE(cat_tech.count(100) == 1);
    REQUIRE(cat_tech.count(101) == 1);
    REQUIRE(cat_tech.count(102) == 0);
}

TEST_CASE("Multi-Hierarchy: Different no_build_levels per hierarchy",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    // Both hierarchies should still return correct results
    auto site_news = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);

    // cat/tech/ai should find id 100
    auto cat_ai = f.search_ids(index.value(), "cat", "tech/ai");
    REQUIRE(cat_ai.count(100) == 1);
}

TEST_CASE("Multi-Hierarchy: Shared vector base distances",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    // id=100 has vector [1,0,0,0]. Query with same vector -> distance = 0.
    auto r_site = f.search(index.value(), "site", "www/news");
    REQUIRE(r_site.has_value());

    auto r_cat = f.search(index.value(), "cat", "tech");
    REQUIRE(r_cat.has_value());

    // Find distance for id=100 in both results — should be ~0 and identical
    float dist_site = -1, dist_cat = -1;
    for (int64_t i = 0; i < r_site.value()->GetDim(); ++i) {
        if (r_site.value()->GetIds()[i] == 100) {
            dist_site = r_site.value()->GetDistances()[i];
        }
    }
    for (int64_t i = 0; i < r_cat.value()->GetDim(); ++i) {
        if (r_cat.value()->GetIds()[i] == 100) {
            dist_cat = r_cat.value()->GetDistances()[i];
        }
    }
    REQUIRE(dist_site >= 0);
    REQUIRE(dist_cat >= 0);
    REQUIRE(std::abs(dist_site - dist_cat) < 1e-6f);
    REQUIRE(std::abs(dist_site) < 1e-6f);
}

TEST_CASE("Multi-Hierarchy: Partial paths - only some hierarchies provided",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());

    // Build with only "site" paths, no "cat" paths
    auto* rv = new float[4]{1.0f, 0.0f, 0.0f, 0.0f};
    auto* ri = new int64_t[1]{100};
    auto* rs = new std::string[1]{"www/news"};
    auto base = vsag::Dataset::Make();
    base->NumElements(1)->Dim(4)->Float32Vectors(rv)->Ids(ri)->Paths("site", rs)->Owner(true);

    auto result = index.value()->Build(base);
    REQUIRE(result.has_value());

    // Search in "site" hierarchy -> should find id=100
    auto site_result = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_result.count(100) == 1);

    // Search in "cat" hierarchy -> should NOT find id=100
    auto cat_result = f.search(index.value(), "cat", "tech");
    REQUIRE(cat_result.has_value());
    REQUIRE(cat_result.value()->GetDim() == 0);
}

TEST_CASE("Multi-Hierarchy: Partial paths - Add to subset of hierarchies",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    // Add one row to site without supplying a cat path.
    constexpr int64_t new_id = 200;
    const std::string site_path = "www/news";
    std::array<float, MultiHierarchyFixture::DIM> vector{0.5F, 0.5F, 0.0F, 0.0F};
    const int64_t ids[] = {new_id};
    const std::string paths[] = {site_path};
    auto add_ds = vsag::Dataset::Make()
                      ->NumElements(1)
                      ->Dim(MultiHierarchyFixture::DIM)
                      ->Float32Vectors(vector.data())
                      ->Ids(ids)
                      ->Paths("site", paths)
                      ->Owner(false);

    auto result = index.value()->Add(add_ds);
    REQUIRE(result.has_value());

    // id=200 should be findable in "site"
    auto site_result = f.search_ids(index.value(), "site", site_path);
    REQUIRE(site_result.count(new_id) == 1);

    // id=200 should NOT be findable in "cat"
    auto cat_tech = f.search_ids(index.value(), "cat", "tech");
    REQUIRE(cat_tech.count(new_id) == 0);
}

TEST_CASE("Multi-Hierarchy: Error - unknown hierarchy in search",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    auto result = f.search(index.value(), "unknown", "anything");
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Multi-Hierarchy: Duplicate label rejected on Add",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    const auto duplicate_id = f.ids.front();
    std::array<float, MultiHierarchyFixture::DIM> vector{0.9F, 0.1F, 0.0F, 0.0F};
    const int64_t ids[] = {duplicate_id};
    auto add_ds = vsag::Dataset::Make()
                      ->NumElements(1)
                      ->Dim(MultiHierarchyFixture::DIM)
                      ->Float32Vectors(vector.data())
                      ->Ids(ids)
                      ->Paths("site", f.site_paths.data())
                      ->Paths("cat", f.cat_paths.data())
                      ->Owner(false);

    auto result = index.value()->Add(add_ds);
    REQUIRE(result.has_value());
    const auto& failed = result.value();
    REQUIRE(std::find(failed.begin(), failed.end(), duplicate_id) != failed.end());
}

TEST_CASE("Multi-Hierarchy: Legacy single-hierarchy serialize compat",
          "[ft][pyramid][multi_hierarchy][serialization][pipnn]") {
    // Build with single-hierarchy (no "hierarchies" param) -> serialize -> deserialize -> search
    std::string single_param = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 4,
        "index_param": {
            "max_degree": 32, "alpha": 1.2, "graph_type": "nsw",
            "base_quantization_type": "fp32", "use_reorder": false,
            "index_min_size": 0, "support_duplicate": false,
            "no_build_levels": [0]
        }
    })";

    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto param_json = nlohmann::json::parse(single_param);
    param_json["index_param"]["graph_type"] = graph_type;
    single_param = param_json.dump();
    auto index1 = vsag::Factory::CreateIndex("pyramid", single_param);
    REQUIRE(index1.has_value());

    const std::array<float, 4> target_vector = {1.0F, 0.0F, 0.0F, 0.0F};
    const std::string target_path = "a/b";
    auto base =
        MakeDenseDataset({target_vector, {0.0F, 1.0F, 0.0F, 0.0F}}, {10, 20}, {target_path, "a/c"});
    REQUIRE(index1.value()->Build(base).has_value());

    auto bs = index1.value()->Serialize();
    REQUIRE(bs.has_value());

    auto index2 = vsag::Factory::CreateIndex("pyramid", single_param);
    REQUIRE(index2.has_value());
    REQUIRE(index2.value()->Deserialize(bs.value()).has_value());

    auto query = MakeSingleQuery(target_vector, target_path);
    std::string sp = R"({"pyramid": {"ef_search": 100}})";
    auto result = index2.value()->KnnSearch(query, 2, sp);
    REQUIRE(result.has_value());

    auto* result_ids = result.value()->GetIds();
    auto cnt = result.value()->GetDim();
    std::set<int64_t> found(result_ids, result_ids + cnt);
    REQUIRE(found.count(10) == 1);
}

TEST_CASE("Multi-Hierarchy: Serialize roundtrip preserves isolation",
          "[ft][pyramid][multi_hierarchy][serialization][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto param_str = f.build_param(graph_type);

    auto index1 = vsag::Factory::CreateIndex("pyramid", param_str);
    REQUIRE(index1.has_value());
    REQUIRE(index1.value()->Build(f.make_base()).has_value());

    auto bs = index1.value()->Serialize();
    REQUIRE(bs.has_value());

    auto index2 = vsag::Factory::CreateIndex("pyramid", param_str);
    REQUIRE(index2.has_value());
    REQUIRE(index2.value()->Deserialize(bs.value()).has_value());

    // Verify isolation: site/www/sports should NOT contain id=100
    auto site_sports = f.search_ids(index2.value(), "site", "www/sports");
    REQUIRE(site_sports.count(100) == 0);
    REQUIRE(site_sports.count(101) == 1);
    REQUIRE(site_sports.count(103) == 1);

    // Verify isolation: cat/science should NOT contain id=100 or id=101
    auto cat_science = f.search_ids(index2.value(), "cat", "science");
    REQUIRE(cat_science.count(100) == 0);
    REQUIRE(cat_science.count(101) == 0);
    REQUIRE(cat_science.count(102) == 1);
    REQUIRE(cat_science.count(103) == 1);
}

TEST_CASE("Multi-Hierarchy: Per-hierarchy build params take effect",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    // Create with different max_degree per hierarchy
    std::string param = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 4,
        "index_param": {
            "max_degree": 16, "alpha": 1.0,
            "graph_type": "nsw",
            "base_quantization_type": "fp32",
            "use_reorder": false,
            "index_min_size": 0, "support_duplicate": false,
            "hierarchies": [
                {"name": "site", "no_build_levels": [0], "max_degree": 64, "alpha": 1.5},
                {"name": "cat", "no_build_levels": [0]}
            ]
        }
    })";

    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto param_json = nlohmann::json::parse(param);
    param_json["index_param"]["graph_type"] = graph_type;
    param = param_json.dump();
    MultiHierarchyFixture f;
    auto index = vsag::Factory::CreateIndex("pyramid", param);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    // Both hierarchies should work correctly regardless of different params
    auto site_news = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);

    auto cat_tech = f.search_ids(index.value(), "cat", "tech");
    REQUIRE(cat_tech.count(100) == 1);
    REQUIRE(cat_tech.count(101) == 1);
}

TEST_CASE("Multi-Hierarchy: Search without hierarchies param in multi-mode errors",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    const std::array<float, MultiHierarchyFixture::DIM> vector{1.0F, 0.0F, 0.0F, 0.0F};
    const std::string legacy_path[] = {f.site_paths.front()};
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(MultiHierarchyFixture::DIM)
                     ->Float32Vectors(vector.data())
                     ->Paths(legacy_path)
                     ->Owner(false);

    const std::string params_without_hierarchies = R"({"pyramid": {"ef_search": 100}})";
    auto result =
        index.value()->KnnSearch(query, MultiHierarchyFixture::NUM, params_without_hierarchies);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Multi-Hierarchy: Multi-hierarchy union/intersection rejected",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    auto query = f.make_query("site", "www/news");

    std::string sp =
        R"({"pyramid": {"ef_search": 100, "hierarchies": ["site", "cat"], "hierarchy_op": "intersection"}})";
    auto result = index.value()->KnnSearch(query, MultiHierarchyFixture::NUM, sp);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("Multi-Hierarchy: RangeSearch works", "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    const std::string hierarchy = "site";
    auto query = f.make_query(hierarchy, "www/news");
    const auto sp = f.search_param(hierarchy);
    constexpr float radius = 2.0F;
    auto result = index.value()->RangeSearch(query, radius, sp);
    REQUIRE(result.has_value());
    auto* rids = result.value()->GetIds();
    auto cnt = result.value()->GetDim();
    std::set<int64_t> found(rids, rids + cnt);
    REQUIRE(found.count(100) == 1);
    REQUIRE(found.count(101) == 0);
    REQUIRE(found.count(103) == 0);
}

TEST_CASE("Multi-Hierarchy: Reorder with multi-hierarchy",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex("pyramid", f.build_param(graph_type, true));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    auto site_news = f.search_ids(index.value(), "site", "www/news");
    REQUIRE(site_news.count(100) == 1);
    REQUIRE(site_news.count(102) == 1);
    REQUIRE(site_news.count(101) == 0);

    auto cat_tech = f.search_ids(index.value(), "cat", "tech");
    REQUIRE(cat_tech.count(100) == 1);
    REQUIRE(cat_tech.count(101) == 1);
}

TEST_CASE("Multi-Hierarchy: Reorder statistics include precise IO",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    MultiHierarchyFixture f;
    fixtures::TempDir temp_dir("pyramid_reorder_stats");
    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index = vsag::Factory::CreateIndex(
        "pyramid", f.build_reorder_stats_param(temp_dir.GenerateRandomFile(false), graph_type));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(f.make_base()).has_value());

    const std::string hierarchy = "site";
    auto query = f.make_query(hierarchy, "www/news");
    const auto sp = f.search_param(hierarchy);
    constexpr float radius = 2.0F;
    auto knn_result = index.value()->KnnSearch(query, 2, sp);
    REQUIRE(knn_result.has_value());
    auto knn_stats = knn_result.value()->GetStatistics({"io_cnt", "reorder_distance_count"});
    REQUIRE(knn_stats.size() == 2);
    REQUIRE(std::stoul(knn_stats[0]) > 0);
    REQUIRE(std::stoul(knn_stats[1]) > 0);

    auto range_result = index.value()->RangeSearch(query, radius, sp);
    REQUIRE(range_result.has_value());
    auto range_stats = range_result.value()->GetStatistics({"io_cnt", "reorder_distance_count"});
    REQUIRE(range_stats.size() == 2);
    REQUIRE(std::stoul(range_stats[0]) > 0);
    REQUIRE(std::stoul(range_stats[1]) > 0);
}

TEST_CASE("Multi-Hierarchy: Single hierarchy in hierarchies config",
          "[ft][pyramid][multi_hierarchy][pipnn]") {
    constexpr int64_t dim = 4;
    constexpr int64_t rows = 2;
    constexpr int64_t target_id = 10;
    const std::string hierarchy = "only";
    std::string param = R"({
        "dtype": "float32", "metric_type": "l2", "dim": 4,
        "index_param": {
            "max_degree": 32, "alpha": 1.2, "graph_type": "nsw",
            "base_quantization_type": "fp32", "use_reorder": false,
            "index_min_size": 0, "support_duplicate": false,
            "hierarchies": [{"no_build_levels": [0]}]
        }
    })";

    const auto graph_type = DAILY_GENERATE(std::string("nsw"), std::string("pipnn"));
    auto param_json = nlohmann::json::parse(param);
    param_json["index_param"]["graph_type"] = graph_type;
    param_json["index_param"]["hierarchies"][0]["name"] = hierarchy;
    param = param_json.dump();
    auto index = vsag::Factory::CreateIndex("pyramid", param);
    REQUIRE(index.has_value());

    const std::array<float, rows * dim> vectors{1, 0, 0, 0, 0, 1, 0, 0};
    const int64_t ids[] = {target_id, 20};
    const std::string paths[] = {"a/b", "a/c"};
    auto ds = vsag::Dataset::Make();
    ds->NumElements(rows)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Ids(ids)
        ->Paths(hierarchy, paths)
        ->Owner(false);
    REQUIRE(index.value()->Build(ds).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Paths(hierarchy, paths)
        ->Owner(false);
    auto result =
        index.value()->KnnSearch(query, rows, MultiHierarchyFixture::search_param(hierarchy));
    REQUIRE(result.has_value());
    auto* rids = result.value()->GetIds();
    std::set<int64_t> found(rids, rids + result.value()->GetDim());
    REQUIRE(found.count(target_id) == 1);
}

TEST_CASE("Pyramid adaptive PiPNN isolates named hierarchy paths",
          "[ft][pyramid][pipnn][pyramid_pipnn_adaptive]") {
    MultiHierarchyFixture fixture;
    auto config = vsag::JsonType::Parse(fixture.build_param("pipnn"));
    config["index_param"]["pipnn_adaptive_pruning"].SetBool(true);
    auto created = vsag::Factory::CreateIndex("pyramid", config.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(fixture.make_base()).has_value());
    const auto news = fixture.search_ids(index, "site", "www/news");
    REQUIRE(news == std::set<int64_t>{100, 102});
    const auto tech = fixture.search_ids(index, "cat", "tech");
    REQUIRE(tech == std::set<int64_t>{100, 101});
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto loaded = vsag::Index::Load(stream, "{}");
    REQUIRE(loaded.has_value());
    REQUIRE(fixture.search_ids(loaded.value(), "site", "www/news") == news);
    REQUIRE(fixture.search_ids(loaded.value(), "cat", "tech") == tech);
}
