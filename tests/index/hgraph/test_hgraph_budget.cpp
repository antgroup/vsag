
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
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "hgraph_scenario_helpers.h"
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

using namespace fixtures::hgraph_scenario;
using namespace fixtures::hgraph_test_matrix;

using namespace fixtures;

TEST_CASE("HGraph budget candidate counts preserve bounds and coverage", "[test_budget]") {
    REQUIRE(HGraphBudgetCounts(128, 1000) == std::vector<uint64_t>{128, 256, 400, 512, 600, 1000});
    REQUIRE(HGraphBudgetCounts(256, 600) == std::vector<uint64_t>{256, 400, 512, 600});
    REQUIRE(HGraphBudgetCounts(320, 1000) == std::vector<uint64_t>{320, 400, 512, 600, 1000});
    REQUIRE(HGraphBudgetCounts(512, 1800) == std::vector<uint64_t>{512, 600, 1000, 1800});
    REQUIRE(HGraphBudgetCounts(1000, 1000) == std::vector<uint64_t>{1000});
    REQUIRE(HGraphBudgetCounts(128, 200) == std::vector<uint64_t>{128, 200});
    REQUIRE(HGraphBudgetCounts(512, 256).empty());
    REQUIRE(HGraphBudgetCounts(0, 0) == std::vector<uint64_t>{0});
    const auto largest = std::numeric_limits<uint64_t>::max();
    REQUIRE(HGraphBudgetCounts(largest, largest) == std::vector<uint64_t>{largest});
}

TEST_CASE("Daily coverage bounds only expensive HGraph functional workloads",
          "[ft][hgraph][daily_plan][test_budget]") {
    const auto title = GENERATE("HGraph Duplicate Build",
                                "HGraph Export Model",
                                "HGraph Search Over Time",
                                "HGraph Estimate Memory And Get Memory Usage",
                                "HGraph Mark Remove",
                                "HGraph Reverse Edges",
                                "HGraph Multi-Query Knn Search",
                                "HGraph Build & ContinueAdd Test",
                                "HGraph Search Empty Index",
                                "HGraph Concurrent Add",
                                "HGraph Build Test");
    const bool enabled = GENERATE(false, true);
    const bool sample = GENERATE(false, true);
    CAPTURE(title, enabled, sample);
    auto resource = std::make_shared<HGraphTestResource>();
    resource->sample = sample;
    const std::string title_str(title);
    resource->identity.name = title_str == "HGraph Search Empty Index"
                                  ? title_str
                                  : std::string(sample ? "(PR) " : "(Daily) ") + title_str;
    resource->base_count = 600;
    resource->dims = {64, 1536};
    resource->metric_types = {"l2", "cosine"};
    const std::vector<std::pair<std::string, float>> expected_test_cases = {
        {"fp32", 0.99F}, {"rabitq,fp32,block_memory_io,4,1", 0.3F}};
    resource->test_cases = expected_test_cases;
    resource->query_count = 100;
    uint64_t expected_count = 600;
    if (enabled && sample) {
        if (title_str == "HGraph Mark Remove" || title_str == "HGraph Build & ContinueAdd Test" ||
            title_str == "HGraph Search Empty Index") {
            expected_count = 128;
        } else if (title_str == "HGraph Duplicate Build" || title_str == "HGraph Export Model" ||
                   title_str == "HGraph Search Over Time" || title_str == "HGraph Reverse Edges" ||
                   title_str == "HGraph Estimate Memory And Get Memory Usage" ||
                   title_str == "HGraph Multi-Query Knn Search") {
            expected_count = 256;
        }
    }
    BoundDailyCoverage(resource, enabled);
    REQUIRE(resource->base_count == expected_count);
    REQUIRE(resource->dims == std::vector<int>{64, 1536});
    REQUIRE(resource->metric_types == std::vector<std::string>{"l2", "cosine"});
    REQUIRE(resource->test_cases == expected_test_cases);
    REQUIRE(resource->query_count == 100);
}

TEST_CASE("HGraph NonstandardID graphs share samples but have independent budgets",
          "[ft][hgraph][daily_plan][test_budget]") {
    const bool coverage = GENERATE(false, true);
    budget::CaseIdentity identity;
    identity.source_file = __FILE__;
    identity.name = "HGraph Test NonstandardID";
    const auto smoke = HGraphTestIndex::GetResource(true, identity, false);
    identity.name = "HGraph NonstandardID large graph";
    const auto large = HGraphTestIndex::GetResource(true, identity, false);
    REQUIRE(smoke->test_cases == large->test_cases);
    REQUIRE(smoke->metric_types == large->metric_types);
    REQUIRE(smoke->dims == large->dims);

    const bool large_graph = GENERATE(false, true);
    CAPTURE(coverage, large_graph);
    auto resource = std::make_shared<HGraphTestResource>();
    resource->sample = true;
    resource->identity = large_graph ? large->identity : smoke->identity;
    resource->report_budget = false;
    resource->dims = {64};
    resource->metric_types = {"ip"};
    resource->test_cases = {{"sq8", 0.95F}, {"pq,fp32", 0.95F}};
    ApplyHGraphBudget(resource, coverage);
    REQUIRE(resource->base_count == (large_graph ? (coverage ? 1000 : 10000) : 600));
    REQUIRE_FALSE(resource->budget_plan->Runs().empty());
    for (const auto& run : resource->budget_plan->Runs()) {
        REQUIRE(run.workload.num == resource->base_count);
        REQUIRE(run.workload.train_num >= run.workload.min_train_num);
    }
}

TEST_CASE("Daily coverage caps respect PQ training floors and preserve non-PR scopes",
          "[ft][hgraph][daily_plan][test_budget]") {
    SECTION("PR and empty-index cases honor PQ floors under Coverage") {
        const auto title = GENERATE(
            "HGraph Build & ContinueAdd Test", "HGraph Mark Remove", "HGraph Search Empty Index");
        const auto quantizer = GENERATE("fp32", "pq,fp32", "rabitq,fp32,block_memory_io,4,1");
        const bool coverage = GENERATE(false, true);
        auto resource = std::make_shared<HGraphTestResource>();
        resource->sample = true;
        const std::string title_str(title);
        resource->identity.name =
            title_str == "HGraph Search Empty Index" ? title_str : "(PR) " + title_str;
        resource->identity.source_file = __FILE__;
        resource->report_budget = false;
        resource->base_count = 600;
        resource->dims = {64};
        resource->metric_types = {"l2"};
        resource->test_cases = {{quantizer, 0.95F}};
        ApplyHGraphBudget(resource, coverage);
        const bool is_pq = std::string(quantizer).rfind("pq", 0) == 0;
        uint64_t expected_count = 600;
        if (coverage) {
            if (title_str == "HGraph Search Empty Index") {
                expected_count = 128;
            } else if (title_str == "HGraph Build & ContinueAdd Test") {
                expected_count = is_pq ? 512 : 128;
            } else if (title_str == "HGraph Mark Remove") {
                expected_count = is_pq ? 256 : 128;
            }
        }
        REQUIRE(resource->base_count == expected_count);
        for (const auto& run : resource->budget_plan->Runs()) {
            REQUIRE(run.workload.num == expected_count);
            REQUIRE(run.workload.train_num >= run.workload.min_train_num);
        }
    }

    SECTION("Mixed PQ and RaBitQ pairs preserve PQ training floors") {
        const auto title = GENERATE("HGraph Build & ContinueAdd Test",
                                    "HGraph Mark Remove",
                                    "HGraph Multi-Query Knn Search");
        auto resource = std::make_shared<HGraphTestResource>();
        resource->sample = true;
        const std::string title_str(title);
        resource->identity.name = "(PR) " + title_str;
        resource->identity.source_file = __FILE__;
        resource->report_budget = false;
        resource->base_count = 600;
        resource->dims = {64};
        resource->metric_types = {"l2"};
        resource->test_cases = {{"pq,fp32", 0.95F}, {"rabitq,fp32,block_memory_io,4,1", 0.3F}};
        ApplyHGraphBudget(resource, true);
        const uint64_t expected_count = title_str == "HGraph Build & ContinueAdd Test" ? 512 : 256;
        REQUIRE(resource->base_count == expected_count);
        for (const auto& run : resource->budget_plan->Runs()) {
            REQUIRE(run.workload.num == expected_count);
            REQUIRE(run.workload.train_num >= run.workload.min_train_num);
        }
    }

    SECTION("Daily, PiPNN, and sibling ContinueAdd scopes stay uncapped under Coverage") {
        struct UncappedCase {
            std::string name;
            bool sample;
            std::string graph_type;
            uint64_t initial_count;
        };
        const std::vector<UncappedCase> cases = {
            {"(Daily) HGraph Build & ContinueAdd Test", false, "nsw", 1800},
            {"(Daily) HGraph Mark Remove", false, "nsw", 1800},
            {"(PR) HGraph Build & ContinueAdd Test PiPNN", true, "pipnn", 600},
            {"(PR) HGraph Build & ContinueAdd Test With Random Allocator", true, "nsw", 600},
        };
        for (const auto& item : cases) {
            CAPTURE(item.name);
            auto resource = std::make_shared<HGraphTestResource>();
            resource->sample = item.sample;
            resource->graph_type = item.graph_type;
            resource->identity.name = item.name;
            resource->identity.source_file = __FILE__;
            resource->report_budget = false;
            resource->base_count = item.initial_count;
            resource->dims = {64};
            resource->metric_types = {"l2"};
            resource->test_cases = {{"fp32", 0.99F}};
            ApplyHGraphBudget(resource, true);
            REQUIRE(resource->base_count == item.initial_count);
        }
    }
}

TEST_CASE("HGraph memory Coverage cap survives budget normalization",
          "[ft][hgraph][daily_plan][test_budget]") {
    const bool coverage = GENERATE(false, true);
    const auto prefix = GENERATE("(PR) ", "(Daily) ");
    const bool pipnn = GENERATE(false, true);
    const auto quantizer = GENERATE("sq8", "pq", "rabitq,fp32");
    CAPTURE(coverage, prefix, pipnn, quantizer);
    auto resource = std::make_shared<HGraphTestResource>();
    resource->sample = std::string(prefix) == "(PR) ";
    resource->graph_type = pipnn ? "pipnn" : "nsw";
    resource->identity.name = std::string(prefix) + "HGraph Estimate Memory And Get Memory Usage" +
                              (pipnn ? " PiPNN" : "");
    resource->identity.source_file = __FILE__;
    resource->report_budget = false;
    resource->base_count = 3000;
    resource->dims = {64};
    resource->metric_types = {"ip"};
    resource->test_cases = {{quantizer, 0.95F}};
    ApplyHGraphBudget(resource, coverage);
    const bool bounded = coverage && resource->sample && !pipnn;
    REQUIRE(resource->base_count == (bounded ? 256 : 1000));
    REQUIRE(resource->dims == std::vector<int>{64});
    REQUIRE(resource->metric_types == std::vector<std::string>{"ip"});
    REQUIRE(resource->test_cases.size() == 1);
    REQUIRE(resource->test_cases.front().first == quantizer);
    REQUIRE(resource->query_count == 100);
    REQUIRE(resource->budget_plan->Runs().front().workload.build_runs == 2);
    REQUIRE(resource->budget_plan->Runs().front().workload.serialize_runs == 1);
    for (const auto& run : resource->budget_plan->Runs()) {
        REQUIRE(run.workload.num == resource->base_count);
        REQUIRE(run.workload.dim ==
                (HGraphTestIndex::IsRaBitQ(quantizer) ? RABITQ_MIN_RACALL_DIM : 64));
    }
}

TEST_CASE("HGraph PR and Nightly quantizer tiers preserve the sampled workload",
          "[ft][hgraph][test_budget][pr]") {
    using namespace fixtures;
    const std::string name = GENERATE("(PR) HGraph Reverse Edges",
                                      "(PR) HGraph Export Model",
                                      "(PR) HGraph Estimate Memory And Get Memory Usage");
    const budget::CaseIdentity identity{name, "", __FILE__, 0};
    const auto original = HGraphTestIndex::GetResource(true, identity, false);
    const auto representative = GetHGraphPrQuantizerTier(identity, false, false);
    const auto extension = GetHGraphPrQuantizerTier(identity, true, false);
    auto combined = representative->test_cases;
    combined.insert(combined.end(), extension->test_cases.begin(), extension->test_cases.end());
    REQUIRE(std::is_permutation(combined.begin(),
                                combined.end(),
                                original->test_cases.begin(),
                                original->test_cases.end()));
    REQUIRE(representative->test_cases.size() == 1);
    REQUIRE(extension->test_cases.size() == 1);
    if (HGraphTestIndex::IsRaBitQ(representative->test_cases.front().first)) {
        REQUIRE(HGraphTestIndex::IsRaBitQ(extension->test_cases.front().first));
    }
    for (const auto& tier : {representative, extension}) {
        REQUIRE(tier->metric_types == original->metric_types);
        REQUIRE(tier->dims == original->dims);
        REQUIRE(tier->base_count == original->base_count);
        REQUIRE(tier->query_count == original->query_count);
    }
}

TEST_CASE("HGraph Daily quantizer splitting preserves the complete tuple inventory",
          "[ft][hgraph][test_budget][daily_plan][pr]") {
    using namespace fixtures;
    SECTION("Groups already split during rotation planning") {
        auto whole = std::make_shared<HGraphTestResource>();
        const auto title = GENERATE("HGraph Build Test",
                                    "HGraph Reverse Edges",
                                    "HGraph ODescent Build",
                                    "HGraph Serialize File",
                                    "HGraph Multi-Query Range Search",
                                    "HGraph Concurrent Add Search Remove",
                                    "HGraph With Extra Info",
                                    "HGraph Compressed Graph Build");
        CAPTURE(title);
        whole->identity = {std::string("(Daily) ") + title, "", __FILE__, 0};
        whole->base_count = 1000;
        whole->query_count = 100;
        whole->metric_types = {"l2", "ip"};
        whole->dims = {32, 128};
        whole->test_cases = {{"fp32", 0.99F}, {"sq8,fp32", 0.95F}, {"pq,fp32", 0.9F}};
        const auto groups = HGraphDailyGroups(whole);
        REQUIRE(groups.size() == 12);
        uint64_t index = 0;
        for (const auto& metric : whole->metric_types) {
            for (const auto dim : whole->dims) {
                for (const auto& quantizer : whole->test_cases) {
                    auto selected = std::make_shared<HGraphTestResource>(*whole);
                    SelectHGraphDailyGroup(selected, groups.at(index++));
                    REQUIRE(selected->metric_types == std::vector<std::string>{metric});
                    REQUIRE(selected->dims == std::vector<int>{dim});
                    REQUIRE(selected->test_cases.size() == 1);
                    REQUIRE(selected->test_cases.front() == quantizer);
                    REQUIRE(selected->base_count == whole->base_count);
                    REQUIRE(selected->query_count == whole->query_count);
                }
            }
        }
        whole->identity.name = "(Daily) HGraph Tune";
        whole->tune_cases = {{"sq8,fp32", "sq8"}, {"sq4,fp32", "sq4"}};
        const auto tunes = HGraphDailyGroups(whole);
        REQUIRE(tunes.size() == 8);
        for (uint64_t i = 0; i < tunes.size(); ++i) {
            auto selected = std::make_shared<HGraphTestResource>(*whole);
            SelectHGraphDailyGroup(selected, tunes.at(i));
            REQUIRE(selected->tune_cases.size() == 1);
            REQUIRE(selected->tune_cases.front() == whole->tune_cases.at(i % 2));
        }
        whole->identity.name = "(Daily) HGraph Build Test";
        auto invalid = groups.front();
        invalid["quantizer_index"] = 99;
        REQUIRE_THROWS_AS(SelectHGraphDailyGroup(whole, invalid), std::invalid_argument);
    }
    SECTION("Execution parts of a preserved rotation group") {
        auto whole = std::make_shared<HGraphTestResource>();
        const auto title =
            GENERATE("HGraph Reader IO", "HGraph Duplicate", "HGraph Multi-Query Knn Search");
        CAPTURE(title);
        whole->identity = {std::string("(Daily) ") + title, "", __FILE__, 0};
        whole->base_count = 1000;
        whole->query_count = 100;
        whole->metric_types = {"l2", "ip"};
        whole->dims = {256, RABITQ_MIN_RACALL_DIM};
        whole->test_cases = {{"fp32", 0.99F},
                             {"sq8_uniform", 0.95F},
                             {"rabitq,fp32,block_memory_io,4,1", 0.3F},
                             {"sq8_uniform,fp32", 0.95F}};
        const auto parents = HGraphDailyGroups(whole);
        const auto inventory = HGraphDailyGroups(whole, true);
        REQUIRE(inventory.size() == parents.size());
        for (uint64_t i = 0; i < inventory.size(); ++i) {
            CAPTURE(i);
            auto parent = inventory.at(i);
            auto parts = parent.at("execution_parts");
            parent.erase("execution_parts");
            REQUIRE(parent == parents.at(i));

            std::vector<uint64_t> expected{0, 1, 2, 3};
            if (std::string(title) == "HGraph Reader IO" && i != 1) {
                expected = {0, 1, 3};
            } else if (std::string(title) == "HGraph Duplicate") {
                expected = {0, 2, 3};
            }
            REQUIRE(parts.size() == expected.size());
            for (uint64_t j = 0; j < parts.size(); ++j) {
                const auto index = expected.at(j);
                auto selected = std::make_shared<HGraphTestResource>(*whole);
                auto part = parts.at(j);
                REQUIRE(part.at("quantizer_index") == index);
                SelectHGraphDailyGroup(selected, part);
                REQUIRE(selected->test_cases.size() == 1);
                REQUIRE(selected->test_cases.front() == whole->test_cases.at(index));
                REQUIRE(selected->base_count == whole->base_count);
                REQUIRE(selected->query_count == whole->query_count);

                part.erase("quantizer_index");
                part["quantizers"] = parent.at("quantizers");
                REQUIRE(part == parent);
            }

            auto invalid = parts.front();
            invalid["quantizer_index"] = whole->test_cases.size();
            REQUIRE_THROWS_AS(SelectHGraphDailyGroup(whole, invalid), std::invalid_argument);
            auto unsplit = std::make_shared<HGraphTestResource>(*whole);
            SelectHGraphDailyGroup(unsplit, parent);
            REQUIRE(unsplit->test_cases == whole->test_cases);
        }
    }
}

TEST_CASE("HGraph Daily Raw Vector preserves each fixed quantizer as an execution part",
          "[ft][hgraph][test_budget][daily_plan][pr]") {
    using namespace fixtures;
    const auto whole = HGraphTestIndex::GetResource(
        false, {"(Daily) HGraph Support Get Raw Vector", "", __FILE__, 0}, false);
    const std::vector<std::pair<std::string, float>> quantizers = {
        {"fp32", 0.99F}, {"sq8", 0.99F}, {"sq4_uniform,fp32", 0.95F}};
    REQUIRE(whole->test_cases == quantizers);
    const auto parents = HGraphDailyGroups(whole);
    const auto inventory = HGraphDailyGroups(whole, true);
    REQUIRE(inventory.size() == parents.size());
    for (uint64_t i = 0; i < inventory.size(); ++i) {
        auto parent = inventory.at(i);
        const auto parts = parent.at("execution_parts");
        parent.erase("execution_parts");
        REQUIRE(parent == parents.at(i));
        REQUIRE(parts.size() == quantizers.size());
        for (uint64_t j = 0; j < parts.size(); ++j) {
            auto selected = std::make_shared<HGraphTestResource>(*whole);
            SelectHGraphDailyGroup(selected, parts.at(j));
            REQUIRE(selected->test_cases ==
                    std::vector<std::pair<std::string, float>>{quantizers.at(j)});
            REQUIRE(selected->base_count == whole->base_count);
            REQUIRE(selected->query_count == whole->query_count);
        }
    }
}

TEST_CASE("HGraph Daily disk IO splitting preserves the original backend sequence",
          "[ft][hgraph][test_budget][daily_plan][pr]") {
    using namespace fixtures;
    auto whole = std::make_shared<HGraphTestResource>();
    whole->identity = {"(Daily) HGraph Disk IO Type Index", "", __FILE__, 0};
    whole->base_count = 600;
    whole->metric_types = {"l2", "ip"};
    // Skipped RaBitQ entries make successive groups start at different backends.
    whole->dims = {64, RABITQ_MIN_RACALL_DIM, 128, RABITQ_MIN_RACALL_DIM + 1};
    using Record = std::tuple<std::string, int, std::string, std::string, std::string>;
    std::vector<Record> expected, unsplit, split;
    const std::vector<std::pair<std::string, std::string>> original_cases = {
        {"sq8_uniform,bf16", "sq8_uniform,bf16,buffer_io"},
        {"rabitq,fp16", "rabitq,fp16,async_io"},
        {"rabitq,fp16", "rabitq,fp16,mmap_io"},
    };
    const std::vector<std::string> original_backends = {"block_memory_io", "mmap_io", "async_io"};
    uint64_t cursor = 0;
    // Independent oracle: the pre-split nested loop, including its skip semantics.
    for (const auto& metric : whole->metric_types) {
        for (const auto dim : whole->dims) {
            for (const auto& [memory, disk] : original_cases) {
                if (memory.rfind("rabitq", 0) == 0 && dim < RABITQ_MIN_RACALL_DIM) {
                    continue;
                }
                expected.emplace_back(metric, dim, memory, disk, original_backends[cursor]);
                cursor = (cursor + 1) % original_backends.size();
            }
        }
    }
    ForEachHGraphDiskIOCase(whole, [&](const auto&... args) { unsplit.emplace_back(args...); });
    const auto groups = HGraphDailyGroups(whole);
    REQUIRE(groups.size() == expected.size());
    for (const auto& group : groups) {
        auto selected = std::make_shared<HGraphTestResource>(*whole);
        SelectHGraphDailyGroup(selected, group);
        const auto before = split.size();
        ForEachHGraphDiskIOCase(selected,
                                [&](const auto&... args) { split.emplace_back(args...); });
        REQUIRE(split.size() == before + 1);
    }
    REQUIRE(unsplit == expected);
    REQUIRE(split == expected);
    REQUIRE(std::any_of(split.begin(), split.end(), [](const auto& value) {
        return std::get<2>(value) == "sq8_uniform,bf16" && std::get<4>(value) == "mmap_io";
    }));
    auto invalid = groups.at(1);
    invalid["disk_graph_io_start"] = 999;
    REQUIRE_THROWS_AS(SelectHGraphDailyGroup(whole, invalid), std::invalid_argument);
    invalid.erase("disk_graph_io_start");
    REQUIRE_THROWS_AS(SelectHGraphDailyGroup(whole, invalid), std::invalid_argument);
    REQUIRE(whole->dims.size() == 4);
    REQUIRE(whole->metric_types.size() == 2);
}

TEST_CASE("HGraph budget normalizes each quantizer before whole-case accounting",
          "[ft][hgraph][test_budget][pr]") {
    using namespace fixtures;
    auto resource = std::make_shared<HGraphTestResource>();
    resource->identity = {"(PR) HGraph Build Test", "", __FILE__, 0};
    resource->dims = {64};
    resource->metric_types = {"l2"};
    resource->test_cases = {{"rabitq,fp32,block_memory_io,32,8", 0.3F}, {"fp32", 0.99F}};
    resource->base_count = 600;
    resource->report_budget = false;
    ApplyHGraphBudget(resource);
    const auto& runs = resource->budget_plan->Runs();
    REQUIRE(runs.size() == 4);
    REQUIRE(runs[0].workload.dim == RABITQ_MIN_RACALL_DIM);
    REQUIRE(runs[2].workload.dim == 64);
    budget::Cost total;
    for (const auto& run : runs) {
        REQUIRE(run.workload.num == resource->base_count);
        total += budget::EstimateCost(run.workload);
    }
    REQUIRE(total.Total() == resource->budget_plan->TotalCost().Total());
    REQUIRE(total.Total() <= resource->budget_plan->Cap());
    std::vector<int> executed_dims;
    ForEachHGraphCase(
        resource, resource->test_cases, {}, [&](const HGraphBuildInput& input, float) {
            executed_dims.push_back(input.build.dim);
        });
    REQUIRE(executed_dims == std::vector<int>{RABITQ_MIN_RACALL_DIM, 64});
}

TEST_CASE("HGraph Tune budget keeps representative PR transitions and full daily matrix",
          "[ft][hgraph][test_budget][pr]") {
    using namespace fixtures;
    const auto resource =
        HGraphTestIndex::GetResource(true, {"(PR) HGraph Tune", "", __FILE__, 0}, false);
    const auto smoke =
        HGraphTestIndex::GetPiPNNResource({"(PR) HGraph Tune PiPNN", "", __FILE__, 0}, false);
    const auto daily =
        HGraphTestIndex::GetResource(false, {"(Daily) HGraph Tune", "", __FILE__, 0}, false);
    const std::vector<std::pair<std::string, std::string>> expected = {
        {"fp32", "bf16"}, {"sq4,bf16", "sq4,fp16"}, {"sq4", "sq4,fp32"}, {"sq4,fp32", "sq4"}};
    REQUIRE(resource->tune_cases == expected);
    REQUIRE(resource->query_count == 20);
    REQUIRE(resource->base_count <= 400);
    REQUIRE(smoke->tune_cases.size() == 1);
    REQUIRE(smoke->query_count == 10);
    REQUIRE(smoke->base_count == 256);
    REQUIRE(daily->tune_cases.size() == 10);
    REQUIRE(daily->query_count == 100);
    for (const auto& planned : {resource, smoke, daily}) {
        REQUIRE(planned->budget_plan->TotalCost().Total() <= planned->budget_plan->Cap());
        const auto disabled =
            std::count_if(planned->budget_plan->Runs().begin(),
                          planned->budget_plan->Runs().end(),
                          [](const auto& run) {
                              return run.key.find("disable-future-tuning") != std::string::npos;
                          });
        REQUIRE(disabled == 1);
    }
}

TEST_CASE("HGraph planned Daily concurrency bounds preserve operations and release scope",
          "[ft][hgraph][test_budget][daily_plan][pr]") {
    using namespace fixtures;
    for (const auto* title : {"HGraph Concurrent Add", "HGraph Concurrent Add Search Remove"}) {
        auto resource = std::make_shared<HGraphTestResource>();
        resource->identity = {std::string("(Daily) ") + title, "", __FILE__, 0};
        resource->sample = false;
        resource->report_budget = false;
        resource->base_count = 3000;
        resource->query_count = 100;
        resource->dims = {32, 768, 1536};
        resource->metric_types = {"l2", "ip"};
        resource->test_cases = {{"fp32", 0.99F}, {"pq,fp32", 0.95F}};
        BoundDailyConcurrency(resource, false);
        REQUIRE(resource->base_count == 3000);
        REQUIRE(resource->dims == std::vector<int>{32, 768, 1536});
        BoundDailyConcurrency(resource, true);
        REQUIRE(resource->base_count == 512);
        REQUIRE(resource->dims == std::vector<int>{32, 256});
        REQUIRE(resource->query_count == 100);
        REQUIRE(resource->metric_types == std::vector<std::string>{"l2", "ip"});
        REQUIRE(resource->test_cases.size() == 2);
        ApplyHGraphBudget(resource);
        REQUIRE(resource->base_count >= 320);  // 80% initial PQ training still has >=256 rows.
        REQUIRE(resource->base_count <= 512);
        REQUIRE(HGraphDailyGroups(resource).size() == 8);
        resource->sample = true;
        resource->identity.name = std::string("(PR) ") + title;
        resource->base_count = 1000;
        resource->dims = {768};
        BoundDailyConcurrency(resource, true);
        REQUIRE(resource->base_count == 1000);
        REQUIRE(resource->dims == std::vector<int>{768});
    }
    auto other = std::make_shared<HGraphTestResource>();
    other->sample = false;
    other->identity = {"(Daily) HGraph With Extra Info", "", __FILE__, 0};
    other->base_count = 1000;
    other->dims = {1536};
    BoundDailyConcurrency(other, true);
    REQUIRE(other->base_count == 1000);
    REQUIRE(other->dims == std::vector<int>{1536});
}

TEST_CASE("HGraph budget respects partial PQ training and independent memory builds",
          "[ft][hgraph][test_budget][pr]") {
    using namespace fixtures;
    for (const auto* title : {"HGraph Concurrent Add", "HGraph Concurrent Add Search Remove"}) {
        auto resource = std::make_shared<HGraphTestResource>();
        resource->identity = {std::string("(PR) ") + title, "", __FILE__, 0};
        resource->dims = {64};
        resource->metric_types = {"l2"};
        resource->test_cases = {{"pq,fp32", 0.95F}};
        resource->base_count = 256;
        resource->report_budget = false;
        REQUIRE_THROWS_AS(ApplyHGraphBudget(resource), std::invalid_argument);
        resource->base_count = 320;
        ApplyHGraphBudget(resource);
        const auto& work = resource->budget_plan->Runs().front().workload;
        REQUIRE(work.num == 320);
        REQUIRE(work.train_num == 256);
        REQUIRE(work.min_train_num == 256);
    }
    auto resource = std::make_shared<HGraphTestResource>();
    resource->identity = {"(PR) HGraph Estimate Memory And Get Memory Usage", "", __FILE__, 0};
    resource->dims = {64};
    resource->metric_types = {"l2"};
    resource->test_cases = {{"pq,fp32", 0.95F}};
    resource->report_budget = false;
    ApplyHGraphBudget(resource);
    const auto& work = resource->budget_plan->Runs().front().workload;
    REQUIRE(work.build_runs == 2);
    REQUIRE(work.train_runs == 2);
    REQUIRE(work.train_iterations == 25);
    REQUIRE(work.serialize_runs == 1);
    for (const auto* title : {"HGraph Duplicate Build", "HGraph Reverse Edges"}) {
        for (const auto* quantizer : {"pq,fp32", "pqfs,fp32", "fp32"}) {
            auto planned = std::make_shared<HGraphTestResource>();
            planned->identity = {std::string("(PR) ") + title, "", __FILE__, 0};
            planned->dims = {64};
            planned->metric_types = {"l2"};
            planned->test_cases = {{quantizer, 0.95F}};
            planned->base_count = 600;
            planned->report_budget = false;
            ApplyHGraphBudget(planned);
            const bool duplicate = std::string(title) == "HGraph Duplicate Build";
            const bool needs_training = std::string(quantizer).rfind("pq", 0) == 0;
            const auto& training = planned->budget_plan->Runs().front().workload;
            REQUIRE(training.train_num == (duplicate ? 2 : 1) * planned->base_count);
            REQUIRE(training.build_runs == (duplicate ? 2 : 1));
            REQUIRE(training.train_runs == (needs_training ? 1 : 0));
            REQUIRE(training.repetitions == (duplicate ? 2 : 1));
            REQUIRE(planned->budget_plan->Runs()[1].workload.train_runs == 0);
            REQUIRE(planned->budget_plan->TotalCost().Total() <= planned->budget_plan->Cap());
        }
    }
}

TEST_CASE("HGraph budget counts serialization roundtrips for each title",
          "[ft][hgraph][test_budget][pr]") {
    using namespace fixtures;
    const std::vector<std::pair<std::string, uint64_t>> cases = {{"HGraph Serialize File", 4},
                                                                 {"HGraph Search Empty Index", 4},
                                                                 {"HGraph Reader IO", 1},
                                                                 {"HGraph Disk IO Type Index", 1},
                                                                 {"HGraph With Attr", 1}};
    for (const auto& [title, roundtrips] : cases) {
        std::vector<HGraphResourcePtr> resources;
        if (title == "HGraph Search Empty Index") {
            resources.push_back(
                HGraphTestIndex::GetResource(true, {title, "", __FILE__, 0}, false));
        } else {
            resources = {
                HGraphTestIndex::GetResource(true, {"(PR) " + title, "", __FILE__, 0}, false),
                HGraphTestIndex::GetResource(false, {"(Daily) " + title, "", __FILE__, 0}, false),
                HGraphTestIndex::GetPiPNNResource({"(PR) " + title + " PiPNN", "", __FILE__, 0},
                                                  false)};
        }
        for (const auto& resource : resources) {
            INFO(resource->identity.name);
            budget::Cost total;
            uint64_t serialization_points = 0;
            for (const auto& run : resource->budget_plan->Runs()) {
                const auto& work = run.workload;
                const bool base_checks = run.key.find("/base-checks") != std::string::npos;
                REQUIRE(work.serialize_runs == (base_checks ? 0 : roundtrips));
                serialization_points +=
                    work.dim * work.num * work.serialize_runs * work.repetitions;
                total += budget::EstimateCost(work);
            }
            REQUIRE(serialization_points > 0);
            REQUIRE(total.serialize == serialization_points);
            REQUIRE(total.Total() == resource->budget_plan->TotalCost().Total());
            REQUIRE(total.Total() <= resource->budget_plan->Cap());
        }
    }
}
