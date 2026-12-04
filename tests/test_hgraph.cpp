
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

namespace fixtures {

const std::vector<std::pair<std::string, float>> HGraphTestIndex::all_test_cases = {
    {"fp32", 0.99},
    {"bf16", 0.98},
    {"fp16", 0.98},
    {"sq8", 0.95},
    {"sq8_uniform", 0.95},
    {"rabitq,fp32,block_memory_io,4,1", 0.3},
    {"rabitq,fp32,block_memory_io,32,1", 0.3},
    {"rabitq,fp32,block_memory_io,32,2", 0.3},
    {"rabitq,fp32,block_memory_io,32,4", 0.3},
    {"rabitq,fp32,block_memory_io,32,8", 0.3},
    {"pq,fp32", 0.95},
    {"sq4_uniform,fp32", 0.95},
    {"sq8_uniform,fp32", 0.98},
    {"sq8_uniform,fp16", 0.98},
    {"sq8_uniform,bf16", 0.98},
};

namespace {

std::string
HGraphCaseTitle(const budget::CaseIdentity& identity) {
    auto title = identity.name;
    for (const std::string prefix : {"(PR) ", "(Daily) "}) {
        if (title.rfind(prefix, 0) == 0) {
            title.erase(0, prefix.size());
        }
    }
    const std::string suffix = " PiPNN";
    if (title.size() >= suffix.size() &&
        title.compare(title.size() - suffix.size(), suffix.size(), suffix) == 0) {
        title.erase(title.size() - suffix.size());
    }
    return title;
}

template <typename T>
std::vector<T>
SelectHGraphValues(const std::vector<T>& values, uint64_t count, uint64_t seed) {
    auto indices = budget::ShuffledIndices(values.size(), seed);
    indices.resize(std::min<uint64_t>(count, indices.size()));
    std::sort(indices.begin(), indices.end());
    std::vector<T> selected;
    for (const auto index : indices) {
        selected.push_back(values[index]);
    }
    return selected;
}

const std::vector<std::string> hgraph_graph_io_types = {"block_memory_io", "mmap_io", "async_io"};

std::vector<std::pair<std::string, std::string>>
HGraphDiskIOCases(int dim) {
    std::vector<std::pair<std::string, std::string>> cases = {
        {"sq8_uniform,bf16", "sq8_uniform,bf16,buffer_io"},
        {"rabitq,fp16", "rabitq,fp16,async_io"},
        {"rabitq,fp16", "rabitq,fp16,mmap_io"},
    };
    cases.erase(std::remove_if(cases.begin(),
                               cases.end(),
                               [&](const auto& value) {
                                   return HGraphTestIndex::IsRaBitQ(value.first) &&
                                          dim < fixtures::RABITQ_MIN_RACALL_DIM;
                               }),
                cases.end());
    return cases;
}

template <typename Callback>
void
ForEachHGraphDiskIOCase(const HGraphResourcePtr& resource, Callback callback) {
    auto select_idx = resource->disk_graph_io_start;
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            const auto cases = HGraphDiskIOCases(dim);
            for (uint64_t i = 0; i < cases.size(); ++i) {
                const auto& [memory_io, disk_io] = cases[i];
                if (resource->disk_case_index < 0 ||
                    i == static_cast<uint64_t>(resource->disk_case_index)) {
                    callback(metric, dim, memory_io, disk_io, hgraph_graph_io_types.at(select_idx));
                }
                // Advance even across unselected entries, retaining the original backend mapping.
                select_idx = (select_idx + 1) % hgraph_graph_io_types.size();
            }
        }
    }
}

bool
SupportsHGraphReaderQuantizer(const std::string& metric, int dim, const std::string& quantizer) {
    return !HGraphTestIndex::IsRaBitQ(quantizer) ||
           (metric == "l2" && dim >= fixtures::RABITQ_MIN_RACALL_DIM);
}

bool
SupportsHGraphDuplicateQuantizer(const std::string& quantizer) {
    // Bare uniform codes store norms that are unsuitable for duplicate detection.
    return quantizer != "sq8_uniform" && quantizer != "sq4_uniform";
}

nlohmann::json
HGraphDailyGroups(const HGraphResourcePtr& resource, bool include_execution_parts = false) {
    nlohmann::json groups = nlohmann::json::array();
    uint64_t disk_graph_io_start = 0;
    const auto title = HGraphCaseTitle(resource->identity);
    const bool disk_io = title == "HGraph Disk IO Type Index";
    const bool split_execution =
        include_execution_parts &&
        (title == "HGraph Reader IO" || title == "HGraph Duplicate" ||
         title == "HGraph Multi-Query Knn Search" || title == "HGraph Support Get Raw Vector");
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            nlohmann::json group = {{"metric", metric},
                                    {"dim", dim},
                                    {"quantizers", resource->test_cases},
                                    {"tune_pairs", resource->tune_cases},
                                    {"base_count", resource->base_count},
                                    {"query_count", resource->query_count}};
            if (disk_io) {
                // Carry the original whole-case cursor across dimensions AND metrics.
                // Unsupported RaBitQ entries never advance it in the original loop.
                group["disk_graph_io_start"] = disk_graph_io_start;
                disk_graph_io_start = (disk_graph_io_start + HGraphDiskIOCases(dim).size()) %
                                      hgraph_graph_io_types.size();
            }
            // These helpers consume test_cases directly. Fixed matrices retain their
            // special contracts; disk tuples use the original backend cursor above.
            const bool split_quantizers =
                title == "HGraph Build Test" || title == "HGraph Clone" ||
                title == "HGraph Build & ContinueAdd Test" ||
                title == "HGraph Build & ContinueAdd Test With Random Allocator" ||
                title == "HGraph Concurrent Add" || title == "HGraph Train & Add Test" ||
                title == "HGraph Export Model" || title == "HGraph Mark Remove" ||
                title == "HGraph Search Over Time" || title == "HGraph Merge" ||
                title == "HGraph Hops Limit" || title == "HGraph Duplicate Build" ||
                title == "HGraph Estimate Memory And Get Memory Usage" ||
                title == "HGraph Reverse Edges" || title == "HGraph ODescent Build" ||
                title == "HGraph Serialize File" || title == "HGraph Multi-Query Range Search" ||
                title == "HGraph Concurrent Add Search Remove" ||
                title == "HGraph With Extra Info" || title == "HGraph Compressed Graph Build";
            if (disk_io) {
                for (uint64_t i = 0; i < HGraphDiskIOCases(dim).size(); ++i) {
                    auto part = group;
                    part["disk_case_index"] = i;
                    groups.push_back(std::move(part));
                }
            } else if (title == "HGraph Tune") {
                for (uint64_t i = 0; i < resource->tune_cases.size(); ++i) {
                    auto part = group;
                    part["tune_index"] = i;
                    part["tune_pairs"] = nlohmann::json::array({resource->tune_cases[i]});
                    groups.push_back(std::move(part));
                }
            } else if (split_quantizers) {
                for (uint64_t i = 0; i < resource->test_cases.size(); ++i) {
                    auto part = group;
                    part["quantizer_index"] = i;
                    part["quantizers"] = nlohmann::json::array({resource->test_cases[i]});
                    groups.push_back(std::move(part));
                }
            } else {
                if (split_execution) {
                    auto parts = nlohmann::json::array();
                    for (uint64_t i = 0; i < resource->test_cases.size(); ++i) {
                        const auto& quantizer = resource->test_cases[i];
                        if ((title == "HGraph Reader IO" &&
                             !SupportsHGraphReaderQuantizer(metric, dim, quantizer.first)) ||
                            (title == "HGraph Duplicate" &&
                             !SupportsHGraphDuplicateQuantizer(quantizer.first))) {
                            continue;
                        }
                        auto part = group;
                        part["quantizer_index"] = i;
                        part["quantizers"] = nlohmann::json::array({quantizer});
                        parts.push_back(std::move(part));
                    }
                    group["execution_parts"] = std::move(parts);
                }
                groups.push_back(std::move(group));
            }
        }
    }
    return groups;
}

void
SelectHGraphDailyGroup(const HGraphResourcePtr& resource, const nlohmann::json& selected) {
    const auto groups = HGraphDailyGroups(resource, selected.contains("quantizer_index"));
    const auto matches = [&selected](const auto& group) {
        const auto parts = group.find("execution_parts");
        if (parts == group.end()) {
            return group == selected;
        }
        return std::find(parts->begin(), parts->end(), selected) != parts->end();
    };
    if (std::none_of(groups.begin(), groups.end(), matches)) {
        throw std::invalid_argument("Daily HGraph configuration not in full inventory");
    }
    if (HGraphCaseTitle(resource->identity) == "HGraph Disk IO Type Index") {
        resource->disk_graph_io_start = selected.at("disk_graph_io_start").get<uint64_t>();
        resource->disk_case_index = selected.at("disk_case_index").get<int64_t>();
    }
    if (selected.contains("quantizer_index")) {
        resource->test_cases = {
            resource->test_cases.at(selected.at("quantizer_index").get<uint64_t>())};
    }
    if (selected.contains("tune_index")) {
        resource->tune_cases = {resource->tune_cases.at(selected.at("tune_index").get<uint64_t>())};
    }
    resource->metric_types = {selected.at("metric").get<std::string>()};
    resource->dims = {selected.at("dim").get<int>()};
}

std::vector<std::pair<std::string, std::string>>
HGraphTuneCases(bool sample, bool pipnn) {
    if (sample && pipnn) {
        return {{"sq8", "fp32"}};
    }
    if (sample) {
        // One representative of basic, precise, add-precise and drop-precise tuning.
        return {
            {"fp32", "bf16"}, {"sq4,bf16", "sq4,fp16"}, {"sq4", "sq4,fp32"}, {"sq4,fp32", "sq4"}};
    }
    return {{"sq8", "sq8"},
            {"fp32", "bf16"},
            {"sq8", "fp32"},
            {"sq4,sq8", "sq4,sq8"},
            {"sq4,bf16", "sq4,fp16"},
            {"sq4,bf16", "sq4,fp32"},
            {"sq4", "sq4,fp16"},
            {"sq4", "sq4,fp32"},
            {"sq4,fp32", "sq4"},
            {"sq4,bf16", "sq4"}};
}

std::vector<uint64_t>
HGraphBudgetCounts(uint64_t minimum, uint64_t maximum) {
    std::vector<uint64_t> counts;
    // Collect legal sizes directly: GCC 13 + TSan diagnoses the erase/remove_if
    // form as stringop-overread under -O2 -Werror.
    for (const uint64_t count : {minimum,
                                 uint64_t{256},
                                 uint64_t{400},
                                 uint64_t{512},
                                 uint64_t{600},
                                 uint64_t{1000},
                                 uint64_t{1800},
                                 maximum}) {
        if (count >= minimum && count <= maximum) {
            counts.push_back(count);
        }
    }
    std::sort(counts.begin(), counts.end());
    counts.resize(std::unique(counts.begin(), counts.end()) - counts.begin());
    return counts;
}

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

uint64_t
HGraphMinBaseCount(const HGraphResourcePtr& resource) {
    const auto title = HGraphCaseTitle(resource->identity);
    const bool tune = title == "HGraph Tune";
    const bool dirty = title == "HGraph Search with Dirty Vector";
    const bool continue_add = title == "HGraph Build & ContinueAdd Test" ||
                              title == "HGraph Build & ContinueAdd Test With Random Allocator";
    const bool concurrent_partial_build =
        title == "HGraph Concurrent Add" || title == "HGraph Concurrent Add Search Remove";
    uint64_t minimum = dirty ? 1000 : 128;
    for (const auto& [quantizer, recall] : resource->test_cases) {
        if (!tune && quantizer.rfind("pq", 0) == 0) {
            const uint64_t training_minimum = continue_add || title == "HGraph Merge"
                                                  ? 512
                                                  : (concurrent_partial_build ? 320 : 256);
            minimum = std::max(minimum, training_minimum);
        }
    }
    return minimum;
}

// Coverage instruments hot distance/pruning paths with atomic counters. Keep these
// functional contracts at a small dataset size; ASan and TSan retain their workloads.
void
BoundDailyCoverage(const HGraphResourcePtr& resource, bool coverage) {
    const auto title = HGraphCaseTitle(resource->identity);
    if (!coverage || !resource->sample) {
        return;
    }
    uint64_t cap = 0;
    if (resource->identity.name == title && title == "HGraph Search Empty Index") {
        cap = 128;
    } else if (resource->identity.name == "(PR) " + title) {
        if (title == "HGraph Build & ContinueAdd Test" || title == "HGraph Mark Remove") {
            cap = 128;
        } else if (title == "HGraph Duplicate Build" || title == "HGraph Export Model" ||
                   title == "HGraph Search Over Time" || title == "HGraph Reverse Edges" ||
                   title == "HGraph Estimate Memory And Get Memory Usage") {
            cap = 256;
        }
    }
    if (cap == 0) {
        return;
    }
    // Preserve the legal training floor (e.g. PQ needs 256 rows, or 512 when ContinueAdd
    // builds half the dataset first). Do not change dimensions, metrics, quantizers,
    // query counts, construction threads, or any correctness assertion.
    const uint64_t target = std::max(cap, HGraphMinBaseCount(resource));
    resource->base_count = std::min(resource->base_count, target);
}

void
ApplyHGraphBudget(const HGraphResourcePtr& resource, bool daily_coverage = false) {
    const auto title = HGraphCaseTitle(resource->identity);
    const bool pipnn = resource->graph_type == "pipnn";
    const bool tune = title == "HGraph Tune";
    const bool dirty = title == "HGraph Search with Dirty Vector";
    const bool reader = title == "HGraph Reader IO";
    const bool disk = title == "HGraph Disk IO Type Index";
    const bool duplicate =
        title == "HGraph Duplicate" || title == "HGraph Duplicate Serialize Compressed";
    const bool continue_add = title == "HGraph Build & ContinueAdd Test" ||
                              title == "HGraph Build & ContinueAdd Test With Random Allocator";
    const bool concurrent_partial_build =
        title == "HGraph Concurrent Add" || title == "HGraph Concurrent Add Search Remove";

    // These helpers execute a fixed matrix instead of the randomly sampled quantizers.
    if (title == "HGraph With Attr") {
        resource->test_cases = {{"fp32", 0.75F}};
    } else if (title == "HGraph Support Get Raw Vector") {
        resource->test_cases = {{"fp32", 0.99F}, {"sq8", 0.99F}, {"sq4_uniform,fp32", 0.95F}};
    } else if (title == "HGraph Ignore Reorder") {
        resource->test_cases = {{"sq8,fp32", 0.95F}};
    } else if (title == "HGraph Search Disable Reorder") {
        resource->test_cases = {{"sq4_uniform,fp32", 0.95F}};
    } else if (disk) {
        resource->test_cases = {
            {"sq8_uniform,bf16", 0.98F}, {"rabitq,fp16", 0.98F}, {"rabitq,fp16", 0.98F}};
    } else if (dirty) {
        resource->dims = {64};
        resource->base_count = 1000;  // CreateNanDataset has a fixed shape.
    } else if (title == "HGraph ReadCache With Async Backend") {
        resource->dims = {128};
        resource->metric_types = {"l2"};
        resource->test_cases = {{"sq8,fp32", 0.98F}};
    } else if (title == "HGraph Search Empty Index") {
        resource->metric_types = {"l2", "ip", "cosine"};
        resource->test_cases = {{"fp32", 0.99F}};
    } else if (title == "HGraph Test NonstandardID") {
        resource->base_count = 10000;
    } else if (title == "HGraph Estimate Memory And Get Memory Usage") {
        resource->base_count = 1000;
    }
    if (tune) {
        resource->tune_cases = HGraphTuneCases(resource->sample, pipnn);
        if (resource->sample) {
            resource->base_count = pipnn ? 256 : 400;
            resource->query_count = pipnn ? 10 : 20;
        }
    }

    // Apply after fixed workload normalization, before selecting the budget. Otherwise
    // the memory contract resets the Coverage cap to 1000 and the plan becomes stale.
    BoundDailyCoverage(resource, daily_coverage);

    const uint64_t minimum = HGraphMinBaseCount(resource);
    const auto counts = HGraphBudgetCounts(minimum, resource->base_count);

    std::vector<std::vector<budget::RunSpec>> candidates;
    for (const auto count : counts) {
        std::vector<budget::RunSpec> runs;
        for (const auto& metric : resource->metric_types) {
            for (const auto raw_dim : resource->dims) {
                auto make_workload = [&](const std::string& quantizer, bool normalize_rabitq) {
                    budget::Workload work;
                    work.dim = normalize_rabitq && HGraphTestIndex::IsRaBitQ(quantizer)
                                   ? std::max<int>(raw_dim, RABITQ_MIN_RACALL_DIM)
                                   : raw_dim;
                    work.num = count;
                    work.query_num = resource->query_count;
                    work.train_num = continue_add
                                         ? count / 2
                                         : (concurrent_partial_build ? count * 4 / 5 : count);
                    work.metric = metric;
                    work.quantizer = quantizer;
                    work.min_num = minimum;
                    work.min_dim = normalize_rabitq && HGraphTestIndex::IsRaBitQ(quantizer)
                                       ? RABITQ_MIN_RACALL_DIM
                                       : 1;
                    work.build_runs = 1;
                    work.oracle_runs = 4;
                    // A conservative logical envelope for TestGeneral's query families.
                    // These are work points, not a prediction of elapsed seconds.
                    work.search_runs = 20;
                    work.build_candidates = 500;
                    work.search_candidates = 200;
                    work.threads = 5;
                    if (quantizer.rfind("pq", 0) == 0) {
                        work.train_runs = 1;
                        // ProductQuantizer and PQFastScanQuantizer use KMeansCluster's
                        // default 25 iterations; 256 centroids also bounds PQFS's 16.
                        work.train_iterations = 25;
                        work.train_centroids = 256;
                        work.min_train_num = 256;
                    }
                    return work;
                };
                const auto prefix = metric + "/" + std::to_string(raw_dim) + "/";
                if (tune) {
                    for (uint64_t i = 0; i < resource->tune_cases.size(); ++i) {
                        const auto& [from, to] = resource->tune_cases[i];
                        auto before = make_workload(from, false);
                        auto after = make_workload(to, false);
                        before.search_runs = resource->sample ? 2 : 22;
                        after.search_runs = resource->sample ? 2 : 22;
                        after.serialize_runs = 1;
                        runs.push_back({prefix + "tune/" + std::to_string(i) + "/before", before});
                        runs.push_back({prefix + "tune/" + std::to_string(i) + "/after", after});
                        if (!resource->sample) {
                            for (const auto& phase : {before, after}) {
                                auto mutations = phase;
                                mutations.query_num = count;
                                mutations.data_runs = 0;
                                mutations.train_runs = 0;
                                mutations.build_runs = 0;
                                mutations.oracle_runs = 0;
                                mutations.serialize_runs = 0;
                                mutations.search_runs = 4;
                                mutations.update_num = 4 * count;
                                runs.push_back({prefix + "tune/" + std::to_string(i) +
                                                    "/base-checks/" + std::to_string(runs.size()),
                                                mutations});
                            }
                        }
                        if (i == 0 && metric == resource->metric_types.front() &&
                            raw_dim == resource->dims.front()) {
                            before.build_runs = 2;  // Initial build and the successful Tune.
                            before.search_runs = 0;
                            runs.push_back({prefix + "disable-future-tuning", before});
                        }
                    }
                    continue;
                }
                for (uint64_t i = 0; i < resource->test_cases.size(); ++i) {
                    const auto& quantizer = resource->test_cases[i].first;
                    const bool rabitq = HGraphTestIndex::IsRaBitQ(quantizer);
                    if ((duplicate && quantizer == "sq8_uniform") || (dirty && rabitq) ||
                        (reader && rabitq && (metric != "l2" || raw_dim < RABITQ_MIN_RACALL_DIM)) ||
                        (disk && rabitq && raw_dim < RABITQ_MIN_RACALL_DIM)) {
                        continue;  // The same unsupported combinations are excluded by the helper.
                    }
                    auto work = make_workload(
                        quantizer, !dirty && !reader && !disk && title != "HGraph GetStatus");
                    if (duplicate) {
                        work.repetitions = 3;  // prefix, suffix and middle, in this one case.
                        work.build_runs = 2;
                        work.serialize_runs = 1;
                    } else if (title == "HGraph Duplicate Build") {
                        work.repetitions = 2;  // flat and compressed storage.
                        work.build_runs = 2;   // Build sees a duplicated dataset.
                        work.train_num = 2 * count;
                        work.update_num = count;
                    } else if (title == "HGraph Reverse Edges") {
                        // Reuse the pre-serialization index for the round-trip check.
                        work.search_runs = 2;
                        work.serialize_runs = 1;
                    } else if (title == "HGraph Export Model" || title == "HGraph Clone" ||
                               title == "HGraph Merge") {
                        work.build_runs = 2;
                        work.serialize_runs = 1;
                    } else if (title == "HGraph Factor Test") {
                        work.search_runs = 4;
                    } else if (title == "HGraph Estimate Memory And Get Memory Usage") {
                        // The estimate and measured-usage helpers build separate indexes.
                        work.build_runs = 2;
                        work.train_runs *= 2;
                        work.serialize_runs = 1;
                    }
                    if (title == "HGraph Serialize File" || title == "HGraph Search Empty Index") {
                        // File, BinarySet, ReaderSet and writer-callback roundtrips.
                        work.serialize_runs = 4;
                    } else if (reader || disk || title == "HGraph With Attr") {
                        work.serialize_runs = 1;
                    }
                    runs.push_back({prefix + std::to_string(i), work});
                    // General checks also query and update base vectors, not only the Q
                    // independent queries. Charge these separately so reducing N reduces
                    // their contribution without pretending Q changed.
                    auto mutations = work;
                    mutations.query_num = count;
                    mutations.data_runs = 0;
                    mutations.train_runs = 0;
                    mutations.build_runs = 0;
                    mutations.oracle_runs = 0;
                    mutations.serialize_runs = 0;
                    mutations.search_runs = 4;
                    mutations.update_num = 4 * count;
                    runs.push_back({prefix + std::to_string(i) + "/base-checks", mutations});
                }
            }
        }
        candidates.push_back(std::move(runs));
    }
    auto policy = budget::CurrentPolicy(!resource->sample);
    // HGraph's 500-candidate builds and 200-candidate general search envelope use
    // a different point scale from a single simple search. These are fixed case
    // caps, never increased in response to a randomly selected configuration.
    policy.name = resource->sample ? "hgraph-pr" : "hgraph-daily";
    policy.cap_points = resource->sample ? 128000000000ULL : 4096000000000ULL;
    if (resource->sample && (continue_add || title == "HGraph Merge")) {
        // These helpers train a half dataset; PQ needs at least 256 training vectors.
        policy.cap_points = 192000000000ULL;
    }
    if (duplicate) {
        policy.cap_points *= 3;
    } else if (title == "HGraph Duplicate Build") {
        policy.cap_points *= 2;
    }
    if (tune && resource->sample) {
        policy.name = pipnn ? "tune-smoke" : "tune-pr";
        policy.cap_points = pipnn ? 150000000ULL : 1500000000ULL;
    }
    resource->budget_plan = std::make_shared<const budget::CasePlan>(
        budget::PlanCase(resource->identity, policy, candidates));
    resource->base_count = resource->budget_plan->Runs().front().workload.num;
    if (resource->report_budget) {
        resource->budget_plan->Log(std::cout);
    }
}

TEST_CASE("Daily coverage bounds only expensive HGraph functional workloads",
          "[ft][hgraph][daily_plan][test_budget]") {
    const auto title = GENERATE("HGraph Duplicate Build",
                                "HGraph Export Model",
                                "HGraph Search Over Time",
                                "HGraph Estimate Memory And Get Memory Usage",
                                "HGraph Mark Remove",
                                "HGraph Reverse Edges",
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
                   title_str == "HGraph Estimate Memory And Get Memory Usage") {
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
        const auto title = GENERATE("HGraph Build & ContinueAdd Test", "HGraph Mark Remove");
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

// Daily concurrency protects interleavings, not a large-dimensional throughput target.
// Full-size stress remains available without the Daily planner (including release runs).
void
BoundDailyConcurrency(const HGraphResourcePtr& resource, bool planned_daily) {
    const auto title = HGraphCaseTitle(resource->identity);
    if (!planned_daily || resource->sample || resource->identity.name.rfind("(Daily) ", 0) != 0 ||
        (title != "HGraph Concurrent Add" && title != "HGraph Concurrent Add Search Remove")) {
        return;
    }
    resource->base_count = std::min(resource->base_count, uint64_t{512});
    for (auto& dim : resource->dims) {
        dim = std::min(dim, 256);
    }
    std::sort(resource->dims.begin(), resource->dims.end());
    resource->dims.erase(std::unique(resource->dims.begin(), resource->dims.end()),
                         resource->dims.end());
}

}  // namespace

HGraphResourcePtr
HGraphTestIndex::GetResource(bool sample,
                             const budget::CaseIdentity& identity,
                             bool report_budget) {
    auto resource = std::make_shared<HGraphTestResource>();
    resource->sample = sample;
    resource->report_budget = report_budget;
    resource->identity = identity;
    const auto seed = budget::CaseSeed(identity.name, budget::CurrentPolicy(!sample).seed);
    auto quantizers = HGraphTestIndex::all_test_cases;
    const auto title = HGraphCaseTitle(identity);
    if (sample && (title == "HGraph Reader IO" || title == "HGraph Search with Dirty Vector")) {
        quantizers.erase(std::remove_if(quantizers.begin(),
                                        quantizers.end(),
                                        [](const auto& value) {
                                            return HGraphTestIndex::IsRaBitQ(value.first);
                                        }),
                         quantizers.end());
    }
    if (sample) {
        resource->dims =
            fixtures::get_common_used_dims(/*count=*/1, /*seed=*/369, /*limited_dim=*/257);
        resource->test_cases = SelectHGraphValues(
            quantizers, title == "HGraph Concurrent Add Search Remove" ? 1 : 2, seed);
        resource->metric_types =
            SelectHGraphValues<std::string>({"ip", "l2", "cosine"}, 1, seed + 1);
        resource->base_count = HGraphTestIndex::base_count;
    } else {
        resource->dims = SelectHGraphValues(fixtures::get_index_test_dims(), 3, seed + 2);
        resource->test_cases = HGraphTestIndex::all_test_cases;
        resource->metric_types =
            SelectHGraphValues<std::string>({"ip", "l2", "cosine"}, 2, seed + 1);
        resource->base_count = HGraphTestIndex::base_count * 3;
    }
    if (title == "HGraph Search Empty Index") {
        resource->dims = SelectHGraphValues(fixtures::get_common_used_dims(), 1, seed + 3);
    }
    BoundDailyConcurrency(resource,
                          std::getenv("VSAG_DAILY_ENUMERATE") != nullptr ||
                              std::getenv("VSAG_DAILY_HGRAPH") != nullptr);
    ApplyHGraphBudget(resource,
                      std::getenv("VSAG_DAILY_COVERAGE") != nullptr &&
                          std::string(std::getenv("VSAG_DAILY_COVERAGE")) == "1");
    // Rotation retains every tuple in the effective workload. Only opt-in Daily
    // concurrency uses bounded shapes; ordinary full/release invocation is unchanged.
    if (!sample && identity.name.rfind("(Daily) ", 0) == 0) {
        if (const auto* path = std::getenv("VSAG_DAILY_ENUMERATE")) {
            std::ofstream output(path);
            output << HGraphDailyGroups(resource, true).dump(2) << std::endl;
            if (!output) {
                throw std::runtime_error("Cannot write Daily configuration inventory");
            }
            // Inventory mode is never counted as test execution.
            SKIP("Daily configuration enumeration only");
        }
        if (const auto* text = std::getenv("VSAG_DAILY_HGRAPH")) {
            const auto selected = nlohmann::json::parse(text);
            SelectHGraphDailyGroup(resource, selected);
            std::cerr << "DAILY_HGRAPH " << selected.dump() << std::endl;
        }
    }
    return resource;
}

HGraphResourcePtr
HGraphTestIndex::GetPiPNNResource(const budget::CaseIdentity& identity, bool report_budget) {
    auto resource = std::make_shared<HGraphTestResource>();
    resource->dims = {128};
    resource->test_cases = {{"fp32", 0.99F}};
    resource->metric_types = {"l2"};
    resource->base_count = HGraphTestIndex::base_count;
    resource->graph_type = "pipnn";
    resource->report_budget = report_budget;
    resource->identity = identity;
    ApplyHGraphBudget(resource);
    return resource;
}

bool
HGraphTestIndex::IsRaBitQ(const std::string& quantization_str) {
    return (quantization_str.find(vsag::QUANTIZATION_TYPE_VALUE_RABITQ) != std::string::npos);
}

void
HGraphTestIndex::TestGeneral(const TestIndex::IndexPtr& index,
                             const TestDatasetPtr& dataset,
                             const std::string& search_param,
                             float recall,
                             bool expect_success) {
    fixtures::daily::Phase daily_phase("TestGeneral");
    REQUIRE(index->GetIndexType() == vsag::IndexType::HGRAPH);
    TestGetMinAndMaxId(index, dataset);
    TestKnnSearch(index, dataset, search_param, recall, true);
    TestKnnSearchIter(index, dataset, search_param, recall, true);
    TestConcurrentKnnSearch(index, dataset, search_param, recall, true);
    TestRangeSearch(index, dataset, search_param, recall, 10, true);
    TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, true);
    TestFilterSearch(index, dataset, search_param, recall, true, true);
    TestCheckIdExist(index, dataset);
    // Sparse dot products accumulate in a different order from the ground-truth backend.
    const float distance_tolerance = dataset->query_->GetSparseVectors() != nullptr ? 1e-4F : 1e-5F;
    if (expect_success) {
        TestStoredDistanceConsistency(index, dataset);
    }
    TestGetRawVectorByIds(index, dataset, expect_success);
    TestMultiQueryBatchCalcDistanceById(index, dataset, distance_tolerance, expect_success);
    TestSearchAllocator(index, dataset, search_param, recall, true);
    TestUpdateVector(index, dataset, search_param, false);
    TestUpdateId(index, dataset, search_param, true);
    TestMemoryUsageDetail(index);
    TestIndexStatus(index);
}

void
HGraphTestIndex::TestMemoryUsageDetail(const IndexPtr& index) {
    auto memory_detail = index->GetMemoryUsageDetail();
    REQUIRE(memory_detail.count("basic_flatten_codes") > 0);
    REQUIRE(memory_detail.count("bottom_graph") > 0);
    REQUIRE(memory_detail.count("route_graph") > 0);
}
}  // namespace fixtures

namespace {

static void
RequireRangeSearchDisableReorderChangesResult(const fixtures::TestIndex::IndexPtr& index,
                                              const fixtures::TestDatasetPtr& dataset,
                                              const std::string& search_param_with_reorder,
                                              const std::string& search_param_without_reorder,
                                              int64_t limited_size = 10) {
    const auto queries = dataset->query_;
    const auto query_count = queries->GetNumElements();
    const auto dim = queries->GetDim();
    bool found_difference = false;
    for (int64_t i = 0; i < query_count; ++i) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(queries->GetFloat32Vectors() + i * dim)
            ->Owner(false);
        auto with_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_with_reorder, limited_size);
        auto without_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_without_reorder, limited_size);
        REQUIRE(with_reorder.has_value());
        REQUIRE(without_reorder.has_value());
        if (with_reorder.value()->GetDim() != without_reorder.value()->GetDim()) {
            found_difference = true;
            break;
        }
        const auto result_dim = with_reorder.value()->GetDim();
        for (int64_t j = 0; j < result_dim; ++j) {
            if (with_reorder.value()->GetIds()[j] != without_reorder.value()->GetIds()[j] ||
                std::abs(with_reorder.value()->GetDistances()[j] -
                         without_reorder.value()->GetDistances()[j]) > 1e-6F) {
                found_difference = true;
                break;
            }
        }
        if (found_difference) {
            break;
        }
    }
    REQUIRE(found_difference);
}

class HGraphBuildBlockLimit {
public:
    HGraphBuildBlockLimit() : original_(vsag::Options::Instance().block_size_limit()) {
        vsag::Options::Instance().set_block_size_limit(2ULL * 1024 * 1024);
    }

    ~HGraphBuildBlockLimit() {
        vsag::Options::Instance().set_block_size_limit(original_);
    }

    HGraphBuildBlockLimit(const HGraphBuildBlockLimit&) = delete;
    HGraphBuildBlockLimit&
    operator=(const HGraphBuildBlockLimit&) = delete;

private:
    uint64_t original_;
};

template <typename Fn>
void
RunWithGeneratedBlockSizeLimit(Fn&& fn) {
    const HGraphBuildBlockLimit block_limit;
    fn();
}

template <typename Cases, typename Fn>
void
ForEachHGraphCase(const fixtures::HGraphResourcePtr& resource, const Cases& test_cases, Fn&& fn) {
    for (const auto& metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& [base_quantization_str, recall] : test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (fixtures::HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                fn(metric_type, dim, base_quantization_str, recall);
            }
        }
    }
}

class CountingThreadPool : public vsag::ThreadPool {
public:
    explicit CountingThreadPool(std::shared_ptr<vsag::ThreadPool> delegate)
        : delegate_(std::move(delegate)) {
    }

    void
    WaitUntilEmpty() override {
        delegate_->WaitUntilEmpty();
    }

    void
    SetQueueSizeLimit(uint64_t limit) override {
        delegate_->SetQueueSizeLimit(limit);
    }

    void
    SetPoolSize(uint64_t limit) override {
        delegate_->SetPoolSize(limit);
    }

    std::future<void>
    Enqueue(std::function<void(void)> task) override {
        submissions_.fetch_add(1, std::memory_order_relaxed);
        return delegate_->Enqueue(std::move(task));
    }

    [[nodiscard]] uint64_t
    Submissions() const {
        return submissions_.load(std::memory_order_relaxed);
    }

private:
    std::shared_ptr<vsag::ThreadPool> delegate_;
    std::atomic<uint64_t> submissions_{0};
};

class ChunkedBufferWriter : public vsag::SerializeWriter {
public:
    void
    Write(const char* data, uint64_t size) override {
        bytes_.append(data, size);
    }

    std::string bytes_;
};

class FramedChunkedBufferWriter : public vsag::SerializeWriter {
public:
    void
    Write(const char* data, uint64_t size) override {
        if (in_frame_) {
            frame_.append(data, size);
        } else {
            bytes_.append(data, size);
        }
    }

    [[nodiscard]] std::string
    GetCompressorName() const override {
        return "test-frame";
    }

    void
    BeginCompressedFrame() override {
        REQUIRE(not in_frame_);
        in_frame_ = true;
        frame_.clear();
    }

    uint64_t
    EndCompressedFrame() override {
        REQUIRE(in_frame_);
        in_frame_ = false;
        const uint64_t payload_size = frame_.size();
        bytes_.append(reinterpret_cast<const char*>(&payload_size), sizeof(payload_size));
        bytes_.append(frame_);
        ++frame_count_;
        return sizeof(payload_size) + payload_size;
    }

    std::string bytes_;
    uint64_t frame_count_{0};

private:
    bool in_frame_{false};
    std::string frame_;
};

class ChunkedBufferReader : public vsag::DeserializeReader {
public:
    explicit ChunkedBufferReader(std::string bytes) : bytes_(std::move(bytes)) {
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return bytes_.size();
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        if (len > bytes_.size() or offset > bytes_.size() - len) {
            throw std::runtime_error("chunked functional-test read is out of range");
        }
        if (len > 0) {
            std::memcpy(dest, bytes_.data() + offset, len);
        }
    }

protected:
    const std::string bytes_;
};

class FramedChunkedBufferReader : public ChunkedBufferReader {
public:
    using ChunkedBufferReader::ChunkedBufferReader;

    void
    ReadDecompressed(uint64_t offset,
                     uint64_t compressed_size,
                     const std::function<void(std::istream&)>& consume) override {
        uint64_t payload_size = 0;
        Read(offset, sizeof(payload_size), &payload_size);
        if (compressed_size != sizeof(payload_size) + payload_size) {
            throw std::runtime_error("compressed frame size does not match its header");
        }
        std::string payload(payload_size, '\0');
        Read(offset + sizeof(payload_size), payload_size, payload.data());
        std::istringstream stream(payload, std::ios::in | std::ios::binary);
        consume(stream);
    }
};

using vsag::test::EraseStreamingBlock;
using vsag::test::InsertUnknownStreamingBlock;
using vsag::test::SetStreamingBlockVersion;
using vsag::test::SetStreamingMajorVersion;
using vsag::test::SetStreamingMinorVersion;

struct HGraphStreamingFixture {
    std::string param;
    fixtures::TestDatasetPtr dataset;
    fixtures::TestIndex::IndexPtr index;
    std::string bytes;
};

enum class StreamingCodes { Flat, Reordered, Deduplicated };

HGraphStreamingFixture
MakeHGraphStreamingFixture(StreamingCodes codes = StreamingCodes::Flat) {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr uint64_t base_count = 100;
    constexpr auto metric = "l2";
    const bool deduplicate_storage = codes == StreamingCodes::Deduplicated;
    const auto quantization = codes == StreamingCodes::Reordered ? "sq8,fp32" : "fp32";
    HGraphTestIndex::HGraphBuildParam build_param(metric, dim, quantization);
    build_param.support_duplicate = deduplicate_storage;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    if (deduplicate_storage) {
        auto param_json = vsag::JsonType::Parse(param);
        param_json[vsag::INDEX_PARAM]["deduplicate_storage"].SetBool(true);
        param = param_json.Dump();
    }
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);
    auto blocks = vsag::test::ParseStreamingBlocks(bytes);
    auto has_code_slot_map = std::any_of(blocks.begin(), blocks.end(), [](const auto& block) {
        return block.tag == static_cast<uint32_t>(vsag::StreamSerializationTag::CODE_SLOT_MAP);
    });
    REQUIRE(has_code_slot_map == deduplicate_storage);
    return HGraphStreamingFixture{param, dataset, index, bytes};
}

TEST_CASE("HGraph deduplicated storage streaming serialization",
          "[ft][serialize][hgraph][streaming][duplicate]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.support_duplicate = true;
    build_param.thread_count = 1;
    auto param_json =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param_json[vsag::INDEX_PARAM]["deduplicate_storage"].SetBool(true);
    auto param = param_json.Dump();

    const std::vector<int64_t> base_ids = {10, 20, 30};
    const auto base_count = static_cast<int64_t>(base_ids.size());
    const auto borrow_rows = [dim](const float* vectors, const int64_t* ids, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids)
            ->Float32Vectors(vectors)
            ->Owner(false);
    };
    // Labels 20 and 30 share the same vector; label 10 is distinct.
    std::vector<float> base_vectors(base_count * dim, 1.0F);
    std::fill_n(base_vectors.begin(), dim, 0.0F);
    auto base = borrow_rows(base_vectors.data(), base_ids.data(), base_count);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == base_count);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto bytes = stream.str();
    auto code_slot_map =
        vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
    REQUIRE(code_slot_map.payload_size > 0);

    auto verify_restored_index = [&](const TestIndex::IndexPtr& restored) {
        REQUIRE(restored->GetNumElements() == base_count);
        REQUIRE(restored->CheckIdExist(20));
        REQUIRE(restored->CheckIdExist(30));

        // Add one new code, then a second label borrowing the same vector.
        std::vector<float> unique_vector(dim, 2.0F);
        const int64_t unique_id = 40;
        const int64_t duplicate_id = 50;
        auto unique = borrow_rows(unique_vector.data(), &unique_id, 1);
        REQUIRE(restored->Add(unique).has_value());
        auto duplicate = borrow_rows(unique_vector.data(), &duplicate_id, 1);
        REQUIRE(restored->Add(duplicate).has_value());
        REQUIRE(restored->GetNumElements() == base_count + 2);

        auto distance = restored->CalcDistanceById(unique_vector.data(), duplicate_id);
        REQUIRE(distance.has_value());
        REQUIRE(distance.value() == 0.0F);

        auto search_param = fmt::format(fixtures::search_param_tmp, 32, false);
        auto result = restored->KnnSearch(unique, 5, search_param);
        REQUIRE(result.has_value());
        auto* result_ids = result.value()->GetIds();
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), unique_id) !=
                result_ids + result.value()->GetDim());
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), duplicate_id) !=
                result_ids + result.value()->GetDim());
    };

    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    std::stringstream deserialize_stream(bytes);
    REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
    verify_restored_index(restored);

    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, "{}");
    REQUIRE(loaded.has_value());
    verify_restored_index(loaded.value());
}

fixtures::TestIndex::IndexPtr
DeserializeHGraphStreamingBytes(const std::string& param, const std::string& bytes) {
    auto index = fixtures::TestIndex::TestFactory(fixtures::HGraphTestIndex::name, param, true);
    std::stringstream stream(bytes);
    auto result = index->DeserializeStreaming(stream);
    REQUIRE(result.has_value());
    return index;
}

void
RequireHGraphStreamingDeserializeFails(const std::string& param, const std::string& bytes) {
    auto index = fixtures::TestIndex::TestFactory(fixtures::HGraphTestIndex::name, param, true);
    std::stringstream stream(bytes);
    REQUIRE_FALSE(index->DeserializeStreaming(stream).has_value());
}

void
RequireHGraphSearchMatches(const fixtures::TestIndex::IndexPtr& expected,
                           const fixtures::TestIndex::IndexPtr& actual,
                           const fixtures::TestDatasetPtr& dataset) {
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    auto expected_result = expected->KnnSearch(query, 10, search_param);
    auto actual_result = actual->KnnSearch(query, 10, search_param);
    REQUIRE(expected_result.has_value());
    REQUIRE(actual_result.has_value());
    REQUIRE(expected_result.value()->GetDim() == actual_result.value()->GetDim());
    for (int64_t i = 0; i < expected_result.value()->GetDim(); ++i) {
        REQUIRE(expected_result.value()->GetIds()[i] == actual_result.value()->GetIds()[i]);
        REQUIRE(expected_result.value()->GetDistances()[i] ==
                actual_result.value()->GetDistances()[i]);
    }
}

constexpr int64_t feedback_dim = 2;

vsag::JsonType
ConjugateFeedbackBuildParameters(const std::string& graph_type, bool with_attributes) {
    using fixtures::HGraphTestIndex;
    HGraphTestIndex::HGraphBuildParam build_param("l2", feedback_dim, "fp32");
    build_param.graph_type = graph_type;
    build_param.thread_count = 1;
    build_param.use_attr_filter = with_attributes;
    auto params =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    params[vsag::INDEX_PARAM][vsag::PARAMETER_USE_CONJUGATE_GRAPH].SetBool(true);
    return params;
}

TEST_CASE("HGraph conjugate graph feedback, update, and serialization",
          "[ft][hgraph][conjugate_graph][pipnn]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto param_json = ConjugateFeedbackBuildParameters(graph_type, /*with_attributes=*/true);
    auto param = param_json.Dump();

    std::vector<int64_t> ids = {10, 20, 30};
    std::vector<float> vectors = {0.0F, 0.0F, 1.0F, 0.0F, 2.0F, 0.0F};
    std::vector<vsag::AttributeSet> attribute_sets(3);
    std::vector<vsag::AttributeValue<std::string>> attributes(3);
    for (uint64_t i = 0; i < attributes.size(); ++i) {
        attributes[i].name_ = "group";
        attributes[i].GetValue() = {i == 1 ? "allowed" : "excluded"};
        attribute_sets[i].attrs_.push_back(&attributes[i]);
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(3)
        ->Dim(feedback_dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->AttributeSets(attribute_sets.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(feedback_dim)
        ->Float32Vectors(vectors.data() + feedback_dim)
        ->Owner(false);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());
    const auto search_disabled = R"({"hgraph":{"ef_search":1,"use_conjugate_graph_search":false}})";
    const auto search_enabled = R"({"hgraph":{"ef_search":1,"use_conjugate_graph_search":true}})";
    const auto memory_before_feedback = index->GetMemoryUsage();
    const auto graph_memory_before_feedback = index->GetMemoryUsageDetail().at("conjugate_graph");
    REQUIRE(index->Feedback(query, 1, search_disabled, 30).value() == 1);
    constexpr uint64_t serialized_edge_size = 2 * sizeof(int64_t) + sizeof(uint64_t);
    REQUIRE(index->GetMemoryUsage() == memory_before_feedback + serialized_edge_size);
    REQUIRE(index->GetMemoryUsageDetail().at("conjugate_graph") ==
            graph_memory_before_feedback + serialized_edge_size);
    REQUIRE(index->Feedback(query, 1, search_disabled, 30).value() == 0);
    REQUIRE_FALSE(index->Feedback(query, 0, search_disabled, 30).has_value());
    REQUIRE_FALSE(index->Feedback(query, 1, search_disabled, 99).has_value());
    REQUIRE(index->UpdateId(30, 300).value());

    auto enhanced = index->KnnSearch(query, 1, search_enabled).value();
    REQUIRE(enhanced->GetIds()[0] == 20);

    auto filtered_query = vsag::Dataset::Make();
    filtered_query->NumElements(1)
        ->Dim(feedback_dim)
        ->Float32Vectors(vectors.data() + 2 * feedback_dim)
        ->Owner(false);
    vsag::SearchRequest filtered_request;
    filtered_request.query_ = filtered_query;
    filtered_request.topk_ = 1;
    filtered_request.params_str_ = search_enabled;
    filtered_request.enable_attribute_filter_ = true;
    filtered_request.attribute_filter_str_ = R"(multi_in(group, "allowed", "|"))";
    auto filtered = index->SearchWithRequest(filtered_request).value();
    REQUIRE(filtered->GetDim() == 1);
    REQUIRE(filtered->GetIds()[0] == 20);

    REQUIRE(index->Pretrain({}, 1, search_disabled).value() == 0);
    REQUIRE_FALSE(index->Pretrain({99}, 1, search_disabled).has_value());
    auto pretrain = index->Pretrain({10}, 2, search_disabled);
    REQUIRE(pretrain.has_value());
    REQUIRE(pretrain.value() > 0);

    auto verify = [&](const TestIndex::IndexPtr& restored) {
        auto feedback = restored->Feedback(query, 1, search_disabled, 300);
        REQUIRE(feedback.has_value());
        REQUIRE(feedback.value() == 0);
    };

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto binary_restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(binary_restored->Deserialize(binary.value()).has_value());
    verify(binary_restored);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();
    auto block =
        vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::CONJUGATE_GRAPH);
    REQUIRE(block.payload_size > 0);
    auto stream_restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    std::stringstream input(bytes);
    REQUIRE(stream_restored->DeserializeStreaming(input).has_value());
    verify(stream_restored);

    param_json[vsag::INDEX_PARAM][vsag::PARAMETER_USE_CONJUGATE_GRAPH].SetBool(false);
    const auto disabled_param = param_json.Dump();
    auto disabled = TestIndex::TestFactory(HGraphTestIndex::name, disabled_param, true);
    REQUIRE(disabled->Build(base).has_value());
    REQUIRE_FALSE(disabled->Feedback(query, 1, search_disabled, 30).has_value());
    REQUIRE_FALSE(disabled->Pretrain({10}, 1, search_disabled).has_value());

    std::stringstream disabled_binary_stream;
    REQUIRE(disabled->Serialize(disabled_binary_stream).has_value());
    const auto disabled_binary_bytes = disabled_binary_stream.str();
    auto disabled_binary_restored =
        TestIndex::TestFactory(HGraphTestIndex::name, disabled_param, true);
    std::stringstream disabled_binary_input(disabled_binary_bytes);
    REQUIRE(disabled_binary_restored->Deserialize(disabled_binary_input).has_value());
    auto binary_mismatched = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    std::stringstream binary_mismatched_input(disabled_binary_bytes);
    REQUIRE(binary_mismatched->Deserialize(binary_mismatched_input).has_value());
    REQUIRE(binary_mismatched->Feedback(query, 1, search_disabled, 30).value() == 1);

    std::stringstream disabled_stream;
    REQUIRE(disabled->SerializeStreaming(disabled_stream).has_value());
    const auto disabled_bytes = disabled_stream.str();
    auto disabled_stream_restored =
        TestIndex::TestFactory(HGraphTestIndex::name, disabled_param, true);
    std::stringstream disabled_input(disabled_bytes);
    REQUIRE(disabled_stream_restored->DeserializeStreaming(disabled_input).has_value());
    auto mismatched = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    std::stringstream enabled_mismatched_input(disabled_bytes);
    REQUIRE(mismatched->DeserializeStreaming(enabled_mismatched_input).has_value());
    REQUIRE(mismatched->Feedback(query, 1, search_disabled, 30).value() == 1);

    auto disabled_mismatched = TestIndex::TestFactory(HGraphTestIndex::name, disabled_param, true);
    std::stringstream mismatched_input(bytes);
    REQUIRE_FALSE(disabled_mismatched->DeserializeStreaming(mismatched_input).has_value());
}

TEST_CASE("HGraph feedback exact search is safe during concurrent Add",
          "[ft][hgraph][conjugate_graph][concurrent][pipnn]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto param_json = ConjugateFeedbackBuildParameters(graph_type, /*with_attributes=*/false);
    param_json[vsag::INDEX_PARAM][vsag::HGRAPH_INIT_CAPACITY].SetUint64(2);
    param_json[vsag::INDEX_PARAM][vsag::RESIZE_INCREASE_COUNT_BIT].SetUint64(1);

    std::vector<int64_t> ids = {10, 20};
    std::vector<float> vectors = {0.0F, 0.0F, 1.0F, 0.0F};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)
        ->Dim(feedback_dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(feedback_dim)->Float32Vectors(vectors.data())->Owner(false);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param_json.Dump(), true);
    REQUIRE(index->Build(base).has_value());
    const auto search_parameters =
        R"({"hgraph":{"ef_search":8,"use_conjugate_graph_search":false}})";
    constexpr int64_t operation_count = 128;
    std::atomic<bool> start{false};
    std::atomic<bool> add_succeeded{true};
    std::atomic<bool> feedback_succeeded{true};

    std::thread writer([&]() {
        while (not start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int64_t i = 0; i < operation_count; ++i) {
            std::vector<int64_t> add_ids = {1000 + i};
            std::vector<float> add_vectors = {static_cast<float>(i + 2), 0.0F};
            auto add = vsag::Dataset::Make();
            add->NumElements(1)
                ->Dim(feedback_dim)
                ->Ids(add_ids.data())
                ->Float32Vectors(add_vectors.data())
                ->Owner(false);
            if (not index->Add(add).has_value()) {
                add_succeeded.store(false, std::memory_order_release);
                return;
            }
        }
    });
    std::thread reader([&]() {
        while (not start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int64_t i = 0; i < operation_count; ++i) {
            if (not index->Feedback(query, 1, search_parameters).has_value()) {
                feedback_succeeded.store(false, std::memory_order_release);
                return;
            }
        }
    });

    start.store(true, std::memory_order_release);
    writer.join();
    reader.join();
    REQUIRE(add_succeeded.load(std::memory_order_acquire));
    REQUIRE(feedback_succeeded.load(std::memory_order_acquire));
    REQUIRE(index->GetNumElements() == base->GetNumElements() + operation_count);
}

TEST_CASE("HGraph conjugate graph does not widen range reorder",
          "[ft][hgraph][conjugate_graph][range][pipnn]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"sq8","precise_quantization_type":"fp32",
        "max_degree":16,"ef_construction":32,"use_reorder":true,"use_conjugate_graph":true}
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", fixtures::WithHGraphGraphType(params, graph_type))
            .value();
    constexpr int64_t count = 20;
    std::vector<float> vectors(count);
    std::vector<int64_t> ids(count);
    std::iota(vectors.begin(), vectors.end(), 0.0F);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = 0.0F;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_vector)->Owner(false);
    constexpr int64_t limit = 2;
    auto result = index->RangeSearch(query,
                                     std::numeric_limits<float>::max(),
                                     R"({"hgraph":{"ef_search":20,"enable_reorder":true}})",
                                     limit);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == limit);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() == limit);
}

#define HGRAPH_PR_DAILY_CASE(title, tags, helper)                                            \
    TEST_CASE("(PR) " title, tags "[pr]") {                                                  \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                     \
        auto resource =                                                                      \
            test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));  \
        helper(test_index, resource);                                                        \
    }                                                                                        \
    TEST_CASE("(Daily) " title, tags "[daily]") {                                            \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                     \
        auto resource =                                                                      \
            test_index->GetResource(false, fixtures::budget::CurrentCaseIdentity(__FILE__)); \
        helper(test_index, resource);                                                        \
    }

#define HGRAPH_PR_DAILY_CASE_WITH_PIPNN(title, tags, helper)                               \
    HGRAPH_PR_DAILY_CASE(title, tags, helper)                                              \
    TEST_CASE("(PR) " title " PiPNN", tags "[pipnn][pr]") {                                \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>();                   \
        auto resource =                                                                    \
            test_index->GetPiPNNResource(fixtures::budget::CurrentCaseIdentity(__FILE__)); \
        helper(test_index, resource);                                                      \
    }

}  // namespace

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
        resource, resource->test_cases, [&](const auto&, int dim, const auto&, float) {
            executed_dims.push_back(dim);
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

namespace {

struct HGraphQueryComputerInput {
    static constexpr int64_t dim = 16;
    // The fixed level RNG samples route-layer nodes within this prefix.
    static constexpr uint64_t base_count = 200;
    static constexpr int64_t result_size = 10;

    std::string
    BuildParameters(bool precise_reorder, int build_threads, const std::string& graph_type) const {
        return fixtures::MakeHGraphQueryComputerCountParam(
            precise_reorder ? "fp32,fp32,memory_io" : "fp32",
            precise_reorder ? "precise" : "base",
            false,
            build_threads,
            graph_type);
    }

    static std::string
    SearchParameters(int parallelism, float brute_force_threshold = 0.0F) {
        return nlohmann::json{{"hgraph",
                               {{"ef_search", 32},
                                {"parallelism", parallelism},
                                {"enable_reorder", true},
                                {"brute_force_threshold", brute_force_threshold}}}}
            .dump();
    }

    const fixtures::TestDatasetPtr dataset =
        fixtures::HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
};

}  // namespace

TEST_CASE("(PR) HGraph query computer count follows cell identity",
          "[ft][hgraph][query_computer][pipnn][pr]") {
    using namespace fixtures;
    const HGraphQueryComputerInput input;
    constexpr auto kResultSize = HGraphQueryComputerInput::result_size;
    const bool precise_reorder = GENERATE(false, true);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    INFO(fmt::format("reorder_source={}", precise_reorder ? "precise" : "base"));

    CAPTURE(graph_type, precise_reorder);
    const auto param = input.BuildParameters(precise_reorder, /*build_threads=*/4, graph_type);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    const auto& dataset = input.dataset;
    TestIndex::TestBuildIndex(index, dataset, true);
    auto query = fixtures::get_one_query(dataset->query_, 0);

    const auto kSearchParam = input.SearchParameters(1);
    const auto kParallelSearchParam = input.SearchParameters(4);
    const auto kBruteForceSearchParam = input.SearchParameters(1, /*brute_force_threshold=*/1.0F);
    const uint64_t expected_count = precise_reorder ? 2 : 1;
    auto require_count = [](const auto& result, uint64_t expected) {
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() > 0);
        auto values = result.value()->GetStatistics({"query_computer_count"});
        REQUIRE(values.size() == 1);
        REQUIRE(std::stoull(values.front()) == expected);
    };

    auto knn_result = index->KnnSearch(query, kResultSize, kSearchParam);
    require_count(knn_result, expected_count);

    auto range_result =
        index->RangeSearch(query, std::numeric_limits<float>::max(), kSearchParam, kResultSize);
    require_count(range_result, expected_count);

    auto parallel_knn_result = index->KnnSearch(query, kResultSize, kParallelSearchParam);
    require_count(parallel_knn_result, precise_reorder ? 5 : 4);
    auto parallel_stats = vsag::JsonType::Parse(parallel_knn_result.value()->GetStatistics());
    REQUIRE(parallel_stats["parallel_search_fallback_count"].GetInt() == 0);

    auto brute_force_result = index->KnnSearch(query, kResultSize, kBruteForceSearchParam);
    require_count(brute_force_result, expected_count);

    vsag::SearchRequest reasoning_request;
    reasoning_request.topk_ = kResultSize;
    reasoning_request.params_str_ = kSearchParam;
    reasoning_request.query_ = query;
    reasoning_request.expected_labels_ = {dataset->base_->GetIds()[0]};
    auto reasoning_result = index->SearchWithRequest(reasoning_request);
    require_count(reasoning_result, expected_count);
    REQUIRE_FALSE(reasoning_result.value()->GetReasoning().empty());

    vsag::FilterPtr filter = nullptr;
    vsag::IteratorContext* iter_ctx = nullptr;
    auto first_page = index->KnnSearch(query, kResultSize, kSearchParam, filter, iter_ctx, false);
    require_count(first_page, expected_count);
    auto second_page = index->KnnSearch(query, kResultSize, kSearchParam, filter, iter_ctx, false);
    require_count(second_page, expected_count);
    delete iter_ctx;

    auto reject_all_filter = std::make_shared<RejectAllFilter>();
    vsag::IteratorContext* empty_iter_ctx = nullptr;
    auto empty_page = index->KnnSearch(
        query, kResultSize, kSearchParam, reject_all_filter, empty_iter_ctx, false);
    REQUIRE(empty_page.has_value());
    REQUIRE(empty_page.value()->GetDim() == 0);
    auto empty_page_stats = vsag::JsonType::Parse(empty_page.value()->GetStatistics());
    REQUIRE(empty_page_stats.Contains("query_computer_count"));
    REQUIRE(empty_page_stats["query_computer_count"].GetInt() ==
            static_cast<int64_t>(expected_count));
    delete empty_iter_ctx;
}

TEST_CASE("(PR) HGraph parallel search falls back without an executor",
          "[ft][hgraph][parallel_fallback][pipnn][pr]") {
    using namespace fixtures;
    const HGraphQueryComputerInput input;
    constexpr auto kResultSize = HGraphQueryComputerInput::result_size;
    const bool precise_reorder = GENERATE(false, true);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    INFO(fmt::format("reorder_source={}", precise_reorder ? "precise" : "base"));

    CAPTURE(graph_type, precise_reorder);
    const auto param = input.BuildParameters(precise_reorder, /*build_threads=*/1, graph_type);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    const auto& dataset = input.dataset;
    TestIndex::TestBuildIndex(index, dataset, true);
    auto query = fixtures::get_one_query(dataset->query_, 0);

    const auto kSerialSearchParam = input.SearchParameters(1);
    const auto kParallelSearchParam = input.SearchParameters(4);
    const uint64_t expected_computer_count = precise_reorder ? 2 : 1;
    auto require_fallback = [expected_computer_count](const auto& result) {
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() > 0);
        auto values = result.value()->GetStatistics(
            {"parallel_search_fallback_count", "query_computer_count"});
        REQUIRE(values.size() == 2);
        REQUIRE(std::stoull(values[0]) == 1);
        REQUIRE(std::stoull(values[1]) == expected_computer_count);
    };

    auto serial_result = index->KnnSearch(query, kResultSize, kSerialSearchParam);
    auto fallback_result = index->KnnSearch(query, kResultSize, kParallelSearchParam);
    require_fallback(fallback_result);
    REQUIRE(serial_result.has_value());
    REQUIRE(serial_result.value()->GetDim() == fallback_result.value()->GetDim());
    for (int64_t i = 0; i < serial_result.value()->GetDim(); ++i) {
        REQUIRE(serial_result.value()->GetIds()[i] == fallback_result.value()->GetIds()[i]);
        REQUIRE(serial_result.value()->GetDistances()[i] ==
                fallback_result.value()->GetDistances()[i]);
    }

    auto range_result = index->RangeSearch(
        query, std::numeric_limits<float>::max(), kParallelSearchParam, kResultSize);
    require_fallback(range_result);

    vsag::FilterPtr filter = nullptr;
    vsag::IteratorContext* iter_ctx = nullptr;
    auto iterator_result =
        index->KnnSearch(query, kResultSize, kParallelSearchParam, filter, iter_ctx, false);
    require_fallback(iterator_result);
    delete iter_ctx;

    auto binary_set = index->Serialize();
    REQUIRE(binary_set.has_value());
    auto reloaded = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto deserialize_result = reloaded->Deserialize(binary_set.value());
    REQUIRE(deserialize_result.has_value());
    auto reloaded_result = reloaded->KnnSearch(query, kResultSize, kParallelSearchParam);
    require_fallback(reloaded_result);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Factory Test With Exceptions",
                             "[ft][hgraph]") {
    const auto require_invalid_parameters = [&](const std::string& param) {
        // A syntax error must not stand in for the parameter validation under test.
        REQUIRE(nlohmann::json::accept(param));
        INFO(param);
        const auto result = vsag::Factory::CreateIndex(name, param);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    };

    SECTION("Empty parameters") {
        auto param = "{}";
        require_invalid_parameters(param);
    }

    SECTION("No dim param") {
        auto param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        require_invalid_parameters(param);
    }

    SECTION("Invalid param") {
        auto metric = GENERATE("", "l4", "inner_product", "cosin", "hamming");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, metric);
        require_invalid_parameters(param);
    }

    SECTION("Invalid datatype param") {
        auto datatype = GENERATE("fp32", "uint8_t", "binary", "", "float", "int8");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "{}",
            "metric_type": "l2",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, datatype);
        require_invalid_parameters(param);
    }

    SECTION("Invalid dim param") {
        int dim = GENERATE(-12, -1, 0);
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, dim);
        require_invalid_parameters(param);
        auto float_param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 3.51,
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        require_invalid_parameters(float_param);
    }

    SECTION("Miss hgraph param") {
        auto param = GENERATE(
            R"({
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {
                }
            })",
            R"({
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35
            })");
        // Both an empty object and an omitted object use the HGraph defaults.
        REQUIRE(nlohmann::json::accept(param));
        INFO(param);
        REQUIRE(vsag::Factory::CreateIndex(name, param).has_value());
    }

    SECTION(
        "Invalid hgraph param "
        "base_quantization_type") {
        auto base_quantization_types = GENERATE("fsa");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "base_quantization_type": "{}"
                }}
            }})";
        auto param = fmt::format(param_temp, base_quantization_types);
        require_invalid_parameters(param);
    }

    SECTION("Invalid hgraph param key") {
        auto param_keys = GENERATE("base_quantization_types", "base_quantization");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "{}": "sq8"
                }}
            }})";
        auto param = fmt::format(param_temp, param_keys);
        require_invalid_parameters(param);
    }

    SECTION(
        "Invalid hgraph param "
        "graph_storage_type") {
        auto graph_storage_type = "fsa";
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "graph_storage_type": "{}"
                }}
            }})";
        auto param = fmt::format(param_temp, graph_storage_type);
        require_invalid_parameters(param);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Factory Test With Correct Parameters",
                             "[ft][hgraph]") {
    // bug issue #883
    SECTION("Empty index_param") {
        auto param = R"(
        {
            "dtype": "float32",
            "dim": 128,
            "metric_type": "l2",
            "index_param": {
            }
        })";
        REQUIRE(TestFactory(name, param, true));
    }
    SECTION("pq index_param") {
        auto param = R"(
        {
            "dtype": "float32",
            "dim": 128,
            "metric_type": "l2",
            "index_param": {
                "base_quantization_type": "pq"
            }
        })";
        REQUIRE(TestFactory(name, param, true));
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph parallel build drains worker exceptions",
                             "[ft][hgraph][concurrent][pr]") {
    auto param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 3,
            "use_reorder": true,
            "precise_quantization_type": "fp32",
            "build_by_base": true,
            "max_degree": 26,
            "ef_construction": 100,
            "build_thread_count": 8
        }
    }
    )";
    auto index_result = vsag::Factory::CreateIndex(name, param);
    REQUIRE(index_result.has_value());

    auto dataset = pool.GetDatasetAndCreate(128, 1000, "l2");
    auto build_result = index_result.value()->Build(dataset->base_);
    REQUIRE_FALSE(build_result.has_value());
    REQUIRE(build_result.error().type == vsag::ErrorType::INTERNAL_ERROR);
    REQUIRE(build_result.error().message.find("building the index is not supported using RabbitQ "
                                              "alone") != std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex, "HGraph GetStatus", "[ft][hgraph]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_duplicate = true;
                build_param.support_remove = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                const auto stats = vsag::JsonType::Parse(index->GetStats());
                REQUIRE(stats["total_count"].GetInt() == dataset->base_->GetNumElements());

                constexpr int64_t sample_count = 10;
                constexpr int64_t topk = 100;
                REQUIRE(dataset->query_->GetNumElements() >= sample_count);
                // Borrow ten rows without changing the metadata of the pooled dataset.
                auto sample = vsag::Dataset::Make()
                                  ->NumElements(sample_count)
                                  ->Dim(dim)
                                  ->Float32Vectors(dataset->query_->GetFloat32Vectors())
                                  ->Owner(false);
                vsag::SearchRequest request;
                request.topk_ = topk;
                request.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
                request.query_ = sample;
                const auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
                REQUIRE(analysis["_analysis"]["analysis_type"].GetString() == "search");
                REQUIRE(analysis["_analysis"]["sample_count"].GetUint64() == sample_count);
                REQUIRE(analysis["_analysis"]["topk"].GetInt() == topk);
                const auto recall_query = analysis["recall_query"].GetFloat();
                REQUIRE(recall_query >= 0.0F);
                REQUIRE(recall_query <= 1.0F);
            }
        }
    }
}

namespace {

struct HGraphBuildInput {
    fixtures::HGraphTestIndex::HGraphBuildParam build;
    uint64_t base_count;

    vsag::IndexPtr
    Create(const std::string& name) const {
        return fixtures::TestIndex::TestFactory(
            name, fixtures::HGraphTestIndex::GenerateHGraphBuildParametersString(build), true);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return fixtures::HGraphTestIndex::pool.GetDatasetAndCreate(build.dim,
                                                                   base_count,
                                                                   build.metric_type,
                                                                   /*with_path=*/false,
                                                                   /*valid_ratio=*/0.8,
                                                                   build.extra_info_size);
    }
};

}  // namespace

static void
TestHGraphBuildAndContinueAdd(const fixtures::HGraphTestIndexPtr& test_index,
                              const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestContinueAdd(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                TestIndex::TestIndexDetailData(index);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build & ContinueAdd Test",
                                "[ft][build][hgraph]",
                                TestHGraphBuildAndContinueAdd)

static void
TestHGraphFactor(const fixtures::HGraphTestIndexPtr& test_index,
                 const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr std::array<float, 4> factors{4.0F, 0.5F, -2.0F, 100.0F};

    constexpr static const char* search_param_template = R"(
        {{
            "hgraph": {{
                "ef_search": 200,
                "factor": {}
            }}
        }})";
    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                for (const auto factor : factors) {
                    CAPTURE(factor);
                    auto search_param = fmt::format(search_param_template, factor);
                    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
                }
            }
        }
    }
}

TEST_CASE("HGraph Factor Test", "[ft][factory][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphFactor(test_index, resource);
}

TEST_CASE("HGraph Factor Test PiPNN", "[ft][factory][hgraph][pipnn][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetPiPNNResource(fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphFactor(test_index, resource);
}

void
TestHGraphTrainAndAddTest(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestTrainAndAdd(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Train & Add Test", "[ft][build][hgraph]", TestHGraphTrainAndAddTest)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search Empty Index",
                             "[ft][hgraph]") {
    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 10;
    constexpr float batch_range_radius = 10.0F;
    constexpr int64_t batch_range_limit = 1;
    auto resource =
        HGraphTestIndex::GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    for (const auto& metric_type : resource->metric_types) {
        auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
        auto ex_search_param = fmt::format(fixtures::search_param_tmp, 200, true);
        auto dim = resource->dims.front();
        auto& [base_quantization_str, recall] = all_test_cases[0];
        const HGraphBuildBlockLimit block_size;
        const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                     resource->base_count};
        auto index = input.Create(name);
        auto dataset = input.MakeDataset();
        auto batch_query = vsag::Dataset::Make();
        batch_query->NumElements(query_count)
            ->Dim(dataset->query_->GetDim())
            ->Float32Vectors(dataset->query_->GetFloat32Vectors())
            ->Owner(false);
        // Both an unbuilt and a fully deleted index must return rectangular padding.
        const auto check_padding = [&](const vsag::IndexPtr& target) {
            auto result = target->KnnSearch(batch_query, topk, search_param);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetNumElements() == batch_query->GetNumElements());
            REQUIRE(result.value()->GetDim() == topk);
            for (int64_t i = 0; i < query_count * topk; ++i) {
                REQUIRE(result.value()->GetIds()[i] == -1);
                REQUIRE(result.value()->GetDistances()[i] ==
                        std::numeric_limits<float>::infinity());
            }
        };
        check_padding(index);

        auto removed_index = input.Create(name);
        TestIndex::TestBuildIndex(removed_index, dataset, true);
        std::vector<int64_t> removed_ids(
            dataset->base_->GetIds(), dataset->base_->GetIds() + dataset->base_->GetNumElements());
        auto remove_result = removed_index->Remove(removed_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == removed_ids.size());
        check_padding(removed_index);

        vsag::SearchRequest batch_range_request;
        batch_range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
        batch_range_request.query_ = batch_query;
        batch_range_request.radius_ = batch_range_radius;
        batch_range_request.limited_size_ = batch_range_limit;
        batch_range_request.params_str_ = search_param;
        auto batch_range_result = index->SearchWithRequest(batch_range_request);
        REQUIRE_FALSE(batch_range_result.has_value());
        auto direct_batch_range_result =
            index->RangeSearch(batch_query, batch_range_radius, search_param, batch_range_limit);
        REQUIRE_FALSE(direct_batch_range_result.has_value());
        TestGetMinAndMaxId(index, dataset, false);
        TestKnnSearch(index, dataset, search_param, recall, false);
        TestKnnSearchIter(index, dataset, search_param, recall, false);
        TestConcurrentKnnSearch(index, dataset, search_param, recall, false);
        TestRangeSearch(index, dataset, search_param, recall, 10, false);
        TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, false);
        TestFilterSearch(index, dataset, search_param, recall, false, true);
        TestCheckIdExist(index, dataset, false);
        TestCalcDistanceById(index, dataset, 2e-6, false);
        TestBatchCalcDistanceById(index, dataset, 2e-6, false);
        TestMultiQueryBatchCalcDistanceById(index, dataset, 2e-6, false, false, true);
        TestKnnSearchExFilter(index, dataset, ex_search_param, recall, false);
        TestKnnSearchIter(index, dataset, ex_search_param, recall, false, true);
        auto extra_info_input = input;
        extra_info_input.build.extra_info_size = 256;
        auto ex_index = extra_info_input.Create(name);
        REQUIRE(ex_index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID));
        auto ex_dataset = extra_info_input.MakeDataset();
        TestKnnSearchExFilter(ex_index, ex_dataset, ex_search_param, recall, false);
        TestKnnSearchIter(ex_index, ex_dataset, ex_search_param, recall, false, true);
        auto index2 = input.Create(name);
        TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
        index2 = input.Create(name);
        TestIndex::TestSerializeBinarySet(index, index2, dataset, search_param, true);
        index2 = input.Create(name);
        TestIndex::TestSerializeReaderSet(index, index2, dataset, search_param, name, true);
        index2 = input.Create(name);
        TestIndex::TestSerializeWriteFunc(index, index2, dataset, search_param, true);
    }
}

static void
TestHGraphBuild(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestExportIDs(index, dataset);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build Test", "[ft][build][hgraph]", TestHGraphBuild)

TEST_CASE("HGraph PiPNN reuses core HGraph build checks", "[ft][build][hgraph][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 600;
    const auto quantization = GENERATE(
        std::string("fp32"), std::string("sq8"), std::string("rabitq,sq8,block_memory_io,32,1"));
    const auto graph_storage = GENERATE(std::string("flat"), std::string("compressed"));
    const auto metric_type = GENERATE(std::string("l2"), std::string("ip"), std::string("cosine"));
    CAPTURE(quantization, graph_storage, metric_type);

    HGraphBuildInput input{{metric_type, dim, quantization}, count};
    input.build.graph_type = "pipnn";
    input.build.graph_storage = graph_storage;
    input.build.thread_count = 4;
    input.build.store_raw_vector = true;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildIndex(index, dataset, true);
    TestIndex::TestExportIDs(index, dataset);
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);

    auto restored = input.Create(HGraphTestIndex::name);
    TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

TEST_CASE("HGraph builds and searches dense configurations", "[ft][hgraph][pr][build_search]") {
    using namespace fixtures;
    const auto quantization = GENERATE(std::string("fp32"), std::string("sq8"));
    constexpr uint64_t dim = 64;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, quantization);
    TestBuildAndSearch({HGraphTestIndex::name,
                        HGraphTestIndex::GenerateHGraphBuildParametersString(build_param),
                        fmt::format(fixtures::search_param_tmp, 200, false),
                        dim,
                        500,
                        "l2",
                        0.95F});
}

TEST_CASE("HGraph PiPNN supports remove after build", "[ft][hgraph][remove][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 200;
    HGraphBuildInput input{{"l2", dim, "fp32"}, count};
    input.build.graph_type = "pipnn";
    input.build.support_remove = true;
    input.build.thread_count = 4;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    REQUIRE(index->Build(dataset->base_).has_value());
    const auto removed_label = dataset->base_->GetIds()[0];
    auto remove_result = index->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == 1);
    REQUIRE_FALSE(index->CheckIdExist(removed_label));
}

TEST_CASE("HGraph PiPNN preserves duplicate-vector search quality",
          "[ft][build][hgraph][duplicate][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 1000;
    const auto graph_storage = GENERATE(std::string("flat"), std::string("compressed"));
    const auto quantization = GENERATE(
        std::string("fp32"), std::string("sq8"), std::string("rabitq,sq8,block_memory_io,32,1"));
    CAPTURE(graph_storage, quantization);

    HGraphBuildInput input{{"l2", dim, quantization}, count};
    input.build.graph_type = "pipnn";
    input.build.graph_storage = graph_storage;
    input.build.support_duplicate = true;
    input.build.thread_count = 4;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(
        input.build.dim, input.base_count, input.build.metric_type);
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildDuplicateIndex(index, dataset, "prefix", true);
    constexpr int64_t duplicate_topk = 10;
    auto duplicate_query = vsag::Dataset::Make();
    duplicate_query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    for (const int64_t search_thread_count : {1, 2}) {
        const auto duplicate_search_param =
            fmt::format(R"({{"hgraph":{{"ef_search":200,"parallel_search_thread_count":{}}}}})",
                        search_thread_count);
        auto duplicate_result =
            index->KnnSearch(duplicate_query, duplicate_topk, duplicate_search_param);
        REQUIRE(duplicate_result.has_value());
        REQUIRE(duplicate_result.value()->GetDim() == duplicate_topk);
        const auto duplicate_distance = duplicate_result.value()->GetDistances()[0];
        for (int64_t i = 0; i < duplicate_result.value()->GetDim(); ++i) {
            REQUIRE(std::abs(duplicate_result.value()->GetDistances()[i] - duplicate_distance) <=
                    2e-6F);
        }
    }
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
    auto restored = input.Create(HGraphTestIndex::name);
    TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

static void
TestHGraphWithAttr(const fixtures::HGraphTestIndexPtr& test_index,
                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.75},
    };
    ForEachHGraphCase(
        resource,
        tmp_test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                input.build.use_attr_filter = true;

                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                if (not index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    return;
                }
                auto build_result = index->Build(dataset->base_);
                REQUIRE(build_result.has_value());
                TestIndex::TestWithAttr(index, dataset, search_param, false);
                auto index2 = input.Create(HGraphTestIndex::name);

                REQUIRE_NOTHROW(test_serializion_file(*index, *index2, "serialize_hgraph"));
                TestIndex::TestWithAttr(index2, dataset, search_param, true);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph With Attr",
                                "[ft][filter_search][hgraph]",
                                TestHGraphWithAttr)

TEST_CASE("HGraph CalcDistancesById default topk returns shaped result", "[ft][hgraph][pr]") {
    using namespace fixtures;

    const HGraphBuildInput input{{"l2", 16, "fp32"}, 256};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    const auto count = dataset->top_k;
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
    auto result = index->CalcDistancesById(
        dataset->query_->GetFloat32Vectors(), dataset->ground_truth_->GetIds(), count, true, -1);
#pragma GCC diagnostic pop

    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDistances() != nullptr);
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == count);
}

TEST_CASE("(PR) HGraph CalcDistanceById reports removed labels", "[ft][hgraph][remove][pr]") {
    using namespace fixtures;
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    build_param.support_remove = true;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    TestIndex::TestCalcDistanceByIdAfterRemove(index, dataset);
}

TEST_CASE("HGraph UpdateVector skips mark-removed neighbors",
          "[ft][hgraph][remove][update_vector][pr]") {
    // Regression: a MARK_REMOVE'd node stays linked in the graph while its label can no longer
    // be addressed. UpdateVector's neighbor-distance loop only caught std::runtime_error, so the
    // VsagException(INVALID_ARGUMENT) raised for such a neighbor escaped and failed the update.
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    build_param.support_remove = true;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    // The generated parameters use a large max_degree, so a 32-point graph links every node to
    // nearly every other one and the removed label is certainly some node's neighbor.
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 32, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    const int64_t dim = dataset->base_->GetDim();
    const int64_t count = static_cast<int64_t>(dataset->base_->GetNumElements());
    const auto* base_vectors = dataset->base_->GetFloat32Vectors();
    const auto* base_ids = dataset->base_->GetIds();
    REQUIRE(count > 1);

    const int64_t removed_id = base_ids[0];
    auto remove_result = index->Remove(removed_id, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == 1);
    REQUIRE_FALSE(index->CheckIdExist(removed_id));
    // MARK_REMOVE only drops the logical count and the label lookup; the node stays in the graph.
    REQUIRE(index->GetNumElements() == static_cast<uint64_t>(count - 1));

    // Perturb every surviving vector enough that the self-distance shortcut does not return
    // early, so the neighbor-distance loop really runs for each update.
    std::vector<float> updated(dim);
    int64_t accepted_id = -1;
    for (int64_t i = 1; i < count; ++i) {
        for (int64_t d = 0; d < dim; ++d) {
            updated[d] = base_vectors[i * dim + d] * 1.125F;
        }
        auto update = vsag::Dataset::Make();
        update->NumElements(1)->Dim(dim)->Float32Vectors(updated.data())->Owner(false);
        auto result = index->UpdateVector(base_ids[i], update);
        REQUIRE(result.has_value());
        if (result.value() and accepted_id == -1) {
            accepted_id = base_ids[i];
            // The stored vector must actually be replaced by the new one.
            auto after = index->CalcDistanceById(update, accepted_id);
            REQUIRE(after.has_value());
            REQUIRE(after.value() < 1e-4F);
        }
    }
    REQUIRE(accepted_id != -1);
}

TEST_CASE("(PR) HGraph Custom Batch Distance", "[ft][hgraph][custom_distance][pr]") {
    using namespace fixtures;

    const HGraphBuildInput input{{"l2", 16, "fp32"}, 256};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    uint64_t max_batch_size = 0;
    vsag::SearchRequest request;
    request.topk_ = 5;
    request.params_str_ = fmt::format(fixtures::search_param_tmp, 256, false);
    request.distance_batch_size_ = 2;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t count, float* distances) {
        max_batch_size = std::max(max_batch_size, count);
        for (uint64_t i = 0; i < count; ++i) {
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(max_batch_size <= request.distance_batch_size_);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() ==
            statistics["distance_evaluations"].GetUint64());
    REQUIRE_FALSE(statistics["complete"].GetBool());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] ==
                static_cast<float>(result.value()->GetIds()[i]));
    }

    auto invalid_batch_request = request;
    invalid_batch_request.distance_batch_size_ = 0;
    auto invalid_batch_size = index->SearchWithRequest(invalid_batch_request);
    REQUIRE_FALSE(invalid_batch_size.has_value());
    REQUIRE(invalid_batch_size.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto non_finite_request = request;
    non_finite_request.distance_batch_size_ = 1;
    non_finite_request.distance_batch_func_ = [](const int64_t*, uint64_t, float* distances) {
        distances[0] = std::numeric_limits<float>::quiet_NaN();
    };
    auto non_finite_score = index->SearchWithRequest(non_finite_request);
    REQUIRE_FALSE(non_finite_score.has_value());
    REQUIRE(non_finite_score.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto validation_request = request;
    validation_request.distance_batch_size_ = 1;
    validation_request.distance_batch_func_ = [](const int64_t*, uint64_t count, float* distances) {
        std::fill(distances, distances + count, 0.0F);
    };
    auto range_request = validation_request;
    range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    auto unsupported_range = index->SearchWithRequest(range_request);
    REQUIRE_FALSE(unsupported_range.has_value());
    REQUIRE(unsupported_range.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto parallel_request = validation_request;
    parallel_request.params_str_ = R"({"hgraph":{"ef_search":256,"parallelism":2}})";
    auto unsupported_parallel = index->SearchWithRequest(parallel_request);
    REQUIRE_FALSE(unsupported_parallel.has_value());
    REQUIRE(unsupported_parallel.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto brute_force_request = validation_request;
    brute_force_request.params_str_ = R"({"hgraph":{"ef_search":256,"brute_force_threshold":0.1}})";
    auto unsupported_brute_force = index->SearchWithRequest(brute_force_request);
    REQUIRE_FALSE(unsupported_brute_force.has_value());
    REQUIRE(unsupported_brute_force.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

static void
TestHGraphGetRawVector(const fixtures::HGraphTestIndexPtr& test_index,
                       const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                input.build.store_raw_vector = true;

                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Support Get Raw Vector",
                                "[ft][update][hgraph]",
                                TestHGraphGetRawVector)

static void
TestHGraphTune(const fixtures::HGraphTestIndexPtr& test_index,
               const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    const auto& test_cases = resource->tune_cases;

    bool is_tested_disable_future_tuning = false;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str1, base_quantization_str2] : test_cases) {
                fixtures::daily::Phase configuration_phase("Tune transition",
                                                           {{"metric", metric_type},
                                                            {"dim", dim},
                                                            {"from", base_quantization_str1},
                                                            {"to", base_quantization_str2}});
                INFO(
                    fmt::format("metric_type: {}, dim: {}, base_quantization_str1: {}, "
                                "base_quantization_str2: {}",
                                metric_type,
                                dim,
                                base_quantization_str1,
                                base_quantization_str2));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str1) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    continue;  // Skip invalid RaBitQ configurations
                }

                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput source{{metric_type, dim, base_quantization_str1},
                                        resource->base_count};
                source.build.graph_type = resource->graph_type;
                source.build.store_raw_vector = true;
                auto target = source;
                target.build.quantization_str = base_quantization_str2;
                const auto target_params =
                    HGraphTestIndex::GenerateHGraphBuildParametersString(target.build);

                auto index1 = source.Create(test_index->name);
                auto index2 = target.Create(test_index->name);
                auto dataset =
                    HGraphTestIndex::pool.GetDatasetAndCreate(source.build.dim,
                                                              source.base_count,
                                                              source.build.metric_type,
                                                              /*with_path=*/false,
                                                              /*valid_ratio=*/0.8,
                                                              source.build.extra_info_size,
                                                              /*id_shift=*/16,
                                                              "dense",
                                                              resource->query_count);
                TestIndex::TestBuildIndex(index1, dataset, true);

                if (not is_tested_disable_future_tuning) {
                    auto index3 = source.Create(test_index->name);
                    if (resource->sample) {
                        TestIndex::TestBuildIndex(index3, dataset, true);
                    } else {
                        // Daily already built these exact vectors. Restore an independent copy
                        // for the tuning flag contract instead of repeating the expensive build.
                        fixtures::daily::Phase phase("Tune snapshot restore");
                        auto snapshot = index1->Serialize();
                        REQUIRE(snapshot.has_value());
                        REQUIRE(index3->Deserialize(snapshot.value()).has_value());
                        REQUIRE(index3->GetNumElements() == index1->GetNumElements());
                        TestIndex::TestKnnSearch(index3, dataset, search_param, 0.7, true);
                    }
                    // set disable_future_tuning
                    auto set_result = index3->Tune(target_params, true);
                    REQUIRE(set_result.has_value());
                    REQUIRE(set_result.value());

                    set_result = index3->Tune(target_params, false);
                    REQUIRE(set_result.has_value());
                    REQUIRE_FALSE(set_result.value());
                    is_tested_disable_future_tuning = true;
                }

                // set index param
                auto set_result = index1->Tune(target_params);
                REQUIRE(set_result.has_value());
                REQUIRE(set_result.value());

                // serialize test
                TestIndex::TestSerializeFile(index1, index2, dataset, search_param, true);

                // PR tuning covers the transition and its restored searchable result. The
                // independent core suites already run the full general contract matrix.
                if (resource->sample) {
                    TestIndex::TestKnnSearch(index1, dataset, search_param, 0.7, true);
                    TestIndex::TestKnnSearch(index2, dataset, search_param, 0.7, true);
                } else {
                    HGraphTestIndex::TestGeneral(index1, dataset, search_param, 0.7);
                    HGraphTestIndex::TestGeneral(index2, dataset, search_param, 0.7);
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Tune", "[ft][search][hgraph]", TestHGraphTune)

TEST_CASE("HGraph Tune uses available codes", "[ft][search][hgraph][tune_codes]") {
    using namespace fixtures;

    constexpr int64_t dim = 32;
    constexpr int64_t base_count = 256;
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, "cosine");

    auto make_parameters = [&](const std::string& quantization, bool store_raw = false) {
        HGraphTestIndex::HGraphBuildParam build_param("cosine", dim, quantization);
        build_param.thread_count = 1;
        build_param.store_raw_vector = store_raw;
        return HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    };
    auto make_index = [&](const std::string& quantization, bool store_raw = false) {
        auto index =
            TestIndex::TestFactory("hgraph", make_parameters(quantization, store_raw), true);
        TestIndex::TestBuildIndex(index, dataset, true);
        return index;
    };
    auto require_fp32_accuracy = [&](const TestIndex::IndexPtr& index) {
        constexpr float tolerance = 2e-6F;
        const auto* queries = dataset->query_->GetFloat32Vectors();
        const auto* gt_ids = dataset->ground_truth_->GetIds();
        const auto* gt_distances = dataset->ground_truth_->GetDistances();
        for (int64_t i = 0; i < dataset->query_->GetNumElements(); ++i) {
            for (int64_t j = 0; j < dataset->top_k; ++j) {
                auto pos = i * dataset->top_k + j;
                auto result = index->CalcDistanceById(queries + i * dim, gt_ids[pos]);
                REQUIRE(result.has_value());
                REQUIRE(std::abs(result.value() - gt_distances[pos]) < tolerance);
            }
        }
    };

    SECTION("separate raw codes") {
        auto index = make_index("sq8,bf16", true);
        auto result = index->Tune(make_parameters("fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("precise fp32 codes") {
        auto index = make_index("bf16,fp32");
        auto result = index->Tune(make_parameters("fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("base fp32 codes") {
        auto index = make_index("fp32,bf16");
        auto result = index->Tune(make_parameters("fp32,fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("unloaded precise codes") {
        auto parsed = vsag::JsonType::Parse(make_parameters("fp32,fp32"));
        parsed[vsag::INDEX_PARAM]["ignore_reorder"].SetBool(true);
        auto parameters = parsed.Dump();

        auto index = TestIndex::TestFactory("hgraph", parameters, true);
        TestIndex::TestBuildIndex(index, dataset, true);
        auto binary_set = index->Serialize();
        REQUIRE(binary_set.has_value());

        auto reloaded = TestIndex::TestFactory("hgraph", parameters, true);
        auto deserialize_result = reloaded->Deserialize(binary_set.value());
        REQUIRE(deserialize_result.has_value());

        auto tune_result = reloaded->Tune(make_parameters("fp32,fp32"), true);
        REQUIRE(tune_result.has_value());
        REQUIRE(tune_result.value());
        require_fp32_accuracy(reloaded);
    }

    SECTION("force-removed codes still cover active ids") {
        auto parsed = vsag::JsonType::Parse(make_parameters("fp32"));
        parsed[vsag::INDEX_PARAM]["support_force_remove"].SetBool(true);
        auto parameters = parsed.Dump();

        auto index = TestIndex::TestFactory("hgraph", parameters, true);
        TestIndex::TestBuildIndex(index, dataset, true);

        auto remove_result =
            index->Remove(dataset->base_->GetIds()[0], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == 1);

        auto tune_result = index->Tune(make_parameters("bf16"), true);
        REQUIRE(tune_result.has_value());
        REQUIRE(tune_result.value());
    }

    SECTION("no usable codes") {
        auto index = make_index("sq8,bf16");
        auto result = index->Tune(make_parameters("bf16,bf16"));
        REQUIRE(result.has_value());
        REQUIRE_FALSE(result.value());
    }

    SECTION("no rebuild") {
        auto index = make_index("sq8,bf16");
        auto result = index->Tune(make_parameters("sq8"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
    }
}

TEST_CASE("(PR) HGraph Tune with ignore_reorder", "[ft][search][hgraph][pipnn][pr]") {
    using namespace fixtures;
    const HGraphBuildBlockLimit block_size;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 200;
    constexpr auto metric = "l2";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);

    const nlohmann::json common = {
        {"dtype", "float32"},
        {"metric_type", metric},
        {"dim", dim},
        {"index_param",
         {{"base_quantization_type", "fp32"},
          {"max_degree", 32},
          {"ef_construction", 100},
          {"build_thread_count", 0}}},
    };
    auto source = common;
    source["index_param"]["store_raw_vector"] = true;
    auto index =
        TestIndex::TestFactory("hgraph", WithHGraphGraphType(source.dump(), graph_type), true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto target = common;
    auto& reorder = target["index_param"];
    reorder["use_reorder"] = true;
    reorder["ignore_reorder"] = true;
    reorder["precise_quantization_type"] = "fp32";
    reorder["precise_io_type"] = "block_memory_io";
    const auto param2 = target.dump();

    auto tune_result = index->Tune(param2, true);
    REQUIRE(tune_result.has_value());
    REQUIRE(tune_result.value());

    auto base_range = index->GetMinAndMaxId();
    REQUIRE(base_range.has_value());

    int64_t query_id = dataset->base_->GetIds()[0];
    auto query_dataset = vsag::Dataset::Make();
    query_dataset->Dim(dim)
        ->NumElements(1)
        ->Ids(&query_id)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    std::string search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    vsag::SearchParam search_param_obj(false, search_param, nullptr, nullptr);
    auto search_result = index->KnnSearch(query_dataset, 5, search_param_obj);
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() > 0);
}

static void
TestHGraphODescentBuild(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = "odescent";
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph ODescent Build", "[ft][build][hgraph]", TestHGraphODescentBuild)

static void
TestHGraphMarkRemove(const fixtures::HGraphTestIndexPtr& test_index,
                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.support_remove = true;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestMarkRemoveIndex(index, dataset, search_param, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Mark Remove", "[ft][remove][hgraph]", TestHGraphMarkRemove)

static void
TestHGraphCompressedBuild(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                input.build.graph_storage = "compressed";
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Compressed Graph Build",
                                "[ft][build][hgraph]",
                                TestHGraphCompressedBuild)

static void
TestHGraphMerge(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                auto model = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                constexpr uint64_t partition_count = 5;
                auto ret = model->Train(dataset->base_);
                REQUIRE(ret.has_value() == true);
                auto merge_index =
                    TestIndex::TestMergeIndexWithSameModel(model, dataset, partition_count, true);
                HGraphTestIndex::TestGeneral(merge_index, dataset, search_param, recall);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Merge", "[ft][merge][hgraph]", TestHGraphMerge)

static void
TestHGraphAdd(const fixtures::HGraphTestIndexPtr& test_index,
              const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestAddIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            });
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Add", "[ft][build][hgraph]", TestHGraphAdd)

static void
TestHGraphNonstandardID(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr int64_t label_shift = 48;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(input.build.dim,
                                                                         input.base_count,
                                                                         input.build.metric_type,
                                                                         /*with_path=*/false,
                                                                         /*valid_ratio=*/0.8,
                                                                         /*extra_info_size=*/0,
                                                                         label_shift);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    TestIndex::TestAddIndex(index, dataset, true);
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                } else {
                    REQUIRE(index->CheckFeature(vsag::SUPPORT_BUILD));
                    TestIndex::TestBuildIndex(index, dataset, true);
                }
                // The test must store a label that cannot fit in a 32-bit ID.
                REQUIRE(dataset->base_->GetNumElements() > 1);
                const auto high_label = dataset->base_->GetIds()[1];
                REQUIRE(high_label == (int64_t{1} << label_shift));
                REQUIRE(index->CheckIdExist(high_label));
            }
        }
    }
}

TEST_CASE("HGraph Test NonstandardID", "[ft][build][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphNonstandardID(test_index, resource);
}

// See #3504 for the Nightly failure caused by omitting added labels from the oracle.
TEST_CASE("HGraph Duplicate filtered recall preserves slots for nearer labels",
          "[ft][hgraph][duplicate][pr][regression]") {
    using namespace fixtures;
    auto dataset = TestDataset::CreateTestDataset(4, 16, "l2");
    const int64_t ids[] = {0, 1, 2};
    const float vectors[] = {1, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0};
    const float query[] = {0, 0, 0, 0};
    const float top_k_distances[] = {0, 1};
    dataset->base_ =
        vsag::Dataset::Make()->Dim(4)->NumElements(3)->Ids(ids)->Float32Vectors(vectors)->Owner(
            false);
    dataset->filter_query_ =
        vsag::Dataset::Make()->Dim(4)->NumElements(1)->Float32Vectors(query)->Owner(false);
    dataset->filter_ground_truth_ =
        vsag::Dataset::Make()->Dim(2)->NumElements(1)->Distances(top_k_distances)->Owner(false);
    dataset->filter_function_ = [](int64_t) { return false; };
    dataset->top_k = 2;

    const std::vector<int64_t> aliases = {3, 4};
    const int64_t base_and_alias[] = {1, 3};
    const int64_t both_tied[] = {3, 4};
    auto result = vsag::Dataset::Make()->Dim(2)->Ids(base_and_alias)->Owner(false);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 2);
    result->Ids(both_tied);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 1);

    // Adding multiple labels of the nearest row can tighten the exact top-k cutoff.
    const float nearest_first[] = {0, 0, 0, 0, 1, 0, 0, 0, -1, 0, 0, 0};
    dataset->base_->Float32Vectors(nearest_first);
    result->Ids(base_and_alias);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 1);

    dataset->query_ = dataset->filter_query_;
    dataset->ground_truth_ = dataset->filter_ground_truth_;
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, false) == 1);

    // A strict filter can leave unused slots in the base-only oracle.
    const float partial_top_k[] = {1, -1};
    dataset->filter_ground_truth_->Distances(partial_top_k);
    dataset->filter_function_ = [](int64_t id) { return id != 1; };
    result->Dim(1);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 1);

    dataset->filter_function_ = [](int64_t id) { return id != 1 && id != 3; };
    result->Dim(2);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 2);

    dataset->filter_function_ = [](int64_t) { return true; };
    result->Dim(0);
    REQUIRE(dataset->CountDenseKnnHits(0, result, "l2", aliases, true) == 0);
}

static void
RunHGraphDuplicateChecks(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource,
                         const std::string& graph_storage,
                         bool run_full_search_checks,
                         bool run_serialize_check) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    for (const auto* duplicate_pos : {"prefix", "suffix", "middle"}) {
        for (auto metric_type : resource->metric_types) {
            for (auto raw_dim : resource->dims) {
                for (auto& [base_quantization_str, recall] : resource->test_cases) {
                    auto dim = raw_dim;
                    if (!SupportsHGraphDuplicateQuantizer(base_quantization_str)) {
                        continue;
                    }
                    INFO(fmt::format(
                        "metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}, "
                        "duplicate_pos: {}",
                        metric_type,
                        dim,
                        base_quantization_str,
                        recall,
                        duplicate_pos));
                    if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                        dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                        dim = fixtures::RABITQ_MIN_RACALL_DIM;
                    }
                    const HGraphBuildBlockLimit block_size;
                    HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                           resource->base_count};
                    input.build.graph_type = resource->graph_type;
                    input.build.support_duplicate = true;
                    input.build.graph_storage = graph_storage;
                    auto index = input.Create(test_index->name);
                    auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(
                        input.build.dim, input.base_count, input.build.metric_type);
                    const auto first_row_aliases =
                        TestIndex::TestBuildDuplicateIndex(index, dataset, duplicate_pos, true);
                    if (run_full_search_checks) {
                        const auto count_knn_hits = [&](uint64_t query,
                                                        const vsag::DatasetPtr& result) {
                            return dataset->CountDenseKnnHits(
                                query, result, metric_type, first_row_aliases, false);
                        };
                        TestIndex::TestKnnSearch(
                            index, dataset, search_param, recall, true, count_knn_hits);
                        // TODO(inabao): Fix knn search iter test
                        // TestIndex::TestKnnSearchIter(index, dataset, search_param, recall, true);
                        TestIndex::TestConcurrentKnnSearch(
                            index, dataset, search_param, recall, true, count_knn_hits);
                        // Range checks use base-only radius ground truth. They can undercount
                        // eligible appended aliases and need a separate radius-based oracle.
                        TestIndex::TestRangeSearch(index, dataset, search_param, recall, 10, true);
                        TestIndex::TestRangeSearch(
                            index, dataset, search_param, recall / 2.0, 5, true);
                        TestIndex::TestFilterSearch(
                            index,
                            dataset,
                            search_param,
                            recall,
                            true,
                            true,
                            [&](uint64_t query, const vsag::DatasetPtr& result) {
                                return dataset->CountDenseKnnHits(
                                    query, result, metric_type, first_row_aliases, true);
                            });
                        TestIndex::TestCheckIdExist(index, dataset);
                        // Duplicate indexes can retain lossy codes without FP32 originals.
                        // Check stored-distance consistency for every configuration, while
                        // retaining exact-oracle coverage when FP32 storage is available.
                        TestIndex::TestStoredDistanceConsistency(index, dataset);
                        if (base_quantization_str.find("fp32") != std::string::npos) {
                            TestIndex::TestCalcDistanceById(index, dataset);
                            TestIndex::TestBatchCalcDistanceById(index, dataset);
                        }
                        TestIndex::TestGetRawVectorByIds(index, dataset);
                        TestIndex::TestMultiQueryBatchCalcDistanceById(index, dataset);
                        TestIndex::TestSearchAllocator(
                            index, dataset, search_param, recall, true, count_knn_hits);
                    }
                    if (run_serialize_check) {
                        auto index2 = input.Create(test_index->name);
                        TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                    }
                }
            }
        }
    }
}

static void
TestHGraphDuplicate(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    RunHGraphDuplicateChecks(test_index, resource, "flat", true, true);
}

static void
TestHGraphDuplicateSerializeCompressed(const fixtures::HGraphTestIndexPtr& test_index,
                                       const fixtures::HGraphResourcePtr& resource) {
    RunHGraphDuplicateChecks(test_index, resource, "compressed", false, true);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Duplicate",
                                "[ft][build][hgraph][duplicate]",
                                TestHGraphDuplicate)

TEST_CASE("(PR) HGraph Duplicate Serialize Compressed",
          "[ft][build][duplicate][serialize][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphDuplicateSerializeCompressed(test_index, resource);
}

TEST_CASE("(PR) HGraph Duplicate Serialize Compressed PiPNN",
          "[ft][build][duplicate][serialize][hgraph][pipnn][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetPiPNNResource(fixtures::budget::CurrentCaseIdentity(__FILE__));
    TestHGraphDuplicateSerializeCompressed(test_index, resource);
}

static void
TestHGraphSearchWithDirtyVector(const fixtures::HGraphTestIndexPtr& test_index,
                                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        auto dataset = HGraphTestIndex::pool.GetNanDataset(metric_type);
        const auto dim = static_cast<int64_t>(dataset->dim_);

        for (auto& [base_quantization_str, recall] : resource->test_cases) {
            INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                             metric_type,
                             dim,
                             base_quantization_str,
                             recall));
            if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                continue;  // Skip invalid RaBitQ configurations
            }
            const HGraphBuildBlockLimit block_size;
            HGraphBuildInput input{{metric_type, dim, base_quantization_str}, resource->base_count};
            input.build.graph_type = resource->graph_type;
            auto index = input.Create(test_index->name);
            TestIndex::TestBuildIndex(index, dataset, true);
            TestIndex::TestSearchWithDirtyVector(index, dataset, search_param, true);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search with Dirty Vector",
                                "[ft][search][hgraph]",
                                TestHGraphSearchWithDirtyVector)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search with Sparse Vector",
                             "[ft][concurrent][hgraph]") {
    constexpr int64_t dim = 128;
    constexpr auto metric = "ip";
    constexpr auto sparse_encoding = "sparse";
    constexpr auto min_recall = 1.0F;
    INFO(fmt::format("metric_type: {}", metric));
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, dim, 0.8);
    const auto search_param = fmt::format(fixtures::search_param_tmp, 100, false);
    const HGraphBuildBlockLimit block_size;
    HGraphBuildInput input{{metric, dim, sparse_encoding}, base_count};
    input.build.data_type = sparse_encoding;
    auto index = input.Create(name);
    TestConcurrentAdd(index, dataset, true);
    TestGeneral(index, dataset, search_param, min_recall);
    auto index2 = input.Create(name);
    TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
}

static void
TestHGraphConcurrentAdd(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildBlockLimit block_size;

                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestConcurrentAdd(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Concurrent Add",
                     "[ft][build][concurrent][hgraph]",
                     TestHGraphConcurrentAdd)

static void
TestHGraphConcurrentAddSearchRemove(const fixtures::HGraphTestIndexPtr& test_index,
                                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    const HGraphBuildBlockLimit block_size;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.support_remove = true;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestConcurrentAddSearchRemove(index, dataset, search_param, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Concurrent Add Search Remove",
                                "[ft][build][concurrent][hgraph]",
                                TestHGraphConcurrentAddSearchRemove)

static void
TestHGraphSerialize(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                auto index2 = input.Create(test_index->name);
                TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                index2 = input.Create(test_index->name);
                TestIndex::TestSerializeBinarySet(index, index2, dataset, search_param, true);
                index2 = input.Create(test_index->name);
                TestIndex::TestSerializeReaderSet(
                    index, index2, dataset, search_param, test_index->name, true);
                index2 = input.Create(test_index->name);
                TestIndex::TestSerializeWriteFunc(index, index2, dataset, search_param, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Serialize File",
                                "[ft][serialize][hgraph][serialization]",
                                TestHGraphSerialize)

TEST_CASE("HGraph Chunked Serialize And Parallel Deserialize",
          "[ft][serialize][parallel_deserialize][hgraph][pr]") {
    using namespace fixtures;

    HGraphBuildInput input{{"l2", 16, "fp32"}, 100};
    input.build.thread_count = 4;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(input.build);
    const auto dataset = input.MakeDataset();

    auto delegate = vsag::Engine::CreateThreadPool(4);
    REQUIRE(delegate.has_value());
    auto counting_pool = std::make_shared<CountingThreadPool>(delegate.value());
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    vsag::Resource resource(allocator, counting_pool);
    vsag::Engine engine(&resource);

    auto index = engine.CreateIndex(HGraphTestIndex::name, param);
    REQUIRE(index.has_value());
    TestIndex::TestBuildIndex(index.value(), dataset, true);

    constexpr uint64_t chunk_size = 512;

    SECTION("plain frames") {
        ChunkedBufferWriter writer;
        REQUIRE(index.value()->Serialize(writer, chunk_size).has_value());

        auto restored = engine.CreateIndex(HGraphTestIndex::name, param);
        REQUIRE(restored.has_value());
        ChunkedBufferReader reader(std::move(writer.bytes_));
        const auto submissions_before = counting_pool->Submissions();
        REQUIRE(restored.value()->ParallelDeserialize(reader).has_value());
        REQUIRE(counting_pool->Submissions() > submissions_before);
        REQUIRE(restored.value()->GetNumElements() == index.value()->GetNumElements());
        RequireHGraphSearchMatches(index.value(), restored.value(), dataset);
    }

    SECTION("compressed frames") {
        FramedChunkedBufferWriter writer;
        REQUIRE(index.value()->Serialize(writer, chunk_size).has_value());
        REQUIRE(writer.frame_count_ > 10);

        auto restored = engine.CreateIndex(HGraphTestIndex::name, param);
        REQUIRE(restored.has_value());
        FramedChunkedBufferReader reader(std::move(writer.bytes_));
        const auto submissions_before = counting_pool->Submissions();
        REQUIRE(restored.value()->ParallelDeserialize(reader).has_value());
        REQUIRE(counting_pool->Submissions() > submissions_before);
        REQUIRE(restored.value()->GetNumElements() == index.value()->GetNumElements());
        RequireHGraphSearchMatches(index.value(), restored.value(), dataset);
    }
}

TEST_CASE("HGraph Serialize Streaming", "[ft][serialize][hgraph][streaming][pipnn]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    HGraphBuildInput input{{"l2", 16, "fp32"}, 100};
    input.build.graph_type = graph_type;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);

    auto index2 = input.Create(HGraphTestIndex::name);
    std::stringstream deserialize_stream(bytes);
    auto deserialize_result = index2->DeserializeStreaming(deserialize_stream);
    REQUIRE(deserialize_result.has_value());
    REQUIRE(index2->GetNumElements() == index->GetNumElements());

    std::stringstream load_stream(bytes);
    auto load_result = vsag::Index::Load(load_stream, "{}");
    REQUIRE(load_result.has_value());
    auto index3 = load_result.value();
    REQUIRE(index3->GetNumElements() == index->GetNumElements());

    auto query = get_one_query(dataset->query_, 0);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr int64_t topk = 10;
    auto result = index->KnnSearch(query, topk, search_param);
    auto result2 = index2->KnnSearch(query, topk, search_param);
    auto result3 = index3->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result2.has_value());
    REQUIRE(result3.has_value());
    REQUIRE(result.value()->GetDim() == result2.value()->GetDim());
    REQUIRE(result.value()->GetDim() == result3.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == result2.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result2.value()->GetDistances()[i]);
        REQUIRE(result.value()->GetIds()[i] == result3.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result3.value()->GetDistances()[i]);
    }
}

TEST_CASE("HGraph streaming Load applies IO parameters",
          "[ft][serialize][hgraph][streaming][pipnn]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    HGraphBuildInput input{{"l2", 128, "rabitq,sq8,block_memory_io,32,3"}, 200};
    input.build.graph_type = graph_type;
    input.build.graph_storage = "compressed";
    input.build.thread_count = 1;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto bytes = stream.str();

    auto precise_path = HGraphTestIndex::dir.GenerateRandomFile(false);
    auto load_param =
        fmt::format(R"({{"precise_io_type":"buffer_io","precise_file_path":"{}"}})", precise_path);
    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, load_param);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->GetNumElements() == index->GetNumElements());

    std::stringstream invalid_load_stream(bytes);
    REQUIRE_FALSE(
        vsag::Index::Load(invalid_load_stream, R"({"precise_io_type":"invalid_io"})").has_value());
}

TEST_CASE("HGraph streaming serialization compatibility",
          "[ft][serialize][hgraph][streaming][compatibility]") {
    SECTION("accepts newer minor version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = SetStreamingMinorVersion(fixture.bytes, 7);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("rejects unsupported major version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = SetStreamingMajorVersion(fixture.bytes, 2);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("skips unknown non-critical block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, false);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("skips unknown non-critical block with unsupported version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, false, 99);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("rejects unknown critical block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, true);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects unsupported critical block version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes =
            SetStreamingBlockVersion(fixture.bytes, vsag::StreamSerializationTag::BASE_CODES, 99);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing required block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::BOTTOM_GRAPH);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing conditional high precision block") {
        auto fixture = MakeHGraphStreamingFixture(StreamingCodes::Reordered);
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::HIGH_PRECISION_CODES);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing deduplicated code slot map") {
        auto fixture = MakeHGraphStreamingFixture(StreamingCodes::Deduplicated);
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects a code slot map in a non-deduplicated stream") {
        auto deduplicated = MakeHGraphStreamingFixture(StreamingCodes::Deduplicated);
        const auto map_block = vsag::test::FindStreamingBlock(
            deduplicated.bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
        const auto map_bytes = deduplicated.bytes.substr(
            static_cast<uint64_t>(map_block.header_offset),
            static_cast<uint64_t>(vsag::test::STREAM_BLOCK_HEADER_SIZE + map_block.payload_size));

        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = fixture.bytes;
        const auto section_end =
            vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::SECTION_END);
        bytes.insert(static_cast<uint64_t>(section_end.header_offset), map_bytes);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }
}

static void
TestHGraphReaderIO(const fixtures::HGraphTestIndexPtr& test_index,
                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (!SupportsHGraphReaderQuantizer(metric_type, dim, base_quantization_str)) {
                    continue;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                auto reader_input = input;
                if (base_quantization_str.find(',') != std::string::npos) {
                    reader_input.build.quantization_str += ",reader_io";
                }
                auto index2 = reader_input.Create(test_index->name);
                TestIndex::TestSerializeReaderSet(
                    index, index2, dataset, search_param, test_index->name, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Reader IO", "[ft][serialize][hgraph]", TestHGraphReaderIO)

static void
TestHGraphClone(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 32;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestClone(index, dataset, search_param);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Clone", "[ft][clone][hgraph]", TestHGraphClone)

static void
TestHGraphExportModel(const fixtures::HGraphTestIndexPtr& test_index,
                      const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto index2 = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestExportModel(index, index2, dataset, search_param);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Export Model",
                                "[ft][export][hgraph]",
                                TestHGraphExportModel)

static void
TestHGraphRandomAllocator(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr uint32_t allocator_seed = 1544291908U;
    RandomAllocator allocator(allocator_seed);
    CAPTURE(allocator_seed, resource->graph_type);
    const auto rows = [](const vsag::DatasetPtr& base, int64_t first, int64_t count) {
        const auto dim = base->GetDim();
        return vsag::Dataset::Make()
            ->Dim(dim)
            ->NumElements(count)
            ->Ids(base->GetIds() + first)
            ->Paths(base->GetPaths() + first)
            ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
            ->Owner(false);
    };
    const auto create = [&](const HGraphBuildInput& input, vsag::Allocator& alloc) {
        auto build = input.build;
        build.thread_count = 1;
        build.graph_type = resource->graph_type;
        return vsag::Factory::CreateIndex(
            test_index->name, HGraphTestIndex::GenerateHGraphBuildParametersString(build), &alloc);
    };
    ForEachHGraphCase(resource,
                      resource->test_cases,
                      [&](const auto& metric, int dim, const auto& quantizer, float) {
                          const HGraphBuildBlockLimit block_size;
                          const HGraphBuildInput input{{metric, dim, quantizer},
                                                       resource->base_count};
                          const auto created = create(input, allocator);
                          if (not created.has_value()) {
                              REQUIRE(created.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                              return;
                          }
                          const auto dataset = input.MakeDataset();
                          const auto& base = dataset->base_;
                          const auto count = base->GetNumElements();
                          const auto halfway = count / 2;
                          const auto& index = created.value();
                          const auto built = index->Build(rows(base, 0, halfway));
                          if (not built.has_value()) {
                              REQUIRE(built.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                              return;
                          }
                          REQUIRE(index->GetNumElements() == halfway);
                          for (int64_t row = halfway; row < count; ++row) {
                              const auto added = index->Add(rows(base, row, 1));
                              if (not added.has_value()) {
                                  REQUIRE(added.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                                  break;
                              }
                              REQUIRE(added.value().empty());
                              REQUIRE(index->GetNumElements() == row + 1);
                          }
                      });

    // The fault run can stop before Add, so verify continuation independently.
    const HGraphBuildBlockLimit block_size;
    const HGraphBuildInput control{{"l2", 16, "fp32"}, 64};
    const auto dataset = control.MakeDataset();
    const auto& base = dataset->base_;
    const auto count = base->GetNumElements();
    const auto halfway = count / 2;
    MemoryRecordAllocator recording;
    {
        auto created = create(control, recording);
        REQUIRE(created.has_value());
        const auto& index = created.value();
        REQUIRE(index->Build(rows(base, 0, halfway)).has_value());
        REQUIRE(index->GetNumElements() == halfway);
        const auto added = index->Add(rows(base, halfway, count - halfway));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        REQUIRE(index->GetNumElements() == count);
        REQUIRE(index->CheckIdExist(base->GetIds()[count - 1]));
        REQUIRE(recording.GetCurrentMemory() > 0);
    }
    REQUIRE(recording.GetCurrentMemory() == 0);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build & ContinueAdd Test With Random Allocator",
                                "[ft][build][hgraph]",
                                TestHGraphRandomAllocator)

static void
TestHGraphDuplicateBuild(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (const auto* graph_storage : {"flat", "compressed"}) {
        for (auto metric_type : resource->metric_types) {
            for (auto raw_dim : resource->dims) {
                for (auto& [base_quantization_str, recall] : resource->test_cases) {
                    auto dim = raw_dim;
                    INFO(fmt::format(
                        "metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                        metric_type,
                        dim,
                        base_quantization_str,
                        recall));
                    if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                        dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                        dim = fixtures::RABITQ_MIN_RACALL_DIM;
                    }
                    const HGraphBuildBlockLimit block_size;

                    HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                           resource->base_count};
                    input.build.support_duplicate = true;
                    input.build.graph_storage = graph_storage;
                    input.build.graph_type = resource->graph_type;
                    auto index = input.Create(test_index->name);
                    auto dataset = input.MakeDataset();
                    TestIndex::TestDuplicateAdd(index, dataset);
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Duplicate Build",
                                "[ft][build][duplicate][hgraph]",
                                TestHGraphDuplicateBuild)

static void
TestHGraphEstimateMemoryAndGetMemoryUsage(const fixtures::HGraphTestIndexPtr& test_index,
                                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr uint64_t extra_info_size = 64;
    const auto estimate_count = resource->base_count;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str}, estimate_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                const auto params =
                    HGraphTestIndex::GenerateHGraphBuildParametersString(input.build);
                auto dataset = input.MakeDataset();
                TestIndex::TestEstimateMemory(test_index->name, params, dataset);
                TestIndex::TestGetMemoryUsage(test_index->name, params, dataset);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Estimate Memory And Get Memory Usage",
                                "[ft][memory][hgraph]",
                                TestHGraphEstimateMemoryAndGetMemoryUsage)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph ELP Optimizer",
                             "[ft][build][hgraph]") {
    fixtures::logger::LoggerReplacer _;
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);

    auto metric_type = fixtures::RandomSelect<std::string>({"l2", "ip", "cosine"})[0];
    INFO(fmt::format("metric_type: {}", metric_type));

    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "use_elp_optimizer": {},
            "base_quantization_type": "sq4_uniform",
            "max_degree": 64,
            "ef_construction": 200,
            "precise_quantization_type": "fp32",
            "ignore_reorder": true
        }}
    }}
    )";

    constexpr int64_t dim = 128;
    constexpr int64_t base_count = 100;
    const HGraphBuildBlockLimit block_size;
    auto base = pool.GetDatasetAndCreate(dim, base_count, metric_type);
    for (const bool use_elp_optimizer : {false, true}) {
        CAPTURE(use_elp_optimizer);
        const auto params = fmt::format(parameter_temp, metric_type, dim, use_elp_optimizer);
        auto index = TestFactory(name, params, true);
        REQUIRE(index->CheckFeature(vsag::SUPPORT_BUILD));
        TestBuildIndex(index, base);
    }
}

static void
TestHGraphIgnoreReorder(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr auto parameter_temp_reorder = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "base_quantization_type": "sq8",
            "max_degree": 96,
            "ef_construction": 400,
            "precise_quantization_type": "fp32",
            "graph_type": "{}",
            "ignore_reorder": true
        }}
    }}
    )";
    float recall = 0.95;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            INFO(fmt::format("metric_type: {}, dim: {}, recall: {}", metric_type, dim, recall));
            const HGraphBuildBlockLimit block_size;
            auto dataset =
                HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
            std::string param =
                fmt::format(parameter_temp_reorder, metric_type, dim, resource->graph_type);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            TestIndex::TestBuildIndex(index, dataset);
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Ignore Reorder",
                                "[ft][search][hgraph]",
                                TestHGraphIgnoreReorder)

static void
TestHGraphSearchDisableReorder(const fixtures::HGraphTestIndexPtr& test_index,
                               const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr const char* search_param_tmp_disable_reorder = R"({{
            "hgraph": {{
                "ef_search": 200,
                "enable_reorder": {}
            }}
        }})";

    const auto search_param_with_reorder = fmt::format(search_param_tmp_disable_reorder, true);
    const auto search_param_without_reorder = fmt::format(search_param_tmp_disable_reorder, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            auto base_quantization_str = "sq4_uniform,fp32";
            float recall_with_reorder = 0.95F;
            float recall_without_reorder = 0.75F;
            INFO(
                fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                            "recall_with_reorder: {}, recall_without_reorder: {}",
                            metric_type,
                            dim,
                            base_quantization_str,
                            recall_with_reorder,
                            recall_without_reorder));
            const HGraphBuildBlockLimit block_size;
            HGraphBuildInput input{{metric_type, dim, base_quantization_str}, resource->base_count};
            input.build.graph_type = resource->graph_type;
            auto index = input.Create(test_index->name);
            auto dataset = input.MakeDataset();
            TestIndex::TestBuildIndex(index, dataset, true);
            auto recall_result_with_reorder = TestIndex::TestKnnSearch(
                index, dataset, search_param_with_reorder, recall_with_reorder, true);
            auto recall_result_without_reorder = TestIndex::TestKnnSearch(
                index, dataset, search_param_without_reorder, recall_without_reorder, true);
            auto iter_recall_result_with_reorder = TestIndex::TestKnnSearchIter(
                index, dataset, search_param_with_reorder, recall_with_reorder, true);
            auto iter_recall_result_without_reorder = TestIndex::TestKnnSearchIter(
                index, dataset, search_param_without_reorder, recall_without_reorder, true);
            REQUIRE(recall_result_with_reorder > recall_result_without_reorder);
            REQUIRE(iter_recall_result_with_reorder > iter_recall_result_without_reorder);
            RequireRangeSearchDisableReorderChangesResult(
                index, dataset, search_param_with_reorder, search_param_without_reorder);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search Disable Reorder",
                                "[ft][search][hgraph]",
                                TestHGraphSearchDisableReorder)

static void
TestHGraphWithExtraInfo(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 256;
    auto search_ex_filter_param = fmt::format(fixtures::search_param_tmp, 500, true);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestBuildAndSearch(index, dataset, search_param, recall);
                TestIndex::TestKnnSearchIter(index, dataset, search_param, recall, true);
                TestIndex::TestRangeSearch(index, dataset, search_param, recall, 10, true);
                TestIndex::TestGetExtraInfoById(index, dataset, extra_info_size);
                TestIndex::TestKnnSearchExFilter(
                    index, dataset, search_ex_filter_param, recall, true);
                TestIndex::TestUpdateExtraInfo(index, dataset, extra_info_size);
                TestIndex::TestKnnSearchExFilter(
                    index, dataset, search_ex_filter_param, recall, true);
                TestIndex::TestKnnSearchIter(
                    index, dataset, search_ex_filter_param, recall, true, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph With Extra Info",
                                "[ft][search][hgraph]",
                                TestHGraphWithExtraInfo)

static void
TestHGraphSearchOverTime(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    constexpr const char* search_param = R"({
            "hgraph": {
                "ef_search": 200,
                "timeout_ms": 5.0
            }
        })";
    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestSearchOvertime(index, dataset, search_param);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search Over Time",
                                "[ft][search][hgraph]",
                                TestHGraphSearchOverTime)

static void
TestHGraphDiskIOType(const fixtures::HGraphTestIndexPtr& test_index,
                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    float recall = 0.98;
    ForEachHGraphDiskIOCase(
        resource,
        [&](const auto& metric_type,
            int dim,
            const auto& memory_io_str,
            const auto& disk_io_str,
            const auto& graph_io_type) {
            fixtures::daily::Phase configuration_phase("Disk tuple",
                                                       {{"metric", metric_type},
                                                        {"dim", dim},
                                                        {"memory", memory_io_str},
                                                        {"disk", disk_io_str},
                                                        {"graph_io", graph_io_type}});
            INFO(fmt::format(
                "metric_type: {}, dim: {}, memory_io_str: {}, disk_io_str: {}, graph_io_type: {}",
                metric_type,
                dim,
                memory_io_str,
                disk_io_str,
                graph_io_type));
            const HGraphBuildBlockLimit block_size;
            HGraphBuildInput source{{metric_type, dim, memory_io_str}, resource->base_count};
            source.build.graph_type = resource->graph_type;
            auto index = source.Create(test_index->name);
            auto dataset = source.MakeDataset();
            TestIndex::TestBuildIndex(index, dataset, true);
            auto restored = source;
            restored.build.quantization_str = disk_io_str;
            restored.build.graph_io_type = graph_io_type;
            auto disk_index = restored.Create(test_index->name);
            TestIndex::TestSerializeFile(index, disk_index, dataset, search_param, true);
            HGraphTestIndex::TestGeneral(disk_index, dataset, search_param, recall);
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Disk IO Type Index",
                                "[ft][serialize][hgraph]",
                                TestHGraphDiskIOType)

TEST_CASE("HGraph Concurrent Read Write", "[ft][concurrent][hgraph]") {
    constexpr uint32_t op_num = 10000;
    constexpr uint32_t dim = 128;
    constexpr uint32_t top_k = 5;
    constexpr float read_ratio = 0.8F;
    constexpr uint32_t thread_num = 5;
    constexpr uint32_t seed = 424242;

    std::vector<std::vector<float>> dataset;
    dataset.reserve(op_num);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-10.0, 10.0);
    for (uint32_t i = 0; i < op_num; ++i) {
        std::vector<float> vector_data;
        vector_data.reserve(dim);
        for (uint32_t j = 0; j < dim; ++j) {
            vector_data.emplace_back(dist(rng));
        }
        dataset.emplace_back(std::move(vector_data));
    }

    std::string search_params = R"({
        "hgraph": {
          "ef_search": 100
        }
    })";

    const auto hgraph_params = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "base_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 100,
            "alpha":1.2,
            "use_reorder": false
        }}
    }})",
                                           dim);
    auto build_res = vsag::Factory::CreateIndex("hgraph", hgraph_params);
    REQUIRE(build_res.has_value());
    auto vsag_index = std::move(build_res.value());

    std::atomic<uint32_t> actual_read_num{0};
    std::atomic<uint32_t> actual_write_num{0};
    constexpr uint32_t expect_read_num = op_num * read_ratio;
    constexpr uint32_t expect_write_num = op_num - expect_read_num;
    std::atomic<uint32_t> successful_reads{0};
    std::atomic<uint32_t> successful_writes{0};

    auto test_func = [&](uint32_t worker) {
        // Decide whether each operation is a write or a read.
        std::mt19937 gen(seed + 1 + worker);
        std::uniform_real_distribution<float> dist(0.0, 1.0);

        uint32_t local_read_num{0};
        uint32_t local_write_num{0};

        auto write_func = [&]() {
            uint32_t old_value = actual_write_num.fetch_add(1);
            if (old_value >= expect_write_num) {
                return;
            }

            int64_t vec_id = static_cast<int64_t>(old_value);
            auto base = vsag::Dataset::Make();
            base->NumElements(1)
                ->Dim(dim)
                ->Ids(&vec_id)
                ->Float32Vectors(dataset[old_value].data())
                ->Owner(false);

            // Add one vector to the graph index.
            auto res = vsag_index->Add(base);
            if (!res.has_value()) {
                std::cout << "put error: " << res.error().message << std::endl;
            } else if (res.value().empty()) {
                ++local_write_num;
            }
        };

        auto read_func = [&]() {
            uint32_t old_value = actual_read_num.fetch_add(1);
            if (old_value >= expect_read_num) {
                return;
            }

            auto query = vsag::Dataset::Make();
            query->NumElements(1)
                ->Dim(dim)
                ->Float32Vectors(dataset[old_value].data())
                ->Owner(false);

            // Do knn search.
            auto res = vsag_index->KnnSearch(query, top_k, search_params);
            if (!res.has_value()) {
                std::cout << "query error: " << res.error().message << std::endl;
            } else {
                ++local_read_num;
            }
        };

        while (true) {
            if (actual_read_num >= expect_read_num && actual_write_num >= expect_write_num) {
                break;
            }

            if (actual_read_num >= expect_read_num) {
                write_func();
            } else if (actual_write_num >= expect_write_num) {
                read_func();
            } else if (dist(gen) > read_ratio) {
                write_func();
            } else {
                read_func();
            }
        }
        successful_reads += local_read_num;
        successful_writes += local_write_num;
    };

    std::vector<std::thread> threads;
    threads.reserve(thread_num);
    for (uint32_t i = 0; i < thread_num; ++i) {
        threads.emplace_back(test_func, i);
    }

    for (auto& thread : threads) {
        thread.join();
    }
    // Catch2 assertions run only on the test thread, after all operations finish.
    REQUIRE(successful_reads.load() == expect_read_num);
    REQUIRE(successful_writes.load() == expect_write_num);
    REQUIRE(vsag_index->GetNumElements() == expect_write_num);
}

// Tests for hops_limit search parameter
static void
TestHGraphHopsLimit(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;

    // Test with valid hops_limit (> ef_search)
    constexpr static const char* search_param_with_hops_limit = R"({
        "hgraph": {
            "ef_search": 30,
            "hops_limit": 100
        }
    })";

    // Test with invalid hops_limit (<= ef_search) - should warn and ignore
    constexpr static const char* search_param_invalid_hops_limit = R"({
        "hgraph": {
            "ef_search": 100,
            "hops_limit": 50
        }
    })";

    // Test without hops_limit (default behavior)
    constexpr static const char* search_param_without_hops_limit = R"({
        "hgraph": {
            "ef_search": 30
        }
    })";

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestBuildIndex(index, dataset, true);

                // Test with valid hops_limit - should work normally
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_with_hops_limit, recall * 0.9, true);

                // Test without hops_limit - should work normally
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_without_hops_limit, recall, true);

                // Test with invalid hops_limit - should warn but still work
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_invalid_hops_limit, recall, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Hops Limit", "[ft][search][hgraph]", TestHGraphHopsLimit)

static void
TestHGraphReverseEdges(const fixtures::HGraphTestIndexPtr& test_index,
                       const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(search_param_tmp, 100, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& test_case : resource->test_cases) {
                auto dim = raw_dim;
                const auto& base_quantization_str = test_case.first;
                const auto& recall = test_case.second;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.thread_count = 1;
                input.build.graph_type = resource->graph_type;
                auto param_json = vsag::JsonType::Parse(
                    HGraphTestIndex::GenerateHGraphBuildParametersString(input.build));
                auto index_param = param_json["index_param"];
                index_param[vsag::HGRAPH_USE_REVERSE_EDGES].SetBool(true);
                const auto mapped = vsag::HGraph::map_hgraph_param(index_param);
                REQUIRE(mapped[vsag::GRAPH_KEY][vsag::HGRAPH_USE_REVERSE_EDGES_KEY].GetBool());
                const auto param = param_json.Dump();
                REQUIRE(vsag::JsonType::Parse(param)["index_param"][vsag::HGRAPH_USE_REVERSE_EDGES]
                            .GetBool());

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = input.MakeDataset();
                // #3435: Serialize the same graph after checking its pre-round-trip recall.
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);

                fixtures::TempDir dir("hgraph_reverse_edge");
                const auto path = dir.GenerateRandomFile();
                {
                    fixtures::daily::Phase serialize_phase("Serialize");
                    std::ofstream out_file(path, std::ios::binary);
                    REQUIRE(out_file.is_open());
                    REQUIRE(index->Serialize(out_file).has_value());
                }

                auto deserialized_index = TestIndex::TestFactory(test_index->name, param, true);
                {
                    fixtures::daily::Phase deserialize_phase("Deserialize");
                    std::ifstream in_file(path, std::ios::binary);
                    REQUIRE(in_file.is_open());
                    REQUIRE(deserialized_index->Deserialize(in_file).has_value());
                }
                TestIndex::TestKnnSearch(deserialized_index, dataset, search_param, recall, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Reverse Edges",
                                "[ft][build][hgraph]",
                                TestHGraphReverseEdges)

TEST_CASE("(PR) HGraph threshold iterator consumes rejected pages",
          "[ft][hgraph][threshold][iterator][pipnn][pr]") {
    constexpr int64_t dim = 1;
    constexpr int64_t base_count = 32;
    std::string params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":64,"use_reorder":false}
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    auto created =
        vsag::Factory::CreateIndex("hgraph", fixtures::WithHGraphGraphType(params, graph_type));
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors(base_count);
    std::vector<int64_t> ids(base_count);
    for (int64_t i = 0; i < base_count; ++i) {
        vectors[i] = static_cast<float>(i);
        ids[i] = i;
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    float query_value = 0.0F;
    query->NumElements(1)->Dim(dim)->Float32Vectors(&query_value)->Owner(false);

    vsag::IteratorContext* iter_ctx = nullptr;
    const auto search_params = R"({"hgraph":{"ef_search":8},"threshold":-1.0})";
    auto first =
        index->KnnSearch(query, 1, search_params, vsag::FilterPtr(nullptr), iter_ctx, false);
    const std::unique_ptr<vsag::IteratorContext> context(iter_ctx);
    REQUIRE(first.has_value());
    REQUIRE(first.value()->GetDim() == 0);
    auto* filter_ctx = dynamic_cast<vsag::IteratorFilterContext*>(context.get());
    REQUIRE(filter_ctx != nullptr);
    REQUIRE(filter_ctx->GetDiscardElementNum() == 0);
}

TEST_CASE("HGraph returns finite duplicate labels at the entry point within ef",
          "[ft][hgraph][duplicate]") {
    // Mirror of the non-finite case: the entry point's duplicate labels must be expanded when its
    // own distance is finite as well.
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false,"support_duplicate":true,
        "deduplicate_storage":true}
    })";
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    constexpr int64_t dim = 1;
    constexpr float shared_value = 0.5F;
    const std::vector<int64_t> ids = {10, 20};
    const auto label_count = static_cast<int64_t>(ids.size());
    const std::vector<float> vectors(label_count * dim, shared_value);
    auto base = vsag::Dataset::Make();
    base->NumElements(label_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = shared_value;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(&query_vector)->Owner(false);
    for (const int64_t thread_count : {1, 2}) {
        const auto search_params =
            fmt::format(R"({{"hgraph":{{"ef_search":{},"parallel_search_thread_count":{}}}}})",
                        label_count,
                        thread_count);
        auto result = index->KnnSearch(query, label_count, search_params);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == label_count);
        std::set<int64_t> result_ids(result.value()->GetIds(),
                                     result.value()->GetIds() + result.value()->GetDim());
        REQUIRE(result_ids == std::set<int64_t>{10, 20});
        REQUIRE(result.value()->GetDistances()[0] <= 1e-6F);
        REQUIRE(result.value()->GetDistances()[1] <= 1e-6F);
    }
}

namespace {

class ConcurrentTuneScenario {
public:
    explicit ConcurrentTuneScenario(const std::string& graph_type)
        : vectors_(num_vectors * dim), ids_(num_vectors) {
        auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        for (uint32_t i = 0; i < num_vectors; ++i) {
            ids_[i] = static_cast<int64_t>(i);
            for (uint32_t j = 0; j < dim; ++j) {
                vectors_[i * dim + j] = dist(rng);
            }
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(num_vectors)
            ->Dim(dim)
            ->Ids(ids_.data())
            ->Float32Vectors(vectors_.data())
            ->Owner(false);
        auto index = vsag::Factory::CreateIndex(
            "hgraph", fixtures::WithHGraphGraphType(Parameters(false, true), graph_type));
        REQUIRE(index.has_value());
        index_ = index.value();
        REQUIRE(index_->Build(base).has_value());
        query_.assign(vectors_.begin(), vectors_.begin() + dim);
    }

    void
    ReadBatch() const {
        (void)index_->CalcDistancesById(query_.data(), batch_ids_.data(), batch_ids_.size());
    }

    void
    ReadSingle() const {
        (void)index_->CalcDistanceById(query_.data(), 0);
    }

    template <typename Read>
    void
    CheckTuneWithReaders(bool disable_future_tuning, Read read) const {
        // Start readers before Tune and let them keep running after it returns.
        constexpr int reader_count = 4;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> cal_count{0};
        std::vector<std::thread> readers;
        for (int i = 0; i < reader_count; ++i) {
            readers.emplace_back([&]() {
                while (!stop.load(std::memory_order_relaxed)) {
                    read();
                    cal_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        // When future tuning is allowed, retain raw vectors for the next Tune.
        auto tune_result =
            index_->Tune(Parameters(true, !disable_future_tuning), disable_future_tuning);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        stop.store(true, std::memory_order_relaxed);
        for (auto& thread : readers) {
            thread.join();
        }
        CHECK(tune_result.has_value());
        REQUIRE(cal_count.load() > 0);
    }

private:
    static std::string
    Parameters(bool tuning, bool store_raw_vector) {
        return fmt::format(R"({{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "{}",
                "max_degree": 32,
                "ef_construction": {},
                "build_thread_count": 0{}
            }}
        }})",
                           dim,
                           tuning ? "sq8" : "fp32",
                           tuning ? 100 : 200,
                           store_raw_vector ? ", \"store_raw_vector\": true" : "");
    }

    static constexpr uint32_t dim = 64;
    static constexpr uint32_t num_vectors = 1000;
    std::vector<float> vectors_;
    std::vector<int64_t> ids_;
    std::vector<float> query_;
    const std::array<int64_t, 3> batch_ids_{0, 1, 2};
    vsag::IndexPtr index_;
};

}  // namespace

TEST_CASE("HGraph Concurrent Tune and CalcDistancesById", "[ft][concurrent][hgraph][pipnn]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const ConcurrentTuneScenario scenario(graph_type);
    scenario.CheckTuneWithReaders(true, [&] { scenario.ReadBatch(); });
}

TEST_CASE("HGraph Concurrent Tune and CalcDistanceById (single id)",
          "[ft][concurrent][hgraph][pipnn]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const ConcurrentTuneScenario scenario(graph_type);
    scenario.CheckTuneWithReaders(true, [&] { scenario.ReadSingle(); });
}

TEST_CASE("HGraph Concurrent Tune(disable_future_tuning=false) and CalcDistancesById",
          "[ft][concurrent][hgraph][pipnn]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const ConcurrentTuneScenario scenario(graph_type);
    scenario.CheckTuneWithReaders(false, [&] { scenario.ReadBatch(); });
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph ReadCache With Async Backend",
                             "[ft][hgraph][cacheio][pr]") {
    auto resource =
        HGraphTestIndex::GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    constexpr int64_t dim = 128;
    constexpr auto metric = "l2";
    constexpr uint64_t precise_cache_bytes = 256ULL * 1024 * 1024;
    constexpr float expected_recall = 0.98F;
    const std::string search_param = R"({"hgraph": {"ef_search": 200}})";

    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric);

    auto precise_file_path = HGraphTestIndex::dir.GenerateRandomFile(false);
    std::string read_cache_param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "base_quantization_type": "sq8",
            "precise_quantization_type": "fp32",
            "max_degree": 96,
            "ef_construction": 500,
            "base_pq_dim": {},
            "base_io_type": "memory_io",
             "precise_io_type": "async_io",
             "precise_enable_read_cache": true,
            "precise_file_path": "{}",
            "precise_cache_total_size": {},
            "graph_io_type": "block_memory_io"
        }}
    }}
    )",
                                               metric,
                                               dim,
                                               dim,
                                               precise_file_path,
                                               precise_cache_bytes);

    auto cache_index = TestIndex::TestFactory(name, read_cache_param, true);
    TestIndex::TestBuildIndex(cache_index, dataset, true);
    HGraphTestIndex::TestGeneral(cache_index, dataset, search_param, expected_recall);
}

namespace {

// Own the repeated query rows for both the batch and its single-query oracle.
class HGraphMultiQueryInput {
public:
    HGraphMultiQueryInput(const vsag::DatasetPtr& source, int64_t count)
        : dim_(source->GetDim()), vectors_(count * dim_) {
        const auto available = source->GetNumElements();
        REQUIRE(available > 0);
        for (int64_t i = 0; i < count; ++i) {
            std::copy_n(source->GetFloat32Vectors() + (i % available) * dim_,
                        dim_,
                        vectors_.data() + i * dim_);
        }
    }

    vsag::DatasetPtr
    Rows(int64_t first, int64_t count) const {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim_)
            ->Float32Vectors(vectors_.data() + first * dim_)
            ->Owner(false);
    }

private:
    int64_t dim_;
    std::vector<float> vectors_;
};

}  // namespace

static void
test_hgraph_multi_query_knn_search(const fixtures::HGraphTestIndexPtr& test_index,
                                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param_str = fmt::format(search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& test_case : resource->test_cases) {
                auto dim = raw_dim;
                const auto& base_quantization_str = test_case.first;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestBuildIndex(index, dataset, true);

                const int64_t num_queries = 5;
                const int64_t k = 10;

                const HGraphMultiQueryInput queries(dataset->query_, num_queries);
                auto multi_query = queries.Rows(0, num_queries);

                auto multi_result = index->KnnSearch(multi_query, k, search_param_str);
                REQUIRE(multi_result.has_value());
                REQUIRE(multi_result.value()->GetNumElements() == num_queries);
                REQUIRE(multi_result.value()->GetDim() == k);

                const auto* multi_ids = multi_result.value()->GetIds();
                for (int64_t q_idx = 0; q_idx < num_queries; ++q_idx) {
                    auto single_query = queries.Rows(q_idx, 1);
                    auto single_result = index->KnnSearch(single_query, k, search_param_str);
                    REQUIRE(single_result.has_value());

                    int64_t single_count = single_result.value()->GetDim();
                    const auto* single_ids = single_result.value()->GetIds();
                    int64_t offset = q_idx * k;
                    // Without filter, all queries should return exactly k results.
                    REQUIRE(single_count == k);
                    for (int64_t i = 0; i < k; ++i) {
                        REQUIRE(multi_ids[offset + i] == single_ids[i]);
                    }
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Multi-Query Knn Search",
                     "[ft][search][hgraph]",
                     test_hgraph_multi_query_knn_search)

static void
test_hgraph_multi_query_range_search(const fixtures::HGraphTestIndexPtr& test_index,
                                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param_str = fmt::format(search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& test_case : resource->test_cases) {
                auto dim = raw_dim;
                const auto& base_quantization_str = test_case.first;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                             resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestBuildIndex(index, dataset, true);

                const int64_t num_queries = 3;
                const float radius = 0.5F;
                const int64_t limited_size = 10;

                const HGraphMultiQueryInput queries(dataset->query_, num_queries);
                auto multi_query = queries.Rows(0, num_queries);

                auto multi_result =
                    index->RangeSearch(multi_query, radius, search_param_str, limited_size);
                REQUIRE_FALSE(multi_result.has_value());
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Multi-Query Range Search",
                     "[ft][search][hgraph]",
                     test_hgraph_multi_query_range_search)

TEST_CASE("(PR) HGraph Batch SearchWithRequest layout and restore", "[ft][hgraph][pr][batch]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 128;
    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 5;
    constexpr int64_t padding_label = -1;
    constexpr auto metric = "l2";
    HGraphTestIndex::HGraphBuildParam build_param(metric, dim, "fp32");
    const auto params = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);
    // Batched queries are a public capability and must be discoverable by callers.
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));
    auto query = vsag::Dataset::Make();
    query->NumElements(query_count)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.query_ = query;
    request.topk_ = topk;
    request.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    const auto check_batch = [&](const vsag::IndexPtr& target) {
        auto result = target->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetNumElements() == query_count);
        REQUIRE(result.value()->GetDim() == topk);
        for (int64_t row = 0; row < query_count; ++row) {
            auto one_query = vsag::Dataset::Make();
            one_query->NumElements(1)
                ->Dim(dim)
                ->Float32Vectors(query->GetFloat32Vectors() + row * dim)
                ->Owner(false);
            auto one_request = request;
            one_request.query_ = one_query;
            auto one = target->SearchWithRequest(one_request);
            REQUIRE(one.has_value());
            REQUIRE(one.value()->GetDim() == topk);
            for (int64_t col = 0; col < topk; ++col) {
                REQUIRE(result.value()->GetIds()[row * topk + col] == one.value()->GetIds()[col]);
                REQUIRE(result.value()->GetDistances()[row * topk + col] ==
                        one.value()->GetDistances()[col]);
            }
        }
    };
    check_batch(index);
    auto serialized = index->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
    REQUIRE(restored->Deserialize(serialized.value()).has_value());
    check_batch(restored);

    const auto check_padding = [&](const vsag::DatasetPtr& result) {
        REQUIRE(result->GetNumElements() == query_count);
        REQUIRE(result->GetDim() == topk);
        for (int64_t i = 0; i < query_count * topk; ++i) {
            REQUIRE(result->GetIds()[i] == padding_label);
            REQUIRE(std::isinf(result->GetDistances()[i]));
        }
    };

    class RelabelFilter : public vsag::Filter {
    public:
        RelabelFilter(vsag::IndexPtr index, int64_t old_label, int64_t new_label)
            : index_(std::move(index)), old_label_(old_label), new_label_(new_label) {
        }
        bool
        CheckValid(int64_t /*id*/) const override {
            if (not updated_) {
                updated_ = true;
                // Publish during the filter callback, before results are packed.
                auto result = index_->UpdateId(old_label_, new_label_);
                update_ok_ = result.has_value() and result.value();
            }
            return true;
        }
        bool
        CheckValid(const char* /*data*/) const override {
            return true;
        }
        float
        ValidRatio() const override {
            return 1.0F;
        }
        vsag::IndexPtr index_;
        int64_t old_label_;
        int64_t new_label_;
        mutable bool updated_ = false;
        mutable bool update_ok_ = false;
    };

    SECTION("filtered rows are padded") {
        request.enable_filter_ = true;
        request.filter_ = std::make_shared<RejectAllFilter>();
        auto result = restored->SearchWithRequest(request);
        REQUIRE(result.has_value());
        check_padding(result.value());
        const auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(statistics["batch_routes"]["hgraph"].GetUint64() +
                    statistics["batch_routes"]["mci"].GetUint64() +
                    statistics["batch_routes"]["hybrid"].GetUint64() +
                    statistics["batch_routes"]["brute_force"].GetUint64() ==
                query_count);
    }
    SECTION("empty index retains rectangular shape") {
        auto empty = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
        auto result = empty->SearchWithRequest(request);
        REQUIRE(result.has_value());
        check_padding(result.value());
    }
    SECTION("active padding label is rejected") {
        const auto old_label = dataset->base_->GetIds()[0];
        auto update = restored->UpdateId(old_label, padding_label);
        REQUIRE(update.has_value());
        REQUIRE(update.value());
        auto result = restored->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("label update during filtering cannot escape as padding") {
        auto filter =
            std::make_shared<RelabelFilter>(restored, dataset->base_->GetIds()[0], padding_label);
        request.enable_filter_ = true;
        request.filter_ = filter;
        auto result = restored->SearchWithRequest(request);
        REQUIRE(filter->updated_);
        REQUIRE(filter->update_ok_);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("ordinary callback relabel with a pinned deletion view") {
        const auto old_label = dataset->base_->GetIds()[0];
        const auto removed_label = dataset->base_->GetIds()[1];
        REQUIRE(restored->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE).value());
        auto filter = std::make_shared<RelabelFilter>(restored, old_label, 999999999);
        request.enable_filter_ = true;
        request.filter_ = filter;
        auto result = restored->SearchWithRequest(request);
        REQUIRE(filter->updated_);
        REQUIRE(filter->update_ok_);
        REQUIRE(result.has_value());
    }
    SECTION("callback relabel into a tombstoned label with a pinned deletion view") {
        const auto old_label = dataset->base_->GetIds()[0];
        const auto removed_label = dataset->base_->GetIds()[1];
        REQUIRE(restored->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE).value());
        auto filter = std::make_shared<RelabelFilter>(restored, old_label, removed_label);
        request.enable_filter_ = true;
        request.filter_ = filter;
        auto result = restored->SearchWithRequest(request);
        REQUIRE(filter->updated_);
        REQUIRE(filter->update_ok_);
        REQUIRE(result.has_value());
        REQUIRE(restored->CheckIdExist(removed_label));
        REQUIRE_FALSE(restored->CheckIdExist(old_label));
    }
    SECTION("null query on a populated index reports invalid argument") {
        request.query_ = nullptr;
        auto result = restored->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("(PR) HGraph Batch KNN preserves partially filtered rows",
          "[ft][hgraph][pr][batch][filter]") {
    constexpr int64_t dim = 4;
    constexpr int64_t base_count = 16;
    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 5;
    constexpr std::array<int64_t, 3> admitted_ids{101, 104, 109};
    constexpr auto admitted_count = static_cast<int64_t>(admitted_ids.size());
    class SelectiveFilter : public vsag::Filter {
    public:
        explicit SelectiveFilter(std::array<int64_t, admitted_count> ids) : ids_(ids) {
        }

        bool
        CheckValid(int64_t id) const override {
            return std::find(ids_.begin(), ids_.end(), id) != ids_.end();
        }
        float
        ValidRatio() const override {
            return static_cast<float>(ids_.size()) / base_count;
        }

    private:
        const std::array<int64_t, admitted_count> ids_;
    };

    std::array<int64_t, base_count> ids{};
    std::array<float, base_count * dim> vectors{};
    for (int64_t i = 0; i < base_count; ++i) {
        ids[i] = 100 + i;
        vectors[i * dim] = 4 * i;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(base_count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    const auto build_params = fmt::format(R"({{
        "dtype":"float32", "metric_type":"l2", "dim":{},
        "index_param":{{"base_quantization_type":"fp32","max_degree":8,"ef_construction":32}}
    }})",
                                          dim);
    const auto created = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(created.has_value());
    const auto& index = created.value();
    REQUIRE(index->CheckFeature(vsag::SUPPORT_BATCH_SEARCH));
    REQUIRE(index->Build(base).has_value());

    std::array<float, query_count * dim> queries{5, 0, 0, 0, 35, 0, 0, 0};
    const auto query_rows = [&](int64_t first_row, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Float32Vectors(queries.data() + first_row * dim)
            ->Owner(false);
    };
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.query_ = query_rows(0, query_count);
    request.topk_ = topk;
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<SelectiveFilter>(admitted_ids);
    // Force exact filtered search so this checks layout, not approximate recall.
    request.params_str_ = R"({"hgraph":{"ef_search":32,"brute_force_threshold":1.0}})";
    const auto batch = index->SearchWithRequest(request);
    REQUIRE(batch.has_value());
    REQUIRE(batch.value()->GetNumElements() == query_count);
    REQUIRE(batch.value()->GetDim() == topk);

    // The same eligible labels rank differently for each query row.
    constexpr int64_t expected_ids[query_count][admitted_count]{{101, 104, 109}, {109, 104, 101}};
    constexpr float expected_l2[query_count][admitted_count]{{1, 121, 961}, {1, 361, 961}};
    for (int64_t row = 0; row < query_count; ++row) {
        CAPTURE(row);
        auto single_request = request;
        single_request.query_ = query_rows(row, 1);
        const auto single = index->SearchWithRequest(single_request);
        REQUIRE(single.has_value());
        REQUIRE(single.value()->GetNumElements() == 1);
        REQUIRE(single.value()->GetDim() == admitted_count);
        for (int64_t col = 0; col < topk; ++col) {
            CAPTURE(col);
            const auto offset = row * topk + col;
            if (col < admitted_count) {
                REQUIRE(batch.value()->GetIds()[offset] == expected_ids[row][col]);
                REQUIRE(batch.value()->GetDistances()[offset] == expected_l2[row][col]);
                REQUIRE(batch.value()->GetIds()[offset] == single.value()->GetIds()[col]);
                REQUIRE(batch.value()->GetDistances()[offset] ==
                        single.value()->GetDistances()[col]);
            } else {
                REQUIRE(batch.value()->GetIds()[offset] == -1);
                REQUIRE(batch.value()->GetDistances()[offset] ==
                        std::numeric_limits<float>::infinity());
            }
        }
    }
}

TEST_CASE("HGraph dense Dataset single-ID distance contract", "[hgraph][distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    const HGraphBuildInput input{{"l2", dim, "fp32"}, 256};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);
    const auto query_view = [&](int64_t rows, int64_t query_dim) {
        return vsag::Dataset::Make()
            ->NumElements(rows)
            ->Dim(query_dim)
            ->Float32Vectors(dataset->base_->GetFloat32Vectors())
            ->Owner(false);
    };
    const auto query = query_view(1, dim);
    const auto id = dataset->base_->GetIds()[0];
    auto raw = index->CalcDistanceById(query->GetFloat32Vectors(), id);
    auto wrapped = index->CalcDistanceById(query, id);
    REQUIRE(raw.has_value());
    REQUIRE(wrapped.has_value());
    REQUIRE(raw.value() == wrapped.value());
    const auto wrong_dim = query_view(1, dim - 1);
    REQUIRE_FALSE(index->CalcDistanceById(wrong_dim, id).has_value());
    const auto multiple_rows = query_view(2, dim);
    REQUIRE_FALSE(index->CalcDistanceById(multiple_rows, id).has_value());
    REQUIRE_FALSE(index->CalcDistanceById(vsag::DatasetPtr{}, id).has_value());
}

TEST_CASE("HGraph empty index distance validation", "[hgraph][distance_contract]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    float query[dim] = {};
    int64_t ids[] = {100, 200};
    constexpr int64_t id_count = std::size(ids);
    auto single = index->CalcDistanceById(query, ids[0]);
    REQUIRE_FALSE(single.has_value());
    REQUIRE(single.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    auto batch = index->CalcDistancesById(query, ids, id_count);
    REQUIRE(batch.has_value());
    REQUIRE(batch.value()->GetDim() == id_count);
    REQUIRE(std::isnan(batch.value()->GetDistances()[0]));
    REQUIRE(std::isnan(batch.value()->GetDistances()[1]));
    REQUIRE_FALSE(batch.value()->GetValids()[0]);
    REQUIRE_FALSE(batch.value()->GetValids()[1]);
    auto empty = index->CalcDistancesById(static_cast<const float*>(nullptr), nullptr, 0);
    REQUIRE(empty.has_value());
    REQUIRE(empty.value()->GetDim() == 0);
    REQUIRE_FALSE(index->CalcDistancesById(query, ids, -1).has_value());
    REQUIRE_FALSE(index->CalcDistancesById(query, ids, id_count, true, 0).has_value());
    REQUIRE_FALSE(index->CalcDistancesById(query, nullptr, id_count).has_value());
    REQUIRE_FALSE(index->CalcDistanceById(static_cast<const float*>(nullptr), ids[0]).has_value());
}

namespace {

void
CheckConcurrentAddWithSmallResize(bool force_remove) {
    constexpr int kThreads = 8;
    constexpr int64_t kVectorCount = 2000;
    constexpr int64_t kDim = 32;

    nlohmann::json params = {
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", kDim},
        {"index_param",
         {{"max_degree", 8},
          {"ef_construction", 20},
          {"build_thread_count", 1},
          {"resize_increase_count_bit", 1}}},
    };
    if (force_remove) {
        params["index_param"]["support_force_remove"] = true;
    }
    auto index = vsag::Factory::CreateIndex("hgraph", params.dump()).value();

    std::vector<float> vectors(static_cast<size_t>(kVectorCount * kDim), 0.5f);
    for (int64_t i = 0; i < kVectorCount; ++i) {
        vectors[static_cast<size_t>(i * kDim)] += static_cast<float>(i) * 1e-6f;
    }

    std::atomic<bool> go{false};
    std::atomic<int> ready{0};
    std::atomic<int> add_failures{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            ready.fetch_add(1, std::memory_order_release);
            while (not go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            int64_t chunk = kVectorCount / kThreads;
            int64_t start = t * chunk;
            int64_t end = (t == kThreads - 1) ? kVectorCount : start + chunk;
            auto ds = vsag::Dataset::Make();
            ds->Dim(kDim)->NumElements(1)->Owner(false);
            for (int64_t i = start; i < end; ++i) {
                ds->Ids(&i)->Float32Vectors(vectors.data() + i * kDim);
                auto res = index->Add(ds);
                if (not res.has_value()) {
                    add_failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    while (ready.load(std::memory_order_acquire) < kThreads) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);

    for (auto& th : threads) {
        th.join();
    }

    REQUIRE(add_failures.load() == 0);
    REQUIRE(index->GetNumElements() == kVectorCount);
}

}  // namespace

TEST_CASE("HGraph concurrent Add with small resize step does not race",
          "[hgraph][concurrent][tsan]") {
    // End-to-end counterpart of the LabelTable unit test.  Adding
    // concurrently from many threads without a prior Build forces
    // frequent HGraph::resize -> LabelTable::Resize.  With
    // resize_increase_count_bit:1, every insertion batch can trigger
    // a reallocation, maximising overlap between the Insert on one
    // thread and the Resize on another.  TSan must find no data race.
    CheckConcurrentAddWithSmallResize(/*force_remove=*/false);
}

TEST_CASE("HGraph concurrent Add with force-remove flag does not race in codes storage",
          "[hgraph][concurrent][tsan]") {
    // This test targets the flatten-codes storage race that occurs when
    // support_force_remove is true: insert_persistent_codes skips the
    // add_mutex_ shared lock in that mode and only serialises on
    // persistent_codes_mutex_.  resize, in turn, reallocates
    // basic_flatten_codes_ under global_mutex_ (via add_mutex_ exclusive
    // in prepare_add_batch).  Before the fix the two paths had no common
    // lock and a concurrent resize could free storage while InsertVector
    // was writing into it, yielding garbage offset/size in ByteIO::Write.
    CheckConcurrentAddWithSmallResize(/*force_remove=*/true);
}

namespace {
class IdSetFilter3290 : public vsag::Filter {
public:
    explicit IdSetFilter3290(std::set<int64_t> valid_ids, uint64_t total)
        : valid_ids_(std::move(valid_ids)), total_(total) {
    }

    bool
    CheckValid(int64_t id) const override {
        return valid_ids_.count(id) > 0;
    }

    float
    ValidRatio() const override {
        return static_cast<float>(valid_ids_.size()) / static_cast<float>(total_);
    }

private:
    std::set<int64_t> valid_ids_;
    uint64_t total_;
};
}  // namespace

TEST_CASE("HGraph filtered search keeps bridges between filter-rejected nodes",
          "[ft][hgraph][filter]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 400;
    constexpr int64_t first_valid = 360;
    constexpr uint64_t k = 5;
    std::vector<int64_t> ids(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
    }

    // The eligible vectors sit at the far end of a chain of rejected vectors, so a search that
    // discards rejected neighbors can never reach them from the query side.
    const auto build_param = fmt::format(R"({{"dtype":"float32","metric_type":"l2","dim":{},
        "index_param":{{"base_quantization_type":"fp32","max_degree":16,"ef_construction":100}}}})",
                                         dim);
    constexpr int64_t search_ef = 50;
    const auto search_parameters = [](int64_t ef_search, int parallelism = 0) {
        nlohmann::json params{{"hgraph", {{"ef_search", ef_search}, {"skip_ratio", 1.0}}}};
        if (parallelism > 0) {
            params["hgraph"]["parallelism"] = parallelism;
        }
        return params.dump();
    };
    const auto search_param = search_parameters(search_ef);
    const auto wide_search_param = search_parameters(count);

    std::vector<float> query_vector(dim, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);

    // Approximate graphs can leave vectors unreachable even without a filter, so only vectors an
    // unfiltered search can reach are eligible. Try a few datasets until enough of the tail is
    // reachable.
    auto thread_pool = vsag::Engine::CreateThreadPool(4);
    REQUIRE(thread_pool.has_value());
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    vsag::Resource resource(allocator, thread_pool.value());
    vsag::Engine engine(&resource);
    vsag::IndexPtr index;
    std::set<int64_t> eligible;
    for (uint32_t seed = 3290; seed < 3390 && index == nullptr; ++seed) {
        std::vector<float> vectors(count * dim, 0.0F);
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> noise(0.0F, 0.3F);
        for (int64_t i = 0; i < count; ++i) {
            vectors[i * dim] = static_cast<float>(i);
            for (int64_t d = 1; d < dim; ++d) {
                vectors[i * dim + d] = noise(rng);
            }
        }
        auto created = engine.CreateIndex("hgraph", build_param);
        REQUIRE(created.has_value());
        auto candidate = created.value();
        auto base = vsag::Dataset::Make();
        base->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);
        REQUIRE(candidate->Build(base).has_value());
        auto all_valid = std::make_shared<IdSetFilter3290>(
            std::set<int64_t>(ids.begin(), ids.end()), static_cast<uint64_t>(count));
        auto result = candidate->KnnSearch(query, count, wide_search_param, all_valid);
        REQUIRE(result.has_value());
        std::set<int64_t> tail;
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            if (result.value()->GetIds()[i] >= first_valid) {
                tail.insert(result.value()->GetIds()[i]);
            }
        }
        if (tail.size() >= 2 * k) {
            index = candidate;
            eligible = tail;
        }
    }
    REQUIRE(index != nullptr);

    SECTION("enough eligible vectors") {
        auto filter = std::make_shared<IdSetFilter3290>(eligible, static_cast<uint64_t>(count));
        auto result = index->KnnSearch(query, k, search_param, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(eligible.count(result.value()->GetIds()[i]) == 1);
        }
    }

    SECTION("fewer eligible vectors than k") {
        std::set<int64_t> few(std::prev(eligible.end(), 2), eligible.end());
        auto filter = std::make_shared<IdSetFilter3290>(few, static_cast<uint64_t>(count));
        auto result = index->KnnSearch(query, k, search_param, filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 2);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(few.count(result.value()->GetIds()[i]) == 1);
        }
    }
    SECTION("parallel search") {
        auto filter = std::make_shared<IdSetFilter3290>(eligible, static_cast<uint64_t>(count));
        auto result =
            index->KnnSearch(query, k, search_parameters(search_ef, /*parallelism=*/2), filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(eligible.count(result.value()->GetIds()[i]) == 1);
        }
    }

    SECTION("custom distance callback") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = static_cast<int64_t>(k);
        request.params_str_ = search_param;
        request.enable_filter_ = true;
        request.filter_ = std::make_shared<IdSetFilter3290>(eligible, static_cast<uint64_t>(count));
        request.distance_batch_size_ = 4;
        request.distance_batch_func_ = [](const int64_t* ids, uint64_t n, float* distances) {
            for (uint64_t i = 0; i < n; ++i) {
                distances[i] = static_cast<float>(ids[i]);
            }
        };
        auto result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            REQUIRE(eligible.count(result.value()->GetIds()[i]) == 1);
            REQUIRE(result.value()->GetDistances()[i] ==
                    static_cast<float>(result.value()->GetIds()[i]));
        }
    }
}
TEST_CASE("(PR) HGraph iterator search via SearchWithRequest with k>1 paging",
          "[ft][hgraph][iterator][search_with_request][pr]") {
    using namespace fixtures;
    constexpr int64_t kDim = 16;
    constexpr uint64_t kBaseCount = 200;
    constexpr int64_t kTopK = 10;
    constexpr int64_t kPageK = 3;
    const std::string kSearchParam = R"({
        "hgraph": {
            "ef_search": 80,
            "parallelism": 1,
            "enable_reorder": false,
            "brute_force_threshold": 0.0
        }
    })";

    const HGraphBuildInput input{{"l2", kDim, "fp32"}, kBaseCount};
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(kDim)
        ->Float32Vectors(dataset->query_->GetFloat32Vectors())
        ->Owner(false);

    // Baseline: standard KnnSearch via SearchWithRequest.
    vsag::SearchRequest baseline_req;
    baseline_req.topk_ = kTopK;
    baseline_req.params_str_ = kSearchParam;
    baseline_req.query_ = query;
    auto baseline_result = index->SearchWithRequest(baseline_req);
    REQUIRE(baseline_result.has_value());
    REQUIRE(baseline_result.value()->GetDim() == kTopK);
    std::vector<int64_t> baseline_ids(baseline_result.value()->GetIds(),
                                      baseline_result.value()->GetIds() + kTopK);

    const auto page_request =
        [&](int64_t page_size, vsag::IteratorContext*& context, bool is_last) {
            auto request = baseline_req;
            request.topk_ = page_size;
            request.enable_iterator_search_ = true;
            request.p_iter_ctx_ = &context;
            request.is_last_search_ = is_last;
            return request;
        };

    // Iterator search via SearchWithRequest with kPageK > 1.
    vsag::IteratorContext* iter_ctx = nullptr;
    std::vector<int64_t> pages_ids;

    while (pages_ids.size() < static_cast<size_t>(kTopK)) {
        bool is_last = false;
        if (pages_ids.size() + kPageK >= static_cast<size_t>(kTopK)) {
            is_last = true;
        }

        const auto req = page_request(kPageK, iter_ctx, is_last);

        auto page = index->SearchWithRequest(req);
        REQUIRE(page.has_value());

        int64_t dim = page.value()->GetDim();
        if (is_last) {
            REQUIRE(page.value()->GetDim() > 0);
        }
        REQUIRE(dim > 0);

        auto* ids = page.value()->GetIds();
        for (int64_t i = 0; i < dim; ++i) {
            pages_ids.push_back(ids[i]);
        }

        if (pages_ids.size() >= static_cast<size_t>(kTopK)) {
            break;
        }
    }

    if (pages_ids.size() > static_cast<size_t>(kTopK)) {
        pages_ids.resize(kTopK);
    }

    // Verify: no duplicate IDs across pages.
    std::set<int64_t> unique_ids(pages_ids.begin(), pages_ids.end());
    REQUIRE(unique_ids.size() == pages_ids.size());

    // Verify: each returned ID is also in the baseline full KNN result.
    std::set<int64_t> baseline_set(baseline_ids.begin(), baseline_ids.end());
    for (auto id : pages_ids) {
        REQUIRE(baseline_set.count(id) > 0);
    }

    // is_last_search=true drain test: first accumulate discard heap via regular
    // iterator searches, then drain with is_last.
    delete iter_ctx;
    iter_ctx = nullptr;
    {
        // Do a few regular page fetches to fill the discard heap.
        for (int i = 0; i < 3; ++i) {
            const auto fill_req = page_request(1, iter_ctx, /*is_last=*/false);

            auto page = index->SearchWithRequest(fill_req);
            REQUIRE(page.has_value());
            REQUIRE(page.value()->GetDim() > 0);
        }

        // Now drain with is_last=true — should return accumulated discard heap.
        const auto drain_req = page_request(100, iter_ctx, /*is_last=*/true);

        auto drain_result = index->SearchWithRequest(drain_req);
        REQUIRE(drain_result.has_value());
        // After a few regular searches with ef_search=80 and kBaseCount=200,
        // the discard heap should have accumulated many candidates.
        REQUIRE(drain_result.value()->GetDim() > 0);
    }

    // is_last_search=true with no prior discard: should return empty.
    {
        vsag::IteratorContext* fresh_ctx = nullptr;
        const auto direct_drain_req = page_request(1, fresh_ctx, /*is_last=*/true);

        auto result = index->SearchWithRequest(direct_drain_req);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 0);
        delete fresh_ctx;
    }

    delete iter_ctx;
}

namespace {

// Gaussian clusters: a query's nearest neighbours sit clearly closer than the rest of the base,
// as in embedding data, so the distance early stop has something to cut.
struct EarlyStopData {
    static constexpr int64_t kDim = 32;
    static constexpr int64_t kBaseCount = 2000;
    static constexpr int64_t kQueryCount = 40;
    std::vector<float> base;
    std::vector<float> queries;
    std::vector<int64_t> ids;
};

const EarlyStopData&
GetEarlyStopData() {
    static const EarlyStopData data = []() {
        EarlyStopData result;
        constexpr int64_t kClusters = 40;
        std::mt19937 rng(20261023);
        std::normal_distribution<float> normal(0.0F, 1.0F);
        std::vector<float> centers(kClusters * EarlyStopData::kDim);
        for (auto& value : centers) {
            value = normal(rng);
        }
        auto sample = [&](std::vector<float>& out, int64_t count) {
            out.resize(count * EarlyStopData::kDim);
            for (int64_t i = 0; i < count; ++i) {
                const auto cluster = static_cast<int64_t>(rng() % kClusters);
                for (int64_t d = 0; d < EarlyStopData::kDim; ++d) {
                    out[i * EarlyStopData::kDim + d] =
                        centers[cluster * EarlyStopData::kDim + d] + 0.35F * normal(rng);
                }
            }
        };
        sample(result.base, EarlyStopData::kBaseCount);
        sample(result.queries, EarlyStopData::kQueryCount);
        result.ids.resize(EarlyStopData::kBaseCount);
        std::iota(result.ids.begin(), result.ids.end(), 1000);
        return result;
    }();
    return data;
}

float
EarlyStopDistance(const float* a, const float* b, const std::string& metric) {
    double dot = 0;
    double norm_a = 0;
    double norm_b = 0;
    double l2 = 0;
    for (int64_t d = 0; d < EarlyStopData::kDim; ++d) {
        dot += static_cast<double>(a[d]) * b[d];
        norm_a += static_cast<double>(a[d]) * a[d];
        norm_b += static_cast<double>(b[d]) * b[d];
        l2 += (static_cast<double>(a[d]) - b[d]) * (static_cast<double>(a[d]) - b[d]);
    }
    if (metric == "cosine") {
        return static_cast<float>(1.0 - dot / std::sqrt(norm_a * norm_b));
    }
    return static_cast<float>(l2);
}

std::vector<std::vector<int64_t>>
EarlyStopTruth(const std::string& metric, int64_t k) {
    const auto& data = GetEarlyStopData();
    std::vector<std::vector<int64_t>> truth(EarlyStopData::kQueryCount);
    for (int64_t q = 0; q < EarlyStopData::kQueryCount; ++q) {
        std::vector<std::pair<float, int64_t>> scored(EarlyStopData::kBaseCount);
        for (int64_t i = 0; i < EarlyStopData::kBaseCount; ++i) {
            scored[i] = {EarlyStopDistance(data.queries.data() + q * EarlyStopData::kDim,
                                           data.base.data() + i * EarlyStopData::kDim,
                                           metric),
                         data.ids[i]};
        }
        std::partial_sort(scored.begin(), scored.begin() + k, scored.end());
        for (int64_t i = 0; i < k; ++i) {
            truth[q].push_back(scored[i].second);
        }
    }
    return truth;
}

vsag::IndexPtr
BuildEarlyStopIndex(const std::string& metric,
                    const std::string& index_param,
                    int64_t base_count = EarlyStopData::kBaseCount) {
    const auto& data = GetEarlyStopData();
    auto params = vsag::JsonType::Parse(R"({"dtype":"float32","dim":32})");
    params["metric_type"].SetString(metric);
    params["index_param"].SetJson(vsag::JsonType::Parse(index_param));
    auto created = vsag::Factory::CreateIndex("hgraph", params.Dump());
    REQUIRE(created.has_value());
    auto base = vsag::Dataset::Make()
                    ->NumElements(base_count)
                    ->Dim(EarlyStopData::kDim)
                    ->Ids(data.ids.data())
                    ->Float32Vectors(data.base.data())
                    ->Owner(false);
    REQUIRE(created.value()->Build(base).has_value());
    return created.value();
}

vsag::DatasetPtr
EarlyStopQuery(int64_t q) {
    return vsag::Dataset::Make()
        ->NumElements(1)
        ->Dim(EarlyStopData::kDim)
        ->Float32Vectors(GetEarlyStopData().queries.data() + q * EarlyStopData::kDim)
        ->Owner(false);
}

std::string
EarlyStopParams(const std::string& extra) {
    return R"({"hgraph":{"ef_search":100)" + extra + "}}";
}

const std::string kEarlyStopDefault = R"(,"early_stop":{"type":"distance"})";
const std::string kEarlyStopTight = R"(,"early_stop":{"type":"distance","alpha":1.1})";

// Recall over all queries, and how many searches the rule ended. Every search must report the
// count exactly when the rule is armed.
struct EarlyStopRun {
    double recall{0};
    uint64_t stops{0};
};

EarlyStopRun
RunEarlyStopQueries(const vsag::IndexPtr& index,
                    const std::string& params,
                    const std::vector<std::vector<int64_t>>& truth,
                    bool armed) {
    constexpr int64_t k = 10;
    EarlyStopRun run;
    uint64_t hits = 0;
    for (int64_t q = 0; q < EarlyStopData::kQueryCount; ++q) {
        auto result = index->KnnSearch(EarlyStopQuery(q), k, params);
        REQUIRE(result.has_value());
        const auto count = result.value()->GetStatistics({"early_stop_count"})[0];
        REQUIRE(count.empty() == not armed);
        if (armed) {
            run.stops += std::stoull(count);
        }
        for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
            hits += std::count(truth[q].begin(), truth[q].end(), result.value()->GetIds()[i]);
        }
    }
    run.recall = static_cast<double>(hits) / static_cast<double>(k * EarlyStopData::kQueryCount);
    return run;
}

class EarlyStopValidIdsFilter : public vsag::Filter {
public:
    explicit EarlyStopValidIdsFilter(std::vector<int64_t> ids) : ids_(std::move(ids)) {
    }

    bool
    CheckValid(int64_t id) const override {
        return std::binary_search(ids_.begin(), ids_.end(), id);
    }

    float
    ValidRatio() const override {
        return 0.5F;
    }

    void
    GetValidIds(const int64_t** valid_ids, int64_t& count) const override {
        *valid_ids = ids_.data();
        count = static_cast<int64_t>(ids_.size());
    }

private:
    std::vector<int64_t> ids_;
};

}  // namespace

TEST_CASE("(PR) HGraph distance early stop keeps recall on clustered data",
          "[ft][hgraph][distance_early_stop][pr]") {
    const auto metric = GENERATE(std::string("l2"), std::string("cosine"));
    CAPTURE(metric);
    auto index = BuildEarlyStopIndex(
        metric, R"({"base_quantization_type":"fp32","max_degree":16,"ef_construction":100})");
    const auto truth = EarlyStopTruth(metric, 10);
    const auto fixed = RunEarlyStopQueries(index, EarlyStopParams(""), truth, false);
    const auto by_default =
        RunEarlyStopQueries(index, EarlyStopParams(kEarlyStopDefault), truth, true);
    const auto tight = RunEarlyStopQueries(index, EarlyStopParams(kEarlyStopTight), truth, true);
    CAPTURE(fixed.recall, by_default.recall, by_default.stops, tight.recall, tight.stops);
    REQUIRE(fixed.recall >= 0.9);
    REQUIRE(by_default.recall >= fixed.recall - 0.02);
    REQUIRE(tight.recall >= fixed.recall - 0.05);
    REQUIRE(tight.stops > 0);
    REQUIRE(tight.stops >= by_default.stops);
}

TEST_CASE("(PR) HGraph distance early stop runs on RaBitQ codes with reordering",
          "[ft][hgraph][distance_early_stop][pr]") {
    auto index = BuildEarlyStopIndex("l2",
                                     R"({"base_quantization_type":"rabitq","use_reorder":true,
        "precise_quantization_type":"fp32","max_degree":16,"ef_construction":100})");
    const auto quantized = RunEarlyStopQueries(
        index, EarlyStopParams(kEarlyStopTight), EarlyStopTruth("l2", 10), true);
    CAPTURE(quantized.recall, quantized.stops);
    REQUIRE(quantized.recall > 0.5);
}

TEST_CASE("(PR) HGraph distance early stop is rejected on fused RaBitQ split storage",
          "[ft][hgraph][distance_early_stop][pr]") {
    constexpr int64_t k = 10;
    auto index = BuildEarlyStopIndex(
        "l2",
        R"({"base_quantization_type":"rabitq","precise_quantization_type":"rabitq",
        "rabitq_bits_per_dim_base":1,"rabitq_bits_per_dim_precise":7,"rabitq_fused_datacell":true,
        "base_io_type":"memory_io","graph_io_type":"memory_io","graph_storage_type":"flat",
        "use_reorder":true,"reorder_source":"base","max_degree":16,"ef_construction":100})",
        200);
    // The index answers the same search without the option, so the error is the option's.
    REQUIRE(index->KnnSearch(EarlyStopQuery(0), k, EarlyStopParams("")).has_value());
    auto rejected = index->KnnSearch(EarlyStopQuery(0), k, EarlyStopParams(kEarlyStopTight));
    REQUIRE_FALSE(rejected.has_value());
    REQUIRE(rejected.error().message.find("fused RaBitQ split storage") != std::string::npos);
}

TEST_CASE("(PR) HGraph distance early stop reports only the traversals it ran on",
          "[ft][hgraph][distance_early_stop][mci][pr]") {
    constexpr int64_t k = 10;
    constexpr int64_t kBaseCount = 400;
    auto index = BuildEarlyStopIndex("l2",
                                     R"({"base_quantization_type":"fp32","graph_type":"odescent",
        "max_degree":12,"alpha":1.2,"graph_iter_turn":6,"neighbor_sample_rate":0.3,
        "mci_mcs":8,"mci_clique_max":4,"mci_incremental_clique_max":4,"mci_alpha":1.2})",
                                     kBaseCount);
    std::vector<int64_t> valid_ids;
    for (int64_t i = 0; i < kBaseCount; i += 2) {
        valid_ids.push_back(GetEarlyStopData().ids[i]);
    }
    auto filter = std::make_shared<EarlyStopValidIdsFilter>(valid_ids);
    auto search = [&](const std::string& extra) {
        auto result = index->KnnSearch(EarlyStopQuery(0), k, EarlyStopParams(extra), filter);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() > 0);
        return vsag::JsonType::Parse(result.value()->GetStatistics());
    };
    // Routes that do not traverse the graph run as before and report no count.
    for (const auto& [extra, route] : std::vector<std::pair<std::string, std::string>>{
             {R"(,"use_mci":true,"hgraph_valid_ratio_threshold":1.0)", "mci"},
             {R"(,"use_mci":false,"use_hybrid_traversal":true)", "hybrid"},
             {R"(,"brute_force_threshold":1.0)", "brute_force"}}) {
        CAPTURE(extra);
        auto stats = search(extra + kEarlyStopTight);
        REQUIRE(stats["mci_hybrid_route"].GetString() == route);
        REQUIRE_FALSE(stats.Contains("early_stop_count"));
    }
    auto graph = search(R"(,"use_mci":true,"hgraph_valid_ratio_threshold":0.0)" + kEarlyStopTight);
    REQUIRE(graph["mci_hybrid_route"].GetString() == "hgraph");
    REQUIRE(graph.Contains("early_stop_count"));
}
