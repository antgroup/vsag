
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

#include "hgraph_test_matrix.h"

namespace fixtures::hgraph_test_matrix {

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
HGraphDailyGroups(const HGraphResourcePtr& resource, bool include_execution_parts) {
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
                   title == "HGraph Estimate Memory And Get Memory Usage" ||
                   title == "HGraph Multi-Query Knn Search") {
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
ApplyHGraphBudget(const HGraphResourcePtr& resource, bool daily_coverage) {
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
        resource->base_count = 600;
    } else if (title == "HGraph NonstandardID large graph") {
        resource->base_count = daily_coverage && resource->sample ? 1000 : 10000;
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

fixtures::HGraphResourcePtr
GetHGraphPrQuantizerTier(const fixtures::budget::CaseIdentity& identity,
                         bool extension,
                         bool report_budget) {
    auto resource = fixtures::HGraphTestIndex::GetResource(true, identity, report_budget);
    // Select the original sample and budget before partitioning its quantizers.
    REQUIRE(resource->test_cases.size() == 2);
    // Prefer the representative that does not require RaBitQ's larger test dimension.
    auto& quantizers = resource->test_cases;
    if (fixtures::HGraphTestIndex::IsRaBitQ(quantizers.front().first) &&
        !fixtures::HGraphTestIndex::IsRaBitQ(quantizers.back().first)) {
        std::swap(quantizers.front(), quantizers.back());
    }
    if (extension) {
        resource->test_cases.erase(resource->test_cases.begin());
    } else {
        resource->test_cases.pop_back();
    }
    return resource;
}

}  // namespace fixtures::hgraph_test_matrix

namespace fixtures {

using namespace hgraph_test_matrix;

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

HGraphResourcePtr
HGraphTestIndex::GetResource(bool sample,
                             const budget::CaseIdentity& identity,
                             bool report_budget) {
    auto resource = std::make_shared<HGraphTestResource>();
    resource->sample = sample;
    resource->report_budget = report_budget;
    resource->identity = identity;
    // Share the original quantizer and metric sample, but plan and report each graph separately.
    const auto& sample_name = identity.name == "HGraph NonstandardID large graph"
                                  ? "HGraph Test NonstandardID"
                                  : identity.name;
    const auto seed = budget::CaseSeed(sample_name, budget::CurrentPolicy(!sample).seed);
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
    TestConcurrentKnnRangeAndFilter(index, dataset, search_param, recall, true);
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
