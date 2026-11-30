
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
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "impl/filter/iterator_filter.h"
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
#include "vsag_exception.h"

namespace fixtures {

class HGraphTestResource {
public:
    std::vector<int> dims;
    std::vector<std::pair<std::string, float>> test_cases;
    std::vector<std::string> metric_types;
    uint64_t base_count;
    std::string graph_type{"nsw"};
    bool sample{true};
    uint64_t query_count{100};
    uint64_t disk_graph_io_start{0};
    int64_t disk_case_index{-1};
    fixtures::budget::CaseIdentity identity;
    std::vector<std::pair<std::string, std::string>> tune_cases;
    std::shared_ptr<const budget::CasePlan> budget_plan;
    bool report_budget{true};
};

using HGraphResourcePtr = std::shared_ptr<HGraphTestResource>;
class HGraphTestIndex : public fixtures::TestIndex {
public:
    struct HGraphBuildParam {
        std::string metric_type;
        int64_t dim;
        std::string quantization_str = "sq8";
        uint32_t rabitq_num_bit_base = 1;
        uint32_t rabitq_num_bit_query = 32;
        int thread_count = 5;
        int extra_info_size = 0;
        std::string data_type = "float32";
        std::string graph_type = "nsw";
        std::string graph_storage = "flat";
        bool support_remove = false;
        bool use_attr_filter = false;
        bool store_raw_vector = false;
        bool support_duplicate = false;
        std::string graph_io_type = "block_memory_io";
        std::string graph_file_path = "./graph_storage";
        HGraphBuildParam(const std::string& metric_type,
                         int64_t dim,
                         const std::string& quantization_str)
            : metric_type(metric_type), dim(dim), quantization_str(quantization_str) {
        }
    };

    static std::string
    GenerateHGraphBuildParametersString(const HGraphBuildParam& param);

    static HGraphResourcePtr
    GetResource(bool sample, const budget::CaseIdentity& identity, bool report_budget = true);

    static HGraphResourcePtr
    GetPiPNNResource(const budget::CaseIdentity& identity, bool report_budget = true);

    static bool
    IsRaBitQ(const std::string& quantization_str);

    static void
    TestGeneral(const IndexPtr& index,
                const TestDatasetPtr& dataset,
                const std::string& search_param,
                float recall,
                bool expect_success = true);

    static void
    TestMemoryUsageDetail(const IndexPtr& index);

    static TestDatasetPool pool;

    static fixtures::TempDir dir;

    static uint64_t base_count;

    static const std::string name;

    static const std::vector<std::pair<std::string, float>> all_test_cases;
};
using HGraphTestIndexPtr = std::shared_ptr<HGraphTestIndex>;

class RejectAllFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t) const override {
        return false;
    }

    bool
    CheckValid(const char*) const override {
        return false;
    }

    float
    ValidRatio() const override {
        return 0.0F;
    }
};

TestDatasetPool HGraphTestIndex::pool{};
fixtures::TempDir HGraphTestIndex::dir{"hgraph_test"};
uint64_t HGraphTestIndex::base_count = 600;
const std::string HGraphTestIndex::name = "hgraph";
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

constexpr static const char* search_param_tmp = R"(
        {{
            "hgraph": {{
                "ef_search": {},
                "use_extra_info_filter": {}
            }}
        }})";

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

// Coverage instruments hot distance/pruning paths with atomic counters. Keep these
// functional contracts at a small dataset size; ASan and TSan retain their workloads.
void
BoundDailyCoverage(const HGraphResourcePtr& resource, bool coverage) {
    const auto title = HGraphCaseTitle(resource->identity);
    if (!coverage || !resource->sample || resource->identity.name != "(PR) " + title ||
        (title != "HGraph Duplicate Build" && title != "HGraph Export Model" &&
         title != "HGraph Search Over Time" && title != "HGraph Mark Remove" &&
         title != "HGraph Reverse Edges" &&
         title != "HGraph Estimate Memory And Get Memory Usage")) {
        return;
    }
    // 256 also preserves the PQ training floor. Do not change dimensions, metrics,
    // quantizers, query counts, construction threads, or any correctness assertion.
    resource->base_count = std::min(resource->base_count, uint64_t{256});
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

    uint64_t minimum = dirty ? 1000 : 128;
    for (const auto& [quantizer, recall] : resource->test_cases) {
        if (!tune && quantizer.rfind("pq", 0) == 0) {
            const uint64_t training_minimum = continue_add || title == "HGraph Merge"
                                                  ? 512
                                                  : (concurrent_partial_build ? 320 : 256);
            minimum = std::max(minimum, training_minimum);
        }
    }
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
                                "HGraph Concurrent Add",
                                "HGraph Build Test");
    const bool enabled = GENERATE(false, true);
    const bool sample = GENERATE(false, true);
    auto resource = std::make_shared<HGraphTestResource>();
    resource->sample = sample;
    resource->identity.name = std::string(sample ? "(PR) " : "(Daily) ") + title;
    resource->base_count = 600;
    resource->dims = {64, 1536};
    resource->metric_types = {"l2", "cosine"};
    resource->test_cases = HGraphTestIndex::all_test_cases;
    resource->query_count = 100;
    const bool bounded = enabled && sample &&
                         (std::string(title) == "HGraph Duplicate Build" ||
                          std::string(title) == "HGraph Export Model" ||
                          std::string(title) == "HGraph Search Over Time" ||
                          std::string(title) == "HGraph Mark Remove" ||
                          std::string(title) == "HGraph Reverse Edges" ||
                          std::string(title) == "HGraph Estimate Memory And Get Memory Usage");
    BoundDailyCoverage(resource, enabled);
    REQUIRE(resource->base_count == (bounded ? 256 : 600));
    REQUIRE(resource->dims == std::vector<int>{64, 1536});
    REQUIRE(resource->metric_types == std::vector<std::string>{"l2", "cosine"});
    REQUIRE(resource->test_cases == HGraphTestIndex::all_test_cases);
    REQUIRE(resource->query_count == 100);
}

TEST_CASE("HGraph memory Coverage cap survives budget normalization",
          "[ft][hgraph][daily_plan][test_budget]") {
    const bool coverage = GENERATE(false, true);
    const auto prefix = GENERATE("(PR) ", "(Daily) ");
    const bool pipnn = GENERATE(false, true);
    const auto quantizer = GENERATE("sq8", "pq", "rabitq,fp32");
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

std::string
HGraphTestIndex::GenerateHGraphBuildParametersString(const HGraphBuildParam& param) {
    std::string build_parameters_str;

    constexpr auto parameter_temp_reorder = R"(
    {{
        "dtype": "{}",
        "metric_type": "{}",
        "dim": {},
        "extra_info_size": {},
        "index_param": {{
            "use_reorder": {},
            "base_quantization_type": "{}",
            "max_degree": 96,
            "ef_construction": 500,
            "build_thread_count": {},
            "base_pq_dim": {},
            "precise_quantization_type": "{}",
            "precise_io_type": "{}",
            "precise_file_path": "{}",
            "graph_type": "{}",
            "graph_storage_type": "{}",
            "graph_iter_turn": 10,
            "neighbor_sample_rate": 0.3,
            "alpha": 1.2,
            "support_remove": {},
            "use_attribute_filter": {},
            "store_raw_vector": {},
            "support_duplicate": {},
            "graph_io_type": "{}",
            "graph_file_path": "{}",
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_query": {}
        }}
    }}
    )";

    constexpr auto parameter_temp_origin = R"(
    {{
        "dtype": "{}",
        "metric_type": "{}",
        "dim": {},
        "extra_info_size": {},
        "index_param": {{
            "base_quantization_type": "{}",
            "max_degree": 96,
            "base_pq_dim": {},
            "ef_construction": 500,
            "build_thread_count": {},
            "graph_type": "{}",
            "graph_storage_type": "{}",
            "graph_iter_turn": 10,
            "neighbor_sample_rate": 0.3,
            "alpha": 1.2,
            "support_remove": {},
            "use_attribute_filter": {},
            "store_raw_vector": {},
            "support_duplicate": {},
            "graph_io_type": "{}",
            "graph_file_path": "{}",
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_query": {}
        }}
    }}
    )";

    int pq_dim = param.dim;
    if (pq_dim % 2 == 0) {
        pq_dim /= 2;
    }

    auto strs = fixtures::SplitString(param.quantization_str, ',');
    std::string high_quantizer_str, precise_io_type = "block_memory_io";
    auto& base_quantizer_str = strs[0];
    uint32_t rabitq_num_bit_query = 32, rabitq_num_bit_base = 1;
    if (strs.size() > 1) {
        high_quantizer_str = strs[1];
        if (strs.size() > 2) {
            precise_io_type = strs[2];
        }
        if (strs.size() > 4 and base_quantizer_str == vsag::QUANTIZATION_TYPE_VALUE_RABITQ) {
            rabitq_num_bit_query = std::stoi(strs[3]);
            rabitq_num_bit_base = std::stoi(strs[4]);
        }
        build_parameters_str = fmt::format(parameter_temp_reorder,
                                           param.data_type,
                                           param.metric_type,
                                           param.dim,
                                           param.extra_info_size,
                                           true, /* reorder */
                                           base_quantizer_str,
                                           param.thread_count,
                                           pq_dim,
                                           high_quantizer_str,
                                           precise_io_type,
                                           dir.GenerateRandomFile(),
                                           param.graph_type,
                                           param.graph_storage,
                                           param.support_remove,
                                           param.use_attr_filter,
                                           param.store_raw_vector,
                                           param.support_duplicate,
                                           param.graph_io_type,
                                           param.graph_file_path,
                                           rabitq_num_bit_base,
                                           rabitq_num_bit_query);
    } else {
        build_parameters_str = fmt::format(parameter_temp_origin,
                                           param.data_type,
                                           param.metric_type,
                                           param.dim,
                                           param.extra_info_size,
                                           base_quantizer_str,
                                           pq_dim,
                                           param.thread_count,
                                           param.graph_type,
                                           param.graph_storage,
                                           param.support_remove,
                                           param.use_attr_filter,
                                           param.store_raw_vector,
                                           param.support_duplicate,
                                           param.graph_io_type,
                                           param.graph_file_path,
                                           param.rabitq_num_bit_base,
                                           param.rabitq_num_bit_query);
    }
    return build_parameters_str;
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

template <typename Fn>
void
RunWithGeneratedBlockSizeLimit(Fn&& fn) {
    const auto origin_size = vsag::Options::Instance().block_size_limit();
    const auto size = 1024 * 1024 * 2;
    vsag::Options::Instance().set_block_size_limit(size);
    fn();
    vsag::Options::Instance().set_block_size_limit(origin_size);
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

class GatedThreadPool : public vsag::ThreadPool {
public:
    explicit GatedThreadPool(std::shared_ptr<vsag::ThreadPool> delegate)
        : delegate_(std::move(delegate)),
          first_started_future_(first_started_.get_future()),
          release_first_future_(release_first_.get_future()) {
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
        const auto submission = submissions_.fetch_add(1, std::memory_order_relaxed) + 1;
        return delegate_->Enqueue([this, submission, task = std::move(task)]() mutable {
            if (submission == 1) {
                first_started_.set_value();
                release_first_future_.wait();
            }
            task();
        });
    }

    bool
    WaitForFirstTask() {
        return first_started_future_.wait_for(std::chrono::seconds(10)) ==
               std::future_status::ready;
    }

    void
    ReleaseFirstTask() {
        release_first_.set_value();
    }

    [[nodiscard]] uint64_t
    Submissions() const {
        return submissions_.load(std::memory_order_relaxed);
    }

private:
    std::shared_ptr<vsag::ThreadPool> delegate_;
    std::promise<void> first_started_;
    std::future<void> first_started_future_;
    std::promise<void> release_first_;
    std::future<void> release_first_future_;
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

std::string
WithHGraphGraphType(const std::string& parameters, const std::string& graph_type) {
    auto parsed = vsag::JsonType::Parse(parameters);
    parsed[vsag::INDEX_PARAM]["graph_type"].SetString(graph_type);
    return parsed.Dump();
}

struct HGraphStreamingFixture {
    std::string param;
    fixtures::TestDatasetPtr dataset;
    fixtures::TestIndex::IndexPtr index;
    std::string bytes;
};

HGraphStreamingFixture
MakeHGraphStreamingFixture(const std::string& quantization = "fp32",
                           bool deduplicate_storage = false) {
    using namespace fixtures;
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, quantization);
    build_param.support_duplicate = deduplicate_storage;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    if (deduplicate_storage) {
        auto param_json = vsag::JsonType::Parse(param);
        param_json[vsag::INDEX_PARAM]["deduplicate_storage"].SetBool(true);
        param = param_json.Dump();
    }
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 100, "l2");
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

    std::vector<float> base_vectors(static_cast<uint64_t>(dim * 3), 0.0F);
    std::fill(base_vectors.begin() + dim, base_vectors.begin() + dim * 2, 1.0F);
    std::copy(
        base_vectors.begin() + dim, base_vectors.begin() + dim * 2, base_vectors.begin() + dim * 2);
    std::vector<int64_t> base_ids = {10, 20, 30};
    auto base = vsag::Dataset::Make();
    base->NumElements(3)
        ->Dim(dim)
        ->Ids(base_ids.data())
        ->Float32Vectors(base_vectors.data())
        ->Owner(false);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == 3);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto bytes = stream.str();
    auto code_slot_map =
        vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
    REQUIRE(code_slot_map.payload_size > 0);

    auto verify_restored_index = [dim](const TestIndex::IndexPtr& restored) {
        REQUIRE(restored->GetNumElements() == 3);
        REQUIRE(restored->CheckIdExist(20));
        REQUIRE(restored->CheckIdExist(30));

        std::vector<float> unique_vector(static_cast<uint64_t>(dim), 2.0F);
        std::vector<int64_t> unique_id = {40};
        auto unique = vsag::Dataset::Make();
        unique->NumElements(1)
            ->Dim(dim)
            ->Ids(unique_id.data())
            ->Float32Vectors(unique_vector.data())
            ->Owner(false);
        REQUIRE(restored->Add(unique).has_value());

        std::vector<int64_t> duplicate_id = {50};
        auto duplicate = vsag::Dataset::Make();
        duplicate->NumElements(1)
            ->Dim(dim)
            ->Ids(duplicate_id.data())
            ->Float32Vectors(unique_vector.data())
            ->Owner(false);
        REQUIRE(restored->Add(duplicate).has_value());
        REQUIRE(restored->GetNumElements() == 5);

        auto distance = restored->CalcDistanceById(unique_vector.data(), duplicate_id[0]);
        REQUIRE(distance.has_value());
        REQUIRE(distance.value() == 0.0F);

        auto search_param = fmt::format(fixtures::search_param_tmp, 32, false);
        auto result = restored->KnnSearch(unique, 5, search_param);
        REQUIRE(result.has_value());
        auto* result_ids = result.value()->GetIds();
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), unique_id[0]) !=
                result_ids + result.value()->GetDim());
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), duplicate_id[0]) !=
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

TEST_CASE("HGraph conjugate graph feedback, update, and serialization",
          "[ft][hgraph][conjugate_graph][pipnn]") {
    using namespace fixtures;
    constexpr int64_t dim = 2;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.graph_type = graph_type;
    build_param.thread_count = 1;
    build_param.use_attr_filter = true;
    auto param_json =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param_json[vsag::INDEX_PARAM][vsag::PARAMETER_USE_CONJUGATE_GRAPH].SetBool(true);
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
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->AttributeSets(attribute_sets.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data() + dim)->Owner(false);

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
        ->Dim(dim)
        ->Float32Vectors(vectors.data() + 2 * dim)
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
    constexpr int64_t dim = 2;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.graph_type = graph_type;
    build_param.thread_count = 1;
    auto param_json =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param_json[vsag::INDEX_PARAM][vsag::PARAMETER_USE_CONJUGATE_GRAPH].SetBool(true);
    param_json[vsag::INDEX_PARAM][vsag::HGRAPH_INIT_CAPACITY].SetUint64(2);
    param_json[vsag::INDEX_PARAM][vsag::RESIZE_INCREASE_COUNT_BIT].SetUint64(1);

    std::vector<int64_t> ids = {10, 20};
    std::vector<float> vectors = {0.0F, 0.0F, 1.0F, 0.0F};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(dim)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param_json.Dump(), true);
    REQUIRE(index->Build(base).has_value());
    const auto search_parameters =
        R"({"hgraph":{"ef_search":8,"use_conjugate_graph_search":false}})";
    std::atomic<bool> start{false};
    std::atomic<bool> add_succeeded{true};
    std::atomic<bool> feedback_succeeded{true};

    std::thread writer([&]() {
        while (not start.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (int64_t i = 0; i < 128; ++i) {
            std::vector<int64_t> add_ids = {1000 + i};
            std::vector<float> add_vectors = {static_cast<float>(i + 2), 0.0F};
            auto add = vsag::Dataset::Make();
            add->NumElements(1)
                ->Dim(dim)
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
        for (int64_t i = 0; i < 128; ++i) {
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
    REQUIRE(index->GetNumElements() == 130);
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
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(params, graph_type)).value();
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
    auto result = index->RangeSearch(query,
                                     std::numeric_limits<float>::max(),
                                     R"({"hgraph":{"ef_search":20,"enable_reorder":true}})",
                                     2);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 2);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() == 2);
}

std::string
MakeHGraphQueryComputerCountParam(const std::string& quantization,
                                  const std::string& reorder_source,
                                  bool store_raw_vector = false,
                                  int build_thread_count = 4,
                                  const std::string& graph_type = "nsw") {
    using namespace fixtures;
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, quantization);
    build_param.thread_count = build_thread_count;
    build_param.graph_io_type = "memory_io";
    build_param.store_raw_vector = store_raw_vector;
    build_param.graph_type = graph_type;

    auto param =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param["index_param"]["use_reorder"].SetBool(true);
    param["index_param"]["reorder_source"].SetString(reorder_source);
    return param.Dump();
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

TEST_CASE("(PR) HGraph query computer count follows cell identity",
          "[ft][hgraph][query_computer][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t kDim = 16;
    // HGraph's fixed level RNG samples route-layer nodes within this prefix.
    constexpr uint64_t kBaseCount = 200;
    constexpr int64_t kResultSize = 10;
    const bool precise_reorder = GENERATE(false, true);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    INFO(fmt::format("reorder_source={}", precise_reorder ? "precise" : "base"));

    auto param = MakeHGraphQueryComputerCountParam(precise_reorder ? "fp32,fp32,memory_io" : "fp32",
                                                   precise_reorder ? "precise" : "base",
                                                   false,
                                                   4,
                                                   graph_type);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(kDim, kBaseCount, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);
    auto query = fixtures::get_one_query(dataset->query_, 0);

    constexpr const char* kSearchParam = R"({
        "hgraph": {
            "ef_search": 32,
            "parallelism": 1,
            "enable_reorder": true,
            "brute_force_threshold": 0.0
        }
    })";
    constexpr const char* kParallelSearchParam = R"({
        "hgraph": {
            "ef_search": 32,
            "parallelism": 4,
            "enable_reorder": true,
            "brute_force_threshold": 0.0
        }
    })";
    constexpr const char* kBruteForceSearchParam = R"({
        "hgraph": {
            "ef_search": 32,
            "parallelism": 1,
            "enable_reorder": true,
            "brute_force_threshold": 1.0
        }
    })";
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

TEST_CASE("(PR) HGraph reasoning query computer count follows raw cell identity",
          "[ft][hgraph][query_computer][reasoning][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t kDim = 16;
    constexpr uint64_t kBaseCount = 200;
    constexpr int64_t kResultSize = 10;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    constexpr const char* kSearchParam = R"({
        "hgraph": {
            "ef_search": 32,
            "parallelism": 1,
            "enable_reorder": true,
            "brute_force_threshold": 0.0
        }
    })";

    struct TestCase {
        const char* quantization;
        const char* reorder_source;
        uint64_t expected_count;
    };
    const TestCase test_cases[] = {
        {"sq8", "base", 2},
        {"sq8,sq8,memory_io", "precise", 3},
        {"sq8,fp32,memory_io", "precise", 2},
    };

    for (const auto& test_case : test_cases) {
        DYNAMIC_SECTION("quantization=" << test_case.quantization
                                        << ", reorder_source=" << test_case.reorder_source) {
            auto param = MakeHGraphQueryComputerCountParam(
                test_case.quantization, test_case.reorder_source, true, 4, graph_type);
            auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
            auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(kDim, kBaseCount, "l2");
            TestIndex::TestBuildIndex(index, dataset, true);
            auto query = fixtures::get_one_query(dataset->query_, 0);

            vsag::SearchRequest request;
            request.topk_ = kResultSize;
            request.params_str_ = kSearchParam;
            request.query_ = query;
            request.expected_labels_ = {dataset->base_->GetIds()[0]};

            auto result = index->SearchWithRequest(request);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() > 0);
            REQUIRE_FALSE(result.value()->GetReasoning().empty());
            auto values = result.value()->GetStatistics({"query_computer_count"});
            REQUIRE(values.size() == 1);
            REQUIRE(std::stoull(values.front()) == test_case.expected_count);
        }
    }
}

TEST_CASE("(PR) HGraph parallel search falls back without an executor",
          "[ft][hgraph][parallel_fallback][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t kDim = 16;
    constexpr uint64_t kBaseCount = 200;
    constexpr int64_t kResultSize = 10;
    const bool precise_reorder = GENERATE(false, true);
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    INFO(fmt::format("reorder_source={}", precise_reorder ? "precise" : "base"));

    auto param = MakeHGraphQueryComputerCountParam(precise_reorder ? "fp32,fp32,memory_io" : "fp32",
                                                   precise_reorder ? "precise" : "base",
                                                   false,
                                                   1,
                                                   graph_type);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(kDim, kBaseCount, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);
    auto query = fixtures::get_one_query(dataset->query_, 0);

    constexpr const char* kSerialSearchParam = R"({
        "hgraph": {
            "ef_search": 32,
            "parallelism": 1,
            "enable_reorder": true,
            "brute_force_threshold": 0.0
        }
    })";
    constexpr const char* kParallelSearchParam = R"({
        "hgraph": {
            "ef_search": 32,
            "parallelism": 4,
            "enable_reorder": true,
            "brute_force_threshold": 0.0
        }
    })";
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
    SECTION("Empty parameters") {
        auto param = "{}";
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("No dim param") {
        auto param = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        REQUIRE_THROWS(TestFactory(name, param, false));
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
        REQUIRE_THROWS(TestFactory(name, param, false));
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
        REQUIRE_THROWS(TestFactory(name, param, false));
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
        REQUIRE_THROWS(TestFactory(name, param, false));
        auto float_param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 3.51,
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        REQUIRE_THROWS(TestFactory(name, float_param, false));
    }

    SECTION("Miss hgraph param") {
        auto param = GENERATE(
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                }}
            }})",
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35
            }})");
        REQUIRE_THROWS(TestFactory(name, param, false));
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
        REQUIRE_THROWS(TestFactory(name, param, false));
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
        REQUIRE_THROWS(TestFactory(name, param, false));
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
        REQUIRE_THROWS(TestFactory(name, param, false));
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
                INFO(index->GetStats());
                vsag::SearchRequest request;
                request.topk_ = 100;
                request.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
                request.query_ = dataset->query_;
                auto raw_num = dataset->query_->GetNumElements();
                dataset->query_->NumElements(10);
                INFO(index->AnalyzeIndexBySearch(request));
                dataset->query_->NumElements(raw_num);
            }
        }
    }
}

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
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;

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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                float factors[4]{4, 0.5, -2.0F, 100};
                for (int i = 0; i < 4; i++) {
                    auto search_param = fmt::format(search_param_template, factors[i], false);
                    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
                }
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

TEST_CASE("HGraph user-defined precise IO builds and searches", "[ft][hgraph][user_defined_io]") {
    struct Store {
        std::mutex mutex;
        std::vector<uint8_t> bytes;
        uint64_t reads{0};
        uint64_t writes{0};
        uint64_t resizes{0};
    };
    auto make_storage = [](const std::shared_ptr<Store>& store) {
        return vsag::Factory::CreateUserDefinedIO(
            [store](uint64_t offset, uint64_t len, void* destination) {
                std::lock_guard<std::mutex> lock(store->mutex);
                if (offset > store->bytes.size() or len > store->bytes.size() - offset) {
                    throw std::runtime_error("read out of bounds");
                }
                if (len > 0) {
                    std::memcpy(destination, store->bytes.data() + offset, len);
                }
                ++store->reads;
            },
            [store](uint64_t offset, uint64_t len, const void* source) {
                std::lock_guard<std::mutex> lock(store->mutex);
                if (offset > UINT64_MAX - len) {
                    throw std::runtime_error("write overflow");
                }
                if (offset + len > store->bytes.size()) {
                    store->bytes.resize(offset + len);
                }
                if (len > 0) {
                    std::memcpy(store->bytes.data() + offset, source, len);
                }
                ++store->writes;
            },
            [store](uint64_t size) {
                std::lock_guard<std::mutex> lock(store->mutex);
                store->bytes.resize(size);
                ++store->resizes;
            },
            0);
    };
    auto store = std::make_shared<Store>();
    auto storage = make_storage(store);
    vsag::UserDefinedIOSet storages;
    storages.Set("hgraph_precise", storage.reader, storage.writer);

    constexpr int64_t dim = 16;
    constexpr int64_t count = 256;
    std::vector<int64_t> ids(count);
    std::vector<float> vectors(count * dim);
    std::mt19937 generator(424242);
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = 1000 + i;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = distribution(generator);
        }
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const std::string external_param = R"({
        "dtype":"float32","metric_type":"l2","dim":16,
        "index_param":{"use_reorder":true,"build_by_base":false,
        "base_quantization_type":"sq8","base_io_type":"block_memory_io",
        "precise_quantization_type":"fp32","precise_io_type":"user_defined_io",
        "precise_user_defined_io":"hgraph_precise","graph_io_type":"block_memory_io",
        "graph_type":"odescent","max_degree":32,"ef_construction":100,
        "build_thread_count":1,"graph_iter_turn":5}}
    )";
    auto external = vsag::Factory::CreateIndex("hgraph", external_param, storages);
    REQUIRE(external.has_value());
    REQUIRE(external.value()->Build(base).has_value());
    REQUIRE(store->writes > 0);
    REQUIRE(store->resizes > 0);
    REQUIRE(store->reads > 0);
    REQUIRE_FALSE(store->bytes.empty());

    const std::string memory_param = R"({
        "dtype":"float32","metric_type":"l2","dim":16,
        "index_param":{"use_reorder":true,"build_by_base":false,
        "base_quantization_type":"sq8","base_io_type":"block_memory_io",
        "precise_quantization_type":"fp32","precise_io_type":"block_memory_io",
        "graph_io_type":"block_memory_io","graph_type":"odescent","max_degree":32,
        "ef_construction":100,"build_thread_count":1,"graph_iter_turn":5}}
    )";
    auto baseline = vsag::Factory::CreateIndex("hgraph", memory_param).value();
    REQUIRE(baseline->Build(base).has_value());

    std::vector<float> query_vector(dim);
    for (int64_t j = 0; j < dim; ++j) {
        query_vector[j] = vectors[37 * dim + j] + static_cast<float>(j + 1) * 0.0001F;
    }
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);
    const auto reads_before_search = store->reads;
    auto actual = external.value()->KnnSearch(query, 10, R"({"hgraph":{"ef_search":200}})");
    auto expected = baseline->KnnSearch(query, 10, R"({"hgraph":{"ef_search":200}})");
    REQUIRE(actual.has_value());
    REQUIRE(expected.has_value());
    REQUIRE(store->reads > reads_before_search);
    // Search results report their count through GetDim() in this codebase (see the
    // GetDim() == topk assertions across tests/); GetNumElements() would be the query count.
    REQUIRE(actual.value()->GetDim() == 10);
    REQUIRE(expected.value()->GetDim() == 10);
    for (int64_t i = 0; i < 10; ++i) {
        REQUIRE(actual.value()->GetIds()[i] == expected.value()->GetIds()[i]);
        REQUIRE(std::abs(actual.value()->GetDistances()[i] - expected.value()->GetDistances()[i]) <
                0.0001F);
    }

    SECTION("ReaderSet restore preserves the independent writable pair") {
        const auto source_bytes = store->bytes;
        auto serialized = external.value()->Serialize();
        REQUIRE(serialized.has_value());
        auto restored_store = std::make_shared<Store>();
        auto restored_storage = make_storage(restored_store);
        vsag::UserDefinedIOSet restored_storages;
        restored_storages.Set("hgraph_precise", restored_storage.reader, restored_storage.writer);
        auto restored =
            vsag::Factory::CreateIndex("hgraph", external_param, restored_storages).value();
        REQUIRE(restored->CheckFeature(vsag::IndexFeature::SUPPORT_DESERIALIZE_READER_SET));
        {
            vsag::ReaderSet readers;
            for (const auto& key : serialized.value().GetKeys()) {
                readers.Set(key,
                            std::make_shared<fixtures::TestReader>(serialized.value().Get(key)));
            }
            auto result = restored->Deserialize(readers);
            REQUIRE(result.has_value());
        }
        REQUIRE(restored->GetNumElements() == count);
        REQUIRE(restored_store->writes > 0);
        REQUIRE(restored_store->bytes == source_bytes);
        const auto reads_before = restored_store->reads;
        auto restored_result = restored->KnnSearch(query, 10, R"({"hgraph":{"ef_search":200}})");
        REQUIRE(restored_result.has_value());
        REQUIRE(restored_store->reads > reads_before);
        for (int64_t i = 0; i < 10; ++i) {
            REQUIRE(restored_result.value()->GetIds()[i] == actual.value()->GetIds()[i]);
            REQUIRE(std::abs(restored_result.value()->GetDistances()[i] -
                             actual.value()->GetDistances()[i]) < 0.0001F);
        }
        auto appended = vsag::Dataset::Make();
        int64_t appended_id = 9000;
        appended->NumElements(1)
            ->Dim(dim)
            ->Ids(&appended_id)
            ->Float32Vectors(query_vector.data())
            ->Owner(false);
        const auto writes_before = restored_store->writes;
        REQUIRE(restored->Add(appended).has_value());
        REQUIRE(restored_store->writes > writes_before);
        REQUIRE(restored->GetNumElements() == count + 1);
        REQUIRE(store->bytes == source_bytes);
    }
}

TEST_CASE("HGraph user-defined IO rejects missing pair", "[ft][hgraph][user_defined_io]") {
    const std::string param = R"({
        "dtype":"float32","metric_type":"l2","dim":16,
        "index_param":{"use_reorder":true,"base_quantization_type":"sq8",
        "precise_quantization_type":"fp32","precise_io_type":"user_defined_io",
        "precise_user_defined_io":"missing"}}
    )";
    vsag::UserDefinedIOSet storages;
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", param, storages).has_value());
}

TEST_CASE("HGraph user-defined IO lifecycle copies are guarded", "[ft][hgraph][user_defined_io]") {
    struct Store {
        std::mutex mutex;
        std::vector<uint8_t> bytes;
    };
    auto store = std::make_shared<Store>();
    auto storage = vsag::Factory::CreateUserDefinedIO(
        [store](uint64_t offset, uint64_t len, void* destination) {
            std::lock_guard<std::mutex> lock(store->mutex);
            if (offset > store->bytes.size() or len > store->bytes.size() - offset) {
                throw std::runtime_error("read out of bounds");
            }
            if (len > 0) {
                std::memcpy(destination, store->bytes.data() + offset, len);
            }
        },
        [store](uint64_t offset, uint64_t len, const void* source) {
            std::lock_guard<std::mutex> lock(store->mutex);
            if (offset + len > store->bytes.size()) {
                store->bytes.resize(offset + len);
            }
            if (len > 0) {
                std::memcpy(store->bytes.data() + offset, source, len);
            }
        },
        [store](uint64_t size) {
            std::lock_guard<std::mutex> lock(store->mutex);
            store->bytes.resize(size);
        },
        0);
    vsag::UserDefinedIOSet storages;
    storages.Set("hgraph_precise", storage.reader, storage.writer);

    constexpr int64_t dim = 16;
    constexpr int64_t count = 128;
    std::vector<int64_t> ids(count);
    std::vector<float> vectors(count * dim);
    std::mt19937 generator(97);
    std::uniform_real_distribution<float> distribution(-1.0F, 1.0F);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = 1000 + i;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = distribution(generator);
        }
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const std::string param = R"({
        "dtype":"float32","metric_type":"l2","dim":16,
        "index_param":{"use_reorder":true,"build_by_base":false,
        "base_quantization_type":"sq8","base_io_type":"block_memory_io",
        "precise_quantization_type":"fp32","precise_io_type":"user_defined_io",
        "precise_user_defined_io":"hgraph_precise","graph_io_type":"block_memory_io",
        "graph_type":"odescent","max_degree":32,"ef_construction":100,
        "build_thread_count":1,"graph_iter_turn":5}}
    )";
    auto index = vsag::Factory::CreateIndex("hgraph", param, storages).value();
    REQUIRE(index->Build(base).has_value());
    const auto size_after_build = store->bytes.size();

    // Clone / ExportModel would re-bind this storage pair into a second HGraph and
    // resize or overwrite the shared backing bytes; both must stay unsupported.
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CLONE));
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_EXPORT_MODEL));
    auto cloned = index->Clone();
    REQUIRE_FALSE(cloned.has_value());
    REQUIRE(cloned.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    auto model = index->ExportModel();
    REQUIRE_FALSE(model.has_value());
    REQUIRE(model.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);

    // A memory-IO index with the same other parameters keeps lifecycle copies.
    const std::string memory_param = R"({
        "dtype":"float32","metric_type":"l2","dim":16,
        "index_param":{"use_reorder":true,"build_by_base":false,
        "base_quantization_type":"sq8","base_io_type":"block_memory_io",
        "precise_quantization_type":"fp32","precise_io_type":"block_memory_io",
        "graph_io_type":"block_memory_io","graph_type":"odescent","max_degree":32,
        "ef_construction":100,"build_thread_count":1,"graph_iter_turn":5}}
    )";
    auto memory_index = vsag::Factory::CreateIndex("hgraph", memory_param).value();
    REQUIRE(memory_index->Build(base).has_value());
    REQUIRE(memory_index->CheckFeature(vsag::IndexFeature::SUPPORT_CLONE));
    REQUIRE(memory_index->CheckFeature(vsag::IndexFeature::SUPPORT_EXPORT_MODEL));
    REQUIRE(store->bytes.size() == size_after_build);
}

TEST_CASE("HGraph user-defined IO rejects invalid binding names", "[ft][hgraph][user_defined_io]") {
    for (const auto* name : {"null", "42", "false", "[]", "{}", "\"\""}) {
        const std::string param = std::string(R"({
            "dtype":"float32","metric_type":"l2","dim":16,
            "index_param":{"use_reorder":true,"base_quantization_type":"sq8",
            "precise_quantization_type":"fp32","precise_io_type":"user_defined_io",
            "precise_user_defined_io":)") +
                                  name + "}}";
        vsag::UserDefinedIOSet storages;
        auto result = vsag::Factory::CreateIndex("hgraph", param, storages);
        REQUIRE_FALSE(result.has_value());
        const auto* expected = std::string(name) == "\"\""
                                   ? "precise_user_defined_io must be non-empty"
                                   : "precise_user_defined_io must be a string";
        REQUIRE(result.error().message.find(expected) != std::string::npos);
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
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestTrainAndAdd(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Train & Add Test", "[ft][build][hgraph]", TestHGraphTrainAndAddTest)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search Empty Index",
                             "[ft][hgraph]") {
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto resource =
        HGraphTestIndex::GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    for (const auto& metric_type : resource->metric_types) {
        auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
        auto ex_search_param = fmt::format(fixtures::search_param_tmp, 200, true);
        auto dim = resource->dims.front();
        auto& [base_quantization_str, recall] = all_test_cases[0];
        vsag::Options::Instance().set_block_size_limit(size);
        HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, base_quantization_str);
        auto param = GenerateHGraphBuildParametersString(build_param);
        auto index = TestFactory(name, param, true);
        auto dataset = pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
        auto batch_query = vsag::Dataset::Make();
        batch_query->NumElements(2)
            ->Dim(dataset->query_->GetDim())
            ->Float32Vectors(dataset->query_->GetFloat32Vectors())
            ->Owner(false);
        auto batch_result = index->KnnSearch(batch_query, 10, search_param);
        REQUIRE(batch_result.has_value());
        REQUIRE(batch_result.value()->GetNumElements() == batch_query->GetNumElements());
        // Batch KNN preserves requested row width on an empty index; every
        // slot is padding rather than dropping the two-query shape.
        REQUIRE(batch_result.value()->GetDim() == 10);
        for (int64_t i = 0; i < 20; ++i) {
            REQUIRE(batch_result.value()->GetIds()[i] == -1);
            REQUIRE(batch_result.value()->GetDistances()[i] ==
                    std::numeric_limits<float>::infinity());
        }

        auto removed_index = TestFactory(name, param, true);
        TestIndex::TestBuildIndex(removed_index, dataset, true);
        std::vector<int64_t> removed_ids(
            dataset->base_->GetIds(), dataset->base_->GetIds() + dataset->base_->GetNumElements());
        auto remove_result = removed_index->Remove(removed_ids, vsag::RemoveMode::MARK_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == removed_ids.size());
        auto removed_batch_result = removed_index->KnnSearch(batch_query, 10, search_param);
        REQUIRE(removed_batch_result.has_value());
        REQUIRE(removed_batch_result.value()->GetNumElements() == batch_query->GetNumElements());
        // Batch KNN preserves requested row width on an empty index; every
        // slot is padding rather than dropping the two-query shape.
        REQUIRE(removed_batch_result.value()->GetDim() == 10);
        for (int64_t i = 0; i < 20; ++i) {
            REQUIRE(removed_batch_result.value()->GetIds()[i] == -1);
            REQUIRE(removed_batch_result.value()->GetDistances()[i] ==
                    std::numeric_limits<float>::infinity());
        }

        vsag::SearchRequest batch_range_request;
        batch_range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
        batch_range_request.query_ = batch_query;
        batch_range_request.radius_ = 10.0F;
        batch_range_request.limited_size_ = 1;
        batch_range_request.params_str_ = search_param;
        auto batch_range_result = index->SearchWithRequest(batch_range_request);
        REQUIRE_FALSE(batch_range_result.has_value());
        auto direct_batch_range_result = index->RangeSearch(batch_query, 10.0F, search_param, 1);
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
        // with ex info empty index
        build_param.extra_info_size = 256;
        auto ex_param = GenerateHGraphBuildParametersString(build_param);
        auto ex_index = TestFactory(name, param, true);
        auto ex_dataset = pool.GetDatasetAndCreate(
            dim, resource->base_count, metric_type, false, 0.8, build_param.extra_info_size);
        TestKnnSearchExFilter(ex_index, ex_dataset, ex_search_param, recall, false);
        TestKnnSearchIter(ex_index, ex_dataset, ex_search_param, recall, false, true);
        auto index2 = TestIndex::TestFactory(name, param, true);
        TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
        index2 = TestIndex::TestFactory(name, param, true);
        TestIndex::TestSerializeBinarySet(index, index2, dataset, search_param, true);
        index2 = TestIndex::TestFactory(name, param, true);
        TestIndex::TestSerializeReaderSet(index, index2, dataset, search_param, name, true);
        index2 = TestIndex::TestFactory(name, param, true);
        TestIndex::TestSerializeWriteFunc(index, index2, dataset, search_param, true);
        vsag::Options::Instance().set_block_size_limit(origin_size);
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
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);

                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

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

    HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, quantization);
    build_param.graph_type = "pipnn";
    build_param.graph_storage = graph_storage;
    build_param.thread_count = 4;
    build_param.store_raw_vector = true;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, metric_type);
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildIndex(index, dataset, true);
    TestIndex::TestExportIDs(index, dataset);
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);

    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

TEST_CASE("HGraph PiPNN supports remove after build", "[ft][hgraph][remove][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 200;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.graph_type = "pipnn";
    build_param.support_remove = true;
    build_param.thread_count = 4;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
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

    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, quantization);
    build_param.graph_type = "pipnn";
    build_param.graph_storage = graph_storage;
    build_param.support_duplicate = true;
    build_param.thread_count = 4;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(dim, count, "l2");
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildDuplicateIndex(index, dataset, "prefix", true);
    auto duplicate_query = vsag::Dataset::Make();
    duplicate_query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    for (const int64_t search_thread_count : {1, 2}) {
        const auto duplicate_search_param =
            fmt::format(R"({{"hgraph":{{"ef_search":200,"parallel_search_thread_count":{}}}}})",
                        search_thread_count);
        auto duplicate_result = index->KnnSearch(duplicate_query, 10, duplicate_search_param);
        REQUIRE(duplicate_result.has_value());
        REQUIRE(duplicate_result.value()->GetDim() == 10);
        const auto duplicate_distance = duplicate_result.value()->GetDistances()[0];
        for (int64_t i = 0; i < duplicate_result.value()->GetDim(); ++i) {
            REQUIRE(std::abs(duplicate_result.value()->GetDistances()[i] - duplicate_distance) <=
                    2e-6F);
        }
    }
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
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
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                build_param.use_attr_filter = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                if (not index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    return;
                }
                auto build_result = index->Build(dataset->base_);
                REQUIRE(build_result.has_value());
                TestIndex::TestWithAttr(index, dataset, search_param, false);
                auto index2 = TestIndex::TestFactory(HGraphTestIndex::name, param, true);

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

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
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

TEST_CASE("(PR) HGraph SearchWithRequest Reasoning", "[ft][hgraph][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 32, false);
    req.query_ = query;
    req.expected_labels_ = {dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["routing"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations"].GetUint64() ==
            statistics["distance_evaluations_by_phase"]["routing"].GetUint64() +
                statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() +
                statistics["distance_evaluations_by_phase"]["rerank"].GetUint64());

    vsag::IteratorContext* iter_ctx = nullptr;
    auto iterator_result = index->KnnSearch(
        query, 5, req.params_str_, std::make_shared<RejectAllFilter>(), iter_ctx, false);
    REQUIRE(iterator_result.has_value());
    REQUIRE(iterator_result.value()->GetDim() == 0);
    auto iterator_statistics = vsag::JsonType::Parse(iterator_result.value()->GetStatistics());
    REQUIRE(iterator_statistics["distance_evaluations"].GetUint64() > 0);
    REQUIRE(iterator_statistics["distance_evaluations"].GetUint64() ==
            iterator_statistics["distance_evaluations_by_phase"]["routing"].GetUint64() +
                iterator_statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() +
                iterator_statistics["distance_evaluations_by_phase"]["rerank"].GetUint64());
    REQUIRE(iterator_statistics["complete"].GetBool());
    delete iter_ctx;

    req.enable_filter_ = true;
    req.filter_ = std::make_shared<RejectAllFilter>();

    auto empty_result = index->SearchWithRequest(req);
    REQUIRE(empty_result.has_value());
    REQUIRE(empty_result.value()->GetDim() == 0);
    REQUIRE_FALSE(empty_result.value()->GetReasoning().empty());
    REQUIRE(empty_result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(empty_result.value()->GetReasoning().find("diagnosis") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Found Verification", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 10;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req.query_ = query;

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];

    req.expected_labels_ = {found_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("1/1") != std::string::npos);
    REQUIRE(reasoning.find("0 missed") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Multiple Labels Mixed", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req.query_ = query;

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];
    int64_t unlikely_label = dataset->base_->GetNumElements() + 99999;

    req.expected_labels_ = {found_label, unlikely_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("expected_analysis") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Does Not Affect Results", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req_without;
    req_without.topk_ = 10;
    req_without.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req_without.query_ = query;

    auto result_without = index->SearchWithRequest(req_without);
    REQUIRE(result_without.has_value());
    REQUIRE(result_without.value()->GetDim() > 0);

    vsag::SearchRequest req_with;
    req_with.topk_ = 10;
    req_with.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req_with.query_ = query;
    req_with.expected_labels_ = {result_without.value()->GetIds()[0]};

    auto result_with = index->SearchWithRequest(req_with);
    REQUIRE(result_with.has_value());
    REQUIRE(result_with.value()->GetDim() == result_without.value()->GetDim());

    auto dim_without = result_without.value()->GetDim();
    for (int64_t i = 0; i < dim_without; ++i) {
        REQUIRE(result_with.value()->GetIds()[i] == result_without.value()->GetIds()[i]);
        REQUIRE(result_with.value()->GetDistances()[i] ==
                result_without.value()->GetDistances()[i]);
    }
}

TEST_CASE("(PR) HGraph Reasoning Empty Expected Labels", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 32, false);
    req.query_ = query;
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Zero Overhead When Disabled", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 64, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(64, 1000, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    constexpr uint64_t warmup_rounds = 20;
    constexpr uint64_t measure_rounds = 20;
    constexpr uint64_t measure_samples = 7;
    // CI runs this test beside six other functional-test processes. Alternating the order and
    // taking the median prevents one scheduler interruption from looking like request overhead.

    std::string search_params = fmt::format(fixtures::search_param_tmp, 100, false);

    vsag::SearchRequest req_no_reasoning;
    req_no_reasoning.topk_ = 10;
    req_no_reasoning.params_str_ = search_params;
    req_no_reasoning.query_ = query;
    req_no_reasoning.expected_labels_ = {};

    for (uint64_t i = 0; i < warmup_rounds; ++i) {
        REQUIRE(index->KnnSearch(query, 10, search_params, vsag::BitsetPtr(nullptr)).has_value());
        REQUIRE(index->SearchWithRequest(req_no_reasoning).has_value());
    }

    auto measure = [&](const auto& search) {
        auto start = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < measure_rounds; ++i) {
            auto result = search();
            REQUIRE(result.has_value());
        }
        return std::chrono::steady_clock::now() - start;
    };
    auto baseline_search = [&] {
        return index->KnnSearch(query, 10, search_params, vsag::BitsetPtr(nullptr));
    };
    auto no_reasoning_search = [&] { return index->SearchWithRequest(req_no_reasoning); };

    std::vector<double> ratios;
    ratios.reserve(measure_samples);
    for (uint64_t sample = 0; sample < measure_samples; ++sample) {
        std::chrono::steady_clock::duration baseline_duration;
        std::chrono::steady_clock::duration no_reasoning_duration;
        if (sample % 2 == 0) {
            baseline_duration = measure(baseline_search);
            no_reasoning_duration = measure(no_reasoning_search);
        } else {
            no_reasoning_duration = measure(no_reasoning_search);
            baseline_duration = measure(baseline_search);
        }
        ratios.push_back(static_cast<double>(no_reasoning_duration.count()) /
                         static_cast<double>(std::max(baseline_duration.count(),
                                                      decltype(baseline_duration.count()){1})));
    }

    std::sort(ratios.begin(), ratios.end());
    REQUIRE(ratios[measure_samples / 2] < 1.5);
}

TEST_CASE("(PR) HGraph Custom Batch Distance", "[ft][hgraph][custom_distance][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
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

    request.distance_batch_size_ = 0;
    auto invalid_batch_size = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_batch_size.has_value());
    REQUIRE(invalid_batch_size.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.distance_batch_size_ = 1;
    request.distance_batch_func_ = [](const int64_t*, uint64_t, float* distances) {
        distances[0] = std::numeric_limits<float>::quiet_NaN();
    };
    auto non_finite_score = index->SearchWithRequest(request);
    REQUIRE_FALSE(non_finite_score.has_value());
    REQUIRE(non_finite_score.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.distance_batch_func_ = [](const int64_t*, uint64_t count, float* distances) {
        std::fill(distances, distances + count, 0.0F);
    };
    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    auto unsupported_range = index->SearchWithRequest(request);
    REQUIRE_FALSE(unsupported_range.has_value());
    REQUIRE(unsupported_range.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.topk_ = 5;
    request.params_str_ = R"({"hgraph":{"ef_search":256,"parallelism":2}})";
    auto unsupported_parallel = index->SearchWithRequest(request);
    REQUIRE_FALSE(unsupported_parallel.has_value());
    REQUIRE(unsupported_parallel.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.params_str_ = R"({"hgraph":{"ef_search":256,"brute_force_threshold":0.1}})";
    auto unsupported_brute_force = index->SearchWithRequest(request);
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
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                build_param.store_raw_vector = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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

                // Set block size limit for current test iteration
                vsag::Options::Instance().set_block_size_limit(size);

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param1(
                    metric_type, dim, base_quantization_str1);
                build_param1.graph_type = resource->graph_type;
                build_param1.store_raw_vector = true;
                auto param1 = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param1);

                // Generate alter index param
                HGraphTestIndex::HGraphBuildParam build_param2(
                    metric_type, dim, base_quantization_str2);
                build_param2.graph_type = resource->graph_type;
                build_param2.store_raw_vector = true;
                auto param2 = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param2);

                // Create index and dataset
                auto index1 = TestIndex::TestFactory(
                    test_index->name, param1, true);  // non-empty, used for test tune
                auto index2 = TestIndex::TestFactory(
                    test_index->name, param2, true);  // empty, used for test serialize and general

                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false,
                                                                         0.8,
                                                                         0,
                                                                         16,
                                                                         "dense",
                                                                         resource->query_count);
                TestIndex::TestBuildIndex(index1, dataset, true);

                if (not is_tested_disable_future_tuning) {
                    auto index3 = TestIndex::TestFactory(test_index->name, param1, true);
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
                    auto set_result = index3->Tune(param2, true);
                    REQUIRE(set_result.has_value());
                    REQUIRE(set_result.value());

                    set_result = index3->Tune(param2, false);
                    REQUIRE(set_result.has_value());
                    REQUIRE_FALSE(set_result.value());
                    is_tested_disable_future_tuning = true;
                }

                // set index param
                auto set_result = index1->Tune(param2);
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

                // Restore original block size limit
                vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    vsag::Options::Instance().set_block_size_limit(size);

    int64_t dim = 128;
    auto metric_type = "l2";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));

    std::string param1 = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0,
            "store_raw_vector": true
        }}
    }})",
                                     metric_type,
                                     dim);

    param1 = WithHGraphGraphType(param1, graph_type);
    auto index = TestIndex::TestFactory("hgraph", param1, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, 200, metric_type);
    TestIndex::TestBuildIndex(index, dataset, true);

    std::string param2 = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "ignore_reorder": true,
            "base_quantization_type": "fp32",
            "precise_quantization_type": "fp32",
            "precise_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0
        }}
    }})",
                                     metric_type,
                                     dim);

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

    vsag::Options::Instance().set_block_size_limit(origin_size);
}

static void
TestHGraphODescentBuild(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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

                // Set block size limit for current test iteration
                vsag::Options::Instance().set_block_size_limit(size);

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = "odescent";
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                // Create index and dataset
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                // Execute build test
                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);

                // Restore original block size limit
                vsag::Options::Instance().set_block_size_limit(origin_size);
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
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_remove = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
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
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                build_param.graph_storage = "compressed";
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto model = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                auto ret = model->Train(dataset->base_);
                REQUIRE(ret.has_value() == true);
                auto merge_index = TestIndex::TestMergeIndexWithSameModel(model, dataset, 5, true);
                HGraphTestIndex::TestGeneral(merge_index, dataset, search_param, recall);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Merge", "[ft][merge][hgraph]", TestHGraphMerge)

static void
TestHGraphAdd(const fixtures::HGraphTestIndexPtr& test_index,
              const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestAddIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Add", "[ft][build][hgraph]", TestHGraphAdd)

static void
TestHGraphNonstandardID(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type, false, 0.8, 0, 48);
                TestIndex::TestAddIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
                vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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
                    vsag::Options::Instance().set_block_size_limit(size);
                    HGraphTestIndex::HGraphBuildParam build_param(
                        metric_type, dim, base_quantization_str);
                    build_param.graph_type = resource->graph_type;
                    build_param.support_duplicate = true;
                    build_param.graph_storage = graph_storage;
                    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                    auto index = TestIndex::TestFactory(test_index->name, param, true);
                    auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(
                        dim, resource->base_count, metric_type);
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
                        auto index2 = TestIndex::TestFactory(test_index->name, param, true);
                        TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                    }
                    vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        auto dataset = HGraphTestIndex::pool.GetNanDataset(metric_type);
        auto dim = dataset->dim_;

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
            vsag::Options::Instance().set_block_size_limit(size);
            HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, base_quantization_str);
            build_param.graph_type = resource->graph_type;
            auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            TestIndex::TestBuildIndex(index, dataset, true);
            TestIndex::TestSearchWithDirtyVector(index, dataset, search_param, true);
            vsag::Options::Instance().set_block_size_limit(origin_size);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search with Dirty Vector",
                                "[ft][search][hgraph]",
                                TestHGraphSearchWithDirtyVector)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search with Sparse Vector",
                             "[ft][concurrent][hgraph]") {
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto metric_type = "ip";
    INFO(fmt::format("metric_type: {}", metric_type));
    auto dim = 128;
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, dim, 0.8);
    auto search_param = fmt::format(fixtures::search_param_tmp, 100, false);
    vsag::Options::Instance().set_block_size_limit(size);

    HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, "sparse");
    build_param.data_type = "sparse";
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestFactory(name, param, true);
    TestConcurrentAdd(index, dataset, true);
    TestGeneral(index, dataset, search_param, true);
    auto index2 = TestIndex::TestFactory(name, param, true);
    TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

static void
TestHGraphConcurrentAdd(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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

                // Set block size limit for current test iteration
                vsag::Options::Instance().set_block_size_limit(size);

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                // Execute build test
                TestIndex::TestConcurrentAdd(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
                // Restore original block size limit
                vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    vsag::Options::Instance().set_block_size_limit(size);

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

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_remove = true;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                // Execute build test
                TestIndex::TestConcurrentAddSearchRemove(index, dataset, search_param, true);
            }
        }
    }
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Concurrent Add Search Remove",
                                "[ft][build][concurrent][hgraph]",
                                TestHGraphConcurrentAddSearchRemove)

static void
TestHGraphSerialize(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                auto index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeBinarySet(index, index2, dataset, search_param, true);
                index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeReaderSet(
                    index, index2, dataset, search_param, test_index->name, true);
                index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeWriteFunc(index, index2, dataset, search_param, true);
                vsag::Options::Instance().set_block_size_limit(origin_size);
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

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    build_param.thread_count = 4;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    const auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 100, "l2");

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
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    build_param.graph_type = graph_type;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 100, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);

    auto index2 = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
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
    auto result = index->KnnSearch(query, 10, search_param);
    auto result2 = index2->KnnSearch(query, 10, search_param);
    auto result3 = index3->KnnSearch(query, 10, search_param);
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
    HGraphTestIndex::HGraphBuildParam build_param("l2", 128, "rabitq,sq8,block_memory_io,32,3");
    build_param.graph_type = graph_type;
    build_param.graph_storage = "compressed";
    build_param.thread_count = 1;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(128, 200, "l2");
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
        auto fixture = MakeHGraphStreamingFixture("sq8,fp32");
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::HIGH_PRECISION_CODES);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing deduplicated code slot map") {
        auto fixture = MakeHGraphStreamingFixture("fp32", true);
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects a code slot map in a non-deduplicated stream") {
        auto deduplicated = MakeHGraphStreamingFixture("fp32", true);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);

                TestIndex::TestBuildIndex(index, dataset, true);
                if (base_quantization_str.find(',') != std::string::npos) {
                    build_param.quantization_str += ",reader_io";
                }
                auto reader_param =
                    HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index2 = TestIndex::TestFactory(test_index->name, reader_param, true);
                TestIndex::TestSerializeReaderSet(
                    index, index2, dataset, search_param, test_index->name, true);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Reader IO", "[ft][serialize][hgraph]", TestHGraphReaderIO)

static void
TestHGraphClone(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 32;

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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestClone(index, dataset, search_param);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Clone", "[ft][clone][hgraph]", TestHGraphClone)

static void
TestHGraphExportModel(const fixtures::HGraphTestIndexPtr& test_index,
                      const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto index2 = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestExportModel(index, index2, dataset, search_param);
                vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto allocator = std::make_shared<fixtures::RandomAllocator>();

    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.thread_count = 1;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = vsag::Factory::CreateIndex(test_index->name, param, allocator.get());
                if (not index.has_value()) {
                    continue;
                }
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestContinueAddIgnoreRequire(index.value(), dataset);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build & ContinueAdd Test With Random Allocator",
                                "[ft][build][hgraph]",
                                TestHGraphRandomAllocator)

static void
TestHGraphDuplicateBuild(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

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
                    vsag::Options::Instance().set_block_size_limit(size);

                    HGraphTestIndex::HGraphBuildParam build_param(
                        metric_type, dim, base_quantization_str);
                    build_param.support_duplicate = true;
                    build_param.graph_storage = graph_storage;
                    build_param.graph_type = resource->graph_type;
                    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                    auto index = TestIndex::TestFactory(test_index->name, param, true);
                    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
                    TestIndex::TestDuplicateAdd(index, dataset);
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                    vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;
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
                vsag::Options::Instance().set_block_size_limit(size);
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         estimate_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestEstimateMemory(test_index->name, param, dataset);
                TestIndex::TestGetMemoryUsage(test_index->name, param, dataset);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Estimate Memory And Get Memory Usage",
                                "[ft][memory][hgraph]",
                                TestHGraphEstimateMemoryAndGetMemoryUsage)

TEST_CASE("HGraph EstimateBuildMemory for in-memory NSW build", "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 512, "l2");
    for (const auto& quantization : {"fp32", "sq8", "sq8_uniform"}) {
        HGraphTestIndex::HGraphBuildParam build_param("l2", 16, quantization);
        build_param.graph_type = "nsw";
        build_param.thread_count = 1;
        auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
        INFO(fmt::format("base_quantization_type: {}", quantization));
        auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);

        // (a) an in-memory NSW build advertises the feature
        REQUIRE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));

        // (b) the build peak is strictly greater than the retained footprint of the same count,
        //     and the estimate grows with the element count
        const uint64_t count = 1024;
        const auto final_estimate = index->EstimateMemory(count);
        const auto build_estimate = index->EstimateBuildMemory(count);
        REQUIRE(build_estimate > final_estimate);
        REQUIRE(build_estimate > index->EstimateBuildMemory(count / 2));

        // boundary: an empty build retains no code, graph or training sample storage
        REQUIRE(index->EstimateBuildMemory(0) == 0);

        // (c) the estimate stays in the same order of magnitude as the allocator footprint
        //     recorded while a real Build() of the same configuration runs
        TestIndex::TestEstimateBuildMemory(HGraphTestIndex::name, param, dataset);
    }
}

TEST_CASE("HGraph EstimateBuildMemory unsupported configuration", "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    // RaBitQ base codes are outside the estimate model, so the feature stays off and the call
    // falls back to the unsupported-operation error of InnerIndexInterface.
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "rabitq");
    build_param.graph_type = "nsw";
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    REQUIRE_THROWS_AS(index->EstimateBuildMemory(100), vsag::VsagException);
    try {
        index->EstimateBuildMemory(100);
        FAIL("EstimateBuildMemory must throw for an unsupported configuration");
    } catch (const vsag::VsagException& e) {
        REQUIRE(e.error_.type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    }
}

TEST_CASE("HGraph EstimateBuildMemory includes reserved capacity and SQ trainer buffers",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;

    SECTION("initial capacity sets the retained-store floor") {
        constexpr int64_t dim = 16;
        constexpr uint64_t count = 512;
        constexpr uint64_t large_capacity = 16384;
        auto make_index = [&](uint64_t init_capacity) {
            HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
            build_param.graph_type = "nsw";
            build_param.graph_io_type = "memory_io";
            build_param.thread_count = 1;
            auto param = vsag::JsonType::Parse(
                HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
            param["index_param"]["base_io_type"].SetString("memory_io");
            param["index_param"]["hgraph_init_capacity"].SetUint64(init_capacity);
            param["index_param"]["max_degree"].SetUint64(4);
            param["index_param"]["ef_construction"].SetUint64(4);
            return TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);
        };
        auto small = make_index(count);
        auto large = make_index(large_capacity);
        REQUIRE(small->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE(large->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));

        const auto small_estimate = small->EstimateBuildMemory(count);
        const auto large_estimate = large->EstimateBuildMemory(count);
        REQUIRE(large_estimate > small_estimate);
        constexpr uint64_t capacity_floor =
            large_capacity * dim * sizeof(float) + large_capacity * (4 + 1) * sizeof(uint32_t);
        REQUIRE(large_estimate >= capacity_floor);
    }

    SECTION("SQ8 retained footprint includes both quantizer bound arrays") {
        constexpr uint64_t dim = 4096;
        constexpr uint64_t count = 2;
        auto make_index = [&](const std::string& quantization) {
            HGraphTestIndex::HGraphBuildParam build_param("l2", dim, quantization);
            build_param.graph_type = "nsw";
            build_param.graph_io_type = "memory_io";
            build_param.thread_count = 1;
            auto param = vsag::JsonType::Parse(
                HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
            param["index_param"]["base_io_type"].SetString("memory_io");
            param["index_param"]["hgraph_init_capacity"].SetUint64(count);
            param["index_param"]["resize_increase_count_bit"].SetUint64(1);
            param["index_param"]["max_degree"].SetUint64(4);
            param["index_param"]["ef_construction"].SetUint64(4);
            return TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);
        };
        auto sq8 = make_index("sq8");
        auto fp32 = make_index("fp32");
        REQUIRE(sq8->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE(fp32->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));

        // Relative to fp32, SQ8 saves three bytes per code coordinate but retains two
        // additional float arrays of dim entries. All other retained terms are identical.
        constexpr uint64_t code_bytes_saved = count * dim * (sizeof(float) - 1);
        constexpr uint64_t bound_array_bytes = 2 * dim * sizeof(float);
        REQUIRE(sq8->EstimateMemory(count) + code_bytes_saved ==
                fp32->EstimateMemory(count) + bound_array_bytes);
        // The retained arrays flow into the build peak alongside the independent training copy.
        REQUIRE(sq8->EstimateBuildMemory(count) >=
                sq8->EstimateMemory(count) + count * dim * sizeof(float));
    }

    SECTION("uniform SQ training includes upper and lower bound buffers") {
        constexpr int64_t dim = 4096;
        constexpr uint64_t count = 2;
        HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "sq8_uniform");
        build_param.graph_type = "nsw";
        build_param.graph_io_type = "memory_io";
        build_param.thread_count = 1;
        auto param = vsag::JsonType::Parse(
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
        param["index_param"]["base_io_type"].SetString("memory_io");
        param["index_param"]["hgraph_init_capacity"].SetUint64(count);
        param["index_param"]["resize_increase_count_bit"].SetUint64(1);
        param["index_param"]["max_degree"].SetUint64(4);
        param["index_param"]["ef_construction"].SetUint64(4);
        auto index = TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);
        REQUIRE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));

        const auto estimate = index->EstimateBuildMemory(count);
        const auto estimated_bytes_per_dim = estimate / dim;
        // Two sampled float rows plus upper(dim) and lower(dim) dominate this small build.
        // Keep a broad bound around the expected ~18 bytes/dim instead of an exact total.
        REQUIRE(estimated_bytes_per_dim >= 16);
        REQUIRE(estimated_bytes_per_dim < 24);
    }
}

TEST_CASE("HGraph EstimateBuildMemory rejects unmodelled storage", "[ft][memory][hgraph][build]") {
    using namespace fixtures;

    SECTION("file-backed precise codes used for construction") {
        for (const bool enable_read_cache : {false, true}) {
            HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "sq8,fp32,buffer_io");
            build_param.graph_type = "nsw";
            build_param.thread_count = 1;
            auto param = vsag::JsonType::Parse(
                HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
            param["index_param"]["build_by_base"].SetBool(false);
            param["index_param"]["precise_enable_read_cache"].SetBool(enable_read_cache);
            param["index_param"]["precise_cache_total_size"].SetUint64(1024 * 1024);
            auto index = TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);
            REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
            REQUIRE_THROWS_AS(index->EstimateBuildMemory(512), vsag::VsagException);
        }
    }

    SECTION("cached file-backed graph") {
        HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
        build_param.graph_type = "nsw";
        build_param.graph_io_type = "buffer_io";
        build_param.graph_file_path = HGraphTestIndex::dir.GenerateRandomFile();
        build_param.thread_count = 1;
        auto param = vsag::JsonType::Parse(
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
        param["index_param"]["graph_enable_read_cache"].SetBool(true);
        param["index_param"]["graph_cache_total_size"].SetUint64(1024 * 1024);
        auto index = TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);
        REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE_THROWS_AS(index->EstimateBuildMemory(512), vsag::VsagException);
    }

    SECTION("reverse edges") {
        HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
        build_param.graph_type = "nsw";
        build_param.thread_count = 1;
        auto param = vsag::JsonType::Parse(
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
        param["index_param"]["use_reverse_edges"].SetBool(true);
        auto index = TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);
        REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE_THROWS_AS(index->EstimateBuildMemory(512), vsag::VsagException);
    }

    SECTION("extra-info storage") {
        HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
        build_param.graph_type = "nsw";
        build_param.thread_count = 1;
        build_param.extra_info_size = 64;
        auto index = TestIndex::TestFactory(
            HGraphTestIndex::name,
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param),
            true);
        REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE_THROWS_AS(index->EstimateBuildMemory(512), vsag::VsagException);
    }

    SECTION("attribute posting lists") {
        HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
        build_param.graph_type = "nsw";
        build_param.thread_count = 1;
        build_param.use_attr_filter = true;
        auto index = TestIndex::TestFactory(
            HGraphTestIndex::name,
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param),
            true);
        REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE_THROWS_AS(index->EstimateBuildMemory(512), vsag::VsagException);
    }
}

TEST_CASE("HGraph EstimateBuildMemory refreshes support after cache export and import",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    // Only an imported cache switches Build() onto the warm-start/refine path, which the cold-NSW
    // estimate does not describe. Export creates snapshot storage without changing the build path.
    // Both operations refresh the advertisement: export stays estimable and import is rejected.
    constexpr int64_t dim = 16;
    constexpr uint64_t count = 512;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "sq8");
    build_param.graph_type = "nsw";
    build_param.thread_count = 1;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    std::vector<std::string> source_ids(count);
    for (uint64_t i = 0; i < count; ++i) {
        source_ids[i] = "source-" + std::to_string(i);
    }
    dataset->base_->SourceID(source_ids.data());

    auto source = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(source->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    REQUIRE(source->Build(dataset->base_).has_value());
    std::stringstream cache;
    REQUIRE(source->ExportCache(cache).has_value());
    // ExportCache() fills cache_->neighbors_ but does not import warm-start build state.
    // CheckFeature and the live estimator check must agree, and the call must not throw.
    REQUIRE(source->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    REQUIRE_NOTHROW(source->EstimateBuildMemory(100));
    dataset->base_->SourceID(nullptr);
    cache.seekg(0);

    auto target = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(target->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    REQUIRE(target->ImportCache(cache).has_value());
    REQUIRE_FALSE(target->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    try {
        target->EstimateBuildMemory(100);
        FAIL("EstimateBuildMemory must throw after a nonempty cache import");
    } catch (const vsag::VsagException& e) {
        REQUIRE(e.error_.type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    }
}

TEST_CASE("HGraph EstimateMemory counts a separate raw-vector store",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    // SQ8 base codes with store_raw_vector create a separate fp32 raw store next to the
    // base codes; the retained estimate must cover both of them.
    constexpr int64_t dim = 16;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "sq8");
    build_param.graph_type = "nsw";
    build_param.store_raw_vector = true;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);

    // The separate raw store is in memory, so the configuration stays estimable.
    REQUIRE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    constexpr uint64_t count = 1024;
    const auto estimate = index->EstimateMemory(count);
    // base sq8 codes (1 byte per dim) + separate fp32 raw store (4 bytes per dim) for
    // every element, before any graph, label or extra-info storage.
    REQUIRE(estimate >= count * dim * (1 + sizeof(float)));

    // The same configuration without store_raw_vector has no separate raw store, so its
    // estimate must be smaller by at least the raw store bytes.
    HGraphTestIndex::HGraphBuildParam plain_param("l2", dim, "sq8");
    plain_param.graph_type = "nsw";
    auto plain =
        TestIndex::TestFactory(HGraphTestIndex::name,
                               HGraphTestIndex::GenerateHGraphBuildParametersString(plain_param),
                               true);
    REQUIRE(estimate >= plain->EstimateMemory(count) + count * dim * sizeof(float));
}

TEST_CASE("HGraph EstimateBuildMemory includes contiguous graph resize",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr uint64_t count = 2048;
    auto make_index = [&](const std::string& graph_io_type) {
        HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
        build_param.graph_type = "nsw";
        build_param.graph_io_type = graph_io_type;
        build_param.thread_count = 1;
        return TestIndex::TestFactory(
            HGraphTestIndex::name,
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param),
            true);
    };
    auto block_graph = make_index("block_memory_io");
    auto contiguous_graph = make_index("memory_io");
    REQUIRE(block_graph->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    REQUIRE(contiguous_graph->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));

    // Backend-specific retained sizes differ, so compare only the build-only overhead. The
    // contiguous graph contributes one previous 1024-row store to the final resize peak.
    const auto block_build_only =
        block_graph->EstimateBuildMemory(count) - block_graph->EstimateMemory(count);
    const auto contiguous_build_only =
        contiguous_graph->EstimateBuildMemory(count) - contiguous_graph->EstimateMemory(count);
    constexpr uint64_t previous_graph_bytes = 1024 * (96 + 1) * sizeof(uint32_t);
    REQUIRE(contiguous_build_only == block_build_only + previous_graph_bytes);
}

TEST_CASE("HGraph EstimateMemory uses exact sizes for contiguous stores",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    RunWithGeneratedBlockSizeLimit([&] {
        constexpr int64_t dim = 16;
        constexpr uint64_t count = 512;
        HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
        build_param.graph_type = "nsw";
        build_param.thread_count = 1;
        auto param = vsag::JsonType::Parse(
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
        param["index_param"]["base_io_type"].SetString("memory_io");
        param["index_param"]["graph_io_type"].SetString("memory_io");
        param["index_param"]["max_degree"].SetUint64(64);
        param["index_param"]["resize_increase_count_bit"].SetUint64(10);
        auto index = TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);
        REQUIRE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));

        constexpr uint64_t capacity = 1024;
        constexpr uint64_t contiguous_store_bytes =
            capacity * dim * sizeof(float) + capacity * (64 + 1) * sizeof(uint32_t);
        const auto retained = index->EstimateMemory(count);
        REQUIRE(retained >= contiguous_store_bytes);
        // Label, route-graph and synchronization bookkeeping accounts for the remaining bytes;
        // neither contiguous store may be rounded up to the 2 MiB test block size.
        REQUIRE(retained < contiguous_store_bytes + 1024 * 1024);
        REQUIRE(index->EstimateBuildMemory(count) < 16 * 1024 * 1024);
    });
}

TEST_CASE("HGraph EstimateMemory uses captured block IO granularity",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    const auto origin_size = vsag::Options::Instance().block_size_limit();
    constexpr uint64_t mib = 1024 * 1024;
    vsag::Options::Instance().set_block_size_limit(3 * mib);
    HGraphTestIndex::HGraphBuildParam build_param("l2", 1, "fp32");
    build_param.graph_type = "nsw";
    build_param.thread_count = 1;
    auto param =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param["index_param"]["resize_increase_count_bit"].SetUint64(1);
    param["index_param"]["max_degree"].SetUint64(4);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param.Dump(), true);

    // MemoryBlockIOParameter rounded 3 MiB down to 2 MiB at construction. Both the base and
    // graph stores occupy one block, and later option changes cannot resize them.
    const auto retained = index->EstimateMemory(1);
    vsag::Options::Instance().set_block_size_limit(8 * mib);
    REQUIRE(index->EstimateMemory(1) == retained);
    vsag::Options::Instance().set_block_size_limit(origin_size);
    REQUIRE(retained >= 4 * mib);
    REQUIRE(retained < 5 * mib);
}

TEST_CASE("HGraph EstimateBuildMemory bounds candidate heap growth",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    constexpr uint64_t count = 1024;
    constexpr uint64_t dim = 16;
    constexpr uint64_t ef_construction = 4;
    auto pool = vsag::Engine::CreateThreadPool(2);
    REQUIRE(pool.has_value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool.value());
    vsag::Engine engine(&resource);
    auto make_parameters = [&](int thread_count) {
        HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
        build_param.graph_type = "nsw";
        build_param.graph_io_type = "memory_io";
        build_param.thread_count = 1;
        auto param = vsag::JsonType::Parse(
            HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
        param["index_param"]["base_io_type"].SetString("memory_io");
        param["index_param"]["hgraph_init_capacity"].SetUint64(count);
        param["index_param"]["resize_increase_count_bit"].SetUint64(10);
        param["index_param"]["max_degree"].SetUint64(4);
        param["index_param"]["ef_construction"].SetUint64(ef_construction);
        param["index_param"]["build_thread_count"].SetInt(thread_count);
        return param;
    };
    auto make_index = [&](int thread_count) {
        auto index =
            engine.CreateIndex(HGraphTestIndex::name, make_parameters(thread_count).Dump());
        REQUIRE(index.has_value());
        return index.value();
    };
    auto serial = make_index(1);
    auto parallel = make_index(2);
    auto serial_without_pool =
        TestIndex::TestFactory(HGraphTestIndex::name, make_parameters(1).Dump(), true);
    REQUIRE(serial->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    REQUIRE(parallel->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
    REQUIRE(serial_without_pool->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));

    // A serial build stays on the calling thread, so supplying a pool adds no task-state charge.
    REQUIRE(serial_without_pool->EstimateBuildMemory(count) == serial->EstimateBuildMemory(count));

    // The parallel build adds one worker's visited list, two heaps, four degree-sized probe
    // vectors and encode row, plus the per-row task/future allowance retained until the join.
    const auto extra_parallel =
        parallel->EstimateBuildMemory(count) - serial->EstimateBuildMemory(count);
    constexpr uint64_t visited_list_bytes =
        (count + 63) / 64 * (sizeof(uint64_t) + sizeof(uint16_t));
    constexpr uint64_t result_heap_entries =
        count < ef_construction + 1 ? count : ef_construction + 1;
    constexpr uint64_t heap_bytes =
        3 * (count + result_heap_entries) * sizeof(std::pair<float, vsag::InnerIdType>);
    constexpr uint64_t max_degree = 4;
    constexpr uint64_t probe_vector_bytes =
        2 * max_degree * (sizeof(vsag::InnerIdType) + sizeof(float));
    constexpr uint64_t worker_scratch =
        visited_list_bytes + heap_bytes + probe_vector_bytes + dim * sizeof(float);
    constexpr uint64_t parallel_task_state_bytes = 512;
    REQUIRE(extra_parallel ==
            worker_scratch + count * (parallel_task_state_bytes + sizeof(std::future<void>)));
}

TEST_CASE("HGraph Build honors NSW insertion thread count on a supplied pool",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr uint64_t count = 512;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.graph_type = "nsw";
    build_param.thread_count = 1;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");

    SECTION("the default keeps insertion on the calling thread") {
        auto delegate = vsag::Engine::CreateThreadPool(4);
        REQUIRE(delegate.has_value());
        auto pool = std::make_shared<CountingThreadPool>(delegate.value());
        vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool);
        vsag::Engine engine(&resource);
        auto index = engine.CreateIndex(HGraphTestIndex::name, param);
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(dataset->base_).has_value());
        REQUIRE(pool->Submissions() == 0);
    }

    SECTION("parallel insertion caps unfinished tasks") {
        auto parallel_param = vsag::JsonType::Parse(param);
        parallel_param["index_param"]["build_thread_count"].SetInt(2);
        auto delegate = vsag::Engine::CreateThreadPool(4);
        REQUIRE(delegate.has_value());
        auto pool = std::make_shared<GatedThreadPool>(delegate.value());
        vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool);
        vsag::Engine engine(&resource);
        auto index = engine.CreateIndex(HGraphTestIndex::name, parallel_param.Dump());
        REQUIRE(index.has_value());
        auto build = std::async(std::launch::async,
                                [&] { return index.value()->Build(dataset->base_).has_value(); });
        const bool started = pool->WaitForFirstTask();
        // Wait for the second submission instead of assuming it lands within a fixed delay.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (pool->Submissions() < 2 and std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        // Waiting longer can only expose an over-cap enqueue, so this settle keeps
        // REQUIRE(submissions == 2) meaningful.
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const auto submissions = pool->Submissions();
        pool->ReleaseFirstTask();
        const bool succeeded = build.get();
        REQUIRE(started);
        REQUIRE(succeeded);
        REQUIRE(submissions == 2);
    }
}

TEST_CASE("HGraph EstimateBuildMemory refreshes support after Tune",
          "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr uint64_t count = 256;
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    auto make_parameters = [&](const std::string& quantization, bool store_raw = false) {
        HGraphTestIndex::HGraphBuildParam build_param("l2", dim, quantization);
        build_param.graph_type = "nsw";
        build_param.thread_count = 1;
        build_param.store_raw_vector = store_raw;
        return HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    };
    auto build_index = [&](const std::string& quantization, bool store_raw = false) {
        auto index = TestIndex::TestFactory(
            HGraphTestIndex::name, make_parameters(quantization, store_raw), true);
        REQUIRE(index->Build(dataset->base_).has_value());
        return index;
    };

    SECTION("fp32 tuned to bf16 disables estimation") {
        auto index = build_index("fp32");
        REQUIRE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        auto result = index->Tune(make_parameters("bf16"), false);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE_THROWS_AS(index->EstimateBuildMemory(count), vsag::VsagException);
    }

    SECTION("bf16 with raw vectors tuned to fp32 enables estimation") {
        auto index = build_index("bf16", true);
        REQUIRE_FALSE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        auto result = index->Tune(make_parameters("fp32", true), false);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        REQUIRE(index->CheckFeature(vsag::SUPPORT_ESTIMATE_BUILD_MEMORY));
        REQUIRE_NOTHROW(index->EstimateBuildMemory(count));
    }
}

TEST_CASE("HGraph estimates a tuned raw-vector alias once", "[ft][memory][hgraph][build]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr uint64_t count = 256;
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    auto make_parameters = [&](const std::string& quantization) {
        HGraphTestIndex::HGraphBuildParam build_param("l2", dim, quantization);
        build_param.graph_type = "nsw";
        build_param.thread_count = 1;
        build_param.store_raw_vector = true;
        return HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    };
    auto tuned = TestIndex::TestFactory(HGraphTestIndex::name, make_parameters("sq8"), true);
    auto reference = TestIndex::TestFactory(HGraphTestIndex::name, make_parameters("fp32"), true);
    REQUIRE(tuned->Build(dataset->base_).has_value());
    REQUIRE(reference->Build(dataset->base_).has_value());
    auto result = tuned->Tune(make_parameters("fp32"), false);
    REQUIRE(result.has_value());
    REQUIRE(result.value());

    REQUIRE(tuned->EstimateMemory(count) == reference->EstimateMemory(count));
    REQUIRE(tuned->EstimateBuildMemory(count) == reference->EstimateBuildMemory(count));
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph ELP Optimizer",
                             "[ft][build][hgraph]") {
    fixtures::logger::LoggerReplacer _;
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);

    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto metric_type = fixtures::RandomSelect<std::string>({"l2", "ip", "cosine"})[0];
    INFO(fmt::format("metric_type: {}", metric_type));

    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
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

    auto dim = 128;
    vsag::Options::Instance().set_block_size_limit(size);
    auto base = pool.GetDatasetAndCreate(dim, 100, metric_type);
    std::string param_weak = fmt::format(parameter_temp, metric_type, dim, false);
    std::string param_strong = fmt::format(parameter_temp, metric_type, dim, true);
    auto index_weak = TestFactory(name, param_weak, true);
    TestBuildIndex(index_weak, base);
    auto index_strong = TestFactory(name, param_strong, true);
    TestBuildIndex(index_strong, base);
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

static void
TestHGraphIgnoreReorder(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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
            vsag::Options::Instance().set_block_size_limit(size);
            auto dataset =
                HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
            std::string param =
                fmt::format(parameter_temp_reorder, metric_type, dim, resource->graph_type);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            TestIndex::TestBuildIndex(index, dataset);
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    constexpr const char* search_param_tmp_disable_reorder = R"({{
            "hgraph": {{
                "ef_search": 200,
                "enable_reorder": {}
            }}
        }})";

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
            vsag::Options::Instance().set_block_size_limit(size);
            HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, base_quantization_str);
            build_param.graph_type = resource->graph_type;
            auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            auto dataset =
                HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
            TestIndex::TestBuildIndex(index, dataset, true);
            auto recall_result_with_reorder =
                TestIndex::TestKnnSearch(index,
                                         dataset,
                                         fmt::format(search_param_tmp_disable_reorder, true),
                                         recall_with_reorder,
                                         true);
            auto recall_result_without_reorder =
                TestIndex::TestKnnSearch(index,
                                         dataset,
                                         fmt::format(search_param_tmp_disable_reorder, false),
                                         recall_without_reorder,
                                         true);
            auto iter_recall_result_with_reorder =
                TestIndex::TestKnnSearchIter(index,
                                             dataset,
                                             fmt::format(search_param_tmp_disable_reorder, true),
                                             recall_with_reorder,
                                             true);
            auto iter_recall_result_without_reorder =
                TestIndex::TestKnnSearchIter(index,
                                             dataset,
                                             fmt::format(search_param_tmp_disable_reorder, false),
                                             recall_without_reorder,
                                             true);
            auto search_param_with_reorder = fmt::format(search_param_tmp_disable_reorder, true);
            auto search_param_without_reorder =
                fmt::format(search_param_tmp_disable_reorder, false);
            REQUIRE(recall_result_with_reorder > recall_result_without_reorder);
            REQUIRE(iter_recall_result_with_reorder > iter_recall_result_without_reorder);
            RequireRangeSearchDisableReorderChangesResult(
                index, dataset, search_param_with_reorder, search_param_without_reorder);
            vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 256;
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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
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
                vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestSearchOvertime(index, dataset, search_param);
                vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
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
            vsag::Options::Instance().set_block_size_limit(size);
            HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, memory_io_str);
            build_param.graph_type = resource->graph_type;
            auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            auto dataset =
                HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
            TestIndex::TestBuildIndex(index, dataset, true);
            build_param.quantization_str = disk_io_str;
            build_param.graph_io_type = graph_io_type;
            param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
            auto disk_index = TestIndex::TestFactory(test_index->name, param, true);
            TestIndex::TestSerializeFile(index, disk_index, dataset, search_param, true);
            HGraphTestIndex::TestGeneral(disk_index, dataset, search_param, recall);
            vsag::Options::Instance().set_block_size_limit(origin_size);
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Disk IO Type Index",
                                "[ft][serialize][hgraph]",
                                TestHGraphDiskIOType)

TEST_CASE("HGraph Concurrent Read Write", "[ft][concurrent][hgraph]") {
    uint32_t op_num = 10000;
    uint32_t dim = 128;
    uint32_t top_k = 5;
    float read_ratio = 0.8;
    float thread_num = 5;

    std::vector<std::vector<float>> dataset;
    dataset.reserve(op_num);
    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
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

    std::string hgraph_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "fp32",
            "base_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 100,
            "alpha":1.2,
            "use_reorder": false
        }
    })";
    auto build_res = vsag::Factory::CreateIndex("hgraph", hgraph_params);
    auto vsag_index = std::move(build_res.value());

    std::atomic<uint32_t> actual_read_num{0};
    std::atomic<uint32_t> actual_write_num{0};
    uint32_t expect_read_num = op_num * read_ratio;
    uint32_t expect_write_num = op_num - expect_read_num;

    auto test_func = [&]() {
        // Decide whether each operation is a write or a read.
        std::random_device rd;
        std::mt19937 gen(rd());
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
            }

            ++local_write_num;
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
            }

            ++local_read_num;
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
    };

    auto threads = std::make_unique<std::vector<std::thread>>();
    threads->reserve(thread_num);
    for (uint32_t i = 0; i < thread_num; ++i) {
        threads->emplace_back(test_func);
    }

    // Wait write completed.
    for (auto& thread : *threads) {
        thread.join();
    }
}

// Tests for hops_limit search parameter
static void
TestHGraphHopsLimit(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;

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

                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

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

                vsag::Options::Instance().set_block_size_limit(origin_size);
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

                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.thread_count = 1;
                build_param.graph_type = resource->graph_type;
                auto param_json = vsag::JsonType::Parse(
                    HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
                auto index_param = param_json["index_param"];
                index_param[vsag::HGRAPH_USE_REVERSE_EDGES].SetBool(true);
                const auto mapped = vsag::HGraph::map_hgraph_param(index_param);
                REQUIRE(mapped[vsag::GRAPH_KEY][vsag::HGRAPH_USE_REVERSE_EDGES_KEY].GetBool());
                const auto param = param_json.Dump();
                REQUIRE(vsag::JsonType::Parse(param)["index_param"][vsag::HGRAPH_USE_REVERSE_EDGES]
                            .GetBool());

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                // #3435: Serialize the same graph after checking its pre-round-trip recall.
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);

                fixtures::TempDir dir("hgraph_reverse_edge");
                const auto path = dir.GenerateRandomFile();
                {
                    fixtures::daily::Phase serialize_phase("Serialize");
                    std::ofstream out_file(path, std::ios::binary);
                    REQUIRE(index->Serialize(out_file).has_value());
                }

                auto deserialized_index = TestIndex::TestFactory(test_index->name, param, true);
                {
                    fixtures::daily::Phase deserialize_phase("Deserialize");
                    std::ifstream in_file(path, std::ios::binary);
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

namespace {

class ModuloFilter : public vsag::Filter {
public:
    ModuloFilter(int64_t modulus, int64_t residue, float valid_ratio)
        : modulus_(modulus), residue_(residue), valid_ratio_(valid_ratio) {
    }

    bool
    CheckValid(int64_t id) const override {
        return (id % modulus_) == residue_;
    }

    float
    ValidRatio() const override {
        return valid_ratio_;
    }

private:
    int64_t modulus_;
    int64_t residue_;
    float valid_ratio_;
};

}  // namespace

TEST_CASE("(PR) HGraph brute_force_threshold", "[ft][hgraph][pipnn][pr][brute_force_threshold]") {
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 1000;
    constexpr int64_t modulus = 50;
    constexpr int64_t residue = 7;
    constexpr int64_t topk = 5;

    std::string hgraph_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 16,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 100,
            "use_reorder": false
        }
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto factory_res =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(hgraph_params, graph_type));
    REQUIRE(factory_res.has_value());
    auto index = std::move(factory_res.value());

    std::mt19937 rng(20260528);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> base_vectors(base_count * dim);
    std::vector<int64_t> ids(base_count);
    for (int64_t i = 0; i < base_count; ++i) {
        ids[i] = i;
        for (int64_t j = 0; j < dim; ++j) {
            base_vectors[i * dim + j] = dist(rng);
        }
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(base_vectors.data())
        ->Owner(false);
    auto build_res = index->Build(base);
    REQUIRE(build_res.has_value());

    std::vector<float> query_vec(dim);
    for (int64_t j = 0; j < dim; ++j) {
        query_vec[j] = dist(rng);
    }
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vec.data())->Owner(false);

    auto filter =
        std::make_shared<ModuloFilter>(modulus, residue, 1.0F / static_cast<float>(modulus));

    auto search_param_graph = R"({"hgraph": {"ef_search": 200}})";
    auto search_param_brute = R"({"hgraph": {"ef_search": 200, "brute_force_threshold": 0.5}})";

    auto res_graph = index->KnnSearch(query, topk, search_param_graph, filter);
    auto res_brute = index->KnnSearch(query, topk, search_param_brute, filter);

    REQUIRE(res_graph.has_value());
    REQUIRE(res_brute.has_value());
    REQUIRE(res_brute.value()->GetDim() == topk);

    // Independent reference: scan all base ids that pass the filter, compute L2.
    std::vector<std::pair<float, int64_t>> reference;
    for (int64_t i = 0; i < base_count; ++i) {
        if ((i % modulus) != residue) {
            continue;
        }
        float d = 0.0F;
        for (int64_t j = 0; j < dim; ++j) {
            float diff = base_vectors[i * dim + j] - query_vec[j];
            d += diff * diff;
        }
        reference.emplace_back(d, ids[i]);
    }
    std::sort(reference.begin(), reference.end());
    REQUIRE(static_cast<int64_t>(reference.size()) >= topk);

    const auto* brute_ids = res_brute.value()->GetIds();
    const auto* brute_dists = res_brute.value()->GetDistances();
    for (int64_t k = 0; k < topk; ++k) {
        REQUIRE(brute_ids[k] == reference[k].second);
        REQUIRE(std::abs(brute_dists[k] - reference[k].first) < 1e-5F);
    }
}

TEST_CASE("(PR) HGraph brute_force_threshold default is no-op",
          "[ft][hgraph][pipnn][pr][brute_force_threshold]") {
    constexpr int64_t dim = 8;
    constexpr int64_t base_count = 200;
    constexpr int64_t topk = 3;

    std::string hgraph_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 8,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 64,
            "use_reorder": false
        }
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(hgraph_params, graph_type))
            .value();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> base_vectors(base_count * dim);
    std::vector<int64_t> ids(base_count);
    for (int64_t i = 0; i < base_count; ++i) {
        ids[i] = i;
        for (int64_t j = 0; j < dim; ++j) {
            base_vectors[i * dim + j] = dist(rng);
        }
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(base_vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> query_vec(dim);
    for (int64_t j = 0; j < dim; ++j) {
        query_vec[j] = dist(rng);
    }
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vec.data())->Owner(false);

    auto baseline = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": 64}})");
    auto with_zero = index->KnnSearch(
        query, topk, R"({"hgraph": {"ef_search": 64, "brute_force_threshold": 0.0}})");
    REQUIRE(baseline.has_value());
    REQUIRE(with_zero.has_value());
    REQUIRE(baseline.value()->GetDim() == with_zero.value()->GetDim());
    for (int64_t k = 0; k < baseline.value()->GetDim(); ++k) {
        REQUIRE(baseline.value()->GetIds()[k] == with_zero.value()->GetIds()[k]);
        REQUIRE(std::abs(baseline.value()->GetDistances()[k] -
                         with_zero.value()->GetDistances()[k]) < 1e-6F);
    }

    auto large_ef = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": 1001}})");
    REQUIRE(large_ef.has_value());
    REQUIRE(large_ef.value()->GetDim() == topk);

    auto zero_ef = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": 0}})");
    auto negative_ef = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": -1}})");
    REQUIRE_FALSE(zero_ef.has_value());
    REQUIRE_FALSE(negative_ef.has_value());
}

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
    auto index =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(params, graph_type)).value();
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
    REQUIRE(first.has_value());
    REQUIRE(first.value()->GetDim() == 0);
    auto* filter_ctx = static_cast<vsag::IteratorFilterContext*>(iter_ctx);
    REQUIRE(filter_ctx->GetDiscardElementNum() == 0);
    delete iter_ctx;
}

TEST_CASE("(PR) HGraph ignores non-finite entry distances",
          "[ft][hgraph][threshold][nonfinite][pipnn][pr]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false}
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(params, graph_type)).value();
    std::vector<float> vectors = {0.0F, std::numeric_limits<float>::max()};
    std::vector<int64_t> ids = {0, 1};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    float overflow_query_value = std::numeric_limits<float>::max();
    auto overflow_query = vsag::Dataset::Make();
    overflow_query->NumElements(1)->Dim(1)->Float32Vectors(&overflow_query_value)->Owner(false);
    auto overflow_result = index->KnnSearch(overflow_query, 1, R"({"hgraph":{"ef_search":8}})");
    REQUIRE(overflow_result.has_value());
    REQUIRE(overflow_result.value()->GetDim() == 1);
    REQUIRE(overflow_result.value()->GetIds()[0] == 1);
    REQUIRE(overflow_result.value()->GetDistances()[0] == 0.0F);

    float nan_query_value = std::numeric_limits<float>::quiet_NaN();
    auto nan_query = vsag::Dataset::Make();
    nan_query->NumElements(1)->Dim(1)->Float32Vectors(&nan_query_value)->Owner(false);
    auto nan_result = index->KnnSearch(nan_query, 1, R"({"hgraph":{"ef_search":8}})");
    REQUIRE(nan_result.has_value());
    for (int64_t i = 0; i < nan_result.value()->GetDim(); ++i) {
        REQUIRE(std::isfinite(nan_result.value()->GetDistances()[i]));
    }
}

TEST_CASE("(PR) HGraph filters non-finite candidates before threshold selection",
          "[ft][hgraph][threshold][nonfinite][pr]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"ip", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    float query_value = std::numeric_limits<float>::max();
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_value)->Owner(false);
    auto result = index->KnnSearch(query, 1, R"({"threshold":1.0,"hgraph":{"ef_search":1}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);

    auto brute_result = index->KnnSearch(
        query, 1, R"({"threshold":1.0,"hgraph":{"ef_search":1,"brute_force_threshold":1.0}})");
    REQUIRE(brute_result.has_value());
    REQUIRE(brute_result.value()->GetDim() == 1);
    REQUIRE(brute_result.value()->GetIds()[0] == 20);
    REQUIRE(brute_result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE("(PR) HGraph continues below an unrankable route seed",
          "[ft][hgraph][threshold][nonfinite][route][pr]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"ip", "dim":2,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    const auto max = std::numeric_limits<float>::max();
    const auto min = std::numeric_limits<float>::min();
    std::vector<float> vectors = {max, -max, 0.0F, min};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(2)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> query_vector = {max, max};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(2)->Float32Vectors(query_vector.data())->Owner(false);
    const auto search_params = R"({"hgraph":{"ef_search":2},"threshold":0.0})";

    auto result = index->KnnSearch(query, 1, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(std::isfinite(result.value()->GetDistances()[0]));

    vsag::IteratorContext* iter_ctx = nullptr;
    auto iterator_result =
        index->KnnSearch(query, 1, search_params, vsag::FilterPtr(nullptr), iter_ctx, false);
    REQUIRE(iterator_result.has_value());
    REQUIRE(iterator_result.value()->GetDim() == 1);
    REQUIRE(iterator_result.value()->GetIds()[0] == 20);
    REQUIRE(std::isfinite(iterator_result.value()->GetDistances()[0]));
    delete iter_ctx;
}

TEST_CASE("(PR) HGraph iterator preserves infinity without threshold",
          "[ft][hgraph][threshold][iterator][nonfinite][pr]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"ip", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {42, 43};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    const auto search_params = R"({"hgraph":{"ef_search":8}})";

    vsag::IteratorContext* iter_ctx = nullptr;
    auto ordinary =
        index->KnnSearch(query, 1, search_params, vsag::FilterPtr(nullptr), iter_ctx, false);
    REQUIRE(ordinary.has_value());
    REQUIRE(ordinary.value()->GetDim() == 1);
    REQUIRE(ordinary.value()->GetIds()[0] == ids[0]);
    REQUIRE(std::isinf(ordinary.value()->GetDistances()[0]));
    REQUIRE(ordinary.value()->GetDistances()[0] < 0.0F);
    delete iter_ctx;

    for (const int64_t thread_count : {1, 2}) {
        const auto params_with_threads = fmt::format(
            R"({{"hgraph":{{"ef_search":8,"parallel_search_thread_count":{}}}}})", thread_count);
        auto range = index->RangeSearch(query, 1.0F, params_with_threads);
        REQUIRE(range.has_value());
        REQUIRE(range.value()->GetDim() == 2);
        REQUIRE(range.value()->GetIds()[0] == ids[0]);
        REQUIRE(std::isinf(range.value()->GetDistances()[0]));
        REQUIRE(range.value()->GetDistances()[0] < 0.0F);
    }

    iter_ctx = nullptr;
    auto threshold = index->KnnSearch(query,
                                      1,
                                      R"({"hgraph":{"ef_search":1},"threshold":1.0})",
                                      vsag::FilterPtr(nullptr),
                                      iter_ctx,
                                      false);
    REQUIRE(threshold.has_value());
    REQUIRE(threshold.value()->GetDim() == 1);
    REQUIRE(threshold.value()->GetIds()[0] == ids[1]);
    REQUIRE(threshold.value()->GetDistances()[0] == 1.0F);
    delete iter_ctx;
}

TEST_CASE("HGraph build tolerates empty non-finite graph probes",
          "[ft][hgraph][build][nonfinite][pipnn]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":64,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false}
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(params, graph_type)).value();
    constexpr int64_t count = 128;
    std::vector<float> vectors(count * 64, std::numeric_limits<float>::quiet_NaN());
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(64)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    std::iota(ids.begin(), ids.end(), count);
    REQUIRE(index->Add(base).has_value());

    std::vector<float> query_vector(64, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(64)->Float32Vectors(query_vector.data())->Owner(false);
    for (uint64_t i = 0; i < 4; ++i) {
        auto result = index->KnnSearch(query, 1, R"({"hgraph":{"ef_search":8}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 0);
    }
}

TEST_CASE("HGraph range reorder ignores KNN threshold",
          "[ft][hgraph][range][reorder][threshold][pipnn]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"sq8","precise_quantization_type":"fp32",
        "max_degree":16,"ef_construction":32,"use_reorder":true}
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(params, graph_type)).value();
    std::vector<float> vectors = {0.0F, 1.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = 0.0F;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_vector)->Owner(false);
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    request.query_ = query;
    request.radius_ = 1.0F;
    request.limited_size_ = 2;
    request.threshold_ = 0.0F;
    request.params_str_ = R"({"hgraph":{"ef_search":8,"enable_reorder":true}})";

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 2);
}

TEST_CASE("HGraph returns non-finite duplicate labels within ef",
          "[ft][hgraph][duplicate][nonfinite]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"ip", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false,"support_duplicate":true,
        "deduplicate_storage":true}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors = {
        0.0F, std::numeric_limits<float>::max(), std::numeric_limits<float>::max()};
    std::vector<int64_t> ids = {10, 20, 30};
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = std::numeric_limits<float>::max();
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_vector)->Owner(false);
    for (const int64_t thread_count : {1, 2}) {
        const auto search_params = fmt::format(
            R"({{"hgraph":{{"ef_search":2,"parallel_search_thread_count":{}}}}})", thread_count);
        auto result = index->KnnSearch(query, 2, search_params);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 2);
        std::set<int64_t> result_ids(result.value()->GetIds(),
                                     result.value()->GetIds() + result.value()->GetDim());
        REQUIRE(result_ids == std::set<int64_t>{20, 30});
        REQUIRE(std::isinf(result.value()->GetDistances()[0]));
        REQUIRE(std::isinf(result.value()->GetDistances()[1]));
    }
}

TEST_CASE("HGraph returns non-finite duplicate labels at the entry point within ef",
          "[ft][hgraph][duplicate][nonfinite]") {
    // Both labels hold the same non-finite-distance vector, so the expectation does not depend on
    // which label owns the entry point (level sampling is platform dependent).
    const auto params = R"({
        "dtype":"float32", "metric_type":"ip", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false,"support_duplicate":true,
        "deduplicate_storage":true}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors = {std::numeric_limits<float>::max(),
                                  std::numeric_limits<float>::max()};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = std::numeric_limits<float>::max();
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_vector)->Owner(false);
    for (const int64_t thread_count : {1, 2}) {
        const auto search_params = fmt::format(
            R"({{"hgraph":{{"ef_search":2,"parallel_search_thread_count":{}}}}})", thread_count);
        auto result = index->KnnSearch(query, 2, search_params);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 2);
        std::set<int64_t> result_ids(result.value()->GetIds(),
                                     result.value()->GetIds() + result.value()->GetDim());
        REQUIRE(result_ids == std::set<int64_t>{10, 20});
        REQUIRE(std::isinf(result.value()->GetDistances()[0]));
        REQUIRE(std::isinf(result.value()->GetDistances()[1]));
    }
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
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors = {0.5F, 0.5F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    const float query_vector = 0.5F;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&query_vector)->Owner(false);
    for (const int64_t thread_count : {1, 2}) {
        const auto search_params = fmt::format(
            R"({{"hgraph":{{"ef_search":2,"parallel_search_thread_count":{}}}}})", thread_count);
        auto result = index->KnnSearch(query, 2, search_params);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 2);
        std::set<int64_t> result_ids(result.value()->GetIds(),
                                     result.value()->GetIds() + result.value()->GetDim());
        REQUIRE(result_ids == std::set<int64_t>{10, 20});
        REQUIRE(result.value()->GetDistances()[0] <= 1e-6F);
        REQUIRE(result.value()->GetDistances()[1] <= 1e-6F);
    }
}

TEST_CASE("HGraph ExportCache + ImportCache + Build acceleration smoke test",
          "[ft][hgraph][cache][concurrent][pr]") {
    // End-to-end smoke test for the cache-accelerated Build path:
    //   (1) Build a baseline HGraph with N points carrying source_id.
    //   (2) ExportCache to an in-memory stream.
    //   (3) Create a fresh HGraph, ImportCache, then Build the same dataset.
    //       Build() should automatically take the warm-start + two-phase
    //       refine path because cache_ has been populated.
    //   (4) Verify the warmed index returns reasonable knn results on a few
    //       random queries (we don't compare absolute recall against the
    //       baseline, only that the index is non-empty, searchable, and
    //       returns the inserted ids).
    constexpr int64_t TEST_DIM = 32;
    constexpr int64_t TEST_COUNT = 200;
    constexpr int64_t TOPK = 10;

    const auto* param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 50
        }
    }
    )";

    // Prepare deterministic data and source_ids.
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(TEST_DIM * TEST_COUNT);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        ids[i] = i + 1;
    }
    std::vector<std::string> source_ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        source_ids[i] = fmt::format("sid_{}", i);
    }

    auto make_dataset = [&]() {
        auto base = vsag::Dataset::Make();
        base->NumElements(TEST_COUNT)
            ->Dim(TEST_DIM)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(source_ids.data())
            ->Owner(false);
        return base;
    };

    // ---- (1) baseline build ----
    auto baseline = vsag::Factory::CreateIndex("hgraph", param).value();
    auto baseline_build = baseline->Build(make_dataset());
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == TEST_COUNT);

    // ---- (2) export cache ----
    std::stringstream cache_buf;
    auto export_result = baseline->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (3) fresh index, import cache, build again ----
    auto warmed = vsag::Factory::CreateIndex("hgraph", param).value();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    auto* logger_ptr = vsag::Options::Instance().logger();
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kINFO);
    }
    auto warmed_build = warmed->Build(make_dataset());
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kWARN);
    }
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == TEST_COUNT);

    // ---- (4) sanity-check knn search on the warmed index ----
    std::vector<float> query_vec(TEST_DIM);
    std::copy(vectors.begin(), vectors.begin() + TEST_DIM, query_vec.begin());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(TEST_DIM)->Float32Vectors(query_vec.data())->Owner(false);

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
        if (knn->GetIds()[i] == ids[0]) {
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
    //   (1) Build baseline with source_id="sid_A" and ExportCache.
    //   (2) Fresh index, ImportCache (so cache_->neighbors_ has key "sid_A"),
    //       then Build with a DIFFERENT source_id "sid_B". Every inserted
    //       node will fail the warm_start lookup and go through the
    //       missed-refine loop. Verifies the missed path does not crash and
    //       still produces a searchable index.
    constexpr int64_t TEST_DIM = 32;
    constexpr int64_t TEST_COUNT = 200;
    constexpr int64_t TOPK = 10;

    const auto* param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 50
        }
    }
    )";

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(TEST_DIM * TEST_COUNT);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        ids[i] = i + 1;
    }
    const std::string source_id_a = "sid_A";
    const std::string source_id_b = "sid_B";
    // Each vector must carry a unique source_id (semantics of source_id are
    // per-vector identifiers, not group tags). Use disjoint prefixes so the
    // second Build cannot match any source_id in the imported cache.
    std::vector<std::string> source_ids_a(TEST_COUNT);
    std::vector<std::string> source_ids_b(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        source_ids_a[i] = fmt::format("A_{}", i);
        source_ids_b[i] = fmt::format("B_{}", i);
    }

    auto make_dataset = [&](const std::vector<std::string>& sids) {
        auto base = vsag::Dataset::Make();
        base->NumElements(TEST_COUNT)
            ->Dim(TEST_DIM)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(sids.data())
            ->Owner(false);
        return base;
    };

    // ---- (1) baseline build with source_id "sid_A" ----
    auto baseline = vsag::Factory::CreateIndex("hgraph", param).value();
    auto baseline_build = baseline->Build(make_dataset(source_ids_a));
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == TEST_COUNT);

    // ---- (2) export cache (contains only "sid_A") ----
    std::stringstream cache_buf;
    auto export_result = baseline->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (3) fresh index, import cache, build with DIFFERENT source_id ----
    auto warmed = vsag::Factory::CreateIndex("hgraph", param).value();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    auto* logger_ptr = vsag::Options::Instance().logger();
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kINFO);
    }
    // sid_B is not present in cache_->neighbors_ => 100% missed nodes.
    auto warmed_build = warmed->Build(make_dataset(source_ids_b));
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kWARN);
    }
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == TEST_COUNT);

    // ---- (4) sanity-check knn search on the warmed index ----
    std::vector<float> query_vec(TEST_DIM);
    std::copy(vectors.begin(), vectors.begin() + TEST_DIM, query_vec.begin());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(TEST_DIM)->Float32Vectors(query_vec.data())->Owner(false);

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
        if (knn->GetIds()[i] == ids[0]) {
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
    constexpr int64_t TEST_DIM = 32;
    constexpr int64_t TEST_COUNT = 200;

    const auto* param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 50
        }
    }
    )";

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(TEST_DIM * TEST_COUNT);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> ids(TEST_COUNT);
    std::vector<std::string> source_ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        ids[i] = i + 1;
        source_ids[i] = fmt::format("sid_{}", i);
    }

    auto make_dataset = [&]() {
        auto base = vsag::Dataset::Make();
        base->NumElements(TEST_COUNT)
            ->Dim(TEST_DIM)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(source_ids.data())
            ->Owner(false);
        return base;
    };

    // ---- (1) normal build: hit-rate is skipped ----
    auto baseline = vsag::Factory::CreateIndex("hgraph", param).value();
    REQUIRE(baseline->Build(make_dataset()).has_value());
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

    auto warmed = vsag::Factory::CreateIndex("hgraph", param).value();
    REQUIRE(warmed->ImportCache(cache_buf).has_value());
    REQUIRE(warmed->Build(make_dataset()).has_value());
    REQUIRE(warmed->GetNumElements() == TEST_COUNT);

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
    REQUIRE(hit_nodes + missed_nodes == TEST_COUNT);
}
TEST_CASE("HGraph Concurrent Tune and CalcDistancesById", "[ft][concurrent][hgraph][pipnn]") {
    constexpr uint32_t dim = 64;
    constexpr uint32_t num_vectors = 1000;

    std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    std::string tune_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0
        }
    })";

    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> vectors(num_vectors * dim);
    std::vector<int64_t> ids(num_vectors);
    for (uint32_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<int64_t>(i);
        for (uint32_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = dist(rng);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    build_params = WithHGraphGraphType(build_params, graph_type);
    auto index = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(base).has_value());

    std::vector<float> query(vectors.begin(), vectors.begin() + dim);
    std::vector<int64_t> batch_ids = {0, 1, 2};

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cal_count{0};

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                (void)index.value()->CalcDistancesById(query.data(), batch_ids.data(), 3);
                cal_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto tune_result = index.value()->Tune(tune_params, true);
    CHECK(tune_result.has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : readers) {
        t.join();
    }

    REQUIRE(cal_count.load() > 0);
}

TEST_CASE("HGraph Concurrent Tune and CalcDistanceById (single id)",
          "[ft][concurrent][hgraph][pipnn]") {
    constexpr uint32_t dim = 64;
    constexpr uint32_t num_vectors = 1000;

    std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    std::string tune_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0
        }
    })";

    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> vectors(num_vectors * dim);
    std::vector<int64_t> ids(num_vectors);
    for (uint32_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<int64_t>(i);
        for (uint32_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = dist(rng);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    build_params = WithHGraphGraphType(build_params, graph_type);
    auto index = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(base).has_value());

    std::vector<float> query(vectors.begin(), vectors.begin() + dim);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cal_count{0};

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                (void)index.value()->CalcDistanceById(query.data(), 0);
                cal_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto tune_result = index.value()->Tune(tune_params, true);
    CHECK(tune_result.has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : readers) {
        t.join();
    }

    REQUIRE(cal_count.load() > 0);
}

TEST_CASE("HGraph Concurrent Tune(disable_future_tuning=false) and CalcDistancesById",
          "[ft][concurrent][hgraph][pipnn]") {
    constexpr uint32_t dim = 64;
    constexpr uint32_t num_vectors = 1000;

    std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    std::string tune_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> vectors(num_vectors * dim);
    std::vector<int64_t> ids(num_vectors);
    for (uint32_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<int64_t>(i);
        for (uint32_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = dist(rng);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    build_params = WithHGraphGraphType(build_params, graph_type);
    auto index = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(base).has_value());

    std::vector<float> query(vectors.begin(), vectors.begin() + dim);
    std::vector<int64_t> batch_ids = {0, 1, 2};

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cal_count{0};

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                (void)index.value()->CalcDistancesById(query.data(), batch_ids.data(), 3);
                cal_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto tune_result = index.value()->Tune(tune_params, false);
    CHECK(tune_result.has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : readers) {
        t.join();
    }

    REQUIRE(cal_count.load() > 0);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph ReadCache With Async Backend",
                             "[ft][hgraph][cacheio][pr]") {
    auto resource =
        HGraphTestIndex::GetResource(true, fixtures::budget::CurrentCaseIdentity(__FILE__));
    auto dim = 128;
    std::string search_param = R"({"hgraph": {"ef_search": 200}})";

    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, "l2");

    auto precise_file_path = HGraphTestIndex::dir.GenerateRandomFile(false);
    std::string read_cache_param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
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
            "precise_cache_total_size": 268435456,
            "graph_io_type": "block_memory_io"
        }}
    }}
    )",
                                               dim,
                                               dim,
                                               precise_file_path);

    auto cache_index = TestIndex::TestFactory(name, read_cache_param, true);
    TestIndex::TestBuildIndex(cache_index, dataset, true);
    HGraphTestIndex::TestGeneral(cache_index, dataset, search_param, 0.98f);
}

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

                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                TestIndex::TestBuildIndex(index, dataset, true);

                const int64_t num_queries = 5;
                const int64_t k = 10;
                int64_t dim_val = dataset->query_->GetDim();
                int64_t available_queries = dataset->query_->GetNumElements();

                std::vector<float> multi_query_data(num_queries * dim_val);
                const float* original_queries = dataset->query_->GetFloat32Vectors();
                for (int64_t i = 0; i < num_queries; ++i) {
                    int64_t src_idx = i % available_queries;
                    std::copy(original_queries + src_idx * dim_val,
                              original_queries + (src_idx + 1) * dim_val,
                              multi_query_data.data() + i * dim_val);
                }

                auto multi_query = vsag::Dataset::Make();
                multi_query->NumElements(num_queries)
                    ->Dim(dim_val)
                    ->Float32Vectors(multi_query_data.data())
                    ->Owner(false);

                auto multi_result = index->KnnSearch(multi_query, k, search_param_str);
                REQUIRE(multi_result.has_value());
                REQUIRE(multi_result.value()->GetNumElements() == num_queries);
                REQUIRE(multi_result.value()->GetDim() == k);

                const auto* multi_ids = multi_result.value()->GetIds();
                for (int64_t q_idx = 0; q_idx < num_queries; ++q_idx) {
                    auto single_query = vsag::Dataset::Make();
                    single_query->NumElements(1)
                        ->Dim(dim_val)
                        ->Float32Vectors(multi_query_data.data() + q_idx * dim_val)
                        ->Owner(false);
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

                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                TestIndex::TestBuildIndex(index, dataset, true);

                const int64_t num_queries = 3;
                int64_t dim_val = dataset->query_->GetDim();
                int64_t available_queries = dataset->query_->GetNumElements();
                const float radius = 0.5F;
                const int64_t limited_size = 10;

                std::vector<float> multi_query_data(num_queries * dim_val);
                const float* original_queries = dataset->query_->GetFloat32Vectors();
                for (int64_t i = 0; i < num_queries; ++i) {
                    int64_t src_idx = i % available_queries;
                    std::copy(original_queries + src_idx * dim_val,
                              original_queries + (src_idx + 1) * dim_val,
                              multi_query_data.data() + i * dim_val);
                }

                auto multi_query = vsag::Dataset::Make();
                multi_query->NumElements(num_queries)
                    ->Dim(dim_val)
                    ->Float32Vectors(multi_query_data.data())
                    ->Owner(false);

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
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    const auto params = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 128, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);
    // Batched queries are a public capability and must be discoverable by callers.
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));
    auto query = vsag::Dataset::Make();
    query->NumElements(2)
        ->Dim(16)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.query_ = query;
    request.topk_ = 5;
    request.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    const auto check_batch = [&](const vsag::IndexPtr& target) {
        auto result = target->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetNumElements() == 2);
        REQUIRE(result.value()->GetDim() == 5);
        for (int64_t row = 0; row < 2; ++row) {
            auto one_query = vsag::Dataset::Make();
            one_query->NumElements(1)
                ->Dim(16)
                ->Float32Vectors(query->GetFloat32Vectors() + row * 16)
                ->Owner(false);
            auto one_request = request;
            one_request.query_ = one_query;
            auto one = target->SearchWithRequest(one_request);
            REQUIRE(one.has_value());
            REQUIRE(one.value()->GetDim() == 5);
            for (int64_t col = 0; col < 5; ++col) {
                REQUIRE(result.value()->GetIds()[row * 5 + col] == one.value()->GetIds()[col]);
                REQUIRE(result.value()->GetDistances()[row * 5 + col] ==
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

    SECTION("filtered rows are padded") {
        request.enable_filter_ = true;
        request.filter_ = std::make_shared<RejectAllFilter>();
        auto result = restored->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetNumElements() == 2);
        REQUIRE(result.value()->GetDim() == 5);
        for (int64_t i = 0; i < 10; ++i) {
            REQUIRE(result.value()->GetIds()[i] == -1);
            REQUIRE(std::isinf(result.value()->GetDistances()[i]));
        }
        const auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
        REQUIRE(statistics["batch_routes"]["hgraph"].GetUint64() +
                    statistics["batch_routes"]["mci"].GetUint64() +
                    statistics["batch_routes"]["hybrid"].GetUint64() +
                    statistics["batch_routes"]["brute_force"].GetUint64() ==
                2);
    }
    SECTION("empty index retains rectangular shape") {
        auto empty = TestIndex::TestFactory(HGraphTestIndex::name, params, true);
        auto result = empty->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetNumElements() == 2);
        REQUIRE(result.value()->GetDim() == 5);
        for (int64_t i = 0; i < 10; ++i) {
            REQUIRE(result.value()->GetIds()[i] == -1);
            REQUIRE(std::isinf(result.value()->GetDistances()[i]));
        }
    }
    SECTION("active padding label is rejected") {
        const auto old_label = dataset->base_->GetIds()[0];
        auto update = restored->UpdateId(old_label, -1);
        REQUIRE(update.has_value());
        REQUIRE(update.value());
        auto result = restored->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("label update during filtering cannot escape as padding") {
        class RelabelDuringSearchFilter : public vsag::Filter {
        public:
            explicit RelabelDuringSearchFilter(vsag::IndexPtr target, int64_t label)
                : target_(std::move(target)), label_(label) {
            }
            bool
            CheckValid(int64_t /*id*/) const override {
                if (not updated_) {
                    updated_ = true;
                    // Deterministically publish after the initial -1 snapshot,
                    // before result packing, without timing-dependent sleeps.
                    auto result = target_->UpdateId(label_, -1);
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
            vsag::IndexPtr target_;
            int64_t label_;
            mutable bool updated_ = false;
            mutable bool update_ok_ = false;
        };
        auto filter =
            std::make_shared<RelabelDuringSearchFilter>(restored, dataset->base_->GetIds()[0]);
        request.enable_filter_ = true;
        request.filter_ = filter;
        auto result = restored->SearchWithRequest(request);
        REQUIRE(filter->updated_);
        REQUIRE(filter->update_ok_);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
    SECTION("ordinary callback relabel with a pinned deletion view") {
        class RelabelFilter : public vsag::Filter {
        public:
            RelabelFilter(vsag::IndexPtr index, int64_t old_label, int64_t new_label)
                : index_(std::move(index)), old_label_(old_label), new_label_(new_label) {
            }
            bool
            CheckValid(int64_t /*id*/) const override {
                if (not updated_) {
                    updated_ = true;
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
        class TombstoneRelabelFilter : public vsag::Filter {
        public:
            TombstoneRelabelFilter(vsag::IndexPtr index, int64_t old_label, int64_t new_label)
                : index_(std::move(index)), old_label_(old_label), new_label_(new_label) {
            }
            bool
            CheckValid(int64_t /*id*/) const override {
                if (not updated_) {
                    updated_ = true;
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
        const auto old_label = dataset->base_->GetIds()[0];
        const auto removed_label = dataset->base_->GetIds()[1];
        REQUIRE(restored->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE).value());
        auto filter = std::make_shared<TombstoneRelabelFilter>(restored, old_label, removed_label);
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

TEST_CASE("HGraph dense Dataset single-ID distance contract", "[hgraph][distance_contract]") {
    using namespace fixtures;
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(16)
                     ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                     ->Owner(false);
    const auto id = dataset->base_->GetIds()[0];
    auto raw = index->CalcDistanceById(query->GetFloat32Vectors(), id);
    auto wrapped = index->CalcDistanceById(query, id);
    REQUIRE(raw.has_value());
    REQUIRE(wrapped.has_value());
    REQUIRE(raw.value() == wrapped.value());
    query->Dim(15);
    REQUIRE_FALSE(index->CalcDistanceById(query, id).has_value());
    query->Dim(16)->NumElements(2);
    REQUIRE_FALSE(index->CalcDistanceById(query, id).has_value());
    REQUIRE_FALSE(index->CalcDistanceById(vsag::DatasetPtr{}, id).has_value());
}

TEST_CASE("HGraph empty index distance validation", "[hgraph][distance_contract]") {
    using namespace fixtures;
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    float query[16] = {};
    int64_t ids[] = {100, 200};
    auto single = index->CalcDistanceById(query, ids[0]);
    REQUIRE_FALSE(single.has_value());
    REQUIRE(single.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    auto batch = index->CalcDistancesById(query, ids, 2);
    REQUIRE(batch.has_value());
    REQUIRE(batch.value()->GetDim() == 2);
    REQUIRE(std::isnan(batch.value()->GetDistances()[0]));
    REQUIRE(std::isnan(batch.value()->GetDistances()[1]));
    REQUIRE_FALSE(batch.value()->GetValids()[0]);
    REQUIRE_FALSE(batch.value()->GetValids()[1]);
    auto empty = index->CalcDistancesById(static_cast<const float*>(nullptr), nullptr, 0);
    REQUIRE(empty.has_value());
    REQUIRE(empty.value()->GetDim() == 0);
    REQUIRE_FALSE(index->CalcDistancesById(query, ids, -1).has_value());
    REQUIRE_FALSE(index->CalcDistancesById(query, ids, 2, true, 0).has_value());
    REQUIRE_FALSE(index->CalcDistancesById(query, nullptr, 2).has_value());
    REQUIRE_FALSE(index->CalcDistanceById(static_cast<const float*>(nullptr), ids[0]).has_value());
}

TEST_CASE("HGraph concurrent Add with small resize step does not race",
          "[hgraph][concurrent][tsan]") {
    // End-to-end counterpart of the LabelTable unit test.  Adding
    // concurrently from many threads without a prior Build forces
    // frequent HGraph::resize -> LabelTable::Resize.  With
    // resize_increase_count_bit:1, every insertion batch can trigger
    // a reallocation, maximising overlap between the Insert on one
    // thread and the Resize on another.  TSan must find no data race.
    constexpr int kThreads = 8;
    constexpr int64_t kVectorCount = 2000;
    constexpr int64_t kDim = 32;

    const char* kHgraphParam = R"END(
        {"dtype":"float32","metric_type":"l2","dim":32,
         "index_param":{"max_degree":8,"ef_construction":20,
                        "build_thread_count":1,"resize_increase_count_bit":1}}
    )END";

    auto index = vsag::Factory::CreateIndex("hgraph", kHgraphParam).value();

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
    constexpr int kThreads = 8;
    constexpr int64_t kVectorCount = 2000;
    constexpr int64_t kDim = 32;

    const char* kHgraphParam = R"END(
        {"dtype":"float32","metric_type":"l2","dim":32,
         "index_param":{"max_degree":8,"ef_construction":20,
                        "build_thread_count":1,"resize_increase_count_bit":1,
                        "support_force_remove":true}}
    )END";

    auto index = vsag::Factory::CreateIndex("hgraph", kHgraphParam).value();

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
    auto build_param = R"({"dtype":"float32","metric_type":"l2","dim":4,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,"ef_construction":100}})";
    auto search_param = R"({"hgraph":{"ef_search":50,"skip_ratio":1.0}})";
    auto wide_search_param = R"({"hgraph":{"ef_search":400,"skip_ratio":1.0}})";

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
        auto candidate = engine.CreateIndex("hgraph", build_param).value();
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
        auto result = index->KnnSearch(
            query, k, R"({"hgraph":{"ef_search":50,"skip_ratio":1.0,"parallelism":2}})", filter);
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

    HGraphTestIndex::HGraphBuildParam build_param("l2", kDim, "fp32");
    auto build_str = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, build_str, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(kDim, kBaseCount, "l2");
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

    // Iterator search via SearchWithRequest with kPageK > 1.
    vsag::IteratorContext* iter_ctx = nullptr;
    std::vector<int64_t> pages_ids;

    while (pages_ids.size() < static_cast<size_t>(kTopK)) {
        bool is_last = false;
        if (pages_ids.size() + kPageK >= static_cast<size_t>(kTopK)) {
            is_last = true;
        }

        vsag::SearchRequest req;
        req.topk_ = kPageK;
        req.params_str_ = kSearchParam;
        req.query_ = query;
        req.enable_iterator_search_ = true;
        req.p_iter_ctx_ = &iter_ctx;
        req.is_last_search_ = is_last;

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
            vsag::SearchRequest fill_req;
            fill_req.topk_ = 1;
            fill_req.params_str_ = kSearchParam;
            fill_req.query_ = query;
            fill_req.enable_iterator_search_ = true;
            fill_req.p_iter_ctx_ = &iter_ctx;
            fill_req.is_last_search_ = false;

            auto page = index->SearchWithRequest(fill_req);
            REQUIRE(page.has_value());
            REQUIRE(page.value()->GetDim() > 0);
        }

        // Now drain with is_last=true — should return accumulated discard heap.
        vsag::SearchRequest drain_req;
        drain_req.topk_ = 100;  // large enough to get all discarded
        drain_req.params_str_ = kSearchParam;
        drain_req.query_ = query;
        drain_req.enable_iterator_search_ = true;
        drain_req.p_iter_ctx_ = &iter_ctx;
        drain_req.is_last_search_ = true;

        auto drain_result = index->SearchWithRequest(drain_req);
        REQUIRE(drain_result.has_value());
        // After a few regular searches with ef_search=80 and kBaseCount=200,
        // the discard heap should have accumulated many candidates.
        REQUIRE(drain_result.value()->GetDim() > 0);
    }

    // is_last_search=true with no prior discard: should return empty.
    {
        vsag::IteratorContext* fresh_ctx = nullptr;
        vsag::SearchRequest direct_drain_req;
        direct_drain_req.topk_ = 1;
        direct_drain_req.params_str_ = kSearchParam;
        direct_drain_req.query_ = query;
        direct_drain_req.enable_iterator_search_ = true;
        direct_drain_req.p_iter_ctx_ = &fresh_ctx;
        direct_drain_req.is_last_search_ = true;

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
