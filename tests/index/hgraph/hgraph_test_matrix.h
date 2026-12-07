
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

#pragma once

#include "hgraph_test_fixture.h"

namespace fixtures::hgraph_test_matrix {

std::vector<std::pair<std::string, std::string>>
HGraphDiskIOCases(int dim);

inline const std::vector<std::string> hgraph_graph_io_types = {
    "block_memory_io", "mmap_io", "async_io"};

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
SupportsHGraphReaderQuantizer(const std::string& metric, int dim, const std::string& quantizer);

bool
SupportsHGraphDuplicateQuantizer(const std::string& quantizer);

nlohmann::json
HGraphDailyGroups(const HGraphResourcePtr& resource, bool include_execution_parts = false);

void
SelectHGraphDailyGroup(const HGraphResourcePtr& resource, const nlohmann::json& selected);

std::vector<uint64_t>
HGraphBudgetCounts(uint64_t minimum, uint64_t maximum);

void
BoundDailyCoverage(const HGraphResourcePtr& resource, bool coverage);

void
ApplyHGraphBudget(const HGraphResourcePtr& resource, bool daily_coverage = false);

void
BoundDailyConcurrency(const HGraphResourcePtr& resource, bool planned_daily);

HGraphResourcePtr
GetHGraphPrQuantizerTier(const budget::CaseIdentity& identity,
                         bool extension,
                         bool report_budget = true);

}  // namespace fixtures::hgraph_test_matrix
