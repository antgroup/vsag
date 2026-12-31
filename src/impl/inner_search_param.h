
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

#include <functional>
#include <limits>
#include <mutex>
#include <optional>

#include "quantization/computer.h"
#include "typing.h"
#include "utils/filter_search_skip_strategy.h"
#include "utils/pointer_define.h"
#include "utils/timer.h"
#include "vsag/search_request.h"

namespace vsag {

DEFINE_POINTER(Filter);
DEFINE_POINTER(Executor);
DEFINE_POINTER(GraphInterface);
struct QueryContext;
class ReasoningContext;

enum InnerSearchMode { KNN_SEARCH = 1, RANGE_SEARCH = 2 };

enum InnerSearchType { PURE = 1, WITH_FILTER = 2, WITH_FILTER_LIMIT = 3 };

class InnerSearchParam {
public:
    InnerSearchParam() = default;

public:
    int64_t topk{0};
    // Result count the filtered KNN search tries to reach by re-expanding filter-rejected bridges.
    uint64_t min_results{0};
    int64_t rerank_topk{0};
    // Maximum unique records read in the external supplement phase; zero derives it from ef and k.
    uint32_t rabitq_rerank_candidates{0};
    float radius{0.0F};
    InnerIdType ep{0};
    uint64_t ef{10};
    uint32_t hops_limit{std::numeric_limits<uint32_t>::max()};
    float rabitq_stop_ratio{0.0F};  // Set only after successful immutable TQ4 calibration.
    FilterPtr is_inner_id_allowed{nullptr};
    // Optional invocation-owned cancellation; cancellable scanners poll after admission.
    std::function<bool()> scan_cancelled;
    bool use_pathseer{false};
    uint64_t pathseer_valid_count{std::numeric_limits<uint64_t>::max()};
    float skip_ratio{0.2F};
    FilterSearchSkipStrategyType skip_strategy_type{
        FilterSearchSkipStrategyType::DETERMINISTIC_ACCUMULATIVE};
    InnerSearchMode search_mode{KNN_SEARCH};
    int range_search_limit_size{-1};
    int64_t parallel_search_thread_count{1};
    bool enable_rabitq_one_bit_search{false};
    SearchDistanceBatchFunc distance_batch_func{nullptr};
    uint64_t distance_batch_size{1};
    ComputerInterfacePtr rabitq_fused_computer{nullptr};
    // Borrowed from HGraph for the duration of the search. The packed PCA query
    // stays local to each fused traversal, including each row of a batch.
    const Vector<GraphInterfacePtr>* rabitq_pca_routes{nullptr};

    // for ivf
    int scan_bucket_size{1};
    bool disable_bucket_scan{false};
    float factor{2.0F};
    bool enable_reorder{true};
    float first_order_scan_ratio{1.0F};
    std::optional<float> distance_threshold{std::nullopt};
    std::vector<ExecutorPtr> executors;
    std::vector<int64_t> bucket_ids;
    QueryContext* query_context{nullptr};
    ReasoningContext* reasoning_ctx{nullptr};

    // deal with duplicate ids
    mutable int64_t duplicate_id{-1};
    InnerIdType duplicate_query_id{std::numeric_limits<InnerIdType>::max()};
    bool find_duplicate{false};
    float duplicate_distance_threshold{0.0F};

    // use in search process with duplicate ids
    bool consider_duplicate{false};

    // time record
    std::shared_ptr<Timer> time_cost{nullptr};

    InnerSearchParam&
    operator=(const InnerSearchParam& other) = default;
};
}  // namespace vsag
