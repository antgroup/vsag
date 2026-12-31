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

#include <array>
#include <mutex>

#include "datacell/flatten_interface.h"
#include "datacell/hgraph_rabitq_fused_datacell.h"
#include "impl/heap/distance_heap.h"
#include "impl/inner_search_param.h"
#include "index_common_param_fwd.h"
#include "query_context.h"
#include "utils/lock_strategy.h"
#include "utils/visited_list.h"

namespace vsag {

class HGraphRaBitQSearcher {
public:
    explicit HGraphRaBitQSearcher(const IndexCommonParam& common_param,
                                  MutexArrayPtr neighbors_mutex);

    static constexpr uint64_t K_DEFERRED_RERANK_MAX_EF = 40;

    [[nodiscard]] static bool
    ShouldDeferRerank(const InnerSearchParam& search_param) {
        return search_param.enable_rabitq_one_bit_search and search_param.enable_reorder and
               search_param.ef <= K_DEFERRED_RERANK_MAX_EF;
    }

    void
    SetMutexArray(const MutexArrayPtr& neighbors_mutex) {
        neighbors_mutex_ = neighbors_mutex;
    }

    // Requires an immutable graph. Calibration reads rows without per-node locks,
    // and a flushed CSR alone does not prevent concurrent row updates.
    // Called before search_one_graph resets its exclusively borrowed visited list.
    [[nodiscard]] float
    CalibrateEarlyStop(const HGraphRaBitQFusedDataCellPtr& graph,
                       const InnerSearchParam& param,
                       VisitedList& visited) const;

    DistHeapPtr
    Search(const HGraphRaBitQFusedDataCellPtr& graph,
           const FlattenInterfacePtr& flatten,
           const VisitedListPtr& visited_list,
           const void* query,
           const InnerSearchParam& search_param,
           QueryContext* ctx,
           RaBitQCandidateVector* lower_bound_candidates,
           bool* search_finalized = nullptr) const;

    InnerIdType
    Route(const GraphInterfacePtr& route_graph,
          const HGraphRaBitQFusedDataCellPtr& fused_graph,
          const FlattenInterfacePtr& flatten,
          const ComputerInterfacePtr& computer,
          InnerIdType entry_point,
          bool enable_one_bit_search) const;

private:
    friend class HGraphFusedInputTestAccess;

    struct Calibration {
        std::weak_ptr<HGraphRaBitQFusedDataCell> graph;
        uint64_t k{0};
        uint64_t ef{0};
        std::once_flag once;
        float ratio{0.0F};
    };
    // Bound per-index cache growth even if every request uses a new width.
    mutable std::mutex calibration_mutex_;
    mutable std::array<std::shared_ptr<Calibration>, 16> calibrations_{};
    mutable size_t next_calibration_{0};

    Allocator* allocator_{nullptr};
    MutexArrayPtr neighbors_mutex_{nullptr};
};

}  // namespace vsag
