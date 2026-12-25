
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

#include "datacell/sindi_candidate_scan.h"
#include "impl/reasoning/reasoning_context.h"

namespace vsag {

template <typename IOTmpl>
template <InnerSearchMode mode, InnerSearchType type>
void
DiskSindiTermDataCell<IOTmpl>::insert_candidate_into_heap(uint32_t id,
                                                          float& dist,
                                                          float& cur_heap_top,
                                                          MaxHeap& heap,
                                                          uint32_t offset_id,
                                                          uint32_t n_candidate,
                                                          float radius,
                                                          const FilterPtr& filter,
                                                          const std::optional<float>& threshold,
                                                          bool enable_reorder, ReasoningContext* reasoning_ctx) const {
    if (reasoning_ctx != nullptr) {
        reasoning_ctx->RecordVisit(id + offset_id, 1.0F + dist,
                                    reasoning_ctx->CurrentHop());  // [reasoning]
    }
    const auto rejected_by_filter = [&]() {
        const bool rejected = not filter->CheckValid(id + offset_id);
        if (rejected && reasoning_ctx != nullptr) {
            reasoning_ctx->RecordFilterReject(id + offset_id);  // [reasoning]
        }
        return rejected;
    };
    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
        if (threshold.has_value() and
            (not std::isfinite(dist) or (not enable_reorder and 1.0F + dist > threshold.value()))) {
            dist = 0.0F;
            return;
        }
    }
    if constexpr (type != InnerSearchType::PURE) {
#if __cplusplus >= 202002L
        if (dist > cur_heap_top or rejected_by_filter()) [[likely]] {
#else
        if (__builtin_expect(dist > cur_heap_top or rejected_by_filter(), 1)) {
#endif
            dist = 0;
            return;
        }
    } else {
#if __cplusplus >= 202002L
        if (dist > cur_heap_top) [[likely]] {
#else
        if (__builtin_expect(dist > cur_heap_top, 1)) {
#endif
            dist = 0;
            return;
        }
    }
    heap.emplace(dist, id + offset_id);
    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
        if (heap.size() > n_candidate) {
            if (reasoning_ctx != nullptr) {
                reasoning_ctx->RecordEviction(heap.top().second,
                                               reasoning_ctx->CurrentHop());  // [reasoning]
            }
            heap.pop();
        }
        cur_heap_top =
            heap.size() == n_candidate ? heap.top().first : std::numeric_limits<float>::max();
    }
    if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
        cur_heap_top = radius - 1;
    }
    dist = 0;
}

template <typename IOTmpl>
template <InnerSearchType type>
bool
DiskSindiTermDataCell<IOTmpl>::fill_heap_initial(uint32_t id,
                                                 float& dist,
                                                 float& cur_heap_top,
                                                 MaxHeap& heap,
                                                 uint32_t offset_id,
                                                 uint32_t n_candidate,
                                                 const FilterPtr& filter,
                                                 const std::optional<float>& threshold,
                                                 bool enable_reorder, ReasoningContext* reasoning_ctx) const {
    if (reasoning_ctx != nullptr) {
        reasoning_ctx->RecordVisit(id + offset_id, 1.0F + dist,
                                    reasoning_ctx->CurrentHop());  // [reasoning]
    }
    if (threshold.has_value() and
        (not std::isfinite(dist) or (not enable_reorder and 1.0F + dist > threshold.value()))) {
        dist = 0.0F;
        return false;
    }
    if (dist < 0) {
        if constexpr (type != InnerSearchType::PURE) {
            if (not filter->CheckValid(id + offset_id)) {
                if (reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordFilterReject(id + offset_id);  // [reasoning]
                }
                dist = 0;
                return false;
            }
        }
        heap.emplace(dist, id + offset_id);
        cur_heap_top = heap.top().first;
        dist = 0;
        return heap.size() == n_candidate;
    }
    return false;
}

template <typename IOTmpl>
template <InnerSearchMode mode, InnerSearchType type>
bool
DiskSindiTermDataCell<IOTmpl>::InsertHeapByWindow(float* dists,
                                                  uint32_t window_id,
                                                  const SparseTermComputerPtr& computer,
                                                  MaxHeap& heap,
                                                  const InnerSearchParam& param,
                                                  uint32_t offset_id,
                                                  const QueryTermBuffers& query_term_buffers,
                                                  const uint64_t* filter_callback_remaining) const {
    std::shared_lock lock(term_layout_mutex_);
    uint32_t id = 0;
    float cur_heap_top = std::numeric_limits<float>::max();
    auto n_candidate = param.ef;
    auto radius = param.radius;
    auto filter = param.is_inner_id_allowed;
    [[maybe_unused]] std::optional<UnorderedSet<uint16_t>> range_candidates;
    if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
        range_candidates.emplace(allocator_);
    }

    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
        if (heap.size() == n_candidate) {
            cur_heap_top = heap.top().first;
        }
    } else {
        cur_heap_top = radius - 1;
    }

    while (computer->HasNextTerm()) {
        auto it = computer->NextTermIter();
        auto term = computer->GetTerm(it);
        auto* tb = this->get_term_buffer_no_lock(term, query_term_buffers);
        if (tb == nullptr) {
            continue;
        }
        if (window_id >= window_count_) {
            continue;
        }
        const auto [start, posting_count] = tb->GetPostingRange(window_id);
        const auto term_size = computer->GetTermScanCount(posting_count);

        const auto* one_term_ids = tb->IdsData();
        uint32_t i = start;
        if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
            if (heap.size() < n_candidate) {
                for (; i < start + term_size; i++) {
                    id = one_term_ids[i];
                    const bool heap_filled = fill_heap_initial<type>(id,
                                                                     dists[id],
                                                                     cur_heap_top,
                                                                     heap,
                                                                     offset_id,
                                                                     n_candidate,
                                                                     filter,
                                                                     param.distance_threshold,
                                                                     param.enable_reorder, param.reasoning_ctx);
                    if constexpr (type == InnerSearchType::WITH_FILTER_LIMIT) {
                        if (filter_callback_remaining != nullptr and
                            *filter_callback_remaining == 0) {
                            computer->ResetTerm();
                            return true;
                        }
                    }
                    if (heap_filled) {
                        i++;
                        break;
                    }
                }
            }
        }

        for (; i < start + term_size; i++) {
            id = one_term_ids[i];
            if constexpr (mode == InnerSearchMode::RANGE_SEARCH) {
                if (not range_candidates->insert(static_cast<uint16_t>(id)).second) {
                    continue;
                }
            }
            insert_candidate_into_heap<mode, type>(id,
                                                   dists[id],
                                                   cur_heap_top,
                                                   heap,
                                                   offset_id,
                                                   n_candidate,
                                                   radius,
                                                   filter,
                                                   param.distance_threshold,
                                                   param.enable_reorder, param.reasoning_ctx);
            if constexpr (type == InnerSearchType::WITH_FILTER_LIMIT) {
                if (filter_callback_remaining != nullptr and *filter_callback_remaining == 0) {
                    computer->ResetTerm();
                    return true;
                }
            }
        }
    }
    computer->ResetTerm();
    return false;
}

template <typename IOTmpl>
template <InnerSearchMode mode, InnerSearchType type>
bool
DiskSindiTermDataCell<IOTmpl>::InsertHeapByDists(float* dists,
                                                 uint32_t dists_size,
                                                 MaxHeap& heap,
                                                 const InnerSearchParam& param,
                                                 uint32_t offset_id,
                                                 const uint64_t* filter_callback_remaining) const {
    float cur_heap_top = std::numeric_limits<float>::max();
    auto n_candidate = param.ef;
    auto radius = param.radius;
    auto filter = param.is_inner_id_allowed;

    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
        if (heap.size() == n_candidate) {
            cur_heap_top = heap.top().first;
        }
    } else {
        cur_heap_top = radius - 1;
    }

    uint32_t id = 0;
    if constexpr (mode == InnerSearchMode::KNN_SEARCH) {
        if (heap.size() < n_candidate) {
            for (; id < dists_size; id++) {
                const bool heap_filled = fill_heap_initial<type>(id,
                                                                 dists[id],
                                                                 cur_heap_top,
                                                                 heap,
                                                                 offset_id,
                                                                 n_candidate,
                                                                 filter,
                                                                 param.distance_threshold,
                                                                 param.enable_reorder, param.reasoning_ctx);
                if constexpr (type == InnerSearchType::WITH_FILTER_LIMIT) {
                    if (filter_callback_remaining != nullptr and *filter_callback_remaining == 0) {
                        return true;
                    }
                }
                if (heap_filled) {
                    id++;
                    break;
                }
            }
        }
    }

    if constexpr (mode == InnerSearchMode::KNN_SEARCH && type == InnerSearchType::PURE) {
        id =
            sindi_detail::ScanFullHeap(dists, id, dists_size, offset_id, heap, cur_heap_top, param);
    }
    for (; id < dists_size; id++) {
        insert_candidate_into_heap<mode, type>(id,
                                               dists[id],
                                               cur_heap_top,
                                               heap,
                                               offset_id,
                                               n_candidate,
                                               radius,
                                               filter,
                                               param.distance_threshold,
                                               param.enable_reorder, param.reasoning_ctx);
        if constexpr (type == InnerSearchType::WITH_FILTER_LIMIT) {
            if (filter_callback_remaining != nullptr and *filter_callback_remaining == 0) {
                return true;
            }
        }
    }
    return false;
}

}  // namespace vsag
