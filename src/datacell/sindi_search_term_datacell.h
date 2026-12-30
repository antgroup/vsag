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

#include <algorithm>
#include <cassert>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

#include "container_types.h"
#include "hash_types.h"
#include "impl/inner_search_param.h"
#include "quantization/sparse_quantization/sparse_term_computer.h"
#include "storage/stream_writer.h"
#include "utils/pointer_define.h"
#include "vsag/allocator.h"
#include "vsag/dataset.h"

namespace vsag {

class SparseEvaluationTracker {
public:
    explicit SparseEvaluationTracker(Allocator* allocator) : generations_(allocator) {
    }

    void
    BeginWindow(uint32_t capacity) {
        if (generations_.size() != capacity) {
            generations_.assign(capacity, 0);
            generation_ = 1;
        } else if (generation_ == std::numeric_limits<uint16_t>::max()) {
            std::fill(generations_.begin(), generations_.end(), 0);
            generation_ = 1;
        } else {
            ++generation_;
        }
    }

    bool
    MarkOne(uint16_t id) {
        if (generations_[id] == generation_) {
            return false;
        }
        generations_[id] = generation_;
        return true;
    }

private:
    Vector<uint16_t> generations_;
    uint16_t generation_{0};
};

struct SindiTermBuffer {
    explicit SindiTermBuffer(Allocator* allocator = nullptr)
        : window_offsets(allocator), ids(allocator), values(allocator) {
    }

    [[nodiscard]] std::pair<uint32_t, uint32_t>
    GetPostingRange(uint32_t window_id) const {
        assert(not window_offsets.empty() && window_id < window_offsets.size() - 1);
        const auto begin = window_offsets[window_id];
        return {begin, window_offsets[window_id + 1] - begin};
    }

    [[nodiscard]] const uint16_t*
    IdsData() const {
        return external_ids != nullptr ? external_ids : ids.data();
    }

    [[nodiscard]] const uint8_t*
    ValuesData() const {
        return external_values != nullptr ? external_values : values.data();
    }

    [[nodiscard]] uint64_t
    ValuesSize() const {
        return external_values != nullptr ? external_values_size : values.size();
    }

    std::shared_ptr<const SindiTermBuffer> owner;
    const uint16_t* external_ids{nullptr};
    const uint8_t* external_values{nullptr};
    uint64_t external_values_size{0};

    Vector<uint32_t> window_offsets;
    Vector<uint16_t> ids;
    Vector<uint8_t> values;
};

struct DiskTermEntry {
    uint64_t posting_payload_offset{0};
    uint32_t posting_payload_size{0};
    uint32_t posting_count{0};
};

struct TermWindowMeta {
    uint32_t window_id{0};
    uint32_t posting_count{0};
};

struct SindiTermPostingView {
    const uint16_t* ids{nullptr};
    const uint8_t* values{nullptr};
    uint32_t count{0};
};

using QueryTermBuffers = UnorderedMap<uint32_t, SindiTermBuffer>;
using MappedQueryTerms = Vector<std::pair<uint32_t, uint32_t>>;

struct SindiQueryContext {
    explicit SindiQueryContext(Allocator* allocator)
        : query_term_buffers(allocator),
          mapped_query_terms(allocator),
          scratch_ranges(allocator),
          candidate_tracker(allocator) {
    }

    // Opt-in, slot-owned ranges from this window only. Immutable posting storage
    // stays borrowed until candidate consumption and scratch clearing complete.
    void
    BeginScratchWindow() {
        record_scratch_ranges = true;
        scratch_ranges_available = false;
        scratch_ranges.clear();
    }

    void
    ClearWindowScratch(float* dists, uint64_t window_size) const {
        // Unsupported DataCells retain the previous full-clear guarantee.
        if (not scratch_ranges_available) {
            std::fill_n(dists, window_size, 0.0F);
            return;
        }
        // Bound sparse duplicate/random stores; dense windows use sequential clearing.
        const auto dense_threshold = std::max<uint64_t>(1, window_size / 4);
        uint64_t postings = 0;
        for (const auto& range : scratch_ranges) {
            postings += range.count;
            if (postings >= dense_threshold) {
                std::fill_n(dists, window_size, 0.0F);
                return;
            }
        }
        for (const auto& range : scratch_ranges) {
            for (uint32_t i = 0; i < range.count; ++i) {
                dists[range.ids[i]] = 0.0F;
            }
        }
    }

    QueryTermBuffers query_term_buffers;
    MappedQueryTerms mapped_query_terms;
    Vector<SindiTermPostingView> scratch_ranges;
    bool record_scratch_ranges{false};
    bool scratch_ranges_available{false};
    bool has_untracked_approximate_evaluations{false};
    bool profile_work{false};
    uint64_t scanned_postings{0};
    mutable SparseEvaluationTracker candidate_tracker;
    bool disable_tail_pruning{false};
    std::shared_ptr<void> custom_query_state;
};

/**
 * Search contract shared by mutable, immutable, and disk SINDI term DataCells.
 *
 * This interface intentionally exposes only operations required by the search path and the shared
 * term-first serialization path. Build and window-first serialization remain on concrete
 * DataCells. QueryTermBuffers is empty for memory DataCells and query-scoped for disk DataCells.
 */
class SindiSearchTermDataCell {
public:
    virtual ~SindiSearchTermDataCell() = default;

    virtual QueryTermBuffers
    LoadQueryTermBuffers(const Vector<uint32_t>& query_term_ids,
                         Allocator* query_allocator = nullptr) const = 0;

    virtual void
    PrepareQueryContext(const SparseTermComputerPtr& computer,
                        const Vector<uint32_t>& query_term_ids,
                        const SINDIV2SearchParameter& search_param,
                        SindiQueryContext& query_context,
                        Allocator* query_allocator = nullptr) const {
        (void)computer;
        (void)search_param;
        query_context.query_term_buffers =
            this->LoadQueryTermBuffers(query_term_ids, query_allocator);
    }

    virtual void
    QueryWindow(float* dists,
                uint32_t window_id,
                const SparseTermComputerPtr& computer,
                bool use_term_lists_heap_insert,
                SindiQueryContext& query_context) const = 0;

    virtual bool
    InsertHeapByWindow(float* dists,
                       uint32_t window_id,
                       const SparseTermComputerPtr& computer,
                       MaxHeap& heap,
                       const InnerSearchParam& param,
                       uint32_t offset_id,
                       InnerSearchMode mode,
                       bool with_filter,
                       const SindiQueryContext& query_context,
                       const uint64_t* filter_callback_remaining = nullptr) const = 0;

    virtual bool
    InsertHeapByDists(float* dists,
                      uint32_t dists_size,
                      MaxHeap& heap,
                      const InnerSearchParam& param,
                      uint32_t offset_id,
                      InnerSearchMode mode,
                      bool with_filter,
                      const uint64_t* filter_callback_remaining = nullptr) const = 0;

    virtual float
    CalcDistanceByInnerId(const SparseTermComputerPtr& computer,
                          uint32_t base_id,
                          const QueryTermBuffers& query_term_buffers) const = 0;

    virtual void
    GetSparseVector(uint32_t inner_id,
                    SparseVector* data,
                    Allocator* specified_allocator) const = 0;

    [[nodiscard]] virtual uint64_t
    GetMemoryUsage() const = 0;

    [[nodiscard]] virtual uint32_t
    GetWindowCount() const = 0;

    [[nodiscard]] virtual uint32_t
    GetTermDictCount() const = 0;

    virtual void
    SerializeTermLayout(StreamWriter& writer, uint32_t term_dict_count) const = 0;
};

DEFINE_POINTER(SindiSearchTermDataCell);

}  // namespace vsag
