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

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <vector>

#include "datacell/disk_sindi_term_datacell.h"
#include "datacell/sindi_datacell_utils.h"
#include "index_common_param.h"
#include "io/common/io_parameter.h"
#include "layout/byte_range_layout.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "vsag/allocator.h"

namespace vsag {

struct TailPageGroup {
    uint32_t page{0};
    uint16_t bytes{0};
    uint8_t peak{0};
    uint8_t pages_4k{0};
};
static_assert(sizeof(TailPageGroup) == 8);

namespace sindi_skeleton_utils {

constexpr uint32_t kSkeletonTailFormatVersion = 1;
constexpr uint32_t kSkeletonPageSize = 4096;

void
BuildAndSerializeSkeletonTailLayout(StreamWriter& writer,
                                    uint32_t term_dict_count,
                                    uint32_t window_count,
                                    uint32_t window_size,
                                    float skeleton_ratio,
                                    uint32_t tail_group_cap_bytes,
                                    std::vector<sindi_datacell_utils::TermPostingRecord> postings);

}  // namespace sindi_skeleton_utils

class SkeletonDiskSindiTermDataCellInterface : public DiskSindiTermDataCellInterface {
public:
    static std::shared_ptr<SkeletonDiskSindiTermDataCellInterface>
    MakeInstance(uint32_t term_id_limit,
                 Allocator* allocator,
                 QuantizationParamsPtr quantization_params,
                 uint32_t window_size,
                 const IOParamPtr& io_param,
                 const IndexCommonParam& common_param);
};

using SkeletonDiskSindiTermDataCellInterfacePtr =
    std::shared_ptr<SkeletonDiskSindiTermDataCellInterface>;

template <typename IOTmpl>
class SkeletonDiskSindiTermDataCell : public SkeletonDiskSindiTermDataCellInterface {
public:
    SkeletonDiskSindiTermDataCell(uint32_t term_id_limit,
                                  Allocator* allocator,
                                  QuantizationParamsPtr quantization_params,
                                  uint32_t window_size,
                                  IOParamPtr io_param,
                                  IndexCommonParam common_param);

    void
    SerializeTermLayout(StreamWriter& writer, uint32_t term_dict_count) const override;

    void
    DeserializeTermLayout(StreamReader& reader,
                          uint32_t window_count,
                          uint64_t total_count) override;

    void
    SetIO(const std::shared_ptr<Reader>& reader) override;

    QueryTermBuffers
    LoadQueryTermBuffers(const Vector<uint32_t>& query_term_ids,
                         Allocator* query_allocator = nullptr) const override;

    void
    PrepareQueryContext(const SparseTermComputerPtr& computer,
                        const Vector<uint32_t>& query_term_ids,
                        const SINDIV2SearchParameter& search_param,
                        SindiQueryContext& query_context,
                        Allocator* query_allocator = nullptr) const override;

    void
    QueryWindow(float* dists,
                uint32_t window_id,
                const SparseTermComputerPtr& computer,
                bool use_term_lists_heap_insert,
                SindiQueryContext& query_context) const override;

    bool
    InsertHeapByWindow(float* dists,
                       uint32_t window_id,
                       const SparseTermComputerPtr& computer,
                       MaxHeap& heap,
                       const InnerSearchParam& param,
                       uint32_t offset_id,
                       InnerSearchMode mode,
                       bool with_filter,
                       const SindiQueryContext& query_context,
                       const uint64_t* filter_callback_remaining = nullptr) const override;

    bool
    InsertHeapByDists(float* dists,
                      uint32_t dists_size,
                      MaxHeap& heap,
                      const InnerSearchParam& param,
                      uint32_t offset_id,
                      InnerSearchMode mode,
                      bool with_filter,
                      const uint64_t* filter_callback_remaining = nullptr) const override;

    float
    CalcDistanceByInnerId(const SparseTermComputerPtr& computer,
                          uint32_t base_id,
                          const QueryTermBuffers& query_term_buffers) const override;

    void
    GetSparseVector(uint32_t inner_id,
                    SparseVector* data,
                    Allocator* specified_allocator) const override;

    [[nodiscard]] uint64_t
    GetMemoryUsage() const override;

    [[nodiscard]] uint32_t
    GetWindowCount() const override {
        return window_count_;
    }

    [[nodiscard]] uint32_t
    GetTermDictCount() const override {
        return term_dict_count_;
    }

    struct QueryTailRun {
        float neg_query_weight{0.0F};
        uint16_t count{0};
        const uint16_t* ids{nullptr};
        uint32_t aligned_id_offset{std::numeric_limits<uint32_t>::max()};
        uint32_t query_index{0};
        const uint8_t* values{nullptr};
    };

    struct SkeletonQueryState {
        std::vector<uint8_t> tail_buffer;
        std::vector<uint16_t> aligned_ids;
        std::vector<typename IOTmpl::Lease> mmap_leases;
        std::vector<std::vector<QueryTailRun>> runs_by_window;
        uint64_t read_bytes{0};
        uint64_t read_ranges{0};
        bool signed_query{false};
    };

private:
    void
    init_io(const IOParamPtr& io_param);

    void
    validate_directory(uint64_t payload_size) const;

    void
    validate_bound_payloads() const;

    [[nodiscard]] uint32_t
    window_doc_count(uint32_t window_id) const {
        const uint64_t start = static_cast<uint64_t>(window_id) * window_size_;
        if (start >= total_count_) {
            return 0;
        }
        return static_cast<uint32_t>(std::min<uint64_t>(window_size_, total_count_ - start));
    }

    [[nodiscard]] float
    decode_sq8(uint8_t qval) const {
        return static_cast<float>(qval) / 255.0F * quantization_params_->diff +
               quantization_params_->min_val;
    }

    [[nodiscard]] float
    compute_skeleton_anchor(const SparseTermComputerPtr& computer,
                            uint32_t probe_terms,
                            Allocator* query_allocator) const;

    template <InnerSearchMode mode, InnerSearchType type>
    bool
    insert_heap_by_dists_impl(float* dists,
                              uint32_t dists_size,
                              MaxHeap& heap,
                              const InnerSearchParam& param,
                              uint32_t offset_id,
                              const uint64_t* filter_callback_remaining) const;

private:
    uint32_t term_id_limit_{0};
    Allocator* allocator_{nullptr};
    QuantizationParamsPtr quantization_params_;
    uint32_t window_size_{0};
    IOParamPtr io_param_{nullptr};
    IndexCommonParam common_param_;
    mutable ByteRangeLayout<IOTmpl> payload_layout_{};

    mutable std::shared_mutex layout_mutex_;
    uint32_t term_dict_count_{0};
    uint32_t window_count_{0};
    uint64_t total_count_{0};
    uint32_t tail_group_cap_bytes_{32768};
    uint64_t payload_size_{0};
    bool payloads_validated_{false};

    // In-RAM Window-First 5% Skeleton (flat CSR: cell = w * term_dict_count_ + t)
    std::vector<uint32_t> skel_head_;
    std::vector<uint16_t> skel_ids_;
    std::vector<uint8_t> skel_values_;

    // In-RAM 8 B/group Page-Group Directory
    std::vector<uint32_t> term_first_group_;
    std::vector<TailPageGroup> groups_;
    std::vector<float> group_peaks_;
    std::vector<uint32_t> group_cum_pages_;
};

}  // namespace vsag
