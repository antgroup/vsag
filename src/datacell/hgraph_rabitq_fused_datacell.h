// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <shared_mutex>
#include <string>
#include <utility>

#include "common.h"
#include "dense_duplicate_tracker.h"
#include "fused_csr_graph.h"
#include "graph_datacell_parameter.h"
#include "graph_interface.h"
#include "hash_types.h"
#include "index_common_param.h"
#include "layout/aligned_block_layout.h"
#include "quantization/scalar_quantization/local_scalar_quantizer.h"
#include "rabitq_fused_code_storage.h"
#include "utils/byte_buffer.h"

namespace vsag {

class PCATransformer;
class GingerPcaProjection;
class GingerPcaCodec;

class HGraphRaBitQFusedDataCell final : public GraphInterface, public RabitQFusedInterface {
public:
    struct NodeView {
        const uint8_t* record;
        const InnerIdType* neighbors;
        const uint8_t* one_bit_code;
        const uint8_t* supplement_code;
        uint32_t neighbor_count;
        uint32_t cluster_id;
    };

    struct CodeView {
        const uint8_t* one_bit_code;
        const uint8_t* supplement_code;
        uint32_t cluster_id;
    };

    HGraphRaBitQFusedDataCell(const GraphDataCellParamPtr& graph_param,
                              uint64_t one_bit_code_size,
                              uint64_t supplement_code_size,
                              const IndexCommonParam& common_param,
                              std::shared_ptr<FusedSupplementStorage> external_supplement = nullptr,
                              bool split_three_five = false,
                              uint64_t pca_dim = 0,
                              uint64_t csr_buffer_size = 0,
                              bool ginger_pca = false);

    [[nodiscard]] bool
    UsesGingerCsr() const {
        return csr_ != nullptr;
    }

    [[nodiscard]] uint64_t
    CsrRowCount() const {
        return csr_ ? csr_->RowCount() : 0;
    }

    [[nodiscard]] uint64_t
    BufferedRowCount() const {
        return csr_ ? csr_->BufferedRowCount() : 0;
    }

    void
    FlushCsr();

    void
    MaybeFlushCsr();

    Vector<InnerIdType>
    ComputeCsrOrder() const;

    void
    ReorderCsr(const Vector<InnerIdType>& order, const Vector<InnerIdType>& inverse);

    // Direct traversal consumes the physical filter layout. Codec-facing views use planes.
    bool
    UsesLanePacking() const override {
        return lane_packed_;
    }

    void
    TrainPca(const float* data, uint64_t count);

    void
    Project(const float* input, float* output) const;

    [[nodiscard]] uint64_t
    PcaDim() const {
        return pca_dim_;
    }

    [[nodiscard]] uint64_t
    PcaModelBytes() const;

    [[nodiscard]] uint64_t
    EstimatedRecordSize() const;

    [[nodiscard]] uint64_t
    EstimatedPcaModelBytes() const;

    [[nodiscard]] bool
    UsesGingerPca() const {
        return ginger_pca_;
    }

    [[nodiscard]] const GingerPcaCodec*
    PcaCodec() const;

    [[nodiscard]] const uint8_t*
    PcaCode(InnerIdType id) const {
        return navigation_ ? navigation_->GetRecord32(id) : GetNodeRecord(id) + pca_offset_;
    }

    void
    PrefetchPca(InnerIdType id) const {
        // Both the record stride and the start of the PCA row are cache-line aligned.
        constexpr uint64_t cache_line_size = 64;
        const auto* row = PcaCode(id);
        for (uint64_t offset = 0; offset < pca_code_size_; offset += cache_line_size) {
            __builtin_prefetch(row + offset, 0, 3);
        }
    }

    bool
    HasExternalSupplement() const override {
        return external_supplement_ != nullptr;
    }

    bool
    HasMemorySupplement() const {
        return external_supplement_ != nullptr and external_supplement_->SupplementInMemory();
    }

    void
    ReadSupplements(const InnerIdType* ids,
                    uint64_t count,
                    uint8_t* codes,
                    const QueryContext* ctx = nullptr) const override;

    void
    InsertNeighborsById(InnerIdType id, const Vector<InnerIdType>& neighbor_ids) override;

    [[nodiscard]] uint32_t
    GetNeighborSize(InnerIdType id) const override;

    void
    GetNeighbors(InnerIdType id, Vector<InnerIdType>& neighbor_ids) const override;

    [[nodiscard]] bool
    CheckIdExists(InnerIdType id) const override;

    void
    Resize(InnerIdType new_size) override;

    void
    Prefetch(InnerIdType id, uint32_t neighbor_i) override;

    void
    Serialize(StreamWriter& writer) override;

    void
    Deserialize(StreamReader& reader) override;

    [[nodiscard]] uint64_t
    GetMemoryUsage() const override;

    DuplicateTrackerPtr
    CreateDuplicateTracker() override;

    // Each parallel publication task owns its scratch until the batch is complete.
    struct PcaWorkspace {
        PcaWorkspace(const HGraphRaBitQFusedDataCell& cell, Allocator* allocator)
            : projected(cell.pca_dim_, allocator),
              navigation(cell.pca_code_size_, allocator),
              sq8(static_cast<int>(cell.pca_dim_), allocator) {
        }

        Vector<float> projected;
        Vector<uint8_t> navigation;
        LocalScalarQuantizer<8> sq8;
    };

    void
    SetNodeCodes(InnerIdType id,
                 LabelType label,
                 uint32_t cluster_id,
                 const uint8_t* one_bit_code,
                 const uint8_t* supplement_code,
                 bool replacing = false,
                 const void* original = nullptr,
                 PcaWorkspace* workspace = nullptr);

    void
    SetLabel(InnerIdType id, LabelType label);

    [[nodiscard]] bool
    GetFusedCodeView(InnerIdType id,
                     RaBitQFusedCodeView& view,
                     const QueryContext* ctx = nullptr) const override;

    [[nodiscard]] bool
    GetScoringFilterView(InnerIdType id, RaBitQFusedCodeView& view) const override;
    bool
    GetFusedFilterView(InnerIdType id, RaBitQFusedCodeView& view) const override;

    [[nodiscard]] RaBitQFusedCodeView
    GetFullCodeView(InnerIdType id) const;

    [[nodiscard]] bool
    GetFusedCodeViews(const InnerIdType* ids,
                      uint64_t count,
                      RaBitQFusedCodeView* views,
                      bool prefetch) const override;

    void
    SetFusedCodes(InnerIdType id,
                  uint32_t cluster_id,
                  const uint8_t* one_bit_code,
                  const uint8_t* supplement_code) override;

    void
    PrefetchFusedCodes(InnerIdType id, bool include_supplement) const override;

    [[nodiscard]] const GingerGraphOffsets*
    CsrSearchOffsets() const {
        return csr_ ? csr_->SearchOffsets() : nullptr;
    }

    void
    PrefetchNodeHeader(InnerIdType id) const {
        if (csr_) {
            csr_->Prefetch(id);
            return;
        }
        constexpr uint64_t cache_line_size = 64;
        const auto* record = GetNodeRecord(id);
        for (uint64_t offset = 0; offset < one_bit_offset_; offset += cache_line_size) {
            __builtin_prefetch(record + offset, 0, 2);
        }
    }

    void
    PrefetchFusedFilter(InnerIdType id) const {
        const auto* record = GetNodeRecord(id);
        PrefetchRange(record + cluster_id_offset_,
                      one_bit_offset_ + one_bit_code_size_ - cluster_id_offset_,
                      3);
    }

    void
    PrefetchFusedSupplement(InnerIdType id) const {
        if (HasExternalSupplement()) {
            return;
        }
        PrefetchRange(GetNodeRecord(id) + supplement_offset_, supplement_code_size_, 2);
    }

    [[nodiscard]] uint64_t
    FusedOneBitCodeSize() const override {
        return one_bit_code_size_;
    }

    [[nodiscard]] uint64_t
    FusedSupplementCodeSize() const override {
        return supplement_code_size_;
    }

    void
    SetCodecModel(std::string codec_model) {
        codec_model_ = std::move(codec_model);
    }

    [[nodiscard]] const std::string&
    CodecModel() const {
        return codec_model_;
    }

    [[nodiscard]] const uint8_t*
    GetNodeRecord(InnerIdType id) const {
        return storage_->GetRecord32(id);
    }

    [[nodiscard]] const InnerIdType*
    GetNeighborData(const uint8_t* record) const;

    [[nodiscard]] bool
    ResolveNeighbor(InnerIdType stored_neighbor, InnerIdType& neighbor) const {
        neighbor = stored_neighbor;
        return neighbor < total_count_.load(std::memory_order_acquire);
    }

    [[nodiscard]] const uint8_t*
    GetOneBitCode(const uint8_t* record) const;

    [[nodiscard]] const uint8_t*
    GetSupplementCode(const uint8_t* record) const {
        return HasExternalSupplement() ? nullptr : record + supplement_offset_;
    }

    [[nodiscard]] LabelType
    GetLabel(const uint8_t* record) const;

    [[nodiscard]] uint32_t
    GetClusterId(const uint8_t* record) const;

    // Traversing a compressed graph needs no full-dimensional code or cluster ID.
    [[nodiscard]] std::pair<const InnerIdType*, uint32_t>
    GetNeighborView(InnerIdType id, Vector<InnerIdType>* scratch) const {
        const InnerIdType* neighbors = nullptr;
        uint32_t count = 0;
        if (csr_) {
            CHECK_ARGUMENT(scratch != nullptr, "compressed graph requires row scratch");
            scratch->resize(maximum_degree_);
            count = csr_->Read(id, scratch->data());
            neighbors = scratch->data();
        } else {
            const auto* record = GetNodeRecord(id);
            std::memcpy(&count, record, sizeof(count));
            neighbors = reinterpret_cast<const InnerIdType*>(record + neighbors_offset_);
        }
        CHECK_ARGUMENT(count <= maximum_degree_, "corrupt fused graph neighbor count");
        return {neighbors, count};
    }

    [[nodiscard]] NodeView
    GetNodeView(InnerIdType id, Vector<InnerIdType>* scratch = nullptr) const {
        const auto [neighbors, neighbor_count] = GetNeighborView(id, scratch);
        const auto* record = GetNodeRecord(id);
        uint32_t cluster_id = 0;
        std::memcpy(&cluster_id, record + cluster_id_offset_, sizeof(cluster_id));
        return {record,
                neighbors,
                record + one_bit_offset_,
                GetSupplementCode(record),
                neighbor_count,
                cluster_id};
    }

    [[nodiscard]] CodeView
    GetCodeView(InnerIdType id) const {
        const auto* record = GetNodeRecord(id);
        uint32_t cluster_id = 0;
        std::memcpy(&cluster_id, record + cluster_id_offset_, sizeof(cluster_id));
        return {record + one_bit_offset_, GetSupplementCode(record), cluster_id};
    }

    // Pointers are borrowed only for the callback. Each invocation owns its scratch,
    // so nested visits cannot overwrite the filter in the outer callback.
    template <typename Visitor>
    void
    VisitCodeViews(const InnerIdType* ids,
                   uint64_t count,
                   bool need_supplement,
                   Allocator* allocator,
                   Visitor&& visit) const {
        if (not lane_packed_ or count == 0) {
            VisitScoringViews(
                ids, count, need_supplement, allocator, [&](uint64_t i, CodeView code) {
                    visit(i, code);
                });
            return;
        }
        ByteBuffer scratch(one_bit_code_size_, allocator_);
        VisitScoringViews(ids, count, need_supplement, allocator, [&](uint64_t i, CodeView code) {
            RestoreFilter(code.one_bit_code, scratch.data);
            code.one_bit_code = scratch.data;
            visit(i, code);
        });
    }
    template <typename Visitor>
    void
    VisitScoringViews(const InnerIdType* ids,
                      uint64_t count,
                      bool need_supplement,
                      Allocator* allocator,
                      Visitor&& visit,
                      const QueryContext* ctx = nullptr) const {
        for (uint64_t i = 0; i < count; ++i) {
            CHECK_ARGUMENT(ids[i] < Capacity(), "invalid fused record id");
        }
        if (count == 0 or not need_supplement or not HasExternalSupplement()) {
            // PCA traversal has not touched the full-dimensional filter rows. Overlap
            // their first read with scoring, after validating every id above.
            constexpr uint64_t lookahead = 6;
            const bool cold_filters = pca_dim_ != 0 and not need_supplement;
            if (cold_filters) {
                for (uint64_t i = 0; i < std::min(count, lookahead); ++i) {
                    PrefetchFusedFilter(ids[i]);
                }
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (cold_filters and i + lookahead < count) {
                    PrefetchFusedFilter(ids[i + lookahead]);
                }
                visit(i, GetCodeView(ids[i]));
            }
            return;
        }

        const auto batch = SupplementBatchSize(count);
        Vector<uint8_t> codes(batch * supplement_code_size_, allocator);
        for (uint64_t begin = 0; begin < count; begin += batch) {
            const auto size = std::min(batch, count - begin);
            ReadSupplements(ids + begin, size, codes.data(), ctx);
            for (uint64_t i = 0; i < size; ++i) {
                auto view = GetCodeView(ids[begin + i]);
                view.supplement_code = codes.data() + i * supplement_code_size_;
                visit(begin + i, view);
            }
        }
    }

    // Size of the contiguous region returned by GetNodeRecord().
    [[nodiscard]] uint64_t
    PrimaryRecordSize() const {
        return ginger_pca_ ? pca_offset_ : record_size_;
    }

    // Serialized stride, including any independently stored navigation suffix.
    [[nodiscard]] uint64_t
    RecordSize() const {
        return record_size_;
    }

    [[nodiscard]] InnerIdType
    Capacity() const {
        return max_capacity_;
    }

    [[nodiscard]] uint64_t
    OneBitOffset() const {
        return one_bit_offset_;
    }

    [[nodiscard]] uint64_t
    NeighborsOffset() const {
        return neighbors_offset_;
    }

    [[nodiscard]] uint64_t
    ClusterIdOffset() const {
        return cluster_id_offset_;
    }

    [[nodiscard]] uint64_t
    LabelOffset() const {
        return label_offset_;
    }

    [[nodiscard]] uint64_t
    SupplementOffset() const {
        return supplement_offset_;
    }

    [[nodiscard]] uint64_t
    OneBitCodeSize() const {
        return one_bit_code_size_;
    }

private:
    static void
    PrefetchRange(const uint8_t* begin, uint64_t size, int locality) {
        constexpr uintptr_t cache_line_size = 64;
        const auto begin_address = reinterpret_cast<uintptr_t>(begin);
        const auto first = begin_address & ~(cache_line_size - 1U);
        const auto end = (begin_address + size + cache_line_size - 1U) & ~(cache_line_size - 1U);
        for (auto address = first; address < end; address += cache_line_size) {
            if (locality == 3) {
                __builtin_prefetch(reinterpret_cast<const void*>(address), 0, 3);
            } else {
                __builtin_prefetch(reinterpret_cast<const void*>(address), 0, 2);
            }
        }
    }

    static uint64_t
    AlignUp(uint64_t value, uint64_t alignment);

    [[nodiscard]] uint8_t*
    MutableNodeRecord(InnerIdType id);

    void
    Reallocate(InnerIdType new_capacity);

private:
    std::unique_ptr<AlignedBlockLayout> storage_;
    // Ginger rows form a dense array in memory. On the wire they remain
    // the aligned suffix of each record, including the original padding.
    std::unique_ptr<AlignedBlockLayout> navigation_;
    std::unique_ptr<FusedCsrGraph> csr_;
    uint64_t csr_buffer_size_{0};
    std::shared_ptr<FusedSupplementStorage> external_supplement_;
    // Retain the last published bytes if a disk update fails after a partial write.
    // HGraph holds its global exclusive lock while replacing a published node.
    UnorderedMap<InnerIdType, std::shared_ptr<ByteBuffer>> failed_updates_;
    uint64_t record_size_{0};
    uint64_t neighbors_offset_{0};
    uint64_t cluster_id_offset_{0};
    uint64_t label_offset_{0};
    uint64_t one_bit_offset_{0};
    uint64_t supplement_offset_{0};
    uint64_t one_bit_code_size_{0};
    uint64_t supplement_code_size_{0};
    int64_t dim_{0};
    bool lane_packed_{false};
    void
    RestoreFilter(const uint8_t* packed, uint8_t* out) const;
    // Optional, independent navigation code. The original split code is never projected.
    uint64_t pca_dim_{0};
    uint64_t pca_offset_{0};
    uint64_t pca_code_size_{0};
    bool ginger_pca_{false};
    uint64_t requested_pca_dim_{0};
    std::shared_ptr<GingerPcaProjection> ginger_projection_;
    std::shared_ptr<PCATransformer> pca_;
    std::string codec_model_;
    // Guards build-time block allocation and directory growth. Mutable HGraph searches hold the owning
    // HGraph's global read lock while resize takes its global write lock; after SetImmutable,
    // the block directory cannot be resized and read-path access is lock-free.
    mutable std::shared_mutex storage_mutex_;
};

DEFINE_POINTER(HGraphRaBitQFusedDataCell);

}  // namespace vsag
