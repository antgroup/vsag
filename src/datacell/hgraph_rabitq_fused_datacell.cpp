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

#include "hgraph_rabitq_fused_datacell.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>
#include <optional>

#ifdef VSAG_USE_GINGER_RGP
#include "rgp.h"
#else
#include "ginger_graph_reorder.h"
#endif
#include "ginger_pca_projection.h"
#include "impl/logger/logger.h"
#include "impl/transform/pca_transformer.h"
#include "query_context.h"
#include "simd/rabitq_lane.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "utils/byte_buffer.h"

namespace vsag {

namespace {
constexpr uint64_t K_CACHE_LINE_SIZE = 64;
constexpr uint64_t K_COUNT_OFFSET = 0;
constexpr uint64_t K_HEADER_SIZE = sizeof(uint32_t);
constexpr uint32_t K_SERIALIZATION_VERSION = 2;
constexpr uint32_t K_EXTERNAL_SUPPLEMENT_VERSION = 3;
constexpr uint32_t K_EXTERNAL_PCA_VERSION = 4;
constexpr uint32_t K_GINGER_CSR_VERSION = 5;
constexpr uint32_t K_GINGER_PCA_VERSION = 6;
// Zero describes a trained model that skipped reduction. An empty, untrained
// cell has no axes yet, even if a fixed output dimension was requested.
constexpr uint64_t K_UNTRAINED_PCA = std::numeric_limits<uint64_t>::max();

uint64_t
max_automatic_pca_dim(uint64_t input_dim) {
    return input_dim < 512 ? 0 : ((input_dim - 1) / 2 + 16) / 128 * 128 - 16;
}

struct FusedWireLayout {
    uint64_t record_size{0};
    uint64_t neighbors_offset{0};
    uint64_t cluster_id_offset{0};
    uint64_t label_offset{0};
    uint64_t one_bit_offset{0};
    uint64_t supplement_offset{0};
    uint64_t one_bit_code_size{0};
    uint64_t supplement_code_size{0};
};

uint64_t
fused_codec_model_size(int64_t dim) {
    CHECK_ARGUMENT(dim > 0, "invalid fused RaBitQ dimension");
    constexpr uint64_t fixed_size = sizeof(uint32_t) + sizeof(uint64_t) + sizeof(uint32_t);
    constexpr uint64_t bytes_per_dimension =
        static_cast<uint64_t>(K_FUSED_CLUSTER_COUNT) * sizeof(float);
    const auto unsigned_dim = static_cast<uint64_t>(dim);
    CHECK_ARGUMENT(
        unsigned_dim <= (std::numeric_limits<uint64_t>::max() - fixed_size) / bytes_per_dimension,
        "fused RaBitQ codec size overflow");
    return fixed_size + unsigned_dim * bytes_per_dimension;
}

uint64_t
remaining_bytes(StreamReader& reader) {
    const auto length = reader.Length();
    const auto cursor = reader.GetCursor();
    CHECK_ARGUMENT(cursor <= length, "invalid fused graph reader cursor");
    return length - cursor;
}
}  // namespace

uint64_t
HGraphRaBitQFusedDataCell::AlignUp(uint64_t value, uint64_t alignment) {
    return (value + alignment - 1) / alignment * alignment;
}

HGraphRaBitQFusedDataCell::HGraphRaBitQFusedDataCell(
    const GraphDataCellParamPtr& graph_param,
    uint64_t one_bit_code_size,
    uint64_t supplement_code_size,
    const IndexCommonParam& common_param,
    std::shared_ptr<FusedSupplementStorage> external_supplement,
    bool split_three_five,
    uint64_t pca_dim,
    uint64_t csr_buffer_size,
    bool ginger_pca)
    : csr_buffer_size_(csr_buffer_size),
      external_supplement_(std::move(external_supplement)),
      failed_updates_(common_param.allocator_.get()),
      one_bit_code_size_(one_bit_code_size),
      supplement_code_size_(supplement_code_size),
      dim_(common_param.dim_),
      pca_dim_(pca_dim),
      ginger_pca_(ginger_pca),
      requested_pca_dim_(pca_dim) {
    CHECK_ARGUMENT(graph_param != nullptr, "fused graph parameter must not be null");
    CHECK_ARGUMENT(graph_param->max_degree_ > 0, "fused graph maximum degree must be positive");
    CHECK_ARGUMENT(graph_param->max_degree_ <= std::numeric_limits<uint32_t>::max(),
                   "fused graph maximum degree exceeds uint32 range");
    CHECK_ARGUMENT(graph_param->init_max_capacity_ <= std::numeric_limits<InnerIdType>::max(),
                   "fused graph initial capacity exceeds id range");
    allocator_ = common_param.allocator_.get();
    lane_packed_ = split_three_five and dim_ > 0 and CanUseRaBitQLane(dim_) and
                   one_bit_code_size_ >= static_cast<uint64_t>(dim_) / 8 * 3;
    maximum_degree_ = static_cast<uint32_t>(graph_param->max_degree_);
    max_capacity_ = static_cast<InnerIdType>(graph_param->init_max_capacity_);
    CHECK_ARGUMENT(not graph_param->support_remove_, "fused RaBitQ graph does not support removal");
    CHECK_ARGUMENT(not graph_param->use_reverse_edges_,
                   "fused RaBitQ graph does not support reverse edges");

    if (csr_buffer_size_ != 0) {
        // No per-node degree or max_degree slab in CSR mode. Keep labels, quantizer
        // metadata and codes addressed by their original physical vector IDs.
        csr_ = std::make_unique<FusedCsrGraph>(allocator_, maximum_degree_);
    } else {
        neighbors_offset_ = K_HEADER_SIZE;
        cluster_id_offset_ =
            neighbors_offset_ + static_cast<uint64_t>(maximum_degree_) * sizeof(InnerIdType);
    }
    label_offset_ = AlignUp(cluster_id_offset_ + sizeof(uint32_t), alignof(LabelType));
    one_bit_offset_ = label_offset_ + sizeof(LabelType);
    supplement_offset_ = one_bit_offset_ + one_bit_code_size_;
    record_size_ =
        AlignUp(supplement_offset_ + (HasExternalSupplement() ? 0 : supplement_code_size_),
                K_CACHE_LINE_SIZE);
    if (pca_dim_ != 0 or ginger_pca_) {
        const bool valid_pca_config = HasExternalSupplement() and dim_ > 0 and
                                      dim_ <= std::numeric_limits<int32_t>::max() and
                                      pca_dim_ < static_cast<uint64_t>(dim_) and
                                      common_param.data_type_ == DataTypes::DATA_TYPE_FLOAT and
                                      common_param.metric_ == MetricType::METRIC_TYPE_L2SQR;
        CHECK_ARGUMENT(valid_pca_config, "invalid fused PCA navigation configuration");
        pca_offset_ = record_size_;
        if (ginger_pca_) {
            pca_code_size_ = pca_dim_ == 0 ? 0 : GingerPcaCodec::CodeSize(pca_dim_);
        } else {
            pca_ = std::make_shared<PCATransformer>(allocator_, dim_, pca_dim_);
            pca_code_size_ = 2 * sizeof(float) + pca_dim_;
        }
        record_size_ += AlignUp(pca_code_size_, K_CACHE_LINE_SIZE);
    }
    CHECK_ARGUMENT(
        max_capacity_ <=
            (std::numeric_limits<uint64_t>::max() - (K_CACHE_LINE_SIZE - 1)) / record_size_,
        "fused graph initial capacity and record stride overflow");

    if (graph_param->support_duplicate_) {
        InitDuplicateTracker();
    }
    const auto primary_size = PrimaryRecordSize();
    storage_ = std::make_unique<AlignedBlockLayout>(primary_size, allocator_);
    if (record_size_ > primary_size) {
        navigation_ = std::make_unique<AlignedBlockLayout>(record_size_ - primary_size, allocator_);
    }
    Reallocate(max_capacity_);
}

void
HGraphRaBitQFusedDataCell::Reallocate(InnerIdType new_capacity) {
    storage_->Reserve(new_capacity);
    if (navigation_) {
        navigation_->Reserve(new_capacity);
    }
    // Supplement length is persisted. Grow it only after both reserves succeed.
    if (external_supplement_ != nullptr) {
        external_supplement_->ResizeSupplement(new_capacity);
    }
    max_capacity_ = new_capacity;
    if (duplicate_tracker_ != nullptr) {
        duplicate_tracker_->Resize(new_capacity);
    }
}

uint8_t*
HGraphRaBitQFusedDataCell::MutableNodeRecord(InnerIdType id) {
    return storage_->GetMutableRecord(id);
}

const InnerIdType*
HGraphRaBitQFusedDataCell::GetNeighborData(const uint8_t* record) const {
    CHECK_ARGUMENT(not csr_, "compressed neighbors require caller-owned scratch");
    return reinterpret_cast<const InnerIdType*>(record + neighbors_offset_);
}

const uint8_t*
HGraphRaBitQFusedDataCell::GetOneBitCode(const uint8_t* record) const {
    return record + one_bit_offset_;
}

LabelType
HGraphRaBitQFusedDataCell::GetLabel(const uint8_t* record) const {
    LabelType label = 0;
    std::memcpy(&label, record + label_offset_, sizeof(label));
    return label;
}

uint32_t
HGraphRaBitQFusedDataCell::GetClusterId(const uint8_t* record) const {
    uint32_t cluster_id = 0;
    std::memcpy(&cluster_id, record + cluster_id_offset_, sizeof(cluster_id));
    return cluster_id;
}

void
HGraphRaBitQFusedDataCell::InsertNeighborsById(InnerIdType id,
                                               const Vector<InnerIdType>& neighbor_ids) {
    CHECK_ARGUMENT(id < std::numeric_limits<InnerIdType>::max(), "invalid fused row id");
    CHECK_ARGUMENT(neighbor_ids.size() <= maximum_degree_,
                   "fused node neighbor count exceeds maximum degree");
    if (id >= max_capacity_) {
        Resize(id + 1);
    }

    if (csr_) {
        csr_->Replace(id, neighbor_ids);
    } else {
        auto* record = MutableNodeRecord(id);
        const auto count = static_cast<uint32_t>(neighbor_ids.size());
        // The caller must hold the exclusive neighbour lock, or own an unreachable new node.
        // Publish the payload before the count. Both are non-atomic: the release fence does not
        // replace the shared/exclusive neighbour locks required by concurrent readers/writers.
        auto* output = reinterpret_cast<InnerIdType*>(record + neighbors_offset_);
        for (uint64_t i = 0; i < neighbor_ids.size(); ++i) {
            output[i] = neighbor_ids[i];
        }
        std::atomic_thread_fence(std::memory_order_release);
        std::memcpy(record + K_COUNT_OFFSET, &count, sizeof(count));
    }
    auto current = total_count_.load(std::memory_order_relaxed);
    while (current < id + 1 and
           not total_count_.compare_exchange_strong(
               current, id + 1, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

void
HGraphRaBitQFusedDataCell::FlushCsr() {
    if (csr_) {
        csr_->Flush(TotalCount());
    }
}

Vector<InnerIdType>
HGraphRaBitQFusedDataCell::ComputeCsrOrder() const {
    const bool can_reorder = csr_ and ginger_pca_ and HasMemorySupplement() and
                             external_supplement_->MutableMemorySupplement(
                                 static_cast<InnerIdType>(csr_->RowCount())) != nullptr;
    CHECK_ARGUMENT(can_reorder, "CSR reordering requires a MemoryIO supplement and Ginger PCA");
#ifdef VSAG_USE_GINGER_RGP
    // Keep Ginger and its C++ dependencies outside the VSAG ABI. The adapter
    // consumes a read-only view of this graph and returns old ID -> new ID.
    const auto rows = csr_->RowCount();
    const bool valid_graph = rows <= INT32_MAX and csr_->BufferedRowCount() == 0;
    CHECK_ARGUMENT(valid_graph, "Ginger requires flushed rows with signed 32-bit IDs");
    Vector<InnerIdType> order(rows, allocator_);
    const auto read =
        [](void* ctx, uint32_t id, uint32_t* dst, uint32_t capacity) noexcept -> int64_t {
        try {
            auto& graph = *static_cast<const FusedCsrGraph*>(ctx);
            const auto degree = graph.Degree(id);
            if (dst == nullptr) {
                return degree;
            }
            if (degree <= capacity) {
                return graph.Read(id, dst);
            }
        } catch (...) {
            // Exceptions cannot cross the adapter's C boundary.
        }
        return -1;
    };
    auto status = vsag_ginger_rgp(
        csr_.get(), read, static_cast<uint32_t>(rows), maximum_degree_, order.data());
    CHECK_ARGUMENT(status == 0, fmt::format("Ginger recursive partitioning failed ({})", status));
    return order;
#else
    return ComputeGingerOrder(*csr_, maximum_degree_, allocator_);
#endif
}

void
HGraphRaBitQFusedDataCell::ReorderCsr(const Vector<InnerIdType>& order,
                                      const Vector<InnerIdType>& inverse) {
    std::unique_lock lock(storage_mutex_);
    const auto n = order.size();
    const bool valid_layout = csr_ and ginger_pca_ and HasMemorySupplement() and n <= Capacity();
    CHECK_ARGUMENT(valid_layout, "invalid fused CSR permutation layout");
    auto* supplement = external_supplement_->MutableMemorySupplement(static_cast<InnerIdType>(n));
    CHECK_ARGUMENT(supplement, "CSR reordering requires a writable MemoryIO supplement");
    const auto primary_size = PrimaryRecordSize();
    const auto nav_size = record_size_ - primary_size;
    Vector<uint8_t> tmp(record_size_ + supplement_code_size_, allocator_);
    Vector<uint8_t> moved(n, 0, allocator_);
    auto primary = [&](InnerIdType id) { return storage_->GetMutableRecord(id); };
    auto nav = [&](InnerIdType id) { return navigation_->GetMutableRecord(id); };
    auto tail = [&](InnerIdType id) { return supplement + uint64_t{id} * supplement_code_size_; };

    // Commit point: Reorder validates the bijection and publishes the new CSR.
    // Keep all checks and allocations above this call. The in-place cycles below
    // must not throw, or the graph and its codes would refer to different IDs.
    csr_->Reorder(order, inverse);
    for (InnerIdType start = 0; start < n; ++start) {
        if (moved[start] != 0 or inverse[start] == start) {
            continue;
        }
        std::memcpy(tmp.data(), primary(start), primary_size);
        if (nav_size != 0) {
            std::memcpy(tmp.data() + primary_size, nav(start), nav_size);
        }
        std::memcpy(tmp.data() + record_size_, tail(start), supplement_code_size_);
        auto dst = start;
        while (inverse[dst] != start) {
            const auto src = inverse[dst];
            std::memcpy(primary(dst), primary(src), primary_size);
            if (nav_size != 0) {
                std::memcpy(nav(dst), nav(src), nav_size);
            }
            std::memcpy(tail(dst), tail(src), supplement_code_size_);
            moved[dst] = 1;
            dst = src;
        }
        std::memcpy(primary(dst), tmp.data(), primary_size);
        if (nav_size != 0) {
            std::memcpy(nav(dst), tmp.data() + primary_size, nav_size);
        }
        std::memcpy(tail(dst), tmp.data() + record_size_, supplement_code_size_);
        moved[dst] = 1;
    }
}

void
HGraphRaBitQFusedDataCell::MaybeFlushCsr() {
    if (not csr_ or csr_->BufferedRowCount() < csr_buffer_size_) {
        return;
    }
    // The logical mutation has already succeeded. As with MCI, an allocation failure
    // in optional maintenance leaves the readable delta in place for the next batch.
    try {
        FlushCsr();
    } catch (const std::bad_alloc&) {
        logger::warn("Fused CSR compaction deferred: allocation failed");
    } catch (const VsagException& e) {
        if (e.error_.type != ErrorType::NO_ENOUGH_MEMORY) {
            throw;
        }
        logger::warn("Fused CSR compaction deferred: allocation failed");
    }
}

void
HGraphRaBitQFusedDataCell::TrainPca(const float* data, uint64_t count) {
    if (ginger_pca_) {
        CHECK_ARGUMENT(TotalCount() == 0, "cannot change a populated Ginger PCA projection");
        auto model = std::make_shared<GingerPcaProjection>(allocator_, dim_);
        model->Train(data, count, requested_pca_dim_);
        const auto dim = model->Dim();
        const auto size = dim == 0 ? 0 : GingerPcaCodec::CodeSize(dim);
        const auto stride = pca_offset_ + AlignUp(size, K_CACHE_LINE_SIZE);
        // Automatic selection can change the navigation width or skip projection.
        if (stride != record_size_) {
            std::unique_ptr<AlignedBlockLayout> rows;
            if (stride > pca_offset_) {
                rows = std::make_unique<AlignedBlockLayout>(stride - pca_offset_, allocator_);
                rows->Reserve(max_capacity_);
            }
            navigation_ = std::move(rows);
            record_size_ = stride;
        }
        pca_dim_ = dim;
        pca_code_size_ = size;
        ginger_projection_ = std::move(model);
    } else if (pca_) {
        pca_->Train(data, count);
    }
}

const GingerPcaCodec*
HGraphRaBitQFusedDataCell::PcaCodec() const {
    return ginger_projection_ ? ginger_projection_->Codec() : nullptr;
}

uint64_t
HGraphRaBitQFusedDataCell::PcaModelBytes() const {
    if (ginger_projection_) {
        return ginger_projection_->GetMemoryUsage();
    }
    return pca_ ? sizeof(float) * dim_ * (pca_dim_ + 1) : 0;
}

uint64_t
HGraphRaBitQFusedDataCell::EstimatedRecordSize() const {
    if (ginger_pca_ and not ginger_projection_ and requested_pca_dim_ == 0 and dim_ >= 512) {
        // Before training, reserve for the largest admissible automatic projection.
        return pca_offset_ +
               AlignUp(GingerPcaCodec::CodeSize(max_automatic_pca_dim(dim_)), K_CACHE_LINE_SIZE);
    }
    return record_size_;
}

uint64_t
HGraphRaBitQFusedDataCell::EstimatedPcaModelBytes() const {
    if (ginger_pca_ and not ginger_projection_) {
        const auto axes =
            requested_pca_dim_ != 0 ? requested_pca_dim_ : max_automatic_pca_dim(dim_);
        return sizeof(GingerPcaProjection) + axes * GingerPcaCodec::CodeSize(dim_) +
               GingerPcaProjection::TileBytes(dim_, axes) +
               (axes == 0 ? 0
                          : GingerPcaCodec::EstimateMemoryUsage(dim_) +
                                GingerPcaCodec::EstimateMemoryUsage(axes));
    }
    return PcaModelBytes();
}

void
HGraphRaBitQFusedDataCell::Project(const float* input, float* output) const {
    if (ginger_pca_) {
        CHECK_ARGUMENT(PcaCodec() != nullptr, "Ginger PCA projection unavailable");
        ginger_projection_->Project(input, output);
    } else {
        pca_->Transform(input, output);
    }
}

void
HGraphRaBitQFusedDataCell::SetNodeCodes(InnerIdType id,
                                        LabelType label,
                                        uint32_t cluster_id,
                                        const uint8_t* one_bit_code,
                                        const uint8_t* supplement_code,
                                        bool replacing,
                                        const void* original,
                                        PcaWorkspace* workspace) {
    std::optional<PcaWorkspace> local;
    if (pca_dim_ != 0) {
        CHECK_ARGUMENT(original != nullptr, "fused PCA requires the original vector");
        if (workspace == nullptr) {
            workspace = &local.emplace(*this, allocator_);
        }
        const bool valid_workspace = workspace->projected.size() == pca_dim_ and
                                     workspace->navigation.size() == pca_code_size_;
        CHECK_ARGUMENT(valid_workspace, "fused PCA workspace dimension mismatch");
        Project(static_cast<const float*>(original), workspace->projected.data());
        if (ginger_pca_) {
            PcaCodec()->Encode(workspace->projected.data(), workspace->navigation.data());
        } else {
            workspace->sq8.EncodeOneImpl(workspace->projected.data(), workspace->navigation.data());
        }
    }
    const bool guard_update = replacing and HasExternalSupplement() and not HasMemorySupplement();
    if (guard_update and failed_updates_.find(id) == failed_updates_.end()) {
        auto backup = std::make_shared<ByteBuffer>(supplement_code_size_, allocator_);
        ReadSupplements(&id, 1, backup->data);
        failed_updates_.emplace(id, std::move(backup));
    }
    SetFusedCodes(id, cluster_id, one_bit_code, supplement_code);
    if (pca_dim_ != 0) {
        const auto& navigation = workspace->navigation;
        auto* dst =
            navigation_ ? navigation_->GetMutableRecord(id) : MutableNodeRecord(id) + pca_offset_;
        std::memcpy(dst, navigation.data(), navigation.size());
    }
    std::memcpy(MutableNodeRecord(id) + label_offset_, &label, sizeof(label));
    if (guard_update) {
        failed_updates_.erase(id);
    }
}

void
HGraphRaBitQFusedDataCell::ReadSupplements(const InnerIdType* ids,
                                           uint64_t count,
                                           uint8_t* codes,
                                           const QueryContext* ctx) const {
    if (count == 0) {
        return;
    }
    // Rows restored from failed_updates_ are served from memory. Measure only backend reads.
    auto* stats = ctx == nullptr ? nullptr : ctx->stats;
    const bool track_io = stats != nullptr and not HasMemorySupplement();
    const auto read = [&](uint64_t begin, uint64_t size) {
        auto* dest = codes + begin * supplement_code_size_;
        if (not track_io) {
            external_supplement_->ReadSupplements(ids + begin, size, dest);
            return;
        }
        const auto start = std::chrono::steady_clock::now();
        external_supplement_->ReadSupplements(ids + begin, size, dest);
        const auto elapsed = std::chrono::steady_clock::now() - start;
        stats->AddFusedSupplementRead(
            size, std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    };
    if (failed_updates_.empty()) {
        read(0, count);
        return;
    }
    uint64_t begin = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const auto found = failed_updates_.find(ids[i]);
        if (found == failed_updates_.end()) {
            continue;
        }
        if (i > begin) {
            read(begin, i - begin);
        }
        std::memcpy(codes + i * supplement_code_size_, found->second->data, supplement_code_size_);
        begin = i + 1;
    }
    if (count > begin) {
        read(begin, count - begin);
    }
}

RaBitQFusedCodeView
HGraphRaBitQFusedDataCell::GetFullCodeView(InnerIdType id) const {
    RaBitQFusedCodeView view;
    CHECK_ARGUMENT(GetFusedCodeView(id, view), "invalid fused record id");
    return view;
}

void
HGraphRaBitQFusedDataCell::SetLabel(InnerIdType id, LabelType label) {
    CHECK_ARGUMENT(id < max_capacity_, "fused graph label id does not exist");
    std::memcpy(MutableNodeRecord(id) + label_offset_, &label, sizeof(label));
}

bool
HGraphRaBitQFusedDataCell::GetFusedCodeView(InnerIdType id,
                                            RaBitQFusedCodeView& view,
                                            const QueryContext* ctx) const {
    if (!GetFusedFilterView(id, view)) {
        return false;
    }
    if (external_supplement_ != nullptr) {
        view.owned_supplement = std::make_shared<ByteBuffer>(supplement_code_size_, allocator_);
        ReadSupplements(&id, 1, view.owned_supplement->data, ctx);
        view.supplement_code = view.owned_supplement->data;
    }
    return true;
}

bool
HGraphRaBitQFusedDataCell::GetFusedCodeViews(const InnerIdType* ids,
                                             uint64_t count,
                                             RaBitQFusedCodeView* views,
                                             bool prefetch) const {
    if (HasExternalSupplement() and not lane_packed_) {
        return RabitQFusedInterface::GetFusedCodeViews(ids, count, views, prefetch);
    }
    constexpr uint64_t batch_size = 64;
    const uint8_t* records[batch_size];
    for (uint64_t begin = 0; begin < count;) {
        const auto size = std::min(batch_size, count - begin);
        // Resolve each slab address once and overlap independent cluster-header loads.
        for (uint64_t i = 0; i < size; ++i) {
            if (ids[begin + i] >= max_capacity_) {
                return false;
            }
            records[i] = GetNodeRecord(ids[begin + i]);
            if (prefetch) {
                __builtin_prefetch(records[i] + cluster_id_offset_, 0, 3);
            }
        }
        // Each returned view may outlive its siblings. Share the allocation, not the slot.
        std::shared_ptr<ByteBuffer> filters;
        std::shared_ptr<ByteBuffer> supplements;
        if (lane_packed_) {
            CHECK_ARGUMENT(one_bit_code_size_ <= std::numeric_limits<uint64_t>::max() / size,
                           "fused filter batch size overflow");
            filters = std::make_shared<ByteBuffer>(size * one_bit_code_size_, allocator_);
        }
        if (HasExternalSupplement()) {
            CHECK_ARGUMENT(supplement_code_size_ <= std::numeric_limits<uint64_t>::max() / size,
                           "fused supplement batch size overflow");
            supplements = std::make_shared<ByteBuffer>(size * supplement_code_size_, allocator_);
            ReadSupplements(ids + begin, size, supplements->data);
        }
        for (uint64_t i = 0; i < size; ++i) {
            auto& view = views[begin + i];
            view = {};
            view.one_bit_code = records[i] + one_bit_offset_;
            if (filters) {
                view.owned_filter = filters;
                auto* out = filters->data + i * one_bit_code_size_;
                RestoreFilter(view.one_bit_code, out);
                view.one_bit_code = out;
            }
            view.owned_supplement = supplements;
            view.supplement_code = supplements ? supplements->data + i * supplement_code_size_
                                               : records[i] + supplement_offset_;
            std::memcpy(&view.cluster_id, records[i] + cluster_id_offset_, sizeof(view.cluster_id));
        }
        begin += size;
    }
    return true;
}

bool
HGraphRaBitQFusedDataCell::GetFusedFilterView(InnerIdType id, RaBitQFusedCodeView& view) const {
    if (!GetScoringFilterView(id, view)) {
        return false;
    }
    if (lane_packed_) {
        view.owned_filter = std::make_shared<ByteBuffer>(one_bit_code_size_, allocator_);
        RestoreFilter(view.one_bit_code, view.owned_filter->data);
        view.one_bit_code = view.owned_filter->data;
    }
    return true;
}

bool
HGraphRaBitQFusedDataCell::GetScoringFilterView(InnerIdType id, RaBitQFusedCodeView& view) const {
    // Logical aliases own codes even when they have no adjacency row.
    view = {};
    if (id >= max_capacity_) {
        return false;
    }
    const auto code = GetCodeView(id);
    view.one_bit_code = code.one_bit_code;
    view.supplement_code = code.supplement_code;
    view.cluster_id = code.cluster_id;
    return true;
}

void
HGraphRaBitQFusedDataCell::RestoreFilter(const uint8_t* packed, uint8_t* out) const {
    const auto bytes = dim_ / 8 * 3;
    UnpackRaBitQLane(packed, out, dim_);
    std::memcpy(out + bytes, packed + bytes, one_bit_code_size_ - bytes);
}

void
HGraphRaBitQFusedDataCell::SetFusedCodes(InnerIdType id,
                                         uint32_t cluster_id,
                                         const uint8_t* one_bit_code,
                                         const uint8_t* supplement_code) {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        one_bit_code != nullptr and supplement_code != nullptr,
        "fused RaBitQ codes must not be null");
    if (id >= max_capacity_) {
        Resize(id + 1);
    }
    auto* record = MutableNodeRecord(id);
    if (external_supplement_ != nullptr) {
        external_supplement_->WriteSupplement(id, supplement_code);
    } else {
        if (record + supplement_offset_ != supplement_code) {
            std::memcpy(record + supplement_offset_, supplement_code, supplement_code_size_);
        }
    }
    std::memcpy(record + cluster_id_offset_, &cluster_id, sizeof(cluster_id));
    auto* dst = record + one_bit_offset_;
    if (lane_packed_) {
        PackRaBitQLane(one_bit_code, dst, dim_);
        const auto bytes = dim_ / 8 * 3;
        std::memcpy(dst + bytes, one_bit_code + bytes, one_bit_code_size_ - bytes);
    } else {
        std::memcpy(dst, one_bit_code, one_bit_code_size_);
    }
}

void
HGraphRaBitQFusedDataCell::PrefetchFusedCodes(InnerIdType id, bool include_supplement) const {
    const auto* record = GetNodeRecord(id);
    const auto prefetch_l1 = [](const uint8_t* begin, uint64_t size) {
        const auto begin_address = reinterpret_cast<uintptr_t>(begin);
        const auto begin_offset = begin_address % K_CACHE_LINE_SIZE;
        const auto* first = begin - begin_offset;
        const auto span = begin_offset + size;
        for (uint64_t offset = 0; offset < span; offset += K_CACHE_LINE_SIZE) {
            __builtin_prefetch(first + offset, 0, 3);
        }
    };
    prefetch_l1(record + one_bit_offset_, one_bit_code_size_);
    if (include_supplement and not HasExternalSupplement()) {
        prefetch_l1(record + supplement_offset_, supplement_code_size_);
    }
}

uint32_t
HGraphRaBitQFusedDataCell::GetNeighborSize(InnerIdType id) const {
    if (csr_) {
        return csr_->Degree(id);
    }
    uint32_t count = 0;
    std::memcpy(&count, GetNodeRecord(id) + K_COUNT_OFFSET, sizeof(count));
    return count;
}

void
HGraphRaBitQFusedDataCell::GetNeighbors(InnerIdType id, Vector<InnerIdType>& neighbor_ids) const {
    if (csr_) {
        neighbor_ids.resize(maximum_degree_);
        const auto count = csr_->Read(id, neighbor_ids.data());
        // Rows are sorted. A graph under construction can refer to not-yet-published IDs.
        const auto total = total_count_.load(std::memory_order_acquire);
        const auto end =
            std::lower_bound(neighbor_ids.begin(), neighbor_ids.begin() + count, total);
        neighbor_ids.resize(end - neighbor_ids.begin());
        return;
    }
    const auto* record = GetNodeRecord(id);
    const auto count = GetNeighborSize(id);
    if (count > maximum_degree_) {
        neighbor_ids.clear();
        return;
    }
    // The matching release fence lives in InsertNeighborsById. The count read above is a plain
    // read of a plain write, so the fence pair is what orders it against the payload for a
    // lock-free reader; today readers hold the shared neighbour lock and this is defence in
    // depth.
    std::atomic_thread_fence(std::memory_order_acquire);
    const auto* input = GetNeighborData(record);
    neighbor_ids.clear();
    neighbor_ids.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        if (input[i] < total_count_.load(std::memory_order_relaxed)) {
            neighbor_ids.push_back(input[i]);
        }
    }
}

bool
HGraphRaBitQFusedDataCell::CheckIdExists(InnerIdType id) const {
    return id < total_count_.load(std::memory_order_relaxed) and id < max_capacity_;
}

void
HGraphRaBitQFusedDataCell::Resize(InnerIdType new_size) {
    std::unique_lock lock(storage_mutex_);
    if (new_size <= max_capacity_) {
        return;
    }
    Reallocate(new_size);
}

void
HGraphRaBitQFusedDataCell::Prefetch(InnerIdType id, uint32_t neighbor_i) {
    if (csr_) {
        csr_->Prefetch(id);
        return;
    }
    const auto* record = GetNodeRecord(id);
    __builtin_prefetch(
        record + neighbors_offset_ + static_cast<uint64_t>(neighbor_i) * sizeof(InnerIdType), 0, 3);
    __builtin_prefetch(record + one_bit_offset_, 0, 3);
}

void
HGraphRaBitQFusedDataCell::Serialize(StreamWriter& writer) {
    GraphInterface::Serialize(writer);
    const auto version =
        HasExternalSupplement() ? K_EXTERNAL_SUPPLEMENT_VERSION : K_SERIALIZATION_VERSION;
    if (csr_) {
        StreamWriter::WriteObj(writer, K_GINGER_CSR_VERSION);
    }
    const auto payload_version =
        ginger_pca_ ? K_GINGER_PCA_VERSION : (pca_ ? K_EXTERNAL_PCA_VERSION : version);
    StreamWriter::WriteObj(writer, payload_version);
    if (ginger_pca_) {
        const bool has_model_or_empty = ginger_projection_ != nullptr or TotalCount() == 0;
        CHECK_ARGUMENT(has_model_or_empty, "untrained Ginger PCA model");
        StreamWriter::WriteObj(writer, ginger_projection_ ? pca_dim_ : K_UNTRAINED_PCA);
        if (ginger_projection_ and pca_dim_ != 0) {
            const auto& axes = ginger_projection_->Axes();
            writer.Write(reinterpret_cast<const char*>(axes.data()), axes.size());
        }
    } else if (pca_) {
        StreamWriter::WriteObj(writer, pca_dim_);
        pca_->Serialize(writer);
    }
    StreamWriter::WriteObj(writer, record_size_);
    StreamWriter::WriteObj(writer, neighbors_offset_);
    StreamWriter::WriteObj(writer, cluster_id_offset_);
    StreamWriter::WriteObj(writer, label_offset_);
    StreamWriter::WriteObj(writer, one_bit_offset_);
    StreamWriter::WriteObj(writer, supplement_offset_);
    StreamWriter::WriteObj(writer, one_bit_code_size_);
    StreamWriter::WriteObj(writer, supplement_code_size_);
    StreamWriter::WriteString(writer, codec_model_);
    const uint64_t bytes = static_cast<uint64_t>(max_capacity_) * record_size_;
    StreamWriter::WriteObj(writer, bytes);
    // Size accounting only needs the unchanged record lengths, not canonical bytes.
    if (writer.IsForSizing() or (not lane_packed_ and not navigation_)) {
        storage_->WriteRecords(writer, max_capacity_);
        if (navigation_) {
            navigation_->WriteRecords(writer, max_capacity_);
        }
    } else {
        // Keep snapshots canonical without mutating records visible to readers.
        const auto batch = std::max<uint64_t>(1, 65536 / record_size_);
        ByteBuffer scratch(batch * record_size_, allocator_);
        for (uint64_t first = 0; first < max_capacity_; first += batch) {
            const auto count = std::min<uint64_t>(batch, max_capacity_ - first);
            for (uint64_t i = 0; i < count; ++i) {
                const auto* src = GetNodeRecord(first + i);
                auto* dst = scratch.data + i * record_size_;
                const auto primary_size = PrimaryRecordSize();
                std::memcpy(dst, src, primary_size);
                if (navigation_) {
                    std::memcpy(dst + primary_size,
                                navigation_->GetRecord(first + i),
                                record_size_ - primary_size);
                }
                if (lane_packed_) {
                    UnpackRaBitQLane(src + one_bit_offset_, dst + one_bit_offset_, dim_);
                }
            }
            writer.Write(reinterpret_cast<const char*>(scratch.data), count * record_size_);
        }
    }
    if (csr_) {
        csr_->Serialize(writer, TotalCount());
    }
    if (not failed_updates_.empty()) {
        // Write a canonical snapshot even when a previously published file row needs repair.
        const auto size = static_cast<uint64_t>(max_capacity_) * supplement_code_size_;
        StreamWriter::WriteObj(writer, size);
        const uint64_t batch = std::max<uint64_t>(1, 65536 / supplement_code_size_);
        Vector<InnerIdType> ids(batch, allocator_);
        ByteBuffer buffer(batch * supplement_code_size_, allocator_);
        for (uint64_t first = 0; first < max_capacity_; first += batch) {
            const auto count = std::min<uint64_t>(batch, max_capacity_ - first);
            std::iota(ids.data(), ids.data() + count, static_cast<InnerIdType>(first));
            ReadSupplements(ids.data(), count, buffer.data);
            writer.Write(reinterpret_cast<const char*>(buffer.data), count * supplement_code_size_);
        }
    } else if (external_supplement_ != nullptr) {
        external_supplement_->SerializeSupplement(writer);
    }
}

void
HGraphRaBitQFusedDataCell::Deserialize(StreamReader& reader) {
    const auto expected_maximum_degree = maximum_degree_;
    FusedWireLayout expected_layout{record_size_,
                                    neighbors_offset_,
                                    cluster_id_offset_,
                                    label_offset_,
                                    one_bit_offset_,
                                    supplement_offset_,
                                    one_bit_code_size_,
                                    supplement_code_size_};

    GraphInterface::Deserialize(reader);
    uint32_t version = 0;
    StreamReader::ReadObj(reader, version);
    if (csr_) {
        CHECK_ARGUMENT(version == K_GINGER_CSR_VERSION, "expected a compressed fused CSR graph");
        StreamReader::ReadObj(reader, version);
    }
    const auto expected_version =
        HasExternalSupplement() ? K_EXTERNAL_SUPPLEMENT_VERSION : K_SERIALIZATION_VERSION;
    const auto payload_version =
        ginger_pca_ ? K_GINGER_PCA_VERSION : (pca_ ? K_EXTERNAL_PCA_VERSION : expected_version);
    CHECK_ARGUMENT(version == payload_version, "unsupported fused graph serialization version");
    std::shared_ptr<GingerPcaProjection> model;
    if (ginger_pca_) {
        uint64_t dim = 0;
        StreamReader::ReadObj(reader, dim);
        if (dim == K_UNTRAINED_PCA) {
            CHECK_ARGUMENT(TotalCount() == 0, "missing Ginger PCA model on populated graph");
            dim = requested_pca_dim_;
        } else {
            const auto input = static_cast<uint64_t>(dim_);
            const bool valid_auto = dim == 0 or (input >= 512 and dim < input and
                                                 2 * dim < input and (dim + 16) % 128 == 0);
            CHECK_ARGUMENT(requested_pca_dim_ == 0 ? valid_auto : dim == requested_pca_dim_,
                           "Ginger PCA dimension mismatch");
            model = std::make_shared<GingerPcaProjection>(allocator_, dim_);
            model->Load(reader, dim);
        }
        expected_layout.record_size =
            pca_offset_ +
            (dim == 0 ? 0 : AlignUp(GingerPcaCodec::CodeSize(dim), K_CACHE_LINE_SIZE));
    } else if (pca_) {
        uint64_t pca_dim = 0;
        StreamReader::ReadObj(reader, pca_dim);
        CHECK_ARGUMENT(pca_dim == pca_dim_, "fused PCA dimension mismatch");
        CHECK_ARGUMENT(remaining_bytes(reader) >= PcaModelBytes() + 2 * sizeof(uint64_t),
                       "truncated fused PCA model");
        pca_->Deserialize(reader);
    }

    FusedWireLayout layout;
    StreamReader::ReadObj(reader, layout.record_size);
    StreamReader::ReadObj(reader, layout.neighbors_offset);
    StreamReader::ReadObj(reader, layout.cluster_id_offset);
    StreamReader::ReadObj(reader, layout.label_offset);
    StreamReader::ReadObj(reader, layout.one_bit_offset);
    StreamReader::ReadObj(reader, layout.supplement_offset);
    StreamReader::ReadObj(reader, layout.one_bit_code_size);
    StreamReader::ReadObj(reader, layout.supplement_code_size);
    CHECK_ARGUMENT(total_count_.load(std::memory_order_relaxed) <= max_capacity_,
                   "invalid fused graph count and capacity");
    CHECK_ARGUMENT(maximum_degree_ == expected_maximum_degree,
                   "fused graph maximum degree does not match construction parameters");

    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.record_size > 0 and layout.record_size % K_CACHE_LINE_SIZE == 0,
        "invalid fused graph record stride");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.neighbors_offset == (csr_ ? 0 : K_HEADER_SIZE) and
            layout.neighbors_offset % alignof(InnerIdType) == 0,
        "invalid fused graph neighbor offset");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        csr_ ? layout.cluster_id_offset == 0
             : layout.cluster_id_offset >= layout.neighbors_offset and
                   static_cast<uint64_t>(maximum_degree_) <=
                       (layout.cluster_id_offset - layout.neighbors_offset) / sizeof(InnerIdType),
        "invalid fused graph cluster offset");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.cluster_id_offset % alignof(uint32_t) == 0 and
            layout.label_offset >= layout.cluster_id_offset and
            sizeof(uint32_t) <= layout.label_offset - layout.cluster_id_offset,
        "invalid fused graph label offset");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.label_offset % alignof(LabelType) == 0 and
            layout.one_bit_offset >= layout.label_offset and
            sizeof(LabelType) <= layout.one_bit_offset - layout.label_offset,
        "invalid fused graph one-bit offset");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.supplement_offset >= layout.one_bit_offset and
            layout.one_bit_code_size <= layout.supplement_offset - layout.one_bit_offset,
        "invalid fused graph supplement offset");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.record_size >= layout.supplement_offset and
            (HasExternalSupplement() or
             layout.supplement_code_size <= layout.record_size - layout.supplement_offset),
        "invalid fused graph code bounds");

    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        max_capacity_ <=
            (std::numeric_limits<uint64_t>::max() - (K_CACHE_LINE_SIZE - 1)) / layout.record_size,
        "fused graph capacity and record stride overflow");

    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.record_size == expected_layout.record_size and
            layout.neighbors_offset == expected_layout.neighbors_offset and
            layout.cluster_id_offset == expected_layout.cluster_id_offset and
            layout.label_offset == expected_layout.label_offset and
            layout.one_bit_offset == expected_layout.one_bit_offset and
            layout.supplement_offset == expected_layout.supplement_offset,
        "fused graph record layout does not match construction parameters");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.one_bit_code_size == expected_layout.one_bit_code_size and
            layout.supplement_code_size == expected_layout.supplement_code_size,
        "fused graph code sizes do not match construction parameters");
    uint64_t codec_model_size = 0;
    StreamReader::ReadObj(reader, codec_model_size);
    if (codec_model_size != 0) {
        CHECK_ARGUMENT(codec_model_size == fused_codec_model_size(dim_),
                       "invalid fused RaBitQ codec payload size");
    }
    auto available_bytes = remaining_bytes(reader);
    CHECK_ARGUMENT(available_bytes >= sizeof(uint64_t), "truncated fused RaBitQ codec payload");
    available_bytes -= sizeof(uint64_t);
    CHECK_ARGUMENT(codec_model_size <= available_bytes, "truncated fused RaBitQ codec payload");
    std::string codec_model(codec_model_size, '\0');
    reader.Read(codec_model.data(), codec_model_size);

    uint64_t bytes = 0;
    StreamReader::ReadObj(reader, bytes);
    const uint64_t expected_bytes = static_cast<uint64_t>(max_capacity_) * layout.record_size;
    CHECK_ARGUMENT(bytes == expected_bytes, "invalid fused graph payload size");
    CHECK_ARGUMENT(bytes <= remaining_bytes(reader), "truncated fused graph node payload");

    const auto primary_size = ginger_pca_ ? pca_offset_ : layout.record_size;
    auto replacement = std::make_unique<AlignedBlockLayout>(primary_size, allocator_);
    replacement->Reserve(max_capacity_);
    std::unique_ptr<AlignedBlockLayout> navigation;
    if (layout.record_size == primary_size) {
        replacement->ReadRecords(reader, max_capacity_);
    } else {
        const auto stride = layout.record_size - primary_size;
        navigation = std::make_unique<AlignedBlockLayout>(stride, allocator_);
        navigation->Reserve(max_capacity_);
        // Split interleaved snapshots in bounded chunks. Never retain a second copy.
        const auto batch = std::max<uint64_t>(1, 65536 / layout.record_size);
        ByteBuffer scratch(batch * layout.record_size, allocator_);
        for (uint64_t first = 0; first < max_capacity_; first += batch) {
            const auto count = std::min<uint64_t>(batch, max_capacity_ - first);
            reader.Read(reinterpret_cast<char*>(scratch.data), count * layout.record_size);
            for (uint64_t i = 0; i < count; ++i) {
                const auto* src = scratch.data + i * layout.record_size;
                std::memcpy(replacement->GetMutableRecord(first + i), src, primary_size);
                std::memcpy(navigation->GetMutableRecord(first + i), src + primary_size, stride);
            }
        }
    }
    if (lane_packed_) {
        ByteBuffer scratch(dim_ / 8 * 3, allocator_);
        for (InnerIdType i = 0; i < max_capacity_; ++i) {
            auto* filter = replacement->GetMutableRecord(i) + one_bit_offset_;
            PackRaBitQLane(filter, scratch.data, dim_);
            std::memcpy(filter, scratch.data, dim_ / 8 * 3);
        }
    }
    std::unique_ptr<FusedCsrGraph> replacement_csr;
    if (csr_) {
        replacement_csr = std::make_unique<FusedCsrGraph>(allocator_, maximum_degree_);
        replacement_csr->Deserialize(reader, TotalCount());
    }
    if (external_supplement_ != nullptr) {
        const bool valid_extent =
            supplement_code_size_ != 0 and
            max_capacity_ <= std::numeric_limits<uint64_t>::max() / supplement_code_size_;
        CHECK_ARGUMENT(valid_extent, "invalid external supplement extent");
        external_supplement_->DeserializeSupplement(
            reader, static_cast<uint64_t>(max_capacity_) * supplement_code_size_);
        failed_updates_.clear();
    }

    if (ginger_pca_) {
        pca_dim_ = model ? model->Dim() : requested_pca_dim_;
        pca_code_size_ = pca_dim_ == 0 ? 0 : GingerPcaCodec::CodeSize(pca_dim_);
        record_size_ = layout.record_size;
        ginger_projection_ = std::move(model);
    }
    codec_model_ = std::move(codec_model);
    storage_ = std::move(replacement);
    navigation_ = std::move(navigation);
    csr_ = std::move(replacement_csr);
    if (duplicate_tracker_ != nullptr) {
        duplicate_tracker_->Resize(max_capacity_);
    }
}

uint64_t
HGraphRaBitQFusedDataCell::GetMemoryUsage() const {
    return sizeof(*this) + storage_->GetMemoryUsage() +
           (navigation_ ? navigation_->GetMemoryUsage() : 0) + codec_model_.capacity() +
           PcaModelBytes() + failed_updates_.size() * (sizeof(ByteBuffer) + supplement_code_size_) +
           (csr_ ? csr_->GetMemoryUsage() : 0);
}

DuplicateTrackerPtr
HGraphRaBitQFusedDataCell::CreateDuplicateTracker() {
    return std::make_shared<DenseDuplicateTracker>(allocator_);
}

}  // namespace vsag
