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
#include <cstring>
#include <limits>
#include <mutex>
#include <numeric>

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
    bool split_three_five)
    : external_supplement_(std::move(external_supplement)),
      failed_updates_(common_param.allocator_.get()),
      one_bit_code_size_(one_bit_code_size),
      supplement_code_size_(supplement_code_size),
      dim_(common_param.dim_) {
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

    neighbors_offset_ = K_HEADER_SIZE;
    cluster_id_offset_ =
        neighbors_offset_ + static_cast<uint64_t>(maximum_degree_) * sizeof(InnerIdType);
    label_offset_ = AlignUp(cluster_id_offset_ + sizeof(uint32_t), alignof(LabelType));
    one_bit_offset_ = label_offset_ + sizeof(LabelType);
    supplement_offset_ = one_bit_offset_ + one_bit_code_size_;
    record_size_ =
        AlignUp(supplement_offset_ + (HasExternalSupplement() ? 0 : supplement_code_size_),
                K_CACHE_LINE_SIZE);
    CHECK_ARGUMENT(
        max_capacity_ <=
            (std::numeric_limits<uint64_t>::max() - (K_CACHE_LINE_SIZE - 1)) / record_size_,
        "fused graph initial capacity and record stride overflow");

    if (graph_param->support_duplicate_) {
        InitDuplicateTracker();
    }
    storage_ = std::make_unique<AlignedBlockLayout>(record_size_, allocator_);
    Reallocate(max_capacity_);
}

void
HGraphRaBitQFusedDataCell::Reallocate(InnerIdType new_capacity) {
    if (external_supplement_ != nullptr) {
        external_supplement_->ResizeSupplement(new_capacity);
    }
    storage_->Reserve(new_capacity);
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
    CHECK_ARGUMENT(neighbor_ids.size() <= maximum_degree_,
                   "fused node neighbor count exceeds maximum degree");
    if (id >= max_capacity_) {
        Resize(id + 1);
    }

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
    auto current = total_count_.load(std::memory_order_relaxed);
    while (current < id + 1 and
           not total_count_.compare_exchange_strong(
               current, id + 1, std::memory_order_release, std::memory_order_relaxed)) {
    }
}

void
HGraphRaBitQFusedDataCell::SetNodeCodes(InnerIdType id,
                                        LabelType label,
                                        uint32_t cluster_id,
                                        const uint8_t* one_bit_code,
                                        const uint8_t* supplement_code,
                                        bool replacing) {
    const bool guard_update = replacing and HasExternalSupplement() and not HasMemorySupplement();
    if (guard_update) {
        // The guarded (replacement) path commits the external supplement record
        // BEFORE the in-memory capacity ensure inside PublishCodes; the write
        // side of the supplement store range-checks nothing (see
        // WriteSupplement -> FixedLayout::Write -> ByteIO::WriteAt). Make the
        // precondition explicit so an out-of-range id fails loudly up front
        // instead of relying on caller discipline. Production callers update
        // existing ids (HGraph::UpdateVector -> sync_fused_node_codes), which
        // always sit below capacity.
        CHECK_ARGUMENT(id < Capacity(),
                       "guarded fused-node replacement target id is out of capacity");
    }
    if (guard_update and failed_updates_.find(id) == failed_updates_.end()) {
        auto backup = std::make_shared<ByteBuffer>(supplement_code_size_, allocator_);
        ReadSupplements(&id, 1, backup->data);
        failed_updates_.emplace(id, std::move(backup));
    }
    if (guard_update) {
        // Commit-before-publish: write the new supplement record and make it
        // durable BEFORE any in-memory field of the node changes. If the
        // commit boundary throws (deferred EIO/ENOSPC surfacing at the
        // fdatasync), the node still presents the fully OLD record - the
        // one-bit/cluster/label fields were not rewritten, and
        // ReadSupplements keeps serving the backup supplement - so no
        // search or serialization can observe bytes from two different
        // vectors. (Note the eager fsync-per-write implementation failed
        // before publishing too; this restores exactly that ordering.)
        external_supplement_->WriteSupplement(id, supplement_code);
        external_supplement_->FlushSupplement();
        // The durable record is now authoritative: publish only the
        // in-memory fields. Do NOT issue a second supplement write via
        // SetFusedCodes - a buffered rewrite after the commit would re-arm
        // the lazy flush and re-open the failure window after
        // failed_updates_ is gone.
        PublishCodes(id, cluster_id, one_bit_code);
    } else {
        SetFusedCodes(id, cluster_id, one_bit_code, supplement_code);
    }
    std::memcpy(MutableNodeRecord(id) + label_offset_, &label, sizeof(label));
    if (guard_update) {
        failed_updates_.erase(id);
    }
}

void
HGraphRaBitQFusedDataCell::ReadSupplements(const InnerIdType* ids,
                                           uint64_t count,
                                           uint8_t* codes) const {
    if (failed_updates_.empty()) {
        external_supplement_->ReadSupplements(ids, count, codes);
        return;
    }
    uint64_t begin = 0;
    for (uint64_t i = 0; i < count; ++i) {
        const auto found = failed_updates_.find(ids[i]);
        if (found == failed_updates_.end()) {
            continue;
        }
        if (i > begin) {
            external_supplement_->ReadSupplements(
                ids + begin, i - begin, codes + begin * supplement_code_size_);
        }
        std::memcpy(codes + i * supplement_code_size_, found->second->data, supplement_code_size_);
        begin = i + 1;
    }
    if (count > begin) {
        external_supplement_->ReadSupplements(
            ids + begin, count - begin, codes + begin * supplement_code_size_);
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
HGraphRaBitQFusedDataCell::GetFusedCodeView(InnerIdType id, RaBitQFusedCodeView& view) const {
    if (!GetFusedFilterView(id, view)) {
        return false;
    }
    if (external_supplement_ != nullptr) {
        view.owned_supplement = std::make_shared<ByteBuffer>(supplement_code_size_, allocator_);
        ReadSupplements(&id, 1, view.owned_supplement->data);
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
HGraphRaBitQFusedDataCell::PublishCodes(InnerIdType id,
                                        uint32_t cluster_id,
                                        const uint8_t* one_bit_code) {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        one_bit_code != nullptr,
        "fused RaBitQ codes must not be null");
    if (id >= max_capacity_) {
        Resize(id + 1);
    }
    auto* record = MutableNodeRecord(id);
    if (external_supplement_ == nullptr) {
        // Nothing was committed externally, so the in-memory record is the
        // only authority; the caller routes memory-backed updates through
        // SetFusedCodes instead. Defensive: fail loudly rather than
        // publishing a supplement-less record.
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "PublishCodes requires a committed external supplement");
    }
    std::memcpy(record + cluster_id_offset_, &cluster_id, sizeof(cluster_id));
    // EncodeFused always returns canonical bit planes. Apply exactly the
    // same storage transform as SetFusedCodes; otherwise UpdateVector on a
    // packed AVX-512 layout writes canonical bits while scoring and Restore
    // interpret them as packed lanes.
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
    uint32_t count = 0;
    std::memcpy(&count, GetNodeRecord(id) + K_COUNT_OFFSET, sizeof(count));
    return count;
}

void
HGraphRaBitQFusedDataCell::GetNeighbors(InnerIdType id, Vector<InnerIdType>& neighbor_ids) const {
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
    const auto* record = GetNodeRecord(id);
    __builtin_prefetch(
        record + neighbors_offset_ + static_cast<uint64_t>(neighbor_i) * sizeof(InnerIdType), 0, 3);
    __builtin_prefetch(record + one_bit_offset_, 0, 3);
}

void
HGraphRaBitQFusedDataCell::Serialize(StreamWriter& writer) {
    GraphInterface::Serialize(writer);
    StreamWriter::WriteObj(
        writer, HasExternalSupplement() ? K_EXTERNAL_SUPPLEMENT_VERSION : K_SERIALIZATION_VERSION);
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
    if (!lane_packed_ or writer.IsForSizing()) {
        storage_->WriteRecords(writer, max_capacity_);
    } else {
        // Keep snapshots canonical without mutating records visible to readers.
        const auto batch = std::max<uint64_t>(1, 65536 / record_size_);
        ByteBuffer scratch(batch * record_size_, allocator_);
        for (uint64_t first = 0; first < max_capacity_; first += batch) {
            const auto count = std::min<uint64_t>(batch, max_capacity_ - first);
            for (uint64_t i = 0; i < count; ++i) {
                const auto* src = GetNodeRecord(first + i);
                auto* dst = scratch.data + i * record_size_;
                std::memcpy(dst, src, record_size_);
                UnpackRaBitQLane(src + one_bit_offset_, dst + one_bit_offset_, dim_);
            }
            writer.Write(reinterpret_cast<const char*>(scratch.data), count * record_size_);
        }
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
    const FusedWireLayout expected_layout{record_size_,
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
    CHECK_ARGUMENT(version == (HasExternalSupplement() ? K_EXTERNAL_SUPPLEMENT_VERSION
                                                       : K_SERIALIZATION_VERSION),
                   "unsupported fused graph serialization version");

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
        layout.neighbors_offset == K_HEADER_SIZE and
            layout.neighbors_offset % alignof(InnerIdType) == 0,
        "invalid fused graph neighbor offset");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        layout.cluster_id_offset >= layout.neighbors_offset and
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

    auto replacement = std::make_unique<AlignedBlockLayout>(record_size_, allocator_);
    replacement->Reserve(max_capacity_);
    replacement->ReadRecords(reader, max_capacity_);
    if (lane_packed_) {
        ByteBuffer scratch(dim_ / 8 * 3, allocator_);
        for (InnerIdType i = 0; i < max_capacity_; ++i) {
            auto* filter = replacement->GetMutableRecord(i) + one_bit_offset_;
            PackRaBitQLane(filter, scratch.data, dim_);
            std::memcpy(filter, scratch.data, dim_ / 8 * 3);
        }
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

    codec_model_ = std::move(codec_model);
    storage_ = std::move(replacement);
    if (duplicate_tracker_ != nullptr) {
        duplicate_tracker_->Resize(max_capacity_);
    }
}

uint64_t
HGraphRaBitQFusedDataCell::GetMemoryUsage() const {
    return sizeof(*this) + storage_->GetMemoryUsage() + codec_model_.capacity() +
           failed_updates_.size() * (sizeof(ByteBuffer) + supplement_code_size_);
}

DuplicateTrackerPtr
HGraphRaBitQFusedDataCell::CreateDuplicateTracker() {
    return std::make_shared<DenseDuplicateTracker>(allocator_);
}

}  // namespace vsag
