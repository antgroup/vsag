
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
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>

#include "common.h"
#include "flatten_code_writer.h"
#include "flatten_interface.h"
#include "index_common_param.h"
#include "layout/fixed_layout.h"
#include "quantization/quantizer.h"
#include "query_context.h"
#include "utils/byte_buffer.h"
#include "utils/timer.h"

namespace vsag {
class BinaryQuantizer;
class MemoryIO;
class MemoryBlockIO;
/*
* thread unsafe
*/
template <typename QuantTmpl, typename LayoutTmpl>
class FlattenDataCell : public FlattenInterface, public FlattenCodeWriter {
public:
    FlattenDataCell() : layout_(std::make_shared<LayoutTmpl>()) {
        if constexpr (LayoutTmpl::InMemory) {
            this->prefetch_stride_code_ = 6;
        }
    }

    explicit FlattenDataCell(const QuantizerParamPtr& quantization_param,
                             const IOParamPtr& io_param,
                             const IndexCommonParam& common_param);

    void
    Query(float* result_dists,
          const ComputerInterfacePtr& computer,
          const InnerIdType* idx,
          InnerIdType id_count,
          QueryContext* ctx = nullptr) override {
        auto comp = static_cast<Computer<QuantTmpl>*>(computer.get());
        if (external_read_mutex_ and id_count > 0) {
            BatchNodeReadGuard guard(*external_read_mutex_, idx, id_count, this->TotalCount());
            this->query(result_dists, comp, idx, id_count, ctx);
            return;
        }
        this->query(result_dists, comp, idx, id_count, ctx);
    }

    void
    SetExternalReadMutexArray(MutexArrayPtr mutexes) override {
        external_read_mutex_ = std::move(mutexes);
    }

    void
    QueryRange(float* result_dists,
               const ComputerInterfacePtr& computer,
               InnerIdType begin,
               InnerIdType count,
               QueryContext* ctx = nullptr) override;

    ComputerInterfacePtr
    FactoryComputer(const void* query) override {
        return this->factory_computer(static_cast<const float*>(query));
    }

    float
    ComputePairVectors(InnerIdType id1, InnerIdType id2) override;

    void
    Train(const void* data, uint64_t count) override;
    bool
    SupportsTrainingRows() const override {
        return this->quantizer_->CanTrainRows();
    }
    void
    TrainRows(const TrainingRows& rows) override {
        if (!this->SupportsTrainingRows())
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "flatten quantizer rejects TrainingRows");
        if (!this->quantizer_->TrainRows(rows))
            throw std::runtime_error("flatten TrainingRows training failed");
    }

    void
    InsertVector(const void* vector, InnerIdType idx) override;

    bool
    UpdateVector(const void* vector,
                 InnerIdType idx = std::numeric_limits<InnerIdType>::max()) override;

    void
    BatchInsertVector(const void* vectors, InnerIdType count, InnerIdType* idx_vec) override;

    void
    InsertEncodedRange(InnerIdType first, InnerIdType count, const uint8_t* codes) override {
        std::lock_guard lock(mutex_);
        layout_->WriteRange(first, codes, count);
        const auto end = first + count;
        auto prev = total_count_.load(std::memory_order_relaxed);
        while (prev < end && !total_count_.compare_exchange_weak(
                                 prev, end, std::memory_order_release, std::memory_order_relaxed)) {
        }
    }

    bool
    Decode(const uint8_t* codes, float* data) override {
        return this->quantizer_->DecodeOne(codes, data);
    }

    bool
    Encode(const float* data, uint8_t* codes) override {
        return this->quantizer_->EncodeOne(data, codes);
    }

    void
    Resize(InnerIdType new_capacity) override {
        if (new_capacity <= this->max_capacity_) {
            return;
        }
        this->layout_->Resize(new_capacity);
        this->max_capacity_ = new_capacity;
    }

    void
    Prefetch(InnerIdType id) override {
        layout_->Prefetch(id, code_size_);
    };

    void
    ExportModel(const FlattenInterfacePtr& other) const override {
        std::stringstream ss;
        IOStreamWriter writer(ss);
        this->quantizer_->Serialize(writer);
        ss.seekg(0, std::ios::beg);
        IOStreamReader reader(ss);
        auto ptr = std::dynamic_pointer_cast<FlattenDataCell<QuantTmpl, LayoutTmpl>>(other);
        if (ptr == nullptr) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "Export model's flatten datacell failed");
        }
        ptr->quantizer_->Deserialize(reader);
    }

    void
    MergeOther(const FlattenInterfacePtr& other, InnerIdType bias) override;

    void
    Move(InnerIdType from, InnerIdType to) override;

    void
    ShrinkToFit(InnerIdType capacity) override {
        std::unique_lock lock(this->mutex_);
        // Caller has moved survivors below capacity; only stale tail slots are truncated.
        // Logical truncation must survive a best-effort physical shrink allocation failure.
        const auto total_count = this->total_count_.load(std::memory_order_relaxed);
        this->total_count_.store(std::min(total_count, capacity), std::memory_order_release);
        this->layout_->Shrink(capacity);
        this->max_capacity_ = capacity;
    }

    [[nodiscard]] std::string
    GetQuantizerName() override;

    [[nodiscard]] MetricType
    GetMetricType() override;

    [[nodiscard]] const uint8_t*
    GetCodesById(InnerIdType id, bool& need_release) const override;

    void
    Release(const uint8_t* data) const override;

    [[nodiscard]] bool
    InMemory() const override;

    bool
    CanBorrowRowsUntilResize() const override {
        using IO = typename LayoutTmpl::IOType;
        return std::is_same_v<IO, MemoryIO> || std::is_same_v<IO, MemoryBlockIO>;
    }

    bool
    HoldMolds() const override;

    bool
    GetCodesById(InnerIdType id, uint8_t* codes) const override;

    [[nodiscard]] const float*
    TryGetContiguousRawFloatData(uint64_t* row_stride = nullptr) override {
        if (row_stride != nullptr) {
            *row_stride = 0;
        }
        if (this->GetQuantizerName() != QUANTIZATION_TYPE_VALUE_FP32) {
            return nullptr;
        }
        if constexpr (LayoutTmpl::InMemory) {
            const auto* data = this->layout_->TryGetContiguousData();
            if (data == nullptr) {
                return nullptr;
            }
            if (row_stride != nullptr) {
                *row_stride = this->code_size_ / sizeof(float);
            }
            return reinterpret_cast<const float*>(data);
        }
        return nullptr;
    }

    void
    Serialize(StreamWriter& writer) override;

    [[nodiscard]] uint64_t
    GetIOSize() const override {
        // any io whose Write persists the bytes (in-memory or file-backed)
        // can be pre-allocated by ReserveIO and filled concurrently by
        // WriteRaw; only SkipDeserialize ios (e.g. reader_io, whose Write is
        // a no-op counter) opt out and fall back to the whole-component path
        if constexpr (not LayoutTmpl::IOType::SkipDeserialize) {
            return this->layout_->GetIOSize();
        } else {
            return 0;
        }
    }

    uint64_t
    ReserveIO(StreamReader& reader) override {
        if constexpr (not LayoutTmpl::IOType::SkipDeserialize) {
            FlattenInterface::Deserialize(reader);
            uint64_t io_size = 0;
            StreamReader::ReadObj(reader, io_size);
            this->layout_->ResizeForOverwrite(io_size);
            return io_size;
        } else {
            return FlattenInterface::ReserveIO(reader);
        }
    }

    void
    WriteRaw(const uint8_t* data, uint64_t size, uint64_t offset) override {
        if constexpr (not LayoutTmpl::IOType::SkipDeserialize) {
            this->layout_->WriteRaw(data, size, offset);
        } else {
            FlattenInterface::WriteRaw(data, size, offset);
        }
    }

    void
    DeserializeTail(StreamReader& reader) override {
        if constexpr (not LayoutTmpl::IOType::SkipDeserialize) {
            this->quantizer_->Deserialize(reader);
            // mirror the sequential Deserialize path: refresh backend_ from the
            // quantizer so the two stay consistent even if a future quantizer
            // makes the backend depend on deserialized state
            this->backend_ = QuantizerDistanceBackend<QuantTmpl>::Get(
                static_cast<const QuantTmpl&>(*this->quantizer_));
        } else {
            FlattenInterface::DeserializeTail(reader);
        }
    }

    void
    Deserialize(LvalueOrRvalue<StreamReader> reader) override;

    inline void
    SetQuantizer(std::shared_ptr<Quantizer<QuantTmpl>> quantizer) {
        this->quantizer_ = quantizer;
        this->code_size_ = quantizer_->GetCodeSize();
        this->layout_->SetCodeSize(this->code_size_);
        this->backend_ =
            QuantizerDistanceBackend<QuantTmpl>::Get(static_cast<const QuantTmpl&>(*quantizer_));
    }

    inline void
    SetIO(std::shared_ptr<typename LayoutTmpl::IOType> io) {
        this->layout_->SetIO(std::move(io));
    }

    void
    InitIO(const IOParamPtr& io_param) override {
        this->layout_->InitIO(io_param);
    }

    IndexCommonParam
    ExportCommonParam() override {
        return common_param_;
    }

    uint64_t
    GetMemoryUsage() const override;

public:
    IndexCommonParam common_param_;

    std::shared_ptr<Quantizer<QuantTmpl>> quantizer_{nullptr};
    std::shared_ptr<LayoutTmpl> layout_{nullptr};

    Allocator* const allocator_{nullptr};

private:
    struct NodeReadLock {
        MutexArray* mutexes;
        InnerIdType id;
        void
        lock_shared() {
            mutexes->SharedLock(id);
        }
        void
        unlock_shared() {
            mutexes->SharedUnlock(id);
        }
    };

    inline void
    query(float* result_dists,
          Computer<QuantTmpl>* computer,
          const InnerIdType* idx,
          InnerIdType id_count,
          QueryContext* ctx);

    ComputerInterfacePtr
    factory_computer(const float* query) {
        auto computer = this->quantizer_->FactoryComputer();
        computer->SetQuery(query);
        return computer;
    }

protected:
    MutexArrayPtr external_read_mutex_;
};

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::Release(const uint8_t* data) const {
    this->layout_->Release(data);
}

template <typename QuantTmpl, typename LayoutTmpl>
bool
FlattenDataCell<QuantTmpl, LayoutTmpl>::HoldMolds() const {
    return this->quantizer_->HoldMolds();
}

template <typename QuantTmpl, typename LayoutTmpl>
FlattenDataCell<QuantTmpl, LayoutTmpl>::FlattenDataCell(const QuantizerParamPtr& quantization_param,
                                                        const IOParamPtr& io_param,
                                                        const IndexCommonParam& common_param)
    : allocator_(common_param.allocator_.get()) {
    this->common_param_ = common_param;
    this->quantizer_ = std::make_shared<QuantTmpl>(quantization_param, common_param);
    this->code_size_ = quantizer_->GetCodeSize();
    if constexpr (LayoutTmpl::InMemory) {
        if (this->code_size_ <= 256) {
            // Prefetching 6 codes ahead only pays off while each code spans a few cache lines.
            this->prefetch_stride_code_ = 6;
        } else if (this->code_size_ <= 1024) {
            // A code of up to 16 cache lines is read from its first byte to its last, so fetch
            // all of it, and start early enough for the whole code to arrive. Longer codes keep
            // the defaults: fetching them whole this early costs more than it saves.
            this->prefetch_stride_code_ = 4;
            this->prefetch_depth_code_ = (this->code_size_ + 63) / 64;
        }
    }
    this->layout_ = std::make_shared<LayoutTmpl>(this->code_size_, io_param, common_param);
    this->backend_ =
        QuantizerDistanceBackend<QuantTmpl>::Get(static_cast<const QuantTmpl&>(*quantizer_));
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::Train(const void* data, uint64_t count) {
    if (this->quantizer_) {
        this->quantizer_->Train(static_cast<const float*>(data), count);
    }
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::InsertVector(const void* vector, InnerIdType idx) {
    {
        if (idx == std::numeric_limits<InnerIdType>::max()) {
            idx = total_count_.fetch_add(1, std::memory_order_acq_rel);
        } else {
            auto prev = total_count_.load(std::memory_order_relaxed);
            while (prev < idx + 1 &&
                   !total_count_.compare_exchange_weak(
                       prev, idx + 1, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            }
        }
    }
    ByteBuffer codes(static_cast<uint64_t>(code_size_), allocator_);
    quantizer_->EncodeOne(static_cast<const float*>(vector), codes.data);
    layout_->Write(idx, codes.data);
    std::atomic_thread_fence(std::memory_order_release);
}

template <typename QuantTmpl, typename LayoutTmpl>
bool
FlattenDataCell<QuantTmpl, LayoutTmpl>::UpdateVector(const void* vector, InnerIdType idx) {
    if (idx >= total_count_.load(std::memory_order_acquire)) {
        return false;
    }
    std::lock_guard lock(mutex_);
    ByteBuffer codes(static_cast<uint64_t>(code_size_), allocator_);
    quantizer_->EncodeOne(static_cast<const float*>(vector), codes.data);
    layout_->Write(idx, codes.data);
    return true;
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::BatchInsertVector(const void* vectors,
                                                          InnerIdType count,
                                                          InnerIdType* idx_vec) {
    if (idx_vec == nullptr) {
        ByteBuffer codes(static_cast<uint64_t>(count) * static_cast<uint64_t>(code_size_),
                         allocator_);
        quantizer_->EncodeBatch(static_cast<const float*>(vectors), codes.data, count);
        uint64_t cur_count;
        {
            cur_count = total_count_.fetch_add(count, std::memory_order_acq_rel);
        }
        layout_->WriteRange(cur_count, codes.data, count);
        std::atomic_thread_fence(std::memory_order_release);
    } else {
        bool ids_are_contiguous = count > 0;
        for (InnerIdType i = 1; i < count and ids_are_contiguous; ++i) {
            ids_are_contiguous = idx_vec[i] == idx_vec[0] + i;
        }
        if (ids_are_contiguous) {
            ByteBuffer codes(static_cast<uint64_t>(count) * static_cast<uint64_t>(code_size_),
                             allocator_);
            quantizer_->EncodeBatch(static_cast<const float*>(vectors), codes.data, count);
            InsertEncodedRange(idx_vec[0], count, codes.data);
            return;
        }
        // The quantizer API type-erases input through float*, but source rows retain
        // their original dtype (and sparse rows are SparseVector records).
        const auto dim = quantizer_->GetDim();
        uint64_t source_stride = dim * sizeof(float);
        switch (common_param_.data_type_) {
            case DataTypes::DATA_TYPE_INT8:
                source_stride = dim * sizeof(int8_t);
                break;
            case DataTypes::DATA_TYPE_FP16:
            case DataTypes::DATA_TYPE_BF16:
                source_stride = dim * sizeof(uint16_t);
                break;
            case DataTypes::DATA_TYPE_SPARSE:
                source_stride = sizeof(SparseVector);
                break;
            case DataTypes::DATA_TYPE_BINARY:
                // dim counts bits; packed rows hold ceil(dim / 8) bytes.
                source_stride = BinaryVectorBytes(dim);
                break;
            case DataTypes::DATA_TYPE_FLOAT:
                break;
        }
        for (int64_t i = 0; i < count; ++i) {
            this->InsertVector(static_cast<const uint8_t*>(vectors) + source_stride * i,
                               idx_vec[i]);
        }
    }
}

template <typename QuantTmpl, typename LayoutTmpl>
std::string
FlattenDataCell<QuantTmpl, LayoutTmpl>::GetQuantizerName() {
    return this->quantizer_->Name();
}

template <typename QuantTmpl, typename LayoutTmpl>
MetricType
FlattenDataCell<QuantTmpl, LayoutTmpl>::GetMetricType() {
    return this->quantizer_->Metric();
}

template <typename QuantTmpl, typename LayoutTmpl>
bool
FlattenDataCell<QuantTmpl, LayoutTmpl>::InMemory() const {
    return LayoutTmpl::InMemory;
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::query(float* result_dists,
                                              Computer<QuantTmpl>* computer,
                                              const InnerIdType* idx,
                                              InnerIdType id_count,
                                              QueryContext* ctx) {
    if (id_count == 0) {
        return;
    }

    Allocator* search_alloc = select_query_allocator(ctx, allocator_);

    const auto total_count = this->TotalCount();
    for (InnerIdType i = 0; i < id_count; ++i) {
        if (idx[i] >= total_count) {
            throw VsagException(ErrorType::READ_ERROR,
                                "invalid internal id " + std::to_string(idx[i]));
        }
    }

    for (uint32_t i = 0; i < this->prefetch_stride_code_ and i < id_count; i++) {
        this->layout_->Prefetch(idx[i], this->prefetch_depth_code_ * 64);
    }
    if constexpr (not LayoutTmpl::InMemory) {
        if (id_count > 1) {
            ByteBuffer codes(
                static_cast<uint64_t>(id_count) * static_cast<uint64_t>(this->code_size_),
                search_alloc);
            double io_cost_ms = 0.0F;
            {
                Timer timer(io_cost_ms);
                if (not this->layout_->MultiRead(idx, id_count, codes.data, search_alloc)) {
                    throw VsagException(ErrorType::READ_ERROR,
                                        "failed to read codes for batch distance evaluation");
                }
            }

            if (ctx != nullptr and ctx->stats != nullptr) {
                ctx->stats->io_cnt.fetch_add(id_count, std::memory_order_relaxed);
                ctx->stats->io_time_ms.fetch_add(static_cast<uint32_t>(io_cost_ms),
                                                 std::memory_order_relaxed);
            }

            this->quantizer_->ScanRowBatchDists(*computer, id_count, codes.data, result_dists);
            if (ctx != nullptr and ctx->stats != nullptr and ctx->track_distance_evaluations)
                ctx->stats->AddDistance(ctx->distance_phase, backend_, id_count);
            return;
        }

        if (ctx != nullptr and ctx->stats != nullptr and id_count > 0) {
            ctx->stats->io_cnt.fetch_add(static_cast<uint32_t>(id_count),
                                         std::memory_order_relaxed);
        }
    }

    std::memset(result_dists, 0, sizeof(float) * id_count);
    int64_t i = 0;
    for (; i + 3 < id_count; i += 4) {
        for (int64_t j = 0; j < 4; ++j) {
            if (i + j + this->prefetch_stride_code_ < id_count) {
                this->layout_->Prefetch(idx[i + j + this->prefetch_stride_code_],
                                        this->prefetch_depth_code_ * 64);
            }
        }
        auto lease1 = this->layout_->Acquire(idx[i]);
        auto lease2 = this->layout_->Acquire(idx[i + 1]);
        auto lease3 = this->layout_->Acquire(idx[i + 2]);
        auto lease4 = this->layout_->Acquire(idx[i + 3]);
        if (not lease1 or not lease2 or not lease3 or not lease4) {
            throw VsagException(ErrorType::READ_ERROR,
                                "failed to acquire codes for batch distance evaluation");
        }
        computer->ComputeDistsBatch4(lease1.Data(),
                                     lease2.Data(),
                                     lease3.Data(),
                                     lease4.Data(),
                                     result_dists[i],
                                     result_dists[i + 1],
                                     result_dists[i + 2],
                                     result_dists[i + 3]);
    }
    for (; i < id_count; ++i) {
        auto lease = this->layout_->Acquire(idx[i]);
        if (not lease) {
            throw VsagException(ErrorType::READ_ERROR,
                                "failed to acquire codes for id " + std::to_string(idx[i]));
        }
        computer->ComputeDist(lease.Data(), result_dists + i);
    }
    if (ctx != nullptr and ctx->stats != nullptr and ctx->track_distance_evaluations)
        ctx->stats->AddDistance(ctx->distance_phase, backend_, static_cast<uint64_t>(id_count));
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::QueryRange(float* result_dists,
                                                   const ComputerInterfacePtr& computer,
                                                   InnerIdType begin,
                                                   InnerIdType count,
                                                   QueryContext* ctx) {
    // Binary codes give exact integer distances whichever kernel computes them, so a contiguous
    // in-memory range can be scanned in place with the batched kernel. Other quantizers keep the
    // per-id path, whose results they are tested against.
    if constexpr (LayoutTmpl::InMemory and std::is_same_v<QuantTmpl, BinaryQuantizer>) {
        if (external_read_mutex_ != nullptr) {
            // Query() takes the per-node read locks of the external owner.
            FlattenInterface::QueryRange(result_dists, computer, begin, count, ctx);
            return;
        }
        if (count == 0) {
            return;
        }
        const auto total_count = this->TotalCount();
        if (begin >= total_count or count > total_count - begin) {
            throw VsagException(
                ErrorType::READ_ERROR,
                "invalid internal id range " + std::to_string(begin) + "+" + std::to_string(count));
        }
        // A lease over a range that crosses a block of block memory is a copy of the whole
        // range, so the range is scanned in pieces that end at multiples of
        // BINARY_SCAN_PIECE_BYTES. Its blocks are powers of two of at least 256 KiB
        // (Options::set_block_size_limit), so a piece never crosses one and is read in place;
        // only a single row that crosses a block is copied, as on the per-id path. A row longer
        // than a piece is scanned on its own.
        constexpr uint64_t BINARY_SCAN_PIECE_BYTES = 64 * 1024;
        auto* comp = static_cast<Computer<QuantTmpl>*>(computer.get());
        const uint64_t code_size = this->code_size_;
        for (InnerIdType done = 0; done < count;) {
            const uint64_t offset = static_cast<uint64_t>(begin + done) * code_size;
            const uint64_t piece_end =
                (offset / BINARY_SCAN_PIECE_BYTES + 1) * BINARY_SCAN_PIECE_BYTES;
            const auto rows = static_cast<InnerIdType>(std::min<uint64_t>(
                std::max<uint64_t>((piece_end - offset) / code_size, 1), count - done));
            auto lease = this->layout_->AcquireRange(begin + done, rows);
            if (not lease) {
                throw VsagException(ErrorType::READ_ERROR,
                                    "failed to acquire codes for range distance evaluation");
            }
            comp->ScanBatchDists(rows, lease.Data(), result_dists + done);
            done += rows;
        }
        if (ctx != nullptr and ctx->stats != nullptr and ctx->track_distance_evaluations) {
            ctx->stats->AddDistance(ctx->distance_phase, backend_, static_cast<uint64_t>(count));
        }
    } else {
        FlattenInterface::QueryRange(result_dists, computer, begin, count, ctx);
    }
}

template <typename QuantTmpl, typename LayoutTmpl>
float
FlattenDataCell<QuantTmpl, LayoutTmpl>::ComputePairVectors(InnerIdType id1, InnerIdType id2) {
    const auto total_count = this->TotalCount();
    if (id1 >= total_count or id2 >= total_count) {
        throw VsagException(ErrorType::READ_ERROR,
                            "invalid internal id for pair distance evaluation");
    }
    NodeReadLock first{external_read_mutex_.get(), std::min(id1, id2)};
    NodeReadLock second{external_read_mutex_.get(), std::max(id1, id2)};
    std::shared_lock<NodeReadLock> first_guard;
    std::shared_lock<NodeReadLock> second_guard;
    if (external_read_mutex_) {
        first_guard = std::shared_lock<NodeReadLock>(first);
        if (first.id != second.id) {
            second_guard = std::shared_lock<NodeReadLock>(second);
        }
    }
    auto lease1 = this->layout_->Acquire(id1);
    auto lease2 = this->layout_->Acquire(id2);
    if (not lease1 or not lease2) {
        throw VsagException(ErrorType::READ_ERROR,
                            "failed to acquire codes for pair distance evaluation");
    }
    return this->quantizer_->Compute(lease1.Data(), lease2.Data());
}

template <typename QuantTmpl, typename LayoutTmpl>
const uint8_t*
FlattenDataCell<QuantTmpl, LayoutTmpl>::GetCodesById(InnerIdType id, bool& need_release) const {
    return layout_->Read(id, need_release);
}

template <typename QuantTmpl, typename LayoutTmpl>
bool
FlattenDataCell<QuantTmpl, LayoutTmpl>::GetCodesById(InnerIdType id, uint8_t* codes) const {
    return layout_->Read(id, codes);
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::Serialize(StreamWriter& writer) {
    FlattenInterface::Serialize(writer);
    this->layout_->Serialize(writer);
    this->quantizer_->Serialize(writer);
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::Deserialize(LvalueOrRvalue<StreamReader> reader) {
    FlattenInterface::Deserialize(reader);
    this->layout_->SetCodeSize(this->code_size_);
    this->layout_->Deserialize(reader);
    this->quantizer_->Deserialize(reader);
    this->backend_ =
        QuantizerDistanceBackend<QuantTmpl>::Get(static_cast<const QuantTmpl&>(*this->quantizer_));
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::MergeOther(const FlattenInterfacePtr& other,
                                                   InnerIdType bias) {
    auto ptr = std::dynamic_pointer_cast<FlattenDataCell<QuantTmpl, LayoutTmpl>>(other);
    if (ptr == nullptr) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "Merge flatten datacell failed: not match type");
    }
    constexpr uint64_t BUFFER_SIZE = 1024 * 1024 * 10;
    uint64_t total_count = ptr->total_count_.load(std::memory_order_acquire);
    uint64_t read_count = 0;
    while (read_count < total_count) {
        uint64_t count = std::min(BUFFER_SIZE / this->code_size_, total_count - read_count);
        auto lease = ptr->layout_->AcquireRange(read_count, count);
        if (not lease) {
            throw VsagException(ErrorType::READ_ERROR,
                                "failed to acquire source records while merging datacell");
        }
        this->layout_->WriteRange(bias + read_count, lease.Data(), count);
        read_count += count;
    }
    this->total_count_.fetch_add(total_count, std::memory_order_release);
}

template <typename QuantTmpl, typename LayoutTmpl>
uint64_t
FlattenDataCell<QuantTmpl, LayoutTmpl>::GetMemoryUsage() const {
    uint64_t memory = sizeof(FlattenDataCell<QuantTmpl, LayoutTmpl>);
    if (LayoutTmpl::InMemory) {
        memory += this->layout_->GetMemoryUsage();
    }
    memory += sizeof(QuantTmpl);
    return memory;
}

template <typename QuantTmpl, typename LayoutTmpl>
void
FlattenDataCell<QuantTmpl, LayoutTmpl>::Move(InnerIdType from, InnerIdType to) {
    this->layout_->Move(from, to);
}

}  // namespace vsag
