// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>

#include "flatten_interface.h"
#include "gdaq_file_reservation.h"
#include "io/async_io/async_io_parameter.h"
#include "io/io_headers.h"
#include "layout/fixed_layout.h"
#include "quantization/gdaq/gdaq_parameter.h"
#include "quantization/gdaq/query_projection.h"
#include "quantization/gdaq/trainer.h"

namespace vsag {

template <typename BaseIO, typename TailIO>
class GDAQDataCell final : public FlattenInterface, public GDAQTraining {
    struct Computer final : ComputerInterface {
        std::vector<float> coordinates;
        float bias{0};
    };

public:
    GDAQDataCell(const IOParamPtr& base,
                 const IOParamPtr& tail,
                 const IndexCommonParam& common,
                 std::unique_ptr<GDAQFileReservation> reservation = nullptr)
        : dim_(common.dim_),
          allocator_(common.allocator_.get()),
          reservation_(std::move(reservation)),
          base_(dim_ * 10 / 32, base, common),
          tail_(dim_ / 2, tail, common) {
        code_size_ = base_.GetCodeSize();
        max_capacity_ = 0;
    }

    void
    Train(const void* data, uint64_t count) override {
        if (!codec_ || (implicit_fit_ && TotalCount() == 0 && count >= 2)) {
            Fit(data, count);
        }
        implicit_fit_ = false;
    }

    void
    TrainForIngestion(const void* data, uint64_t count, bool fresh_build) override {
        // An exclusive rebuild can replace a failed fit. A one-row Add may
        // still need that fit, and concurrent Add batches must share it.
        if (!codec_ || (fresh_build && implicit_fit_ && count >= 2)) {
            Fit(data, count);
            implicit_fit_ = true;
        }
    }

private:
    void
    Fit(const void* data, uint64_t count) {
        CHECK_ARGUMENT(data != nullptr && count >= 2, "gdaq needs at least two training rows");
        const auto* x = static_cast<const float*>(data);
        const auto rows = std::min<uint64_t>(131072, count);
        const auto offset = count >= rows + 32768 ? rows : 0;
        Install(
            gdaq::Train(x, rows, dim_, x + offset * dim_, std::min<uint64_t>(32768, count), count));
    }

public:
    ComputerInterfacePtr
    FactoryComputer(const void* query) override {
        CHECK_ARGUMENT(query != nullptr, "GDAQ requires FP32 query vectors");
        EnsureTrained();
        auto c = std::make_shared<Computer>();
        c->coordinates.resize(dim_);
        const auto* x = static_cast<const float*>(query);
        if (!query_projection_.Project(x, model_.projection.mean, c->coordinates.data())) {
            model_.projection.Project(x, 1, c->coordinates.data(), false);
        }
        c->bias = codec_->PrefixBias(c->coordinates.data());
        return c;
    }

    void
    Query(float* out,
          const ComputerInterfacePtr& c,
          const InnerIdType* ids,
          InnerIdType n,
          QueryContext* ctx) override {
        if (ctx && ctx->distance_phase == DistanceEvaluationPhase::RERANK) {
            QueryWithDistanceHint(out, nullptr, c, ids, n, ctx);
            return;
        }
        QueryWithDistanceLowerBound(out, nullptr, c, ids, n, ctx);
    }

    void
    QueryWithDistanceLowerBound(float* out,
                                float* bounds,
                                const ComputerInterfacePtr& c,
                                const InnerIdType* ids,
                                InnerIdType n,
                                QueryContext*) override {
        const auto guard = LockForRead();
        const auto& computer = static_cast<const Computer&>(*c);
        const auto* q = computer.coordinates.data();
        const auto* coeff = model_.coefficients.data();
        InnerIdType i = 0;
        for (; n - i >= 4; i += 4) {
            for (InnerIdType j = 4; j < 8 && j < n - i; ++j) {
                base_.Prefetch(ids[i + j], code_size_);
            }
            ScoreRows<4>(q, ids + i, coeff, computer.bias, out + i);
        }
        switch (n - i) {
            case 3:
                ScoreRows<3>(q, ids + i, coeff, computer.bias, out + i);
                break;
            case 2:
                ScoreRows<2>(q, ids + i, coeff, computer.bias, out + i);
                break;
            case 1:
                ScoreRows<1>(q, ids + i, coeff, computer.bias, out + i);
                break;
            default:
                break;
        }
        if (bounds) {
            // Only the opt-in one-bit candidate path consumes these estimates.
            // Empirical margin for normalized embeddings, not a certified L2 bound.
            constexpr float kApproximateMargin = 0.004F;
            for (InnerIdType j = 0; j < n; ++j) {
                bounds[j] = out[j] - kApproximateMargin * std::sqrt(out[j]);
            }
        }
    }

    void
    QueryWithDistanceHint(float* out,
                          const float*,
                          const ComputerInterfacePtr& c,
                          const InnerIdType* ids,
                          InnerIdType n,
                          QueryContext* ctx) override {
        if (!n) {
            return;
        }
        const auto* q = static_cast<const Computer&>(*c).coordinates.data();
        auto* alloc = ctx && ctx->alloc ? ctx->alloc : allocator_;
        // Single-candidate rescoring should not allocate a tail buffer. Keep
        // large batches on the request allocator, not in long-lived TLS.
        std::array<uint8_t, 1024> local;
        Vector<uint8_t> batch(alloc);
        const auto bytes = n * tail_.GetCodeSize();
        auto* buf = local.data();
        if (bytes > local.size()) {
            batch.resize(bytes);
            buf = batch.data();
        }
        // Keep both streams at the same version until the last joint score.
        const auto guard = LockForRead();
        if (!tail_.MultiRead(ids, n, buf, alloc)) {
            throw VsagException(ErrorType::INTERNAL_ERROR, "GDAQ supplement read failed");
        }
        for (InnerIdType i = 0; i < n; ++i) {
            auto row = base_.Acquire(ids[i]);
            out[i] = codec_->template Score<true>(q, row.Data(), buf + i * tail_.GetCodeSize());
        }
    }

    void
    Resize(InnerIdType capacity) override {
        std::unique_lock lock(mutex_);
        if (capacity > max_capacity_) {
            std::unique_lock guard(update_mutex_);
            base_.Resize(capacity);
            tail_.Resize(capacity);
            max_capacity_ = capacity;
        }
    }

    void
    InsertVector(const void* data, InnerIdType id) override {
        BatchInsertVector(data, 1, id == std::numeric_limits<InnerIdType>::max() ? nullptr : &id);
    }

    bool
    UpdateVector(const void* data, InnerIdType id) override {
        if (id >= TotalCount()) {
            return false;
        }
        if constexpr (!TailIO::InMemory) {
            // A short or failed disk write could itself make rollback impossible.
            throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                "GDAQ does not support updates with an external supplement");
        }
        EnsureTrained();
        std::vector<float> z(dim_);
        std::vector<uint8_t> high(code_size_), low(tail_.GetCodeSize());
        model_.projection.Project(static_cast<const float*>(data), 1, z.data(), true);
        codec_->Encode(z.data(), high.data(), low.data());
        // Existing rows are fully allocated in both memory layouts. Their in-range
        // writes are memcpy only; all allocation and encoding precedes publication.
        std::unique_lock guard(update_mutex_);
        tail_.Write(id, low.data());
        base_.Write(id, high.data());
        return true;
    }

    void
    BatchInsertVector(const void* data, InnerIdType n, InnerIdType* ids) override {
        EnsureTrained();
        const auto* input = static_cast<const float*>(data);
        // Keep an implicit append's offset private through publication. Explicit IDs
        // are allocated by HGraph and disjoint batches can still write in parallel.
        std::unique_lock<std::mutex> append_lock(append_mutex_, std::defer_lock);
        if (ids == nullptr) {
            append_lock.lock();
        }
        const uint64_t start = TotalCount();
        const uint64_t end = ids && n ? uint64_t(*std::max_element(ids, ids + n)) + 1 : start + n;
        CHECK_ARGUMENT(end <= std::numeric_limits<InnerIdType>::max(), "GDAQ row id overflow");
        Resize(end);
        // Disjoint inserts may proceed together, but must pin both layouts against growth.
        const auto guard = LockForRead();
        // Limit each projection batch to 1 MiB per worker, including wide inputs.
        constexpr uint64_t kMaxFloats = 1U << 18;
        const uint64_t batch = std::min<uint64_t>({512, n, kMaxFloats / dim_});
        thread_local std::vector<float> z;
        thread_local std::vector<uint8_t> high, low;
        z.resize(batch * dim_);
        high.resize(batch * code_size_);
        low.resize(batch * tail_.GetCodeSize());
        for (uint64_t i = 0; i < n; i += batch) {
            const auto rows = std::min<uint64_t>(batch, n - i);
            model_.projection.Project(input + i * dim_, rows, z.data(), true);
            for (uint64_t j = 0; j < rows; ++j) {
                auto* prefix = high.data() + j * code_size_;
                auto* suffix = low.data() + j * tail_.GetCodeSize();
                codec_->Encode(z.data() + j * dim_, prefix, suffix);
            }
            // ParallelBatchInsertVector supplies explicit IDs even for dense builds.
            // Flush each ascending run once, without sorting or bridging holes.
            for (uint64_t first = 0; first < rows;) {
                const uint64_t id = ids ? ids[i + first] : start + i + first;
                uint64_t stop = rows;
                if (ids) {
                    stop = first + 1;
                    while (stop < rows && ids[i + stop] == id + (stop - first)) {
                        ++stop;
                    }
                }
                base_.WriteRange(id, high.data() + first * code_size_, stop - first);
                tail_.WriteRange(id, low.data() + first * tail_.GetCodeSize(), stop - first);
                first = stop;
            }
        }
        auto previous = TotalCount();
        while (previous < end && !total_count_.compare_exchange_weak(previous, end)) {
        }
    }

    float
    ComputePairVectors(InnerIdType a, InnerIdType b) override {
        const auto guard = LockForRead();
        auto lhs = base_.Acquire(a);
        auto rhs = base_.Acquire(b);
        thread_local std::vector<float> q;
        q.resize(dim_);
        codec_->DecodePrefix(lhs.Data(), q.data());
        return codec_->template Score<false>(q.data(), rhs.Data(), nullptr);
    }

    bool
    Encode(const float* x, uint8_t* out) override {
        EnsureTrained();
        std::vector<float> z(dim_);
        std::vector<uint8_t> low(tail_.GetCodeSize());
        model_.projection.Project(x, 1, z.data(), true);
        codec_->Encode(z.data(), out, low.data());
        return true;
    }

    bool
    Decode(const uint8_t* codes, float* out) override {
        EnsureTrained();
        std::vector<float> z(dim_);
        codec_->DecodePrefix(codes, z.data());
        const auto& p = model_.projection;
        std::copy(p.mean.begin(), p.mean.end(), out);
        using B = BlasFunction;
        B::Sgemv(
            B::RowMajor, B::Trans, dim_, dim_, 1, p.rotation.data(), dim_, z.data(), 1, 1, out, 1);
        return true;
    }

    void
    Prefetch(InnerIdType /*id*/) override {
        // QueryWithDistanceLowerBound prefetches batches while holding the layout
        // guard. Avoid racing Resize or taking a shared lock for each graph edge.
    }
    std::string
    GetQuantizerName() override {
        return QUANTIZATION_TYPE_VALUE_GDAQ;
    }
    MetricType
    GetMetricType() override {
        return MetricType::METRIC_TYPE_L2SQR;
    }
    const uint8_t*
    GetCodesById(InnerIdType id, bool& release) const override {
        // A borrowed pointer could outlive the shared lock.
        const auto guard = LockForRead();
        auto* copy = static_cast<uint8_t*>(allocator_->Allocate(code_size_));
        if (!base_.Read(id, copy)) {
            allocator_->Deallocate(copy);
            release = false;
            return nullptr;
        }
        release = true;
        return copy;
    }
    bool
    GetCodesById(InnerIdType id, uint8_t* out) const override {
        const auto guard = LockForRead();
        return base_.Read(id, out);
    }
    void
    Release(const uint8_t* p) const override {
        allocator_->Deallocate(const_cast<uint8_t*>(p));
    }
    void
    ExportModel(const FlattenInterfacePtr& other) const override {
        auto* dest = dynamic_cast<GDAQDataCell*>(other.get());
        CHECK_ARGUMENT(dest && dest->dim_ == dim_ && !dest->TotalCount(),
                       "incompatible GDAQ model");
        EnsureTrained();
        dest->Install(model_);
    }

    void
    Serialize(StreamWriter& writer) override {
        const auto guard = LockForRead();
        FlattenInterface::Serialize(writer);
        StreamWriter::WriteObj(writer, kFormat);
        StreamWriter::WriteObj(writer, dim_);
        StreamWriter::WriteObj(writer, static_cast<uint8_t>(codec_ != nullptr));
        if (codec_) {
            // All lengths are implied by dim. LUTs are rebuilt, not persisted.
            const auto write = [&](const auto& values) {
                writer.Write(reinterpret_cast<const char*>(values.data()),
                             values.size() * sizeof(values[0]));
            };
            write(model_.projection.mean);
            write(model_.projection.rotation);
            for (const auto& axis : model_.axes) {
                StreamWriter::WriteObj(writer, axis.scale);
                StreamWriter::WriteObj(writer, axis.shape);
                StreamWriter::WriteObj(writer, axis.radius);
            }
            write(model_.prefix);
            write(model_.leaf);
            write(model_.coefficients);
        }
        // A failed growth of the second layout can leave the first layout
        // overallocated. The header commits only the capacity shared by both.
        const auto save = [&](auto& layout) {
            const uint64_t stride = layout.GetCodeSize();
            const uint64_t bytes = max_capacity_ * stride;
            if (layout.GetIOSize() == bytes) {
                layout.Serialize(writer);
                return;
            }
            CHECK_ARGUMENT(layout.GetIOSize() >= bytes, "truncated GDAQ storage");
            StreamWriter::WriteObj(writer, bytes);
            const auto batch = std::max<uint64_t>(1, (1U << 20) / stride);
            for (uint64_t i = 0; i < max_capacity_; i += batch) {
                const auto count = std::min<uint64_t>(batch, max_capacity_ - i);
                auto rows = layout.AcquireRange(static_cast<InnerIdType>(i), count);
                writer.Write(reinterpret_cast<const char*>(rows.Data()), count * stride);
            }
        };
        save(base_);
        save(tail_);
    }

    void
    InitIO(const IOParamPtr&) override {
        // Deserialize eagerly copies both payloads to the configured writable layouts.
        // No ReaderSet handle is retained or needed after restoration.
    }

    void
    Deserialize(LvalueOrRvalue<StreamReader> source) override {
        StreamReader& reader = source;
        FlattenInterface::Deserialize(reader);
        uint32_t format = 0;
        uint64_t dim = 0;
        uint8_t trained = 0;
        StreamReader::ReadObj(reader, format);
        StreamReader::ReadObj(reader, dim);
        StreamReader::ReadObj(reader, trained);
        CHECK_ARGUMENT(format == kFormat && dim == dim_ && code_size_ == base_.GetCodeSize() &&
                           TotalCount() <= max_capacity_ && trained <= 1 &&
                           (trained || !TotalCount()),
                       "invalid GDAQ header");
        if (trained) {
            gdaq::Model model;
            const auto read = [&](auto& values, uint64_t count) {
                values.resize(count);
                reader.Read(reinterpret_cast<char*>(values.data()), count * sizeof(values[0]));
            };
            auto& projection = model.projection;
            read(projection.mean, dim);
            read(projection.rotation, dim * dim);
            const auto finite = [](float v) { return std::isfinite(v); };
            CHECK_ARGUMENT(
                std::all_of(projection.mean.begin(), projection.mean.end(), finite) &&
                    std::all_of(projection.rotation.begin(), projection.rotation.end(), finite),
                "invalid GDAQ projection");
            model.axes.resize(dim);
            projection.scales.reserve(dim);
            for (auto& axis : model.axes) {
                StreamReader::ReadObj(reader, axis.scale);
                StreamReader::ReadObj(reader, axis.shape);
                StreamReader::ReadObj(reader, axis.radius);
                projection.scales.push_back(axis.scale);
            }
            read(model.prefix, dim / 8);
            read(model.leaf, dim / 8);
            read(model.coefficients, 3 * dim);
            CHECK_ARGUMENT(
                std::all_of(model.coefficients.begin(), model.coefficients.end(), finite),
                "invalid GDAQ coefficients");
            Install(std::move(model));
        } else {
            codec_.reset();
            query_projection_ = {};
            model_ = {};
        }
        const auto load = [&](auto& layout) {
            uint64_t bytes = 0;
            StreamReader::ReadObj(reader, bytes);
            CHECK_ARGUMENT(bytes == max_capacity_ * layout.GetCodeSize(),
                           "invalid GDAQ payload size");
            layout.DeserializePayload(reader, bytes);
        };
        load(base_);
        load(tail_);
    }

private:
    // Separate from the capacity lock: HGraph can pin storage while scoring.
    mutable std::shared_mutex update_mutex_;
    std::mutex append_mutex_;

    std::shared_lock<std::shared_mutex>
    LockForRead() const {
        return std::shared_lock<std::shared_mutex>(update_mutex_);
    }

    static constexpr uint32_t kFormat = 0x47444A02;  // GDJ v2

    template <int Count, size_t... I>
    void
    ScoreRowsImpl(const float* q,
                  const InnerIdType* ids,
                  const float* coeff,
                  float bias,
                  float* out,
                  std::index_sequence<I...>) const {
        // A row straddling two blocks owns a temporary copy. Keep the leases
        // alive through the whole vectorized kernel, including partial batches.
        const auto leases = std::array{base_.Acquire(ids[I])...};
        const uint8_t* rows[] = {leases[I].Data()...};
        codec_->template PrefixBatch<Count>(q, rows, coeff, bias, out);
    }

    template <int Count>
    void
    ScoreRows(
        const float* q, const InnerIdType* ids, const float* coeff, float bias, float* out) const {
        ScoreRowsImpl<Count>(q, ids, coeff, bias, out, std::make_index_sequence<Count>{});
    }

    void
    EnsureTrained() const {
        CHECK_ARGUMENT(codec_ != nullptr, "untrained GDAQ model");
    }
    void
    Install(gdaq::Model model) {
        auto codec = std::make_unique<gdaq::JointCodec>(model.axes, model.prefix, model.leaf);
        CHECK_ARGUMENT(codec->BaseSize() == code_size_ && codec->TailSize() == tail_.GetCodeSize(),
                       "incompatible GDAQ budgets");
        gdaq::QueryProjection projection;
        projection.Prepare(model.projection.rotation.data(), dim_);
        query_projection_ = std::move(projection);
        model_ = std::move(model);
        codec_ = std::move(codec);
        implicit_fit_ = false;
    }
    bool implicit_fit_{false};
    uint64_t dim_;
    Allocator* allocator_;
    // Declared before the layouts so their descriptors close first.
    std::unique_ptr<GDAQFileReservation> reservation_;
    FixedLayout<BaseIO> base_;
    FixedLayout<TailIO> tail_;
    gdaq::QueryProjection query_projection_;
    gdaq::Model model_;
    std::unique_ptr<gdaq::JointCodec> codec_;
};

template <typename BaseIO>
FlattenInterfacePtr
MakeGDAQWithTail(const FlattenInterfaceParamPtr& param, const IndexCommonParam& common) {
    const auto& base = param->io_parameter;
    const auto& tail = param->supplement_io_parameter ? param->supplement_io_parameter : base;
    const auto type = tail->GetTypeName();
    if (type == IO_TYPE_VALUE_ASYNC_IO) {
        // Reserve the destination atomically before the backend opens it for writing.
        const auto file = std::dynamic_pointer_cast<AsyncIOParameter>(tail);
        CHECK_ARGUMENT(file && !file->path_.empty(), "missing GDAQ supplement destination");
        auto reservation = std::make_unique<GDAQFileReservation>(file->path_);
        return std::make_shared<GDAQDataCell<BaseIO, AsyncIO>>(
            base, tail, common, std::move(reservation));
    }
    if (type == IO_TYPE_VALUE_BLOCK_MEMORY_IO) {
        return std::make_shared<GDAQDataCell<BaseIO, MemoryBlockIO>>(base, tail, common);
    }
    CHECK_ARGUMENT(type == IO_TYPE_VALUE_MEMORY_IO, "unsupported GDAQ supplement storage");
    return std::make_shared<GDAQDataCell<BaseIO, MemoryIO>>(base, tail, common);
}

inline FlattenInterfacePtr
MakeGDAQDataCell(const FlattenInterfaceParamPtr& param, const IndexCommonParam& common) {
    CHECK_ARGUMENT(common.data_type_ == DataTypes::DATA_TYPE_FLOAT &&
                       common.metric_ == MetricType::METRIC_TYPE_L2SQR && common.dim_ > 0 &&
                       common.dim_ <= 65536 && common.dim_ % 16 == 0,
                   "gdaq requires FP32 L2 and a dimension divisible by 16");
    if (param->io_parameter->GetTypeName() == IO_TYPE_VALUE_BLOCK_MEMORY_IO) {
        return MakeGDAQWithTail<MemoryBlockIO>(param, common);
    }
    CHECK_ARGUMENT(param->io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO,
                   "GDAQ requires an in-memory prefix");
    return MakeGDAQWithTail<MemoryIO>(param, common);
}

}  // namespace vsag
