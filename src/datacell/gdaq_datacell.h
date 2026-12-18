// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <utility>

#include "flatten_interface.h"
#include "io/io_headers.h"
#include "layout/fixed_layout.h"
#include "quantization/gdaq/gdaq_parameter.h"
#include "quantization/gdaq/query_projection.h"
#include "quantization/gdaq/trainer.h"

namespace vsag {

template <typename BaseIO, typename TailIO>
class GDAQDataCell final : public FlattenInterface {
    struct Computer final : ComputerInterface {
        std::vector<float> coordinates;
        float bias{0};
    };

public:
    GDAQDataCell(const IOParamPtr& base, const IOParamPtr& tail, const IndexCommonParam& common)
        : dim_(common.dim_),
          allocator_(common.allocator_.get()),
          base_(dim_ * 10 / 32, base, common),
          tail_(dim_ / 2, tail, common) {
        code_size_ = base_.GetCodeSize();
        max_capacity_ = 0;
    }

    void
    Train(const void* data, uint64_t count) override {
        if (codec_) {
            return;
        }
        CHECK_ARGUMENT(data != nullptr && count >= 2, "gdaq_j needs at least two training rows");
        const auto* x = static_cast<const float*>(data);
        const auto rows = std::min<uint64_t>(131072, count);
        const auto offset = count >= rows + 32768 ? rows : 0;
        Install(
            gdaq::Train(x, rows, dim_, x + offset * dim_, std::min<uint64_t>(32768, count), count));
    }

    ComputerInterfacePtr
    FactoryComputer(const void* query) override {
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
        QueryWithDistanceLowerBound(out, nullptr, c, ids, n, ctx);
    }

    void
    QueryWithDistanceLowerBound(float* out,
                                float* bounds,
                                const ComputerInterfacePtr& c,
                                const InnerIdType* ids,
                                InnerIdType n,
                                QueryContext*) override {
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
            for (InnerIdType j = 0; j < n; ++j) {
                bounds[j] = out[j] - 0.004F * std::sqrt(out[j]);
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
        Vector<uint8_t> buf(n * tail_.GetCodeSize(), alloc);
        if (!tail_.MultiRead(ids, n, buf.data(), alloc)) {
            throw VsagException(ErrorType::INTERNAL_ERROR, "GDAQ supplement read failed");
        }
        for (InnerIdType i = 0; i < n; ++i) {
            auto row = base_.Acquire(ids[i]);
            out[i] =
                codec_->template Score<true>(q, row.Data(), buf.data() + i * tail_.GetCodeSize());
        }
    }

    void
    Resize(InnerIdType capacity) override {
        std::unique_lock lock(mutex_);
        if (capacity > max_capacity_) {
            base_.Resize(capacity);
            tail_.Resize(capacity);
            max_capacity_ = capacity;
        }
    }

    void
    InsertVector(const void* data, InnerIdType id) override {
        BatchInsertVector(data, 1, id == std::numeric_limits<InnerIdType>::max() ? nullptr : &id);
    }

    void
    BatchInsertVector(const void* data, InnerIdType n, InnerIdType* ids) override {
        EnsureTrained();
        const auto* input = static_cast<const float*>(data);
        const uint64_t start = TotalCount();
        const uint64_t end = ids && n ? uint64_t(*std::max_element(ids, ids + n)) + 1 : start + n;
        CHECK_ARGUMENT(end <= std::numeric_limits<InnerIdType>::max(), "GDAQ row id overflow");
        Resize(end);
        const uint64_t batch = std::min<uint64_t>(512, n);
        std::vector<float> z(batch * dim_);
        std::vector<uint8_t> high(batch * code_size_), low(batch * tail_.GetCodeSize());
        for (uint64_t i = 0; i < n; i += batch) {
            const auto rows = std::min<uint64_t>(batch, n - i);
            model_.projection.Project(input + i * dim_, rows, z.data(), true);
            for (uint64_t j = 0; j < rows; ++j) {
                auto* prefix = high.data() + j * code_size_;
                auto* suffix = low.data() + j * tail_.GetCodeSize();
                codec_->Encode(z.data() + j * dim_, prefix, suffix);
                if (ids) {
                    base_.Write(ids[i + j], prefix);
                    tail_.Write(ids[i + j], suffix);
                }
            }
            if (!ids) {
                base_.WriteRange(start + i, high.data(), rows);
                tail_.WriteRange(start + i, low.data(), rows);
            }
        }
        auto previous = TotalCount();
        while (previous < end && !total_count_.compare_exchange_weak(previous, end)) {
        }
    }

    float
    ComputePairVectors(InnerIdType a, InnerIdType b) override {
        auto lhs = base_.Acquire(a);
        auto rhs = base_.Acquire(b);
        std::vector<float> q(dim_);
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
    Prefetch(InnerIdType id) override {
        base_.Prefetch(id, std::min<uint64_t>(128, code_size_));
    }
    std::string
    GetQuantizerName() override {
        return QUANTIZATION_TYPE_VALUE_GDAQ_J;
    }
    MetricType
    GetMetricType() override {
        return MetricType::METRIC_TYPE_L2SQR;
    }
    const uint8_t*
    GetCodesById(InnerIdType id, bool& release) const override {
        return base_.Read(id, release);
    }
    bool
    GetCodesById(InnerIdType id, uint8_t* out) const override {
        return base_.Read(id, out);
    }
    void
    Release(const uint8_t* p) const override {
        base_.Release(p);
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
        base_.Serialize(writer);
        tail_.Serialize(writer);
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
        query_projection_.Prepare(model.projection.rotation.data(), dim_);
        model_ = std::move(model);
        codec_ = std::move(codec);
    }
    uint64_t dim_;
    Allocator* allocator_;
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
        return std::make_shared<GDAQDataCell<BaseIO, AsyncIO>>(base, tail, common);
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
                   "gdaq_j requires FP32 L2 and a dimension divisible by 16");
    if (param->io_parameter->GetTypeName() == IO_TYPE_VALUE_BLOCK_MEMORY_IO) {
        return MakeGDAQWithTail<MemoryBlockIO>(param, common);
    }
    CHECK_ARGUMENT(param->io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO,
                   "GDAQ requires an in-memory prefix");
    return MakeGDAQWithTail<MemoryIO>(param, common);
}

}  // namespace vsag
