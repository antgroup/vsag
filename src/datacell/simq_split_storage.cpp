// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#include "simq_split_storage.h"

#include <chrono>
#include <numeric>

#include "common.h"
#include "index_common_param.h"
#include "inner_string_params.h"
#include "io/io_headers.h"
#include "quantization/rabitq_quantization/rabitq_quantizer.h"
#include "simd/fp32_simd.h"

namespace vsag {
namespace {
using Quant = RaBitQuantizer<MetricType::METRIC_TYPE_IP>;
struct SplitTokenComputer {
    std::shared_ptr<Computer<Quant>> computer;
    Vector<float> transformed;
    float raw_norm;
};
struct SplitComputer : ComputerInterface {
    std::vector<SplitTokenComputer> tokens;
};
struct DocumentLocation {
    uint64_t token_offset;
    uint32_t count;
};

template <typename IO>
class SplitStorage final : public SIMQSplitStorage {
public:
    SplitStorage(const IOParamPtr& io_param,
                 const IndexCommonParam& common,
                 const RaBitQSplitConfig& config)
        : allocator_(common.allocator_.get()),
          dim_(common.dim_),
          quant_(dim_,
                 dim_,
                 32,
                 config.TotalBits(),
                 true,
                 false,
                 allocator_,
                 "split",
                 1.9F,
                 config.filter_bits),
          io_(io_param, common),
          filters_(allocator_),
          docs_(allocator_) {
        const bool valid_metric_dim = common.metric_ == MetricType::METRIC_TYPE_IP && dim_ > 0;
        CHECK_ARGUMENT(valid_metric_dim, "SIMQ split storage requires IP and positive dim");
        max_capacity_ = 0;
        code_size_ = dim_ * sizeof(float);
    }

    void
    Train(const void* data, uint64_t count) override {
        validate_tokens(static_cast<const float*>(data), count);
        CHECK_ARGUMENT(quant_.Train(static_cast<const float*>(data), count),
                       "SIMQ RaBitQ training failed");
    }
    bool
    SupportsTokenTrainingRows() const override {
        return false;
    }
    void
    TrainTokenRows(const TrainingRows& /*rows*/) override {
        unsupported();
    }
    void
    InsertFloat16Document(const MultiVector16& /*document*/,
                          InnerIdType /*id*/,
                          float* /*scratch*/) override {
        unsupported();
    }
    ComputerInterfacePtr
    MakeFloat16QueryComputer(const MultiVector16& /*query*/) override {
        unsupported();
    }
    void
    EncodeToken(const float* token, uint8_t* code) const override {
        std::memcpy(code, token, code_size_);
    }
    float
    ComputeTokenCodes(const uint8_t* lhs, const uint8_t* rhs) const override {
        return 1.0F - FP32ComputeIP(reinterpret_cast<const float*>(lhs),
                                    reinterpret_cast<const float*>(rhs),
                                    dim_);
    }
    bool
    Decode(const uint8_t* code, float* token) override {
        std::memcpy(token, code, code_size_);
        return true;
    }
    bool
    Encode(const float* token, uint8_t* code) override {
        EncodeToken(token, code);
        return true;
    }
    uint64_t
    GetQuantizerCodeSize() const override {
        return code_size_;
    }
    std::string
    GetQuantizerName() override {
        return "fp32";
    }
    MetricType
    GetMetricType() override {
        return MetricType::METRIC_TYPE_IP;
    }
    bool
    InMemory() const override {
        return IO::InMemory;
    }
    void
    ExportModel(const FlattenInterfacePtr& /*other*/) const override {
        unsupported();
    }
    float
    ComputePairVectors(InnerIdType /*id1*/, InnerIdType /*id2*/) override {
        unsupported();
    }
    const uint8_t*
    GetCodesById(InnerIdType /*id*/, bool& /*need_release*/) const override {
        unsupported();
    }
    bool
    GetCodesById(InnerIdType /*id*/, uint8_t* /*codes*/) const override {
        unsupported();
    }
    void
    Release(const uint8_t* /*data*/) const override {
    }
    void
    Prefetch(InnerIdType /*id*/) override {
    }

    void
    Resize(InnerIdType capacity) override {
        std::lock_guard lock(mutex_);
        docs_.reserve(capacity);
        max_capacity_ = std::max(max_capacity_, capacity);
    }
    void
    InsertVector(const void* vector, InnerIdType id) override {
        CHECK_ARGUMENT(vector != nullptr, "SIMQ document is null");
        const auto& doc = *static_cast<const MultiVector*>(vector);
        validate_tokens(doc.vectors_, doc.len_);
        std::lock_guard lock(mutex_);
        if (id == std::numeric_limits<InnerIdType>::max()) {
            id = docs_.size();
        }
        CHECK_ARGUMENT(id == docs_.size(), "SIMQ split storage only supports sequential insertion");
        const auto fs = quant_.GetOneBitCodeSize();
        const auto ss = quant_.GetSupplementCodeSize();
        const bool valid_code_sizes = fs != 0 && ss != 0;
        CHECK_ARGUMENT(valid_code_sizes, "SIMQ split code sizes invalid");
        const auto token_offset = filters_.size() / fs;
        const auto max_bytes = static_cast<uint64_t>(PTRDIFF_MAX);
        const bool valid_storage_size =
            token_offset <= max_bytes / fs && doc.len_ <= max_bytes / fs - token_offset &&
            token_offset <= max_bytes / ss && doc.len_ <= max_bytes / ss - token_offset &&
            docs_.size() < std::numeric_limits<InnerIdType>::max();
        CHECK_ARGUMENT(valid_storage_size, "SIMQ split storage size overflow");
        Vector<uint8_t> full(quant_.GetCodeSize(), allocator_);
        Vector<uint8_t> filter(static_cast<uint64_t>(doc.len_) * fs, allocator_);
        Vector<uint8_t> supplement(static_cast<uint64_t>(doc.len_) * ss, allocator_);
        for (uint32_t j = 0; j < doc.len_; ++j) {
            CHECK_ARGUMENT(
                quant_.EncodeOne(doc.vectors_ + static_cast<uint64_t>(j) * dim_, full.data()),
                "SIMQ RaBitQ encode failed");
            quant_.SplitCode(full.data(),
                             filter.data() + static_cast<uint64_t>(j) * fs,
                             supplement.data() + static_cast<uint64_t>(j) * ss);
        }
        // Existing file-backed IO may retain an old, longer logical extent. Start fresh
        // storage at the first insertion, but do not truncate during construction: the
        // instance may be created for deserialization instead of building.
        if (docs_.empty()) {
            io_.Resize(0);
        }
        io_.Write(supplement.data(), supplement.size(), token_offset * ss);
        filters_.insert(filters_.end(), filter.begin(), filter.end());
        docs_.push_back({token_offset, doc.len_});
        total_count_.store(docs_.size(), std::memory_order_release);
        max_capacity_ = std::max(max_capacity_, static_cast<InnerIdType>(docs_.size()));
    }
    void
    BatchInsertVector(const void* vectors, InnerIdType count, InnerIdType* ids) override {
        const bool valid_documents = vectors != nullptr || count == 0;
        CHECK_ARGUMENT(valid_documents, "SIMQ documents are null");
        const auto* docs = static_cast<const MultiVector*>(vectors);
        for (InnerIdType i = 0; i < count; ++i) {
            InsertVector(docs + i,
                         ids != nullptr ? ids[i] : std::numeric_limits<InnerIdType>::max());
        }
    }
    ComputerInterfacePtr
    FactoryComputer(const void* query) override {
        CHECK_ARGUMENT(query != nullptr, "SIMQ query is null");
        const auto& doc = *static_cast<const MultiVector*>(query);
        validate_tokens(doc.vectors_, doc.len_);
        auto computer = std::make_shared<SplitComputer>();
        for (uint32_t j = 0; j < doc.len_; ++j) {
            auto token = quant_.FactoryComputer();
            Vector<float> transformed(dim_, allocator_);
            float raw_norm = 0.0F;
            float mrq_norm_sqr = 0.0F;
            quant_.TransformFusedQuery(doc.vectors_ + static_cast<uint64_t>(j) * dim_,
                                       transformed,
                                       raw_norm,
                                       mrq_norm_sqr);
            quant_.ProcessTransformedFusedQuery(transformed.data(), raw_norm, mrq_norm_sqr, *token);
            computer->tokens.push_back({std::move(token), std::move(transformed), raw_norm});
        }
        return computer;
    }
    void
    QueryLowerBounds(float* bounds,
                     const ComputerInterfacePtr& computer,
                     const InnerIdType* ids,
                     InnerIdType count,
                     QueryContext* /*ctx*/) override {
        const bool valid_bounds_outputs = count == 0 || (bounds != nullptr && ids != nullptr);
        CHECK_ARGUMENT(valid_bounds_outputs, "SIMQ bounds outputs are null");
        const auto& queries = get_computer(computer).tokens;
        std::shared_lock lock(mutex_);
        const auto fs = quant_.GetOneBitCodeSize();
        for (InnerIdType i = 0; i < count; ++i) {
            const auto& doc = get_doc(ids[i]);
            float sum = 0;
            bool valid = true;
            for (const auto& query : queries) {
                float minimum = std::numeric_limits<float>::max();
                for (uint32_t j = 0; j < doc.count; ++j) {
                    float estimate;
                    float bound;
                    const auto* filter = filters_.data() + (doc.token_offset + j) * fs;
                    const bool computed =
                        quant_.NeedsStableSplitIP(query.raw_norm, filter)
                            ? quant_.ComputeStableSplitIP(
                                  query.transformed.data(), query.raw_norm, filter, nullptr, &bound)
                            : quant_.ComputeDistWithOneBitLowerBound(
                                  *query.computer, filter, &estimate, &bound);
                    if (!computed || !IsFiniteRaBitQValue(bound) ||
                        bound == std::numeric_limits<float>::max()) {
                        valid = false;
                        break;
                    }
                    minimum = std::min(minimum, bound);
                }
                if (!valid) {
                    break;
                }
                sum += minimum;
            }
            bounds[i] =
                valid && IsFiniteRaBitQValue(sum) ? sum : -std::numeric_limits<float>::max();
        }
    }
    void
    Query(float* distances,
          const ComputerInterfacePtr& computer,
          const InnerIdType* ids,
          InnerIdType count,
          QueryContext* ctx) override {
        if (count == 0) {
            return;
        }
        const bool valid_query_outputs = distances != nullptr && ids != nullptr;
        CHECK_ARGUMENT(valid_query_outputs, "SIMQ query outputs are null");
        const auto& queries = get_computer(computer).tokens;
        std::shared_lock lock(mutex_);
        const auto ss = quant_.GetSupplementCodeSize();
        const auto fs = quant_.GetOneBitCodeSize();
        const auto start = std::chrono::steady_clock::now();
        std::vector<InnerIdType> order(count);
        std::iota(order.begin(), order.end(), 0);
        for (InnerIdType i = 0; i < count; ++i) {
            get_doc(ids[i]);
        }
        std::sort(order.begin(), order.end(), [&](auto a, auto b) {
            return docs_[ids[a]].token_offset < docs_[ids[b]].token_offset;
        });
        std::vector<uint64_t> sizes(count);
        std::vector<uint64_t> offsets(count);
        uint64_t bytes = 0;
        for (InnerIdType i = 0; i < count; ++i) {
            const auto& doc = docs_[ids[order[i]]];
            sizes[i] = static_cast<uint64_t>(doc.count) * ss;
            offsets[i] = doc.token_offset * ss;
            CHECK_ARGUMENT(sizes[i] <= std::numeric_limits<uint64_t>::max() - bytes,
                           "SIMQ batch size overflow");
            bytes += sizes[i];
        }
        Vector<uint8_t> data(bytes, allocator_);
        CHECK_ARGUMENT(io_.MultiRead(data.data(), sizes.data(), offsets.data(), count),
                       "SIMQ supplement MultiRead failed");
        const auto after_io = std::chrono::steady_clock::now();
        const auto width = queries.size() >= 4 && quant_.SupportsSplitQuery4() ? 4U : 1U;
        uint64_t cursor = 0;
        for (InnerIdType i = 0; i < count; ++i) {
            const auto& doc = docs_[ids[order[i]]];
            float sum = 0;
            for (uint64_t q = 0; q < queries.size();) {
                const auto n = queries.size() - q >= width ? width : 1U;
                Computer<Quant>* computers[4];
                float minimum[4];
                for (uint32_t r = 0; r < n; ++r) {
                    computers[r] = queries[q + r].computer.get();
                    minimum[r] = std::numeric_limits<float>::max();
                }
                for (uint32_t j = 0; j < doc.count; ++j) {
                    const auto* filter = filters_.data() + (doc.token_offset + j) * fs;
                    const auto* supplement = data.data() + cursor + static_cast<uint64_t>(j) * ss;
                    bool stable[4];
                    bool batch = n == 4;
                    for (uint32_t r = 0; r < n; ++r) {
                        stable[r] = quant_.NeedsStableSplitIP(queries[q + r].raw_norm, filter);
                        batch = batch && !stable[r];
                    }
                    float distances4[4];
                    if (batch) {
                        batch =
                            quant_.ComputeSplitQuery4(computers, filter, supplement, distances4);
                    }
                    for (uint32_t r = 0; r < n; ++r) {
                        const auto& query = queries[q + r];
                        auto* out = distances4 + r;
                        const bool computed =
                            batch ||
                            (stable[r] ? quant_.ComputeStableSplitIP(query.transformed.data(),
                                                                     query.raw_norm,
                                                                     filter,
                                                                     supplement,
                                                                     out)
                                       : quant_.ComputeDistWithSplitCode(
                                             *computers[r], filter, supplement, out));
                        const bool valid_distance = computed && IsFiniteRaBitQValue(*out);
                        CHECK_ARGUMENT(valid_distance, "SIMQ split distance failed");
                        minimum[r] = std::min(minimum[r], *out);
                    }
                }
                for (uint32_t r = 0; r < n; ++r) {
                    sum += minimum[r];
                }
                q += n;
            }
            CHECK_ARGUMENT(IsFiniteRaBitQValue(sum), "SIMQ document distance overflow");
            distances[order[i]] = sum;
            cursor += sizes[i];
        }
        if (ctx != nullptr && ctx->stats != nullptr) {
            const auto end = std::chrono::steady_clock::now();
            ctx->stats->mv_io_time_ms.fetch_add(
                std::chrono::duration_cast<std::chrono::milliseconds>(after_io - start).count());
            ctx->stats->mv_compute_time_ms.fetch_add(
                std::chrono::duration_cast<std::chrono::milliseconds>(end - after_io).count());
            ctx->stats->mv_candidate_count.fetch_add(count);
            ctx->stats->mv_io_bytes.fetch_add(bytes);
            ctx->stats->AddDistance(DistanceEvaluationPhase::RERANK, "rabitq", count);
        }
    }
    void
    Serialize(StreamWriter& writer) override {
        std::shared_lock lock(mutex_);
        FlattenInterface::Serialize(writer);
        quant_.Serialize(writer);
        StreamWriter::WriteVector(writer, filters_);
        StreamWriter::WriteObj(writer, static_cast<uint64_t>(docs_.size()));
        for (const auto& doc : docs_) {
            StreamWriter::WriteObj(writer, doc.count);
        }
        io_.Serialize(writer);
    }
    void
    Deserialize(LvalueOrRvalue<StreamReader> reader) override {
        std::lock_guard lock(mutex_);
        FlattenInterface::Deserialize(reader);
        CHECK_ARGUMENT(code_size_ == dim_ * sizeof(float), "SIMQ split dimension mismatch");
        quant_.DeserializeChecked(reader);
        StreamReader::ReadVector(reader, filters_);
        uint64_t count;
        StreamReader::ReadObj(reader, count);
        CHECK_ARGUMENT(count == total_count_.load(), "SIMQ split doc count mismatch");
        docs_.resize(count);
        uint64_t offset = 0;
        for (auto& doc : docs_) {
            StreamReader::ReadObj(reader, doc.count);
            const bool valid_document_count =
                doc.count > 0 && doc.count <= std::numeric_limits<uint64_t>::max() - offset;
            CHECK_ARGUMENT(valid_document_count, "SIMQ split invalid document count");
            doc.token_offset = offset;
            offset += doc.count;
        }
        io_.Deserialize(reader);
        const auto fs = quant_.GetOneBitCodeSize();
        const auto ss = quant_.GetSupplementCodeSize();
        const bool valid_payload_size = fs != 0 && ss != 0 && filters_.size() % fs == 0 &&
                                        filters_.size() / fs == offset && io_.Size() % ss == 0 &&
                                        io_.Size() / ss == offset;
        CHECK_ARGUMENT(valid_payload_size, "SIMQ split payload size mismatch");
    }
    uint64_t
    GetMemoryUsage() const override {
        return sizeof(*this) + filters_.capacity() + docs_.capacity() * sizeof(DocumentLocation) +
               io_.GetMemoryUsage();
    }

private:
    void
    validate_tokens(const float* values, uint64_t count) const {
        const bool valid_token_input =
            values != nullptr && count > 0 &&
            count <= static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / dim_;
        CHECK_ARGUMENT(valid_token_input, "SIMQ token input is empty or too large");
        // A trained centroid is a mean of validated tokens, and rotation preserves norms.
        // Centering can therefore double the norm (quadruple its square). Native
        // RaBitQ also multiplies two residual norms, applies a factor of two, and
        // divides by an estimated correlation whose magnitude can be as low as
        // 1e-5. Keep ample headroom for these intermediates and float roundoff.
        constexpr double max_norm_sqr = std::numeric_limits<float>::max() / (1U << 24U);
        for (uint64_t i = 0; i < count; ++i) {
            double norm_sqr = 0;
            for (uint64_t j = 0; j < dim_; ++j) {
                const float value = values[i * dim_ + j];
                CHECK_ARGUMENT(IsFiniteRaBitQValue(value), "SIMQ token contains nonfinite input");
                norm_sqr += static_cast<double>(value) * value;
            }
            CHECK_ARGUMENT(norm_sqr <= max_norm_sqr, "SIMQ token norm overflow");
        }
    }
    [[noreturn]] static void
    unsupported() {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "SIMQ split storage does not support this operation");
    }
    const DocumentLocation&
    get_doc(InnerIdType id) const {
        CHECK_ARGUMENT(id < docs_.size(), "SIMQ split document ID out of range");
        return docs_[id];
    }
    const SplitComputer&
    get_computer(const ComputerInterfacePtr& computer) const {
        const auto* result = dynamic_cast<const SplitComputer*>(computer.get());
        CHECK_ARGUMENT(result != nullptr, "SIMQ split computer mismatch");
        return *result;
    }
    Allocator* allocator_;
    uint64_t dim_;
    Quant quant_;
    IO io_;
    Vector<uint8_t> filters_;
    Vector<DocumentLocation> docs_;
};
}  // namespace

std::shared_ptr<SIMQSplitStorage>
MakeSIMQSplitStorage(const IOParamPtr& io_param,
                     const IndexCommonParam& common,
                     const RaBitQSplitConfig& config) {
    CHECK_ARGUMENT(io_param != nullptr, "SIMQ split IO parameter is required");
    const auto name = io_param->GetTypeName();
    if (name == IO_TYPE_VALUE_MEMORY_IO) {
        return std::make_shared<SplitStorage<MemoryIO>>(io_param, common, config);
    }
    if (name == IO_TYPE_VALUE_BLOCK_MEMORY_IO) {
        return std::make_shared<SplitStorage<MemoryBlockIO>>(io_param, common, config);
    }
    if (name == IO_TYPE_VALUE_BUFFER_IO) {
        return std::make_shared<SplitStorage<BufferIO>>(io_param, common, config);
    }
    if (name == IO_TYPE_VALUE_ASYNC_IO) {
        return std::make_shared<SplitStorage<AsyncIO>>(io_param, common, config);
    }
    throw VsagException(ErrorType::INVALID_ARGUMENT, "unsupported SIMQ split IO type");
}
}  // namespace vsag
