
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

#include "flatten_interface.h"
#include "io/memory_block_io/memory_block_io.h"
#include "layout/variable_record_layout.h"
#include "quantization/multi_vector_computer.h"
#include "quantization/quantizer.h"
#include "token_code_interface.h"
#include "typing.h"
#include "vsag/dataset.h"

namespace vsag {

template <typename QuantTmpl, typename IOTmpl>
class MultiVectorDataCell : public FlattenInterface, public TokenCodeInterface {
public:
    MultiVectorDataCell() = default;

private:
    template <typename Document>
    void
    insert_document(const Document& document, InnerIdType idx, float* scratch);

public:
    MultiVectorDataCell(const QuantizerParamPtr& quantization_param,
                        const IOParamPtr& io_param,
                        const IndexCommonParam& common_param);

    void
    Query(float* result_dists,
          const ComputerInterfacePtr& computer,
          const InnerIdType* idx,
          InnerIdType id_count,
          QueryContext* ctx = nullptr) override;

    ComputerInterfacePtr
    FactoryComputer(const void* query) override;

    bool
    Decode(const uint8_t* codes, float* vector) override {
        this->quantizer_->DecodeOne(codes, vector);
        return true;
    }

    void
    EncodeToken(const float* token, uint8_t* code) const override {
        CHECK_ARGUMENT(this->quantizer_->EncodeOne(token, code),
                       "multi-vector token encoding failed");
    }

    float
    ComputeTokenCodes(const uint8_t* lhs, const uint8_t* rhs) const override {
        return this->quantizer_->Compute(lhs, rhs);
    }

    bool
    Encode(const float* vector, uint8_t* codes) override {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "Encode is not supported for MultiVectorDataCell");
    }

    float
    ComputePairVectors(InnerIdType id1, InnerIdType id2) override {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "ComputePairVectors is not supported for MultiVectorDataCell");
    }

    void
    Train(const void* data, uint64_t count) override;

    void
    InsertVector(const void* vector, InnerIdType idx) override;

    bool
    SupportsTokenTrainingRows() const override;
    void
    TrainTokenRows(const TrainingRows& rows) override;
    ComputerInterfacePtr
    MakeFloat16QueryComputer(const MultiVector16& query) override;
    void
    InsertFloat16Document(const MultiVector16& document, InnerIdType id, float* scratch) override;

    void
    BatchInsertVector(const void* vectors, InnerIdType count, InnerIdType* idx_vec) override;

    void
    Resize(InnerIdType new_capacity) override;

    void
    Prefetch(InnerIdType id) override {
    }

    void
    ExportModel(const FlattenInterfacePtr& other) const override {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "ExportModel is not supported for MultiVectorDataCell");
    }

    [[nodiscard]] std::string
    GetQuantizerName() override;

    [[nodiscard]] uint64_t
    GetQuantizerCodeSize() const override {
        return this->quantizer_->GetCodeSize();
    }

    [[nodiscard]] MetricType
    GetMetricType() override;

    [[nodiscard]] const uint8_t*
    GetCodesById(InnerIdType id, bool& need_release) const override;

    void
    Release(const uint8_t* data) const override;

    [[nodiscard]] bool
    InMemory() const override;

    void
    Flush() override {
        // Commit the payload before callers publish split state or merged
        // labels; in-memory payload IOs no-op.
        layout_.Payload().Flush();
    }

    bool
    GetCodesById(InnerIdType id, uint8_t* codes) const override {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "fixed-length GetCodesById is not supported for MultiVectorDataCell");
    }

    void
    Serialize(StreamWriter& writer) override;

    void
    Deserialize(LvalueOrRvalue<StreamReader> reader) override;

    uint64_t
    GetMemoryUsage() const override;

private:
    std::shared_ptr<Quantizer<QuantTmpl>> quantizer_{nullptr};

    Allocator* const allocator_{nullptr};
    VariableRecordLayout<HeaderLengthLocationPolicy, MemoryBlockIO, IOTmpl> layout_{};

    uint32_t multi_vector_dim_{0};
    MetricType metric_{MetricType::METRIC_TYPE_L2SQR};

    // Per-doc token count cache, populated during InsertVector (Build / incremental Add)
    // and rebuilt during Deserialize via batched MultiRead. Allows Query to skip the
    // io_->MultiRead that would otherwise fetch the 4-byte token count from disk for
    // every candidate, eliminating one io_submit + io_getevents round trip per query.
    Vector<uint32_t> token_counts_{allocator_};
};

}  // namespace vsag

#include "multi_vector_datacell.inl"
