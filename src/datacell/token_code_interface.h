// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>

#include "quantization/computer.h"
#include "typing.h"
#include "vsag/dataset.h"

namespace vsag {

class TrainingRows;

// Optional multi-vector token capability. Both encoded operands must belong
// to the same owning data cell's quantizer/model. The owning shared_ptr keeps
// this interface alive throughout a build or incremental update.
class TokenCodeInterface {
public:
    virtual ~TokenCodeInterface() = default;
    virtual void
    EncodeToken(const float* token, uint8_t* code) const = 0;
    virtual bool
    SupportsTokenTrainingRows() const = 0;
    virtual void
    TrainTokenRows(const TrainingRows& rows) = 0;
    virtual ComputerInterfacePtr
    MakeFloat16QueryComputer(const MultiVector16& query) = 0;
    // scratch holds at least one decoded token (the data cell dimension).
    virtual void
    InsertFloat16Document(const MultiVector16& document, InnerIdType id, float* scratch) = 0;
    virtual float
    ComputeTokenCodes(const uint8_t* lhs, const uint8_t* rhs) const = 0;
};

}  // namespace vsag
