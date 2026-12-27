// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "common.h"
#include "container_types.h"
#include "simd/pipnn_half_simd.h"
#include "vsag/dataset.h"
#include "vsag_exception.h"

namespace vsag {

// Input precision is independent of the stored token codes and representative graph.
struct MultiVectorInput {
    const MultiVector* fp32;
    const MultiVector16* fp16;
    uint64_t dim;

    MultiVectorInput(const Dataset& data, bool half, int64_t dimension)
        : fp32(data.GetMultiVectors()), fp16(data.GetFloat16MultiVectors()), dim(dimension) {
        CHECK_ARGUMENT(
            half ? fp16 != nullptr && fp32 == nullptr : fp32 != nullptr && fp16 == nullptr,
            "Index requires exactly one multi-vector payload matching dtype");
        CHECK_ARGUMENT(data.GetMultiVectorDim() == dimension,
                       "Input multi-vector dimension mismatch");
    }

    uint32_t
    length(uint64_t doc) const {
        return fp16 == nullptr ? fp32[doc].len_ : fp16[doc].len_;
    }

    void
    validate(uint64_t doc) const {
        CHECK_ARGUMENT(length(doc) > 0, "Multi-vector documents must contain at least one token");
        CHECK_ARGUMENT(
            (fp16 == nullptr ? fp32[doc].vectors_ != nullptr : fp16[doc].vectors_ != nullptr),
            "Multi-vector token buffer must not be null");
        CHECK_ARGUMENT(dim <= static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / length(doc),
                       "Multi-vector token buffer size overflow");
    }

    const float*
    token(uint64_t doc, uint32_t token, float* scratch) const {
        const auto offset = static_cast<uint64_t>(token) * dim;
        if (fp16 == nullptr) {
            return fp32[doc].vectors_ + offset;
        }
        pipnn_half::GetDispatch().decode_fp16(fp16[doc].vectors_ + offset, scratch, dim);
        return scratch;
    }

    MultiVector
    query(Vector<float>& scratch) const {
        validate(0);
        if (fp16 == nullptr) {
            return fp32[0];
        }
        const auto count = length(0);
        scratch.resize(static_cast<uint64_t>(count) * dim);
        pipnn_half::GetDispatch().decode_fp16(
            fp16[0].vectors_, scratch.data(), static_cast<uint64_t>(count) * dim);
        return {count, scratch.data()};
    }
};

}  // namespace vsag
