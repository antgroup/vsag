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

#include "half_precision_quantizer.h"

#include <cstring>
#include <type_traits>

#include "simd/normalize.h"
#include "typing.h"
#include "utils/float_utils.h"
#include "utils/half_input.h"
#include "vsag_exception.h"

namespace vsag {

template <typename Format, MetricType metric>
HalfPrecisionQuantizer<Format, metric>::HalfPrecisionQuantizer(int dim, Allocator* allocator)
    : Quantizer<HalfPrecisionQuantizer<Format, metric>>(dim, allocator) {
    this->code_size_ = dim * 2;
    this->query_code_size_ = this->code_size_;
    this->metric_ = metric;
}

template <typename Format, MetricType metric>
HalfPrecisionQuantizer<Format, metric>::HalfPrecisionQuantizer(
    const HalfPrecisionQuantizerParameter<Format>& param, const IndexCommonParam& common_param)
    : HalfPrecisionQuantizer<Format, metric>(common_param.dim_, common_param.allocator_.get()) {
}

template <typename Format, MetricType metric>
HalfPrecisionQuantizer<Format, metric>::HalfPrecisionQuantizer(const QuantizerParamPtr& param,
                                                               const IndexCommonParam& common_param)
    : HalfPrecisionQuantizer<Format, metric>(common_param.dim_, common_param.allocator_.get()) {
    if (param && param->GetTypeName() != Format::TYPE_NAME) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "Parameter type mismatch: expected " + std::string(Format::TYPE_NAME) +
                                " but got " + param->GetTypeName());
    }
}

template <typename Format, MetricType metric>
bool
HalfPrecisionQuantizer<Format, metric>::TrainImpl(const float* data, uint64_t count) {
    this->is_trained_ = true;
    return data != nullptr;
}

template <typename Format, MetricType metric>
bool
HalfPrecisionQuantizer<Format, metric>::EncodeOneImpl(const float* data, uint8_t* codes) const {
    auto* codes_half = reinterpret_cast<uint16_t*>(codes);
    if constexpr (metric == MetricType::METRIC_TYPE_COSINE) {
        Vector<float> tmp(this->dim_, this->allocator_);
        Normalize(data, tmp.data(), this->dim_);
        for (uint64_t i = 0; i < this->dim_; ++i) {
            codes_half[i] = Format::FloatToHalf(tmp[i]);
        }
    } else {
        for (uint64_t i = 0; i < this->dim_; ++i) {
            codes_half[i] = Format::FloatToHalf(data[i]);
        }
    }
    return true;
}

template <typename Format, MetricType metric>
bool
HalfPrecisionQuantizer<Format, metric>::EncodeOneHalf(const uint16_t* data, uint8_t* codes) const {
    if constexpr (metric == MetricType::METRIC_TYPE_COSINE) {
        Vector<float> values(this->dim_, this->allocator_);
        for (uint64_t i = 0; i < this->dim_; ++i) {
            if constexpr (std::is_same_v<Format, FP16Format>) {
                values[i] = half_input::FP16ToFloat(data[i]);
            } else {
                values[i] = Format::HalfToFloat(data[i]);
            }
        }
        return this->EncodeOneImpl(values.data(), codes);
    } else {
        std::memcpy(codes, data, this->code_size_);
        return true;
    }
}

template <typename Format, MetricType metric>
bool
HalfPrecisionQuantizer<Format, metric>::EncodeBatchHalf(const uint16_t* data,
                                                        uint8_t* codes,
                                                        uint64_t count) const {
    for (uint64_t i = 0; i < count; ++i) {
        if (!this->EncodeOneHalf(data + i * this->dim_, codes + i * this->code_size_)) {
            return false;
        }
    }
    return true;
}

template <typename Format, MetricType metric>
void
HalfPrecisionQuantizer<Format, metric>::ProcessQueryHalf(
    const uint16_t* query, Computer<HalfPrecisionQuantizer<Format, metric>>& computer) const {
    try {
        if (computer.buf_ == nullptr) {
            computer.buf_ =
                reinterpret_cast<uint8_t*>(this->allocator_->Allocate(this->query_code_size_));
        }
        this->EncodeOneHalf(query, computer.buf_);
    } catch (const std::bad_alloc& e) {
        throw VsagException(
            ErrorType::NO_ENOUGH_MEMORY, "bad alloc when init computer buf", e.what());
    }
}

template <typename Format, MetricType metric>
bool
HalfPrecisionQuantizer<Format, metric>::DecodeOneImpl(const uint8_t* codes, float* data) {
    const auto* codes_half = reinterpret_cast<const uint16_t*>(codes);
    for (uint64_t d = 0; d < this->dim_; d++) {
        if constexpr (std::is_same_v<Format, FP16Format>) {
            // Keep the legacy storage decoder's bit mapping, including exponent
            // 0 and 31. Unlike native FP16 input, these codes are not decoded
            // with IEEE half semantics. Inline the conversion for vectorization.
            const uint32_t bits = codes_half[d];
            const uint32_t sign = (bits & 0x8000U) << 16U;
            const uint32_t exponent = ((bits & 0x7c00U) + (112U << 10U)) << 13U;
            const uint32_t mantissa = (bits & 0x03ffU) << 13U;
            data[d] = BitCast<float>(sign | exponent | mantissa);
        } else {
            data[d] = Format::HalfToFloat(codes_half[d]);
        }
    }
    return true;
}

template <typename Format, MetricType metric>
float
HalfPrecisionQuantizer<Format, metric>::ComputeImpl(const uint8_t* codes1,
                                                    const uint8_t* codes2) const {
    if constexpr (metric == MetricType::METRIC_TYPE_L2SQR) {
        return Format::ComputeL2Sqr(codes1, codes2, this->dim_);
    } else if constexpr (metric == MetricType::METRIC_TYPE_IP or
                         metric == MetricType::METRIC_TYPE_COSINE) {
        return 1 - Format::ComputeIP(codes1, codes2, this->dim_);
    } else {
        throw VsagException(ErrorType::INTERNAL_ERROR, "unsupported metric type");
    }
}

template <typename Format, MetricType metric>
void
HalfPrecisionQuantizer<Format, metric>::ProcessQueryImpl(
    const float* query, Computer<HalfPrecisionQuantizer<Format, metric>>& computer) const {
    try {
        if (computer.buf_ == nullptr) {
            computer.buf_ =
                reinterpret_cast<uint8_t*>(this->allocator_->Allocate(this->query_code_size_));
        }
        this->EncodeOneImpl(query, computer.buf_);
    } catch (const std::bad_alloc& e) {
        throw VsagException(
            ErrorType::NO_ENOUGH_MEMORY, "bad alloc when init computer buf", e.what());
    }
}

template <typename Format, MetricType metric>
void
HalfPrecisionQuantizer<Format, metric>::ComputeDistImpl(
    Computer<HalfPrecisionQuantizer<Format, metric>>& computer,
    const uint8_t* codes,
    float* dists) const {
    dists[0] = this->ComputeImpl(computer.buf_, codes);
}

template class HalfPrecisionQuantizer<FP16Format, MetricType::METRIC_TYPE_L2SQR>;
template class HalfPrecisionQuantizer<FP16Format, MetricType::METRIC_TYPE_IP>;
template class HalfPrecisionQuantizer<FP16Format, MetricType::METRIC_TYPE_COSINE>;
template class HalfPrecisionQuantizer<BF16Format, MetricType::METRIC_TYPE_L2SQR>;
template class HalfPrecisionQuantizer<BF16Format, MetricType::METRIC_TYPE_IP>;
template class HalfPrecisionQuantizer<BF16Format, MetricType::METRIC_TYPE_COSINE>;

}  // namespace vsag
