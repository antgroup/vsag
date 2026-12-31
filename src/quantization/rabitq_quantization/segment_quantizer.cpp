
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

#include "segment_quantizer.h"

#include <cmath>

#include "impl/transform/fht_kac_rotate_transformer.h"
#include "simd/rabitq_simd.h"

namespace vsag {
namespace {

// One independent stage at a time. SIMD may process different elements together,
// but must never regroup additions across butterfly stages.
void
ordered_fht(float* data, uint64_t dim) {
    for (uint64_t step = 1; step < dim; step *= 2) {
        RotateOp(data, 0, static_cast<int>(dim), static_cast<int>(step));
    }
}

// Some v1 snapshots were built with a fast-math AVX-512 transform that evaluated
// (a-b) + (c-d) as ((a-b)-d)+c inside 256-element register blocks. Recover that
// order on any CPU, only for geometric bounds and only after checking the saved CRC.
void
legacy_fht(float* data, uint64_t dim) {
    constexpr uint64_t lanes = 16;
    constexpr uint64_t block = lanes * lanes;
    for (uint64_t i = 0; i < dim; i += lanes) {
        ordered_fht(data + i, lanes);
    }
    for (uint64_t i = 0; i < dim; i += block) {
        // Complete the difference branch of two stages, leaving the two sums
        // for the next stage. Each column is independent.
        const auto combine = [base = data + i](uint64_t first, uint64_t stride) {
            for (uint64_t j = 0; j < lanes; ++j) {
                auto* col = base + first * lanes + j;
                const auto step = stride * lanes;
                const float a = col[0];
                const float b = col[step];
                const float c = col[2 * step];
                const float d = col[3 * step];
                col[0] = a + b;
                col[step] = ((a - b) - d) + c;
                col[2 * step] = c + d;
                col[3 * step] = ((a - b) - c) + d;
            }
        };
        for (uint64_t j = 0; j < lanes; j += 4) {
            combine(j, 1);
        }
        combine(0, 2);
        combine(8, 2);
        for (auto j : {0, 1, 3}) {
            combine(j, 4);
        }
        for (auto j : {0, 1, 2, 3, 6}) {
            auto* row = data + i + j * lanes;
            for (uint64_t k = 0; k < lanes; ++k) {
                const float a = row[k];
                const float b = row[k + 8 * lanes];
                row[k] = a + b;
                row[k + 8 * lanes] = a - b;
            }
        }
    }
    for (uint64_t step = block; step < dim; step *= 2) {
        RotateOp(data, 0, static_cast<int>(dim), static_cast<int>(step));
    }
}

float
read_float(const uint8_t* bytes) {
    float value;
    std::memcpy(&value, bytes, sizeof(value));
    return value;
}

float
estimate_l2(float base, float query, float dot, float error) {
    return base * base + query * query - (2.0F * base * query) * (dot / error);
}

}  // namespace

SegmentQuantizer::SegmentQuantizer(int dim, Allocator* allocator)
    : RaBitQuantizer<>(dim, dim, 32, 1, true, false, allocator) {
    inv_sqrt_d_ = static_cast<float>(1.0 / std::sqrt(static_cast<double>(dim)));
}

void
SegmentQuantizer::DecodeCenter(const uint8_t* code,
                               float* output,
                               float* scratch,
                               Decoder decoder) const {
    const float norm = read_float(code + offset_norm_);
    for (uint64_t d = 0; d < original_dim_; ++d) {
        const auto sign = (code[d / 8] >> (d % 8)) & 1U;
        scratch[d] = std::fma(sign != 0 ? inv_sqrt_d_ : -inv_sqrt_d_, norm, centroid_[d]);
    }
    const bool legacy = decoder == Decoder::LEGACY_AVX512 and original_dim_ >= 256;
    static_cast<const FhtKacRotator&>(*rom_).InverseTransformWith(
        scratch, output, legacy ? legacy_fht : ordered_fht);
}

void
SegmentQuantizer::RotateQuery(const float* query, float* rotated) const {
    static_cast<const FhtKacRotator&>(*rom_).TransformWith(query, rotated, ordered_fht);
}

float
SegmentQuantizer::NormalizeQuery(const float* rotated, float* normalized) const {
    // Use fixed lanes so reduction order is independent of SIMD width.
    constexpr uint64_t width = 16;
    float sums[width]{};
    uint64_t d = 0;
    for (; d + width <= original_dim_; d += width) {
        for (uint64_t i = 0; i < width; ++i) {
            const auto value = rotated[d + i] - centroid_[d + i];
            normalized[d + i] = value;
            sums[i] += value * value;
        }
    }
    for (uint64_t step = width / 2; step > 0; step /= 2) {
        for (uint64_t i = 0; i < step; ++i) {
            sums[i] += sums[i + step];
        }
    }
    float squared = sums[0];
    for (; d < original_dim_; ++d) {
        const auto value = rotated[d] - centroid_[d];
        normalized[d] = value;
        squared += value * value;
    }
    const float norm = squared < 1e-5F ? 1.0F : std::sqrt(squared);
    const float inverse = 1.0F / norm;
    for (uint64_t i = 0; i < original_dim_; ++i) {
        normalized[i] *= inverse;
    }
    return norm;
}

void
SegmentQuantizer::ComputePackedBinaryBlock(const float* normalized,
                                           float norm,
                                           const uint8_t* block,
                                           float* distances) const {
    constexpr auto batch = FASTSCAN_BATCH_SIZE;
    float ips[batch];
    const auto kernel = RaBitQFloatBinaryIPBatch32 != nullptr ? RaBitQFloatBinaryIPBatch32
                                                              : generic::RaBitQFloatBinaryIPBatch32;
    kernel(normalized, block, original_dim_, inv_sqrt_d_, ips);
    const auto* metadata = block + (original_dim_ / 8) * batch;
    float norms[batch];
    float errors[batch];
    std::memcpy(norms, metadata, sizeof(norms));
    std::memcpy(errors, metadata + sizeof(norms), sizeof(errors));
    for (uint64_t i = 0; i < batch; ++i) {
        distances[i] = estimate_l2(norms[i], norm, ips[i], errors[i]);
    }
}

float
SegmentQuantizer::ComputeTailDistance(const float* normalized,
                                      float norm,
                                      const uint8_t* code) const {
    const bool signed_bits = inv_sqrt_d_ >= 1e-3F;
    float dot = 0;
    for (uint64_t d = 0; d < original_dim_; ++d) {
        const auto bit = (code[d / 8] >> (d % 8)) & 1U;
        const float weight =
            signed_bits ? (bit != 0 ? inv_sqrt_d_ : -inv_sqrt_d_) : static_cast<float>(bit);
        dot += normalized[d] * weight;
    }
    float error = read_float(code + offset_error_);
    if (std::abs(error) < 1e-5F) {
        error = error >= 0.0F ? 1.0F : -1.0F;
    }
    return estimate_l2(read_float(code + offset_norm_), norm, dot, error);
}

}  // namespace vsag
