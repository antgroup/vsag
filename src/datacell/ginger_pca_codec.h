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

#include <cstdint>

#include "container_types.h"

namespace vsag {

// Asymmetric TurboQuant for the PCA navigation stage. Both buffers begin with
// two float32 values (squared norm and dot-product scale). The remaining bytes
// hold a 4-bit code per database coordinate or a signed byte per query coordinate.
class GingerPcaCodec {
public:
    GingerPcaCodec(Allocator* allocator, uint64_t dim);

    static constexpr uint64_t
    CodeSize(uint64_t dim) {
        return 2 * sizeof(float) + dim / 2 + dim % 2;
    }

    static constexpr uint64_t
    QuerySize(uint64_t dim) {
        return 2 * sizeof(float) + dim + dim % 2;
    }

    static uint64_t
    EstimateMemoryUsage(uint64_t dim);

    uint64_t
    GetMemoryUsage() const {
        return (signs_.capacity() + rotation_.capacity()) * sizeof(float);
    }

    // Navigation codes use a shared randomized rotation and norm correction.
    void
    Encode(const float* projected, uint8_t* dst) const;

    void
    EncodeQuery(const float* projected, uint8_t* dst) const;

    // Expand a rotated navigation code into a separate QuerySize(dim) buffer
    // for calibration. The regularizer has units of squared distance.
    // Skip zero vectors and invalid headers.
    [[nodiscard]] bool
    EncodePseudoQuery(const uint8_t* base, uint8_t* query, float& regularizer) const;

    float
    Distance(const uint8_t* query, const uint8_t* base) const;

    void
    DistanceBatch4(const uint8_t* query, const uint8_t* const* bases, float* out) const;

    // PCA matrix multiplication uses unrotated, max-abs scaled values.
    // Allocate CodeSize(dim) for each axis and QuerySize(dim) for the input.
    static void
    EncodeAxis(const float* axis, uint64_t dim, uint8_t* dst);

    // Expand one axis into its lane in a D2 tile and return its scale.
    static float
    PackAxisLane(const uint8_t* axis, uint64_t dim, uint8_t* lane);

    static void
    EncodeProjectionQuery(const float* input, uint64_t dim, uint8_t* dst);

    float
    Dot(const uint8_t* query, const uint8_t* base) const;

    void
    DotBatch4(const uint8_t* query, const uint8_t* const* bases, float* out) const;

private:
    void
    EncodeNavigation(const float* projected, uint8_t* dst, bool query) const;

    Allocator* allocator_;
    uint64_t dim_;
    uint64_t sub_dim_;
    Vector<float> signs_;
    Vector<float> rotation_;
};

}  // namespace vsag
