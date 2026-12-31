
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

#include "rabitq_quantizer.h"

namespace vsag {

// The snapshot layout always uses L2, unprojected FP32 queries and one-bit FHT codes.
// Keep the ordered arithmetic local to routing, independent of index search kernels.
class SegmentQuantizer final : public RaBitQuantizer<> {
public:
    SegmentQuantizer(int dim, Allocator* allocator);

    enum class Decoder { ORDERED, LEGACY_AVX512, UNVERIFIED };

    void
    DecodeCenter(const uint8_t* code, float* output, float* scratch, Decoder decoder) const;

    void
    RotateQuery(const float* query, float* rotated) const;

    [[nodiscard]] float
    NormalizeQuery(const float* rotated, float* normalized) const;

    void
    ComputePackedBinaryBlock(const float* normalized,
                             float norm,
                             const uint8_t* block,
                             float* distances) const;

    [[nodiscard]] float
    ComputeTailDistance(const float* normalized, float norm, const uint8_t* code) const;
};

}  // namespace vsag
