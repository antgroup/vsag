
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
#include "rabitq_simd.h"

namespace vsag::generic {
namespace {
void
binary_ip_table(const float* query, float* table) {
    for (uint32_t i = 0; i < 16; ++i) {
        const float a = (i & 1U) != 0 ? query[0] : -query[0];
        const float b = (i & 2U) != 0 ? query[1] : -query[1];
        const float c = (i & 4U) != 0 ? query[2] : -query[2];
        const float d = (i & 8U) != 0 ? query[3] : -query[3];
        table[i] = (a + b) + (c + d);
    }
}
}  // namespace

void
RaBitQFloatBinaryIPBatch32(
    const float* query, const uint8_t* block, uint64_t dim, float inv_sqrt_d, float* results) {
    float lo[32]{};
    float hi[32]{};
    for (uint64_t d = 0; d < dim; d += 8, block += 32) {
        float low_table[16];
        float high_table[16];
        binary_ip_table(query + d, low_table);
        binary_ip_table(query + d + 4, high_table);
        for (uint64_t i = 0; i < 32; ++i) {
            lo[i] += low_table[block[i] & 15U];
            hi[i] += high_table[block[i] >> 4];
        }
    }
    for (uint64_t i = 0; i < 32; ++i) {
        results[i] = (lo[i] + hi[i]) * inv_sqrt_d;
    }
}

}  // namespace vsag::generic
