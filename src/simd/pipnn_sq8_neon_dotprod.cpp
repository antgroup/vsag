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

#include <arm_neon.h>

#include <cstdint>

#include "pipnn_sq8_common.h"

namespace vsag::pipnn_simd::detail {

namespace {

uint32_t
sq8_dot_1x1_neon_dotprod(const uint8_t* a, const uint8_t* b_u8, uint64_t dim_pad16) {
    uint32x4_t acc = vdupq_n_u32(0);
    for (uint64_t k = 0; k < dim_pad16; k += 16) {
        acc = vdotq_u32(acc, vld1q_u8(a + k), vld1q_u8(b_u8 + k));
    }
    return vaddvq_u32(acc);
}

void
sq8_dot_4x4_neon_dotprod(const uint8_t* const a[4],
                         const uint8_t* const b_u8[4],
                         uint64_t dim_pad16,
                         uint32_t out[4][4]) {
    uint32x4_t c[4][4];
    for (auto& row : c) {
        for (auto& acc : row) {
            acc = vdupq_n_u32(0);
        }
    }
    for (uint64_t k = 0; k < dim_pad16; k += 16) {
        uint8x16_t b[4];
        for (uint32_t j = 0; j < 4; ++j) {
            b[j] = vld1q_u8(b_u8[j] + k);
        }
        for (uint32_t r = 0; r < 4; ++r) {
            const uint8x16_t ar = vld1q_u8(a[r] + k);
            for (uint32_t j = 0; j < 4; ++j) {
                c[r][j] = vdotq_u32(c[r][j], ar, b[j]);
            }
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t j = 0; j < 4; ++j) {
            out[r][j] = vaddvq_u32(c[r][j]);
        }
    }
}

struct neon_dot_prod_backend {
    static constexpr bool SIGNED_B = false;
    static constexpr uint64_t COL_TILE = 4;
    static constexpr uint64_t PAD_ALIGN = 16;
    using AccType = uint32_t;
    using BPtr = const uint8_t*;

    static uint32_t
    Dot1x1(const uint8_t* a, const uint8_t* b, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_neon_dotprod(a, b, pad);
    }

    static uint32_t
    Dot1x1RawB(const uint8_t* a, const uint8_t* b_u8, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_neon_dotprod(a, b_u8, pad);
    }

    static void
    Dot4xN(const uint8_t* const a[4],
           const uint8_t* const b[4],
           uint64_t /*dim*/,
           uint64_t pad,
           uint32_t out[4][4]) {
        sq8_dot_4x4_neon_dotprod(a, b, pad, out);
    }
};

}  // namespace

namespace neon_dotprod {

PIPNN_CONSTINIT const Sq8OverlayDispatch OVERLAY =
    make_generic_sq8_overlay<neon_dot_prod_backend>();

}  // namespace neon_dotprod

}  // namespace vsag::pipnn_simd::detail
