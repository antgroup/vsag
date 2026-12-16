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
#include <cstring>

#include "pipnn_sq8_common.h"

namespace vsag::pipnn_simd::detail {

namespace {

uint32_t
sq8_dot_1x1_neon(const uint8_t* a, const uint8_t* b_u8, uint64_t dim_pad16) {
    uint32x4_t acc = vdupq_n_u32(0);
    for (uint64_t k = 0; k < dim_pad16; k += 16) {
        const uint8x16_t va = vld1q_u8(a + k);
        const uint8x16_t vb = vld1q_u8(b_u8 + k);
        acc = vpadalq_u16(acc, vmull_u8(vget_low_u8(va), vget_low_u8(vb)));
        acc = vpadalq_u16(acc, vmull_u8(vget_high_u8(va), vget_high_u8(vb)));
    }
    return vaddvq_u32(acc);
}

void
sq8_dot_4x2_neon(const uint8_t* const a[4],
                 const uint8_t* const b_u8[2],
                 uint64_t dim_pad16,
                 uint32_t out[4][2]) {
    uint32x4_t c[4][2];
    for (auto& row : c) {
        row[0] = vdupq_n_u32(0);
        row[1] = vdupq_n_u32(0);
    }
    for (uint64_t k = 0; k < dim_pad16; k += 16) {
        const uint8x16_t b0 = vld1q_u8(b_u8[0] + k);
        const uint8x16_t b1 = vld1q_u8(b_u8[1] + k);
        const uint8x8_t b0l = vget_low_u8(b0);
        const uint8x8_t b0h = vget_high_u8(b0);
        const uint8x8_t b1l = vget_low_u8(b1);
        const uint8x8_t b1h = vget_high_u8(b1);
        for (uint32_t r = 0; r < 4; ++r) {
            const uint8x16_t ar = vld1q_u8(a[r] + k);
            const uint8x8_t arl = vget_low_u8(ar);
            const uint8x8_t arh = vget_high_u8(ar);
            c[r][0] = vpadalq_u16(c[r][0], vmull_u8(arl, b0l));
            c[r][0] = vpadalq_u16(c[r][0], vmull_u8(arh, b0h));
            c[r][1] = vpadalq_u16(c[r][1], vmull_u8(arl, b1l));
            c[r][1] = vpadalq_u16(c[r][1], vmull_u8(arh, b1h));
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        out[r][0] = vaddvq_u32(c[r][0]);
        out[r][1] = vaddvq_u32(c[r][1]);
    }
}

struct neon_backend {
    static constexpr bool SIGNED_B = false;
    static constexpr uint64_t COL_TILE = 2;
    static constexpr uint64_t PAD_ALIGN = 16;
    using AccType = uint32_t;
    using BPtr = const uint8_t*;

    static uint32_t
    Dot1x1(const uint8_t* a, const uint8_t* b, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_neon(a, b, pad);
    }

    static uint32_t
    Dot1x1RawB(const uint8_t* a, const uint8_t* b_u8, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_neon(a, b_u8, pad);
    }

    static void
    Dot4xN(const uint8_t* const a[4],
           const uint8_t* const b[2],
           uint64_t /*dim*/,
           uint64_t pad,
           uint32_t out[4][2]) {
        sq8_dot_4x2_neon(a, b, pad, out);
    }
};

}  // namespace

namespace neon {

void
quantize_row_sq8_local(const float* src,
                       uint64_t dim,
                       uint64_t stride,
                       float pre_scale,
                       MetricKind metric,
                       uint8_t* dst_u8,
                       QMeta& out_meta) {
    if (dim == 0 or not is_finite_f32(pre_scale)) {
        std::memset(dst_u8, 0, stride);
        out_meta = QMeta{};
        return;
    }
    const float32x4_t vpre = vdupq_n_f32(pre_scale);
    float32x4_t vmin = vdupq_n_f32(SENTINEL);
    float32x4_t vmax = vdupq_n_f32(-SENTINEL);
    uint32x4_t vnan = vdupq_n_u32(0);
    uint64_t k = 0;
    for (; k + 4 <= dim; k += 4) {
        const float32x4_t v = vmulq_f32(vld1q_f32(src + k), vpre);
        vnan = vorrq_u32(vnan, vmvnq_u32(vceqq_f32(v, v)));
        vmin = vminq_f32(vmin, v);
        vmax = vmaxq_f32(vmax, v);
    }
    bool has_non_finite = (vmaxvq_u32(vnan) != 0);
    float min_val = (k > 0) ? vminvq_f32(vmin) : (src[0] * pre_scale);
    float max_val = (k > 0) ? vmaxvq_f32(vmax) : (src[0] * pre_scale);
    quantize_tail_minmax(src, k, dim, pre_scale, min_val, max_val, has_non_finite);
    float step = 0.0F;
    float inv_step = 0.0F;
    if (not prepare_quantize_scale(src,
                                   dim,
                                   stride,
                                   pre_scale,
                                   min_val,
                                   max_val,
                                   has_non_finite,
                                   metric,
                                   dst_u8,
                                   out_meta,
                                   step,
                                   inv_step)) {
        return;
    }

    const float32x4_t vmin_v = vdupq_n_f32(min_val);
    const float32x4_t vinv = vdupq_n_f32(inv_step);
    const float32x4_t vzero = vdupq_n_f32(0.0F);
    const float32x4_t v255 = vdupq_n_f32(255.0F);
    uint32x4_t vsum = vdupq_n_u32(0);
    uint32x4_t vsum2 = vdupq_n_u32(0);

    k = 0;
    for (; k + 4 <= dim; k += 4) {
        float32x4_t v = vsubq_f32(vmulq_f32(vld1q_f32(src + k), vpre), vmin_v);
        v = vmulq_f32(v, vinv);
        v = vminq_f32(v255, vmaxq_f32(vzero, v));
        const uint32x4_t vi = vcvtnq_u32_f32(v);
        vsum = vaddq_u32(vsum, vi);
        vsum2 = vmlaq_u32(vsum2, vi, vi);
        const uint16x4_t v16 = vmovn_u32(vi);
        const uint8x8_t v8 = vmovn_u16(vcombine_u16(v16, v16));
        const uint32_t packed = vget_lane_u32(vreinterpret_u32_u8(v8), 0);
        std::memcpy(dst_u8 + k, &packed, sizeof(packed));
    }
    uint32_t s1_lanes[4];
    uint32_t s2_lanes[4];
    vst1q_u32(s1_lanes, vsum);
    vst1q_u32(s2_lanes, vsum2);
    uint64_t sum_u = 0;
    uint64_t sum_u2 = 0;
    for (int l = 0; l < 4; ++l) {
        sum_u += s1_lanes[l];
        sum_u2 += s2_lanes[l];
    }
    quantize_tail_and_finalize(src,
                               k,
                               dim,
                               stride,
                               pre_scale,
                               min_val,
                               step,
                               inv_step,
                               sum_u,
                               sum_u2,
                               metric,
                               dst_u8,
                               out_meta);
}

PIPNN_CONSTINIT const Sq8OverlayDispatch OVERLAY = make_generic_sq8_overlay<neon_backend>();

}  // namespace neon

}  // namespace vsag::pipnn_simd::detail
