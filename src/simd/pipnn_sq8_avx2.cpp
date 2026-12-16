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

#include <immintrin.h>

#include <algorithm>
#include <cstdint>
#include <cstring>

#include "pipnn_sq8_common.h"

namespace vsag::pipnn_simd::detail {

namespace {

__attribute__((always_inline)) inline int32_t
hsum256_i32(__m256i v) {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

__attribute__((always_inline)) inline uint16_t
cmp_ge_u16_mask_avx2(__m256i a, __m256i b) {
    const __m256i gt = _mm256_cmpgt_epi16(b, a);
    const __m128i lo = _mm256_castsi256_si128(gt);
    const __m128i hi = _mm256_extracti128_si256(gt, 1);
    const auto lt_mask = static_cast<uint16_t>(_mm_movemask_epi8(_mm_packs_epi16(lo, hi)));
    return static_cast<uint16_t>(~lt_mask);
}

__attribute__((always_inline)) inline uint16_t
cmp_eq_u16_mask_avx2(__m256i sv, __m256i su) {
    const __m256i eq = _mm256_cmpeq_epi16(sv, su);
    const __m128i lo = _mm256_castsi256_si128(eq);
    const __m128i hi = _mm256_extracti128_si256(eq, 1);
    return static_cast<uint16_t>(_mm_movemask_epi8(_mm_packs_epi16(lo, hi)));
}

struct avx2_fp32_hasher {
    struct vec {
        __m256 lo;
        __m256 hi;
    };

    static void
    Gather(const uint32_t* leaf_points,
           uint64_t point_count,
           const float* global_sketches,
           float* leaf_sk) {
        for (uint64_t i = 0; i < point_count; ++i) {
            if (i + 8 < point_count) {
                _mm_prefetch(reinterpret_cast<const char*>(
                                 global_sketches + static_cast<uint64_t>(leaf_points[i + 8]) * 16),
                             _MM_HINT_T0);
            }
            const float* src = global_sketches + static_cast<uint64_t>(leaf_points[i]) * 16;
            _mm256_store_ps(leaf_sk + i * 16, _mm256_loadu_ps(src));
            _mm256_store_ps(leaf_sk + i * 16 + 8, _mm256_loadu_ps(src + 8));
        }
    }

    static vec
    Load(const float* leaf_sk, uint64_t idx) {
        const float* ptr = leaf_sk + static_cast<size_t>(idx) * 16;
        return {_mm256_load_ps(ptr), _mm256_load_ps(ptr + 8)};
    }

    static void
    HashPair(const vec& su,
             const vec& sv,
             uint16_t plane_mask,
             uint16_t coincident_flag,
             uint16_t& fwd_h,
             uint16_t& rev_h) {
        fwd_h = static_cast<uint16_t>(
            (_mm256_movemask_ps(_mm256_cmp_ps(sv.lo, su.lo, _CMP_GE_OQ)) |
             (_mm256_movemask_ps(_mm256_cmp_ps(sv.hi, su.hi, _CMP_GE_OQ)) << 8)) &
            plane_mask);
        rev_h = static_cast<uint16_t>(
            (_mm256_movemask_ps(_mm256_cmp_ps(su.lo, sv.lo, _CMP_GE_OQ)) |
             (_mm256_movemask_ps(_mm256_cmp_ps(su.hi, sv.hi, _CMP_GE_OQ)) << 8)) &
            plane_mask);
        const auto eq = static_cast<uint16_t>(
            (_mm256_movemask_ps(_mm256_cmp_ps(sv.lo, su.lo, _CMP_EQ_OQ)) |
             (_mm256_movemask_ps(_mm256_cmp_ps(sv.hi, su.hi, _CMP_EQ_OQ)) << 8)) &
            plane_mask);
        if (eq == plane_mask) [[unlikely]] {
            fwd_h |= coincident_flag;
            rev_h |= coincident_flag;
        }
    }
};

struct avx2_u16_hasher {
    static void
    Gather(const uint32_t* leaf_points,
           uint64_t point_count,
           const uint16_t* global_sketches,
           uint16_t* leaf_sk) {
        const __m256i sign_flip = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
        for (uint64_t i = 0; i < point_count; ++i) {
            if (i + 8 < point_count) {
                _mm_prefetch(reinterpret_cast<const char*>(
                                 global_sketches + static_cast<uint64_t>(leaf_points[i + 8]) * 16),
                             _MM_HINT_T0);
            }
            const __m256i sk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                global_sketches + static_cast<uint64_t>(leaf_points[i]) * 16));
            _mm256_store_si256(reinterpret_cast<__m256i*>(leaf_sk + i * 16),
                               _mm256_xor_si256(sk, sign_flip));
        }
    }

    static __m256i
    Load(const uint16_t* leaf_sk, uint64_t idx) {
        return _mm256_load_si256(
            reinterpret_cast<const __m256i*>(leaf_sk + static_cast<size_t>(idx) * 16));
    }

    static void
    HashPair(__m256i su_s,
             __m256i sv_s,
             uint16_t plane_mask,
             uint16_t coincident_flag,
             uint16_t& fwd_h,
             uint16_t& rev_h) {
        fwd_h = cmp_ge_u16_mask_avx2(sv_s, su_s) & plane_mask;
        rev_h = cmp_ge_u16_mask_avx2(su_s, sv_s) & plane_mask;
        const uint16_t eq = cmp_eq_u16_mask_avx2(sv_s, su_s) & plane_mask;
        if (eq == plane_mask) [[unlikely]] {
            fwd_h |= coincident_flag;
            rev_h |= coincident_flag;
        }
    }
};

template <MetricKind metric_kind>
void
select_leaf_topk_from_dots_fp32_avx2_impl(const uint32_t* leaf_points,
                                          uint64_t point_count,
                                          const float* dot_matrix,
                                          const float* global_norms,
                                          const uint32_t* global_ids_map,
                                          bool ids_is_identity,
                                          uint32_t neighbor_count,
                                          VnniScratch& scratch) {
    init_fp32_leaf_topk_scratch(leaf_points,
                                point_count,
                                global_norms,
                                global_ids_map,
                                ids_is_identity,
                                neighbor_count,
                                scratch);

    const __m256 v_zero = _mm256_setzero_ps();
    const __m256 v_one = _mm256_set1_ps(1.0F);
    const __m256 v_neg_one = _mm256_set1_ps(-1.0F);
    const __m256 v_inf = _mm256_set1_ps(INF_DIST);
    const __m256 v_neg_inf = _mm256_set1_ps(-INF_DIST);

    for (uint64_t src = 0; src < point_count; ++src) {
        const float* row = dot_matrix + src * point_count;
        const float n_src = scratch.norms[src];
        const __m256 v_nsrc = _mm256_set1_ps(n_src);
        __m256 v_far = _mm256_set1_ps(INF_DIST);

        uint64_t j = 0;
        for (; j + 8 <= point_count; j += 8) {
            const __m256 v_dot = _mm256_loadu_ps(row + j);
            __m256 v_d;
            if constexpr (metric_kind == MetricKind::L2_SQR) {
                const __m256 v_sum = _mm256_add_ps(v_nsrc, _mm256_loadu_ps(scratch.norms + j));
                const __m256 v_raw = _mm256_sub_ps(_mm256_sub_ps(v_sum, v_dot), v_dot);
                const __m256 is_neg_inf = _mm256_cmp_ps(v_raw, v_neg_inf, _CMP_EQ_OQ);
                v_d = _mm256_blendv_ps(_mm256_max_ps(v_zero, v_raw), v_inf, is_neg_inf);
            } else if constexpr (metric_kind == MetricKind::IP) {
                v_d = _mm256_sub_ps(v_one, v_dot);
            } else {
                const __m256 v_mul =
                    _mm256_mul_ps(_mm256_mul_ps(v_dot, v_nsrc), _mm256_loadu_ps(scratch.norms + j));
                const __m256 v_sim = _mm256_min_ps(v_one, _mm256_max_ps(v_neg_one, v_mul));
                v_d = _mm256_sub_ps(v_one, v_sim);
            }
            uint32_t mask = (scratch.topk_count[src] < neighbor_count or
                             not is_finite_f32(scratch.farthest_dist[src]))
                                ? 0xFFU
                                : static_cast<uint32_t>(
                                      _mm256_movemask_ps(_mm256_cmp_ps(v_d, v_far, _CMP_LE_OQ)));
            if (src >= j and src < j + 8) {
                mask &= ~(1U << (src - j));
            }
            if (mask != 0) {
                alignas(32) float tmp_d[8];
                _mm256_store_ps(tmp_d, v_d);
                while (mask != 0) {
                    const auto lane = static_cast<uint32_t>(__builtin_ctz(mask));
                    mask &= (mask - 1U);
                    update_leaf_topk(static_cast<uint32_t>(src),
                                     static_cast<uint32_t>(j + lane),
                                     sanitize_distance(tmp_d[lane]),
                                     neighbor_count,
                                     scratch.global_ids,
                                     scratch);
                }
                v_far = _mm256_set1_ps(scratch.farthest_dist[src]);
            }
        }
        select_leaf_topk_fp32_tail(
            src, j, point_count, row, n_src, metric_kind, neighbor_count, scratch);
    }
}

int32_t
sq8_dot_1x1_avx2(const uint8_t* a, const int8_t* b_i8, uint64_t dim_pad16) {
    __m256i acc = _mm256_setzero_si256();
    for (uint64_t k = 0; k < dim_pad16; k += 16) {
        const __m256i va =
            _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
        const __m256i vb =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_i8 + k)));
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
    }
    return hsum256_i32(acc);
}

int32_t
sq8_dot_1x1_raw_b_avx2(const uint8_t* a, const uint8_t* b_u8, uint64_t dim_pad16) {
    const __m128i flip = _mm_set1_epi8(static_cast<char>(0x80));
    __m256i acc = _mm256_setzero_si256();
    for (uint64_t k = 0; k < dim_pad16; k += 16) {
        const __m256i va =
            _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a + k)));
        const __m128i br =
            _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_u8 + k)), flip);
        const __m256i vb = _mm256_cvtepi8_epi16(br);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(va, vb));
    }
    return hsum256_i32(acc);
}

void
sq8_dot_4x2_avx2(const uint8_t* const a[4],
                 const int8_t* const b_i8[2],
                 uint64_t dim_pad16,
                 int32_t out[4][2]) {
    __m256i c[4][2];
    for (auto& row : c) {
        row[0] = _mm256_setzero_si256();
        row[1] = _mm256_setzero_si256();
    }
    for (uint64_t k = 0; k < dim_pad16; k += 16) {
        const __m256i b0 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_i8[0] + k)));
        const __m256i b1 =
            _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b_i8[1] + k)));
        for (uint32_t r = 0; r < 4; ++r) {
            const __m256i ar =
                _mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a[r] + k)));
            c[r][0] = _mm256_add_epi32(c[r][0], _mm256_madd_epi16(ar, b0));
            c[r][1] = _mm256_add_epi32(c[r][1], _mm256_madd_epi16(ar, b1));
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        out[r][0] = hsum256_i32(c[r][0]);
        out[r][1] = hsum256_i32(c[r][1]);
    }
}

struct avx2_backend {
    static constexpr bool SIGNED_B = true;
    static constexpr uint64_t COL_TILE = 2;
    static constexpr uint64_t PAD_ALIGN = 16;
    using AccType = int32_t;
    using BPtr = const int8_t*;

    static int32_t
    Dot1x1(const uint8_t* a, const int8_t* b, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_avx2(a, b, pad);
    }

    static int32_t
    Dot1x1RawB(const uint8_t* a, const uint8_t* b_u8, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_raw_b_avx2(a, b_u8, pad);
    }

    static void
    Dot4xN(const uint8_t* const a[4],
           const int8_t* const b[2],
           uint64_t /*dim*/,
           uint64_t pad,
           int32_t out[4][2]) {
        sq8_dot_4x2_avx2(a, b, pad, out);
    }
};

}  // namespace

namespace avx2 {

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
    const __m256 vpre = _mm256_set1_ps(pre_scale);
    __m256 vmin = _mm256_set1_ps(SENTINEL);
    __m256 vmax = _mm256_set1_ps(-SENTINEL);
    __m256 vnan = _mm256_setzero_ps();
    uint64_t k = 0;
    for (; k + 8 <= dim; k += 8) {
        const __m256 v = _mm256_mul_ps(_mm256_loadu_ps(src + k), vpre);
        vnan = _mm256_or_ps(vnan, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        vmin = _mm256_min_ps(vmin, v);
        vmax = _mm256_max_ps(vmax, v);
    }
    bool has_non_finite = (_mm256_movemask_ps(vnan) != 0);
    float min_val = src[0] * pre_scale;
    float max_val = min_val;
    if (k > 0 and not has_non_finite) {
        alignas(32) float mn_arr[8];
        alignas(32) float mx_arr[8];
        _mm256_store_ps(mn_arr, vmin);
        _mm256_store_ps(mx_arr, vmax);
        min_val = mn_arr[0];
        max_val = mx_arr[0];
        for (int i = 1; i < 8; ++i) {
            if (mn_arr[i] < min_val) {
                min_val = mn_arr[i];
            }
            if (mx_arr[i] > max_val) {
                max_val = mx_arr[i];
            }
        }
    }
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

    const __m256 vmin_v = _mm256_set1_ps(min_val);
    const __m256 vinv = _mm256_set1_ps(inv_step);
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 v255 = _mm256_set1_ps(255.0F);
    __m256i vsum = _mm256_setzero_si256();
    __m256i vsum2 = _mm256_setzero_si256();

    k = 0;
    for (; k + 8 <= dim; k += 8) {
        __m256 v = _mm256_sub_ps(_mm256_mul_ps(_mm256_loadu_ps(src + k), vpre), vmin_v);
        v = _mm256_mul_ps(v, vinv);
        v = _mm256_min_ps(v255, _mm256_max_ps(vzero, v));
        const __m256i vi = _mm256_cvtps_epi32(v);
        vsum = _mm256_add_epi32(vsum, vi);
        vsum2 = _mm256_add_epi32(vsum2, _mm256_mullo_epi32(vi, vi));
        const __m128i lo = _mm256_castsi256_si128(vi);
        const __m128i hi = _mm256_extracti128_si256(vi, 1);
        const __m128i p16 = _mm_packus_epi32(lo, hi);
        const __m128i p8 = _mm_packus_epi16(p16, p16);
        const int64_t packed = _mm_cvtsi128_si64(p8);
        std::memcpy(dst_u8 + k, &packed, sizeof(packed));
    }
    alignas(32) uint32_t s1_lanes[8];
    alignas(32) uint32_t s2_lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(s1_lanes), vsum);
    _mm256_store_si256(reinterpret_cast<__m256i*>(s2_lanes), vsum2);
    uint64_t sum_u = 0;
    uint64_t sum_u2 = 0;
    for (int l = 0; l < 8; ++l) {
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

uint16_t
relative_hash16(const float* sketch_u,
                const float* sketch_v,
                uint64_t planes,
                uint16_t coincident_flag) {
    const __m256 su0 = _mm256_loadu_ps(sketch_u);
    const __m256 su1 = _mm256_loadu_ps(sketch_u + 8);
    const __m256 sv0 = _mm256_loadu_ps(sketch_v);
    const __m256 sv1 = _mm256_loadu_ps(sketch_v + 8);
    const auto plane_mask = static_cast<uint16_t>((1U << planes) - 1U);
    auto ge_mask =
        static_cast<uint16_t>((_mm256_movemask_ps(_mm256_cmp_ps(sv0, su0, _CMP_GE_OQ)) |
                               (_mm256_movemask_ps(_mm256_cmp_ps(sv1, su1, _CMP_GE_OQ)) << 8)) &
                              plane_mask);
    const auto eq_mask =
        static_cast<uint16_t>((_mm256_movemask_ps(_mm256_cmp_ps(sv0, su0, _CMP_EQ_OQ)) |
                               (_mm256_movemask_ps(_mm256_cmp_ps(sv1, su1, _CMP_EQ_OQ)) << 8)) &
                              plane_mask);
    if (eq_mask == plane_mask) [[unlikely]] {
        ge_mask |= coincident_flag;
    }
    return ge_mask;
}

uint16_t
relative_hash16_u16(const uint16_t* sketch_u,
                    const uint16_t* sketch_v,
                    uint64_t planes,
                    uint16_t coincident_flag) {
    const __m256i sign_flip = _mm256_set1_epi16(static_cast<int16_t>(0x8000));
    const __m256i su = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sketch_u));
    const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sketch_v));
    const auto plane_mask = static_cast<uint16_t>((1U << planes) - 1U);
    uint16_t ge_mask =
        cmp_ge_u16_mask_avx2(_mm256_xor_si256(sv, sign_flip), _mm256_xor_si256(su, sign_flip)) &
        plane_mask;
    const uint16_t eq_mask = cmp_eq_u16_mask_avx2(sv, su) & plane_mask;
    if (eq_mask == plane_mask) [[unlikely]] {
        ge_mask |= coincident_flag;
    }
    return ge_mask;
}

void
select_leaf_topk_from_dots_fp32(const uint32_t* leaf_points,
                                uint64_t point_count,
                                const float* dot_matrix,
                                const float* global_norms,
                                const uint32_t* global_ids_map,
                                bool ids_is_identity,
                                MetricKind metric,
                                uint32_t neighbor_count,
                                VnniScratch& scratch) {
    dispatch_metric(metric, [&](auto kind) {
        select_leaf_topk_from_dots_fp32_avx2_impl<kind.value>(leaf_points,
                                                              point_count,
                                                              dot_matrix,
                                                              global_norms,
                                                              global_ids_map,
                                                              ids_is_identity,
                                                              neighbor_count,
                                                              scratch);
    });
}

uint64_t
group_and_hash_leaf_edges_fp32(const uint32_t* leaf_points,
                               uint64_t point_count,
                               uint32_t neighbor_count,
                               const uint32_t* topk_idx,
                               const float* topk_dists,
                               const uint32_t* topk_count,
                               const float* global_sketches_f32,
                               uint64_t hash_planes,
                               uint16_t coincident_flag,
                               VnniScratch& scratch,
                               uint64_t* offsets,
                               uint32_t* g_targets,
                               uint16_t* g_dist_keys,
                               uint16_t* g_hashes) {
    return group_and_hash_leaf_edges_impl<float, avx2_fp32_hasher>(leaf_points,
                                                                   point_count,
                                                                   neighbor_count,
                                                                   topk_idx,
                                                                   topk_dists,
                                                                   topk_count,
                                                                   global_sketches_f32,
                                                                   hash_planes,
                                                                   coincident_flag,
                                                                   scratch,
                                                                   offsets,
                                                                   g_targets,
                                                                   g_dist_keys,
                                                                   g_hashes);
}

uint64_t
group_and_hash_leaf_edges_u16(const uint32_t* leaf_points,
                              uint64_t point_count,
                              uint32_t neighbor_count,
                              const uint32_t* topk_idx,
                              const float* topk_dists,
                              const uint32_t* topk_count,
                              const uint16_t* global_sketches_u16,
                              uint64_t hash_planes,
                              uint16_t coincident_flag,
                              VnniScratch& scratch,
                              uint64_t* offsets,
                              uint32_t* g_targets,
                              uint16_t* g_dist_keys,
                              uint16_t* g_hashes) {
    return group_and_hash_leaf_edges_impl<uint16_t, avx2_u16_hasher>(leaf_points,
                                                                     point_count,
                                                                     neighbor_count,
                                                                     topk_idx,
                                                                     topk_dists,
                                                                     topk_count,
                                                                     global_sketches_u16,
                                                                     hash_planes,
                                                                     coincident_flag,
                                                                     scratch,
                                                                     offsets,
                                                                     g_targets,
                                                                     g_dist_keys,
                                                                     g_hashes);
}

uint16_t
find_hash_u16(const uint16_t* hashes, uint16_t deg, uint16_t target) {
    const __m256i t = _mm256_set1_epi16(static_cast<int16_t>(target));
    uint32_t i = 0;
    for (; i + 16U <= deg; i += 16U) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(hashes + i));
        const auto m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(v, t)));
        if (m != 0) {
            return static_cast<uint16_t>(i + static_cast<uint32_t>(__builtin_ctz(m) >> 1));
        }
    }
    for (; i < deg; ++i) {
        if (hashes[i] == target) {
            return static_cast<uint16_t>(i);
        }
    }
    return deg;
}

uint16_t
find_id_u32(const uint32_t* ids, uint16_t deg, uint32_t target) {
    const __m256i t = _mm256_set1_epi32(static_cast<int32_t>(target));
    uint32_t i = 0;
    for (; i + 8U <= deg; i += 8U) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ids + i));
        const auto m = static_cast<uint32_t>(
            _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(v, t))));
        if (m != 0) {
            return static_cast<uint16_t>(i + static_cast<uint32_t>(__builtin_ctz(m)));
        }
    }
    for (; i < deg; ++i) {
        if (ids[i] == target) {
            return static_cast<uint16_t>(i);
        }
    }
    return deg;
}

uint16_t
find_farthest_slot_u16(const uint16_t* dists,
                       const uint16_t* hashes,
                       const uint32_t* neighbors,
                       const uint32_t* ids,
                       bool ids_is_identity,
                       uint16_t deg,
                       uint16_t& out_farthest_dist) {
    __m256i vmax = _mm256_setzero_si256();
    uint32_t i = 0;
    for (; i + 16U <= deg; i += 16U) {
        vmax =
            _mm256_max_epu16(vmax, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dists + i)));
    }
    const __m128i lo128 = _mm256_castsi256_si128(vmax);
    const __m128i hi128 = _mm256_extracti128_si256(vmax, 1);
    const __m128i m128 = _mm_max_epu16(lo128, hi128);
    const __m128i inv = _mm_xor_si128(m128, _mm_set1_epi16(-1));
    const __m128i minpos = _mm_minpos_epu16(inv);
    auto max_d = static_cast<uint16_t>(~static_cast<uint32_t>(_mm_cvtsi128_si32(minpos)) & 0xFFFFU);
    for (; i < deg; ++i) {
        if (dists[i] > max_d) {
            max_d = dists[i];
        }
    }
    out_farthest_dist = max_d;

    const __m256i vt = _mm256_set1_epi16(static_cast<int16_t>(max_d));
    uint16_t best_idx = 0;
    bool have_best = false;
    uint32_t far_id = 0;
    uint16_t far_hash = 0;
    uint32_t base = 0;
    for (; base + 16U <= deg; base += 16U) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(dists + base));
        auto m = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(v, vt)));
        while (m != 0) {
            const auto lane = static_cast<uint32_t>(__builtin_ctz(m) >> 1);
            m &= ~(3U << (lane * 2U));
            const auto idx = static_cast<uint16_t>(base + lane);
            update_farthest_tie_break(idx,
                                      hashes,
                                      neighbors,
                                      ids,
                                      ids_is_identity,
                                      have_best,
                                      best_idx,
                                      far_id,
                                      far_hash);
        }
    }
    for (; base < deg; ++base) {
        if (dists[base] == max_d) {
            update_farthest_tie_break(static_cast<uint16_t>(base),
                                      hashes,
                                      neighbors,
                                      ids,
                                      ids_is_identity,
                                      have_best,
                                      best_idx,
                                      far_id,
                                      far_hash);
        }
    }
    return best_idx;
}

PIPNN_CONSTINIT const Dispatch DISPATCH =
    make_full_dispatch(&quantize_row_sq8_local,
                       &relative_hash16,
                       &relative_hash16_u16,
                       &select_leaf_topk_from_dots_fp32,
                       &group_and_hash_leaf_edges_fp32,
                       &group_and_hash_leaf_edges_u16,
                       &find_hash_u16,
                       &find_id_u32,
                       &find_farthest_slot_u16,
                       make_generic_sq8_overlay<avx2_backend>());

}  // namespace avx2

}  // namespace vsag::pipnn_simd::detail
