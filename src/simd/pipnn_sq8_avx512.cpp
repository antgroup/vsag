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

__attribute__((always_inline)) inline uint16_t
horizontal_max_u16_avx512(__m512i v) {
    const __m256i lo256 = _mm512_castsi512_si256(v);
    const __m256i hi256 = _mm512_extracti64x4_epi64(v, 1);
    const __m256i m256 = _mm256_max_epu16(lo256, hi256);
    const __m128i lo128 = _mm256_castsi256_si128(m256);
    const __m128i hi128 = _mm256_extracti128_si256(m256, 1);
    const __m128i m128 = _mm_max_epu16(lo128, hi128);
    const __m128i inv = _mm_xor_si128(m128, _mm_set1_epi16(-1));
    const __m128i minpos = _mm_minpos_epu16(inv);
    return static_cast<uint16_t>(~static_cast<uint32_t>(_mm_cvtsi128_si32(minpos)) & 0xFFFFU);
}

struct avx512_fp32_hasher {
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
            const __m512 sk =
                _mm512_loadu_ps(global_sketches + static_cast<uint64_t>(leaf_points[i]) * 16);
            _mm512_store_ps(leaf_sk + i * 16, sk);
        }
    }

    static __m512
    Load(const float* leaf_sk, uint64_t idx) {
        return _mm512_load_ps(leaf_sk + static_cast<size_t>(idx) * 16);
    }

    static void
    HashPair(__m512 su,
             __m512 sv,
             uint16_t plane_mask,
             uint16_t coincident_flag,
             uint16_t& fwd_h,
             uint16_t& rev_h) {
        fwd_h = static_cast<uint16_t>(_mm512_cmp_ps_mask(sv, su, _CMP_GE_OQ)) & plane_mask;
        rev_h = static_cast<uint16_t>(_mm512_cmp_ps_mask(su, sv, _CMP_GE_OQ)) & plane_mask;
        const uint16_t eq =
            static_cast<uint16_t>(_mm512_cmp_ps_mask(sv, su, _CMP_EQ_OQ)) & plane_mask;
        if (eq == plane_mask) [[unlikely]] {
            fwd_h |= coincident_flag;
            rev_h |= coincident_flag;
        }
    }
};

struct avx512_u16_hasher {
    static void
    Gather(const uint32_t* leaf_points,
           uint64_t point_count,
           const uint16_t* global_sketches,
           uint16_t* leaf_sk) {
        for (uint64_t i = 0; i < point_count; ++i) {
            if (i + 8 < point_count) {
                _mm_prefetch(reinterpret_cast<const char*>(
                                 global_sketches + static_cast<uint64_t>(leaf_points[i + 8]) * 16),
                             _MM_HINT_T0);
            }
            const __m256i sk = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                global_sketches + static_cast<uint64_t>(leaf_points[i]) * 16));
            _mm256_store_si256(reinterpret_cast<__m256i*>(leaf_sk + i * 16), sk);
        }
    }

    static __m256i
    Load(const uint16_t* leaf_sk, uint64_t idx) {
        return _mm256_load_si256(
            reinterpret_cast<const __m256i*>(leaf_sk + static_cast<size_t>(idx) * 16));
    }

    static void
    HashPair(__m256i su,
             __m256i sv,
             uint16_t plane_mask,
             uint16_t coincident_flag,
             uint16_t& fwd_h,
             uint16_t& rev_h) {
        fwd_h = static_cast<uint16_t>(_mm256_cmpge_epu16_mask(sv, su)) & plane_mask;
        rev_h = static_cast<uint16_t>(_mm256_cmpge_epu16_mask(su, sv)) & plane_mask;
        const uint16_t eq = static_cast<uint16_t>(_mm256_cmpeq_epu16_mask(sv, su)) & plane_mask;
        if (eq == plane_mask) [[unlikely]] {
            fwd_h |= coincident_flag;
            rev_h |= coincident_flag;
        }
    }
};

template <MetricKind metric_kind>
void
select_leaf_topk_from_dots_fp32_avx512_impl(const uint32_t* leaf_points,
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

    const __m512 v_zero = _mm512_setzero_ps();
    const __m512 v_one = _mm512_set1_ps(1.0F);
    const __m512 v_neg_one = _mm512_set1_ps(-1.0F);
    const __m512 v_inf = _mm512_set1_ps(INF_DIST);

    for (uint64_t src = 0; src < point_count; ++src) {
        const float* row = dot_matrix + src * point_count;
        const float n_src = scratch.norms[src];
        const __m512 v_nsrc = _mm512_set1_ps(n_src);
        __m512 v_far = _mm512_set1_ps(INF_DIST);

        uint64_t j = 0;
        for (; j + 16 <= point_count; j += 16) {
            const __m512 v_dot = _mm512_loadu_ps(row + j);
            __m512 v_d;
            if constexpr (metric_kind == MetricKind::L2_SQR) {
                const __m512 v_sum = _mm512_add_ps(v_nsrc, _mm512_load_ps(scratch.norms + j));
                const __m512 v_raw = _mm512_sub_ps(_mm512_sub_ps(v_sum, v_dot), v_dot);
                const __mmask16 non_finite = _mm512_fpclass_ps_mask(v_raw, 0x99);
                v_d = _mm512_mask_mov_ps(_mm512_max_ps(v_zero, v_raw), non_finite, v_inf);
            } else if constexpr (metric_kind == MetricKind::IP) {
                v_d = _mm512_sub_ps(v_one, v_dot);
            } else {
                const __m512 v_mul =
                    _mm512_mul_ps(_mm512_mul_ps(v_dot, v_nsrc), _mm512_load_ps(scratch.norms + j));
                const __m512 v_sim = _mm512_min_ps(v_one, _mm512_max_ps(v_neg_one, v_mul));
                v_d = _mm512_sub_ps(v_one, v_sim);
            }
            if (src >= j and src < j + 16) {
                const auto self_m = static_cast<__mmask16>(1U << (src - j));
                v_d = _mm512_mask_mov_ps(v_d, self_m, v_inf);
            }
            uint32_t mask = (scratch.topk_count[src] < neighbor_count or
                             not is_finite_f32(scratch.farthest_dist[src]))
                                ? 0xFFFFU
                                : static_cast<uint32_t>(_mm512_cmp_ps_mask(v_d, v_far, _CMP_LE_OQ));
            if (mask != 0) {
                alignas(64) float tmp_d[16];
                _mm512_store_ps(tmp_d, v_d);
                while (mask != 0) {
                    const auto lane = static_cast<uint32_t>(__builtin_ctz(mask));
                    mask &= (mask - 1U);
                    const uint64_t cand = j + lane;
                    if (cand == src) {
                        continue;
                    }
                    update_leaf_topk(static_cast<uint32_t>(src),
                                     static_cast<uint32_t>(cand),
                                     sanitize_distance(tmp_d[lane]),
                                     neighbor_count,
                                     scratch.global_ids,
                                     scratch);
                }
                v_far = _mm512_set1_ps(scratch.farthest_dist[src]);
            }
        }
        select_leaf_topk_fp32_tail(
            src, j, point_count, row, n_src, metric_kind, neighbor_count, scratch);
    }
}

int32_t
sq8_dot_1x1_avx512_bw(const uint8_t* a, const int8_t* b_i8, uint64_t dim_pad32) {
    __m512i acc = _mm512_setzero_si512();
    for (uint64_t k = 0; k < dim_pad32; k += 32) {
        const __m512i va =
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)));
        const __m512i vb =
            _mm512_cvtepi8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_i8 + k)));
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(va, vb));
    }
    return _mm512_reduce_add_epi32(acc);
}

int32_t
sq8_dot_1x1_raw_b_avx512_bw(const uint8_t* a, const uint8_t* b_u8, uint64_t dim_pad32) {
    const __m256i flip = _mm256_set1_epi8(static_cast<char>(0x80));
    __m512i acc = _mm512_setzero_si512();
    for (uint64_t k = 0; k < dim_pad32; k += 32) {
        const __m512i va =
            _mm512_cvtepu8_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + k)));
        const __m256i br =
            _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_u8 + k)), flip);
        const __m512i vb = _mm512_cvtepi8_epi16(br);
        acc = _mm512_add_epi32(acc, _mm512_madd_epi16(va, vb));
    }
    return _mm512_reduce_add_epi32(acc);
}

void
sq8_dot_4x4_avx512_bw(const uint8_t* const a[4],
                      const int8_t* const b_i8[4],
                      uint64_t dim_pad32,
                      int32_t out[4][4]) {
    __m512i c[4][4];
    for (auto& row : c) {
        for (auto& acc : row) {
            acc = _mm512_setzero_si512();
        }
    }
    for (uint64_t k = 0; k < dim_pad32; k += 32) {
        __m512i b[4];
        for (uint32_t j = 0; j < 4; ++j) {
            b[j] = _mm512_cvtepi8_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_i8[j] + k)));
        }
        for (uint32_t r = 0; r < 4; ++r) {
            const __m512i ar = _mm512_cvtepu8_epi16(
                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a[r] + k)));
            for (uint32_t j = 0; j < 4; ++j) {
                c[r][j] = _mm512_add_epi32(c[r][j], _mm512_madd_epi16(ar, b[j]));
            }
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        for (uint32_t j = 0; j < 4; ++j) {
            out[r][j] = _mm512_reduce_add_epi32(c[r][j]);
        }
    }
}

struct avx512_bw_backend {
    static constexpr bool SIGNED_B = true;
    static constexpr uint64_t COL_TILE = 4;
    static constexpr uint64_t PAD_ALIGN = 32;
    using AccType = int32_t;
    using BPtr = const int8_t*;

    static int32_t
    Dot1x1(const uint8_t* a, const int8_t* b, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_avx512_bw(a, b, pad);
    }

    static int32_t
    Dot1x1RawB(const uint8_t* a, const uint8_t* b_u8, uint64_t /*dim*/, uint64_t pad) {
        return sq8_dot_1x1_raw_b_avx512_bw(a, b_u8, pad);
    }

    static void
    Dot4xN(const uint8_t* const a[4],
           const int8_t* const b[4],
           uint64_t /*dim*/,
           uint64_t pad,
           int32_t out[4][4]) {
        sq8_dot_4x4_avx512_bw(a, b, pad, out);
    }
};

}  // namespace

namespace avx512 {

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
    const __m512 vpre = _mm512_set1_ps(pre_scale);
    __m512 vmin = _mm512_set1_ps(SENTINEL);
    __m512 vmax = _mm512_set1_ps(-SENTINEL);
    __mmask16 nan_mask = 0;
    uint64_t k = 0;
    for (; k + 16 <= dim; k += 16) {
        const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(src + k), vpre);
        nan_mask = static_cast<__mmask16>(nan_mask | _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q));
        vmin = _mm512_min_ps(vmin, v);
        vmax = _mm512_max_ps(vmax, v);
    }
    bool has_non_finite = (nan_mask != 0);
    float min_val = (k > 0) ? _mm512_reduce_min_ps(vmin) : (src[0] * pre_scale);
    float max_val = (k > 0) ? _mm512_reduce_max_ps(vmax) : (src[0] * pre_scale);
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

    const __m512 vmin_v = _mm512_set1_ps(min_val);
    const __m512 vinv = _mm512_set1_ps(inv_step);
    const __m512 vzero = _mm512_setzero_ps();
    const __m512 v255 = _mm512_set1_ps(255.0F);
    __m512i vsum = _mm512_setzero_si512();
    __m512i vsum2 = _mm512_setzero_si512();

    k = 0;
    for (; k + 16 <= dim; k += 16) {
        __m512 v = _mm512_sub_ps(_mm512_mul_ps(_mm512_loadu_ps(src + k), vpre), vmin_v);
        v = _mm512_mul_ps(v, vinv);
        v = _mm512_min_ps(v255, _mm512_max_ps(vzero, v));
        const __m512i vi = _mm512_cvtps_epi32(v);
        vsum = _mm512_add_epi32(vsum, vi);
        vsum2 = _mm512_add_epi32(vsum2, _mm512_mullo_epi32(vi, vi));
        const __m128i vb = _mm512_cvtusepi32_epi8(vi);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_u8 + k), vb);
    }
    alignas(64) uint32_t s1_lanes[16];
    alignas(64) uint32_t s2_lanes[16];
    _mm512_store_si512(reinterpret_cast<void*>(s1_lanes), vsum);
    _mm512_store_si512(reinterpret_cast<void*>(s2_lanes), vsum2);
    uint64_t sum_u = 0;
    uint64_t sum_u2 = 0;
    for (uint32_t l = 0; l < 16; ++l) {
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
    const __m512 su = _mm512_loadu_ps(sketch_u);
    const __m512 sv = _mm512_loadu_ps(sketch_v);
    const auto plane_mask = static_cast<uint16_t>((1U << planes) - 1U);
    uint16_t ge_mask = static_cast<uint16_t>(_mm512_cmp_ps_mask(sv, su, _CMP_GE_OQ)) & plane_mask;
    const uint16_t eq_mask =
        static_cast<uint16_t>(_mm512_cmp_ps_mask(sv, su, _CMP_EQ_OQ)) & plane_mask;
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
    const __m256i su = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sketch_u));
    const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sketch_v));
    const auto plane_mask = static_cast<uint16_t>((1U << planes) - 1U);
    uint16_t ge_mask = static_cast<uint16_t>(_mm256_cmpge_epu16_mask(sv, su)) & plane_mask;
    const uint16_t eq_mask = static_cast<uint16_t>(_mm256_cmpeq_epu16_mask(sv, su)) & plane_mask;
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
        select_leaf_topk_from_dots_fp32_avx512_impl<kind.value>(leaf_points,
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
    return group_and_hash_leaf_edges_impl<float, avx512_fp32_hasher>(leaf_points,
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
    return group_and_hash_leaf_edges_impl<uint16_t, avx512_u16_hasher>(leaf_points,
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
    const __m512i t = _mm512_set1_epi16(static_cast<int16_t>(target));
    uint32_t i = 0;
    for (; i + 32U <= deg; i += 32U) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(hashes + i));
        const __mmask32 m = _mm512_cmpeq_epi16_mask(v, t);
        if (m != 0) {
            return static_cast<uint16_t>(i + static_cast<uint32_t>(__builtin_ctz(m)));
        }
    }
    if (i < deg) {
        const uint32_t rem = deg - i;
        const auto valid = static_cast<__mmask32>((1U << rem) - 1U);
        const __m512i v =
            _mm512_maskz_loadu_epi16(valid, reinterpret_cast<const void*>(hashes + i));
        const __mmask32 m = _mm512_cmpeq_epi16_mask(v, t) & valid;
        if (m != 0) {
            return static_cast<uint16_t>(i + static_cast<uint32_t>(__builtin_ctz(m)));
        }
    }
    return deg;
}

uint16_t
find_id_u32(const uint32_t* ids, uint16_t deg, uint32_t target) {
    const __m512i t = _mm512_set1_epi32(static_cast<int32_t>(target));
    uint32_t i = 0;
    for (; i + 16U <= deg; i += 16U) {
        const __m512i v = _mm512_loadu_si512(reinterpret_cast<const void*>(ids + i));
        const __mmask16 m = _mm512_cmpeq_epi32_mask(v, t);
        if (m != 0) {
            return static_cast<uint16_t>(i + static_cast<uint32_t>(__builtin_ctz(m)));
        }
    }
    if (i < deg) {
        const uint32_t rem = deg - i;
        const auto valid = static_cast<__mmask16>((1U << rem) - 1U);
        const __m512i v = _mm512_maskz_loadu_epi32(valid, reinterpret_cast<const void*>(ids + i));
        const __mmask16 m = _mm512_cmpeq_epi32_mask(v, t) & valid;
        if (m != 0) {
            return static_cast<uint16_t>(i + static_cast<uint32_t>(__builtin_ctz(m)));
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
    if (deg == 0) {
        out_farthest_dist = 0;
        return 0;
    }
    if (deg <= 64) {
        const __mmask32 m0_valid =
            (deg >= 32) ? 0xFFFFFFFFU : static_cast<__mmask32>((1U << deg) - 1U);
        const __m512i v0 = _mm512_maskz_loadu_epi16(m0_valid, reinterpret_cast<const void*>(dists));
        __m512i vmax = v0;
        __m512i v1 = _mm512_setzero_si512();
        __mmask32 m1_valid = 0;
        if (deg > 32) {
            const uint32_t rem = deg - 32U;
            m1_valid = (rem == 32U) ? 0xFFFFFFFFU : static_cast<__mmask32>((1U << rem) - 1U);
            v1 = _mm512_maskz_loadu_epi16(m1_valid, reinterpret_cast<const void*>(dists + 32));
            vmax = _mm512_max_epu16(v0, v1);
        }
        const uint16_t max_d = horizontal_max_u16_avx512(vmax);
        out_farthest_dist = max_d;
        const __m512i vt = _mm512_set1_epi16(static_cast<int16_t>(max_d));
        const auto eq0 = static_cast<uint64_t>(_mm512_cmpeq_epi16_mask(v0, vt) & m0_valid);
        const uint64_t eq1 =
            (deg > 32) ? static_cast<uint64_t>(_mm512_cmpeq_epi16_mask(v1, vt) & m1_valid) : 0ULL;
        uint64_t eq_mask = eq0 | (eq1 << 32);
        if ((eq_mask & (eq_mask - 1ULL)) == 0) [[likely]] {
            return static_cast<uint16_t>(__builtin_ctzll(eq_mask));
        }
        uint16_t best_idx = 0;
        bool have_best = false;
        uint32_t far_id = 0;
        uint16_t far_hash = 0;
        while (eq_mask != 0) {
            const auto idx = static_cast<uint16_t>(__builtin_ctzll(eq_mask));
            eq_mask &= (eq_mask - 1ULL);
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
        return best_idx;
    }

    __m512i vmax = _mm512_setzero_si512();
    uint32_t i = 0;
    for (; i + 32U <= deg; i += 32U) {
        vmax = _mm512_max_epu16(vmax, _mm512_loadu_si512(reinterpret_cast<const void*>(dists + i)));
    }
    if (i < deg) {
        const uint32_t rem = deg - i;
        const auto valid = static_cast<__mmask32>((1U << rem) - 1U);
        vmax = _mm512_max_epu16(
            vmax, _mm512_maskz_loadu_epi16(valid, reinterpret_cast<const void*>(dists + i)));
    }
    const uint16_t max_d = horizontal_max_u16_avx512(vmax);
    out_farthest_dist = max_d;
    const __m512i vt = _mm512_set1_epi16(static_cast<int16_t>(max_d));

    uint16_t best_idx = 0;
    bool have_best = false;
    uint32_t far_id = 0;
    uint16_t far_hash = 0;
    for (uint32_t base = 0; base < deg; base += 32U) {
        const uint32_t rem = std::min<uint32_t>(32U, deg - base);
        const __mmask32 valid =
            (rem == 32U) ? 0xFFFFFFFFU : static_cast<__mmask32>((1U << rem) - 1U);
        const __m512i v =
            _mm512_maskz_loadu_epi16(valid, reinterpret_cast<const void*>(dists + base));
        uint32_t m = _mm512_cmpeq_epi16_mask(v, vt) & valid;
        while (m != 0) {
            const auto idx = static_cast<uint16_t>(base + static_cast<uint32_t>(__builtin_ctz(m)));
            m &= (m - 1U);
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
                       make_generic_sq8_overlay<avx512_bw_backend>());

}  // namespace avx512

}  // namespace vsag::pipnn_simd::detail
