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

#ifdef __OPTIMIZE__
#define PIPNN_FORCE_INLINE __attribute__((always_inline)) inline
#else
#define PIPNN_FORCE_INLINE inline
#endif

PIPNN_FORCE_INLINE void
prefetch_vec_u8(const uint8_t* ptr, uint64_t dim_pad4) {
    _mm_prefetch(reinterpret_cast<const char*>(ptr), _MM_HINT_T0);
    if (dim_pad4 > 64) {
        _mm_prefetch(reinterpret_cast<const char*>(ptr + 64), _MM_HINT_T0);
    }
    if (dim_pad4 > 128) {
        _mm_prefetch(reinterpret_cast<const char*>(ptr + 128), _MM_HINT_T0);
    }
}

PIPNN_FORCE_INLINE void
copy_vec_u8_avx512(const uint8_t* src, uint8_t* dst, uint64_t bytes) {
    uint64_t i = 0;
    for (; i + 64 <= bytes; i += 64) {
        _mm512_storeu_si512(reinterpret_cast<void*>(dst + i),
                            _mm512_loadu_si512(reinterpret_cast<const void*>(src + i)));
    }
    if (i < bytes) {
        std::memcpy(dst + i, src + i, bytes - i);
    }
}

inline void
transpose_panel_16_u8_to_i8(const uint32_t* const ptrs[16],
                            uint64_t valid,
                            uint64_t total_tiles,
                            int8_t* dst_panel) {
    auto* panel_u32 = reinterpret_cast<uint32_t*>(dst_panel);
    for (uint64_t t = 0; t < total_tiles; ++t) {
        uint32_t* dst_tile = panel_u32 + t * 16;
        for (uint64_t lane = 0; lane < valid; ++lane) {
            dst_tile[lane] = ptrs[lane][t] ^ FLIP_U32;
        }
        for (uint64_t lane = valid; lane < 16; ++lane) {
            dst_tile[lane] = 0;
        }
    }
}

inline void
pack_leaf_u8_and_panels_avx512(const uint32_t* leaf_points,
                               uint64_t point_count,
                               const uint8_t* q_data_u8,
                               const QMeta* q_meta,
                               const uint32_t* global_ids_map,
                               bool ids_is_identity,
                               uint64_t dim,
                               uint64_t dim_pad4,
                               uint64_t q_stride,
                               bool init_farthest,
                               VnniScratch& scratch) {
    const auto dim_f = static_cast<float>(dim);
    const uint64_t total_tiles = dim_pad4 / 4;
    const uint64_t num_panels = (point_count + 15) / 16;
    const uint64_t padded_pts = num_panels * 16;
    const size_t panel_bytes = total_tiles * 64;

    scratch.EnsureU8(point_count * dim_pad4);
    scratch.EnsurePanels(num_panels * panel_bytes);
    scratch.EnsureMeta(padded_pts);

    for (uint64_t i = 0; i < point_count; ++i) {
        if (i + 6 < point_count) {
            const uint32_t pf = leaf_points[i + 6];
            prefetch_vec_u8(q_data_u8 + static_cast<size_t>(pf) * q_stride, dim_pad4);
            _mm_prefetch(reinterpret_cast<const char*>(q_meta + pf), _MM_HINT_T0);
        }
        const uint32_t pid = leaf_points[i];
        copy_vec_u8_avx512(q_data_u8 + static_cast<size_t>(pid) * q_stride,
                           scratch.u8_buf + i * dim_pad4,
                           dim_pad4);
        const QMeta& m = q_meta[pid];
        scratch.steps[i] = m.step;
        scratch.min_vals[i] = m.min_val;
        scratch.su[i] = m.su;
        scratch.c_vals[i] = m.min_val + 128.0F * m.step;
        scratch.sum_x[i] = dim_f * m.min_val + m.su;
        scratch.norms[i] = m.norm;
        scratch.global_ids[i] = ids_is_identity ? pid : global_ids_map[pid];
        scratch.topk_count[i] = 0;
        if (init_farthest) {
            scratch.farthest_dist[i] = INF_DIST;
            scratch.topk_farthest_pos[i] = 0;
        }
    }
    for (uint64_t i = point_count; i < padded_pts; ++i) {
        scratch.steps[i] = 0.0F;
        scratch.min_vals[i] = 0.0F;
        scratch.su[i] = 0.0F;
        scratch.c_vals[i] = 0.0F;
        scratch.sum_x[i] = 0.0F;
        scratch.norms[i] = INF_DIST;
        scratch.global_ids[i] = 0;
        if (init_farthest) {
            scratch.farthest_dist[i] = -INF_DIST;
            scratch.topk_count[i] = 0;
            scratch.topk_farthest_pos[i] = 0;
        }
    }

    for (uint64_t p = 0; p < num_panels; ++p) {
        const uint64_t base = p * 16;
        const uint64_t valid = std::min<uint64_t>(16, point_count - base);
        const uint32_t* ptrs[16];
        for (uint64_t lane = 0; lane < valid; ++lane) {
            ptrs[lane] =
                reinterpret_cast<const uint32_t*>(scratch.u8_buf + (base + lane) * dim_pad4);
        }
        transpose_panel_16_u8_to_i8(ptrs, valid, total_tiles, scratch.panel_buf + p * panel_bytes);
    }
}

// =============================================================================
// Shared AVX-512 VNNI Register-Blocked Micro-Kernels (4x4, 4x2, 4x1, 1x1)
// =============================================================================
PIPNN_FORCE_INLINE void
vnni_gemm_4x4(const int32_t* const qp[4],
              const int8_t* p0,
              const int8_t* p1,
              const int8_t* p2,
              const int8_t* p3,
              uint64_t total_tiles,
              __m512i (&c)[4][4]) {
    for (auto& row : c) {
        for (auto& acc : row) {
            acc = _mm512_setzero_si512();
        }
    }
    for (uint64_t t = 0; t < total_tiles; ++t) {
        const size_t off = t * 64;
        const __m512i b0 = _mm512_load_si512(reinterpret_cast<const void*>(p0 + off));
        const __m512i b1 = _mm512_load_si512(reinterpret_cast<const void*>(p1 + off));
        const __m512i b2 = _mm512_load_si512(reinterpret_cast<const void*>(p2 + off));
        const __m512i b3 = _mm512_load_si512(reinterpret_cast<const void*>(p3 + off));
        for (uint32_t r = 0; r < 4; ++r) {
            const __m512i qv = _mm512_set1_epi32(qp[r][t]);
            c[r][0] = _mm512_dpbusd_epi32(c[r][0], qv, b0);
            c[r][1] = _mm512_dpbusd_epi32(c[r][1], qv, b1);
            c[r][2] = _mm512_dpbusd_epi32(c[r][2], qv, b2);
            c[r][3] = _mm512_dpbusd_epi32(c[r][3], qv, b3);
        }
    }
}

PIPNN_FORCE_INLINE void
vnni_gemm_4x2(const int32_t* const qp[4],
              const int8_t* p0,
              const int8_t* p1,
              uint64_t total_tiles,
              __m512i (&c)[4][2]) {
    for (auto& row : c) {
        row[0] = _mm512_setzero_si512();
        row[1] = _mm512_setzero_si512();
    }
    for (uint64_t t = 0; t < total_tiles; ++t) {
        const size_t off = t * 64;
        const __m512i b0 = _mm512_load_si512(reinterpret_cast<const void*>(p0 + off));
        const __m512i b1 = _mm512_load_si512(reinterpret_cast<const void*>(p1 + off));
        for (uint32_t r = 0; r < 4; ++r) {
            const __m512i qv = _mm512_set1_epi32(qp[r][t]);
            c[r][0] = _mm512_dpbusd_epi32(c[r][0], qv, b0);
            c[r][1] = _mm512_dpbusd_epi32(c[r][1], qv, b1);
        }
    }
}

PIPNN_FORCE_INLINE void
vnni_gemm_4x1(const int32_t* const qp[4], const int8_t* p0, uint64_t total_tiles, __m512i (&c)[4]) {
    for (auto& acc : c) {
        acc = _mm512_setzero_si512();
    }
    for (uint64_t t = 0; t < total_tiles; ++t) {
        const __m512i b0 = _mm512_load_si512(reinterpret_cast<const void*>(p0 + t * 64));
        for (uint32_t r = 0; r < 4; ++r) {
            c[r] = _mm512_dpbusd_epi32(c[r], _mm512_set1_epi32(qp[r][t]), b0);
        }
    }
}

PIPNN_FORCE_INLINE __m512i
vnni_gemm_1x1(const int32_t* qp, const int8_t* p0, uint64_t total_tiles) {
    __m512i acc = _mm512_setzero_si512();
    for (uint64_t t = 0; t < total_tiles; ++t) {
        acc = _mm512_dpbusd_epi32(acc,
                                  _mm512_set1_epi32(qp[t]),
                                  _mm512_load_si512(reinterpret_cast<const void*>(p0 + t * 64)));
    }
    return acc;
}

template <MetricKind metric_kind>
PIPNN_FORCE_INLINE __m512
compute_panel_distance_avx512_t(__m512i acc_i32,
                                __m512 v_c_b,
                                __m512 v_sum_x_b,
                                __m512 v_step_b,
                                __m512 v_norm_b,
                                float step_q,
                                float min_q,
                                float su_q,
                                float norm_q) {
    __m512 dot =
        _mm512_mul_ps(_mm512_cvtepi32_ps(acc_i32), _mm512_mul_ps(_mm512_set1_ps(step_q), v_step_b));
    dot = _mm512_fmadd_ps(_mm512_set1_ps(su_q), v_c_b, dot);
    dot = _mm512_fmadd_ps(_mm512_set1_ps(min_q), v_sum_x_b, dot);
    __m512 d;
    if constexpr (metric_kind == MetricKind::L2_SQR) {
        const __m512 sum = _mm512_add_ps(_mm512_set1_ps(norm_q), v_norm_b);
        const __m512 raw = _mm512_fnmadd_ps(_mm512_set1_ps(2.0F), dot, sum);
        // Check non-finite on `raw` before clamping so -Inf maps to +Inf (matching scalar),
        // rather than clamping -Inf to 0.0F as a false nearest neighbor.
        const __mmask16 non_finite = _mm512_fpclass_ps_mask(raw, 0x99);
        return _mm512_mask_mov_ps(
            _mm512_max_ps(_mm512_setzero_ps(), raw), non_finite, _mm512_set1_ps(INF_DIST));
    } else if constexpr (metric_kind == MetricKind::IP) {
        d = _mm512_sub_ps(_mm512_set1_ps(1.0F), dot);
    } else {
        const __m512 sim =
            _mm512_min_ps(_mm512_set1_ps(1.0F), _mm512_max_ps(_mm512_set1_ps(-1.0F), dot));
        d = _mm512_sub_ps(_mm512_set1_ps(1.0F), sim);
    }
    // Map QNaN/SNaN/+Inf/-Inf (FPCLASS mask 0x99) to +Inf to match `sanitize_distance`.
    const __mmask16 non_finite = _mm512_fpclass_ps_mask(d, 0x99);
    return _mm512_mask_mov_ps(d, non_finite, _mm512_set1_ps(INF_DIST));
}

template <MetricKind metric_kind, uint32_t num_cols>
PIPNN_FORCE_INLINE void
eval_panel_block_4xn(const __m512i (&c)[4][num_cols],
                     const VnniScratch& panel_scratch,
                     uint64_t p_start,
                     const QMeta qm[4],
                     float (&block_d)[4][4][16]) {
    for (uint32_t j = 0; j < num_cols; ++j) {
        const uint64_t pb = (p_start + j) * 16;
        const __m512 vc = _mm512_load_ps(panel_scratch.c_vals + pb);
        const __m512 vx = _mm512_load_ps(panel_scratch.sum_x + pb);
        const __m512 vs = _mm512_load_ps(panel_scratch.steps + pb);
        const __m512 vn = _mm512_load_ps(panel_scratch.norms + pb);
        for (uint32_t r = 0; r < 4; ++r) {
            _mm512_store_ps(
                block_d[r][j],
                compute_panel_distance_avx512_t<metric_kind>(
                    c[r][j], vc, vx, vs, vn, qm[r].step, qm[r].min_val, qm[r].su, qm[r].norm));
        }
    }
}

// =============================================================================
// Register-Resident Branchless AVX-512 Per-Lane Top-K Helpers
// =============================================================================
template <uint32_t k_val>
PIPNN_FORCE_INLINE void
simd_topk_insert_reg(__m512 (&d)[k_val], __m512i (&idx)[k_val], __m512 dv, __m512i iv) {
    const __mmask16 lt_last = _mm512_cmp_ps_mask(dv, d[k_val - 1], _CMP_LT_OQ);
    if (lt_last == 0) {
        return;
    }
    if constexpr (k_val == 1) {
        d[0] = _mm512_mask_mov_ps(d[0], lt_last, dv);
        idx[0] = _mm512_mask_mov_epi32(idx[0], lt_last, iv);
    } else if constexpr (k_val == 2) {
        const __mmask16 lt0 = _mm512_cmp_ps_mask(dv, d[0], _CMP_LT_OQ);
        d[1] = _mm512_mask_mov_ps(d[1], lt_last, _mm512_mask_mov_ps(dv, lt0, d[0]));
        idx[1] = _mm512_mask_mov_epi32(idx[1], lt_last, _mm512_mask_mov_epi32(iv, lt0, idx[0]));
        d[0] = _mm512_mask_mov_ps(d[0], lt0, dv);
        idx[0] = _mm512_mask_mov_epi32(idx[0], lt0, iv);
    } else {
        __mmask16 lt[k_val];
        for (uint32_t s = 0; s + 1 < k_val; ++s) {
            lt[s] = _mm512_cmp_ps_mask(dv, d[s], _CMP_LT_OQ);
        }
        lt[k_val - 1] = lt_last;
        for (uint32_t s = k_val - 1; s > 0; --s) {
            d[s] = _mm512_mask_mov_ps(d[s], lt[s], _mm512_mask_mov_ps(dv, lt[s - 1], d[s - 1]));
            idx[s] = _mm512_mask_mov_epi32(
                idx[s], lt[s], _mm512_mask_mov_epi32(iv, lt[s - 1], idx[s - 1]));
        }
        d[0] = _mm512_mask_mov_ps(d[0], lt[0], dv);
        idx[0] = _mm512_mask_mov_epi32(idx[0], lt[0], iv);
    }
}

PIPNN_FORCE_INLINE void
simd_topk_insert_dyn(
    float* __restrict d_base, uint32_t* __restrict i_base, uint32_t k, __m512 dv, __m512i iv) {
    const __m512 d_last = _mm512_load_ps(d_base + static_cast<size_t>(k - 1) * 16);
    const __mmask16 lt_last = _mm512_cmp_ps_mask(dv, d_last, _CMP_LT_OQ);
    if (lt_last == 0) {
        return;
    }
    __m512 d[8];
    __m512i idx[8];
    __mmask16 lt[8];
    for (uint32_t s = 0; s + 1 < k; ++s) {
        d[s] = _mm512_load_ps(d_base + static_cast<size_t>(s) * 16);
        idx[s] =
            _mm512_load_si512(reinterpret_cast<const void*>(i_base + static_cast<size_t>(s) * 16));
        lt[s] = _mm512_cmp_ps_mask(dv, d[s], _CMP_LT_OQ);
    }
    d[k - 1] = d_last;
    idx[k - 1] =
        _mm512_load_si512(reinterpret_cast<const void*>(i_base + static_cast<size_t>(k - 1) * 16));
    lt[k - 1] = lt_last;

    for (uint32_t s = k - 1; s > 0; --s) {
        const __m512 new_d =
            _mm512_mask_mov_ps(d[s], lt[s], _mm512_mask_mov_ps(dv, lt[s - 1], d[s - 1]));
        const __m512i new_i =
            _mm512_mask_mov_epi32(idx[s], lt[s], _mm512_mask_mov_epi32(iv, lt[s - 1], idx[s - 1]));
        _mm512_store_ps(d_base + static_cast<size_t>(s) * 16, new_d);
        _mm512_store_si512(reinterpret_cast<void*>(i_base + static_cast<size_t>(s) * 16), new_i);
    }
    _mm512_store_ps(d_base, _mm512_mask_mov_ps(d[0], lt[0], dv));
    _mm512_store_si512(reinterpret_cast<void*>(i_base), _mm512_mask_mov_epi32(idx[0], lt[0], iv));
}

template <uint32_t k_const, uint32_t batch_n>
PIPNN_FORCE_INLINE void
simd_topk_insert_batch(uint32_t k,
                       float* __restrict d_base,
                       uint32_t* __restrict i_base,
                       const __m512 (&dv)[batch_n],
                       const __m512i (&iv)[batch_n]) {
    if constexpr (k_const > 0) {
        (void)k;
        const __m512 d_last = _mm512_load_ps(d_base + static_cast<size_t>(k_const - 1) * 16);
        __m512 d_min = dv[0];
        if constexpr (batch_n == 2) {
            d_min = _mm512_min_ps(dv[0], dv[1]);
        } else if constexpr (batch_n == 4) {
            d_min = _mm512_min_ps(_mm512_min_ps(dv[0], dv[1]), _mm512_min_ps(dv[2], dv[3]));
        }
        if (_mm512_cmp_ps_mask(d_min, d_last, _CMP_LT_OQ) == 0) {
            return;
        }
        __m512 d[k_const];
        __m512i idx[k_const];
        for (uint32_t s = 0; s + 1 < k_const; ++s) {
            d[s] = _mm512_load_ps(d_base + static_cast<size_t>(s) * 16);
            idx[s] = _mm512_load_si512(
                reinterpret_cast<const void*>(i_base + static_cast<size_t>(s) * 16));
        }
        d[k_const - 1] = d_last;
        idx[k_const - 1] = _mm512_load_si512(
            reinterpret_cast<const void*>(i_base + static_cast<size_t>(k_const - 1) * 16));
        for (uint32_t b = 0; b < batch_n; ++b) {
            simd_topk_insert_reg<k_const>(d, idx, dv[b], iv[b]);
        }
        for (uint32_t s = 0; s < k_const; ++s) {
            _mm512_store_ps(d_base + static_cast<size_t>(s) * 16, d[s]);
            _mm512_store_si512(reinterpret_cast<void*>(i_base + static_cast<size_t>(s) * 16),
                               idx[s]);
        }
    } else {
        for (uint32_t b = 0; b < batch_n; ++b) {
            simd_topk_insert_dyn(d_base, i_base, k, dv[b], iv[b]);
        }
    }
}

template <uint32_t k_const>
PIPNN_FORCE_INLINE void
simd_topk_insert(
    uint32_t k, float* __restrict d_base, uint32_t* __restrict i_base, __m512 dv, __m512i iv) {
    const __m512 dva[1] = {dv};
    const __m512i iva[1] = {iv};
    simd_topk_insert_batch<k_const, 1>(k, d_base, i_base, dva, iva);
}

PIPNN_FORCE_INLINE uint32_t
horizontal_reduce_simd_topk(const float* __restrict q_d,
                            const uint32_t* __restrict q_i,
                            uint32_t k,
                            float* __restrict out_d,
                            uint32_t* __restrict out_i) {
    alignas(64) float cur_d_arr[16];
    alignas(64) uint32_t cur_i_arr[16];
    uint8_t ptr[16] = {};
    __m512 cur_d = _mm512_load_ps(q_d);
    _mm512_store_ps(cur_d_arr, cur_d);
    _mm512_store_si512(reinterpret_cast<void*>(cur_i_arr),
                       _mm512_load_si512(reinterpret_cast<const void*>(q_i)));

    uint32_t out_cnt = 0;
    for (uint32_t s = 0; s < k; ++s) {
        const float best_d = _mm512_reduce_min_ps(cur_d);
        if (not is_finite_f32(best_d)) {
            break;
        }
        const __mmask16 eq = _mm512_cmp_ps_mask(cur_d, _mm512_set1_ps(best_d), _CMP_EQ_OQ);
        const auto lane = static_cast<uint32_t>(__builtin_ctz(eq));
        out_d[out_cnt] = best_d;
        out_i[out_cnt] = cur_i_arr[lane];
        ++out_cnt;

        const auto ns = static_cast<uint8_t>(ptr[lane] + 1U);
        ptr[lane] = ns;
        if (ns < k) {
            cur_d_arr[lane] = q_d[static_cast<size_t>(ns) * 16 + lane];
            cur_i_arr[lane] = q_i[static_cast<size_t>(ns) * 16 + lane];
        } else {
            cur_d_arr[lane] = INF_DIST;
        }
        cur_d = _mm512_load_ps(cur_d_arr);
    }
    return out_cnt;
}

__attribute__((noinline)) void
flush_leaf_mask_hits(uint64_t q_idx,
                     uint64_t panel_base,
                     uint32_t neighbor_count,
                     uint32_t q_mask,
                     uint32_t db_mask,
                     const float* tmp_d,
                     VnniScratch& scratch) {
    uint32_t m = q_mask;
    while (m != 0) {
        const auto lane = static_cast<uint32_t>(__builtin_ctz(m));
        m &= (m - 1U);
        update_leaf_topk(static_cast<uint32_t>(q_idx),
                         static_cast<uint32_t>(panel_base + lane),
                         sanitize_distance(tmp_d[lane]),
                         neighbor_count,
                         scratch.global_ids,
                         scratch);
    }
    m = db_mask;
    while (m != 0) {
        const auto lane = static_cast<uint32_t>(__builtin_ctz(m));
        m &= (m - 1U);
        update_leaf_topk(static_cast<uint32_t>(panel_base + lane),
                         static_cast<uint32_t>(q_idx),
                         sanitize_distance(tmp_d[lane]),
                         neighbor_count,
                         scratch.global_ids,
                         scratch);
    }
}

__attribute__((noinline)) void
flush_leader_mask_hits(uint64_t qi,
                       uint64_t panel_base,
                       uint32_t fanout,
                       uint32_t mask,
                       const float* tmp_d,
                       const VnniScratch& leader_scratch,
                       VnniScratch& worker_scratch) {
    uint32_t m = mask;
    while (m != 0) {
        const auto lane = static_cast<uint32_t>(__builtin_ctz(m));
        m &= (m - 1U);
        update_leader_topk(static_cast<uint32_t>(qi),
                           static_cast<uint32_t>(panel_base + lane),
                           sanitize_distance(tmp_d[lane]),
                           fanout,
                           leader_scratch.global_ids,
                           worker_scratch);
    }
}

__attribute__((noinline)) void
fill_overflow_leaf_topk_fallback(uint64_t i,
                                 uint64_t point_count,
                                 uint32_t target_cnt,
                                 const uint32_t* global_ids,
                                 uint32_t& out,
                                 float* out_d,
                                 uint32_t* out_i) {
    const uint32_t src_id = global_ids[i];
    while (out < target_cnt) {
        uint32_t best_j = UINT32_MAX;
        for (uint64_t j = 0; j < point_count; ++j) {
            if (j == i) {
                continue;
            }
            bool used = false;
            for (uint32_t s = 0; s < out; ++s) {
                if (out_i[s] == static_cast<uint32_t>(j)) {
                    used = true;
                    break;
                }
            }
            if (used) {
                continue;
            }
            if (best_j == UINT32_MAX or
                better_leaf(INF_DIST, src_id, global_ids[j], INF_DIST, global_ids[best_j])) {
                best_j = static_cast<uint32_t>(j);
            }
        }
        out_d[out] = INF_DIST;
        out_i[out] = best_j;
        ++out;
    }
}

__attribute__((noinline)) void
fill_overflow_leader_fallback(uint64_t leader_count,
                              uint32_t target_cnt,
                              const uint32_t* leader_global_ids,
                              uint32_t& filled,
                              uint32_t* dst) {
    while (filled < target_cnt) {
        uint32_t best_li = UINT32_MAX;
        for (uint64_t li = 0; li < leader_count; ++li) {
            bool used = false;
            for (uint32_t s = 0; s < filled; ++s) {
                if (dst[s] == static_cast<uint32_t>(li)) {
                    used = true;
                    break;
                }
            }
            if (used) {
                continue;
            }
            if (best_li == UINT32_MAX or leader_global_ids[li] < leader_global_ids[best_li]) {
                best_li = static_cast<uint32_t>(li);
            }
        }
        dst[filled++] = best_li;
    }
}

PIPNN_FORCE_INLINE void
check_and_scatter_leaf_masked_avx512(uint64_t q_idx,
                                     uint64_t panel_base,
                                     uint64_t point_count,
                                     uint32_t neighbor_count,
                                     __m512 d_vec,
                                     VnniScratch& scratch) {
    const uint64_t lo = (q_idx >= panel_base) ? (q_idx - panel_base + 1) : 0;
    const uint64_t hi = std::min<uint64_t>(16, point_count - panel_base);
    if (lo >= hi) {
        return;
    }
    const auto valid_mask = static_cast<uint16_t>(((1U << hi) - 1U) & ~((1U << lo) - 1U));
    const __mmask16 q_mask =
        ((scratch.topk_count[q_idx] < neighbor_count or
          not is_finite_f32(scratch.farthest_dist[q_idx]))
             ? 0xFFFFU
             : _mm512_cmp_ps_mask(
                   d_vec, _mm512_set1_ps(scratch.farthest_dist[q_idx]), _CMP_LE_OQ)) &
        valid_mask;
    const __m512 v_db_far = _mm512_load_ps(scratch.farthest_dist + panel_base);
    const __mmask16 db_mask = (_mm512_cmp_ps_mask(d_vec, v_db_far, _CMP_LE_OQ) |
                               _mm512_cmp_ps_mask(v_db_far, _mm512_set1_ps(SENTINEL), _CMP_GT_OQ)) &
                              valid_mask;
    if ((q_mask | db_mask) != 0) {
        alignas(64) float tmp_d[16];
        _mm512_store_ps(tmp_d, d_vec);
        flush_leaf_mask_hits(q_idx, panel_base, neighbor_count, q_mask, db_mask, tmp_d, scratch);
    }
}

PIPNN_FORCE_INLINE void
check_and_update_leader_avx512(uint64_t qi,
                               uint64_t panel_base,
                               uint16_t valid_mask,
                               uint32_t fanout,
                               __m512 d_vec,
                               const VnniScratch& leader_scratch,
                               VnniScratch& worker_scratch) {
    const __mmask16 mask =
        ((worker_scratch.topk_count[qi] < fanout or
          not is_finite_f32(worker_scratch.farthest_dist[qi]))
             ? 0xFFFFU
             : _mm512_cmp_ps_mask(
                   d_vec, _mm512_set1_ps(worker_scratch.farthest_dist[qi]), _CMP_LE_OQ)) &
        valid_mask;
    if (mask != 0) {
        alignas(64) float tmp_d[16];
        _mm512_store_ps(tmp_d, d_vec);
        flush_leader_mask_hits(qi, panel_base, fanout, mask, tmp_d, leader_scratch, worker_scratch);
    }
}

float
quantized_pair_distance_avx512_vnni(const uint8_t* qa_u8,
                                    const QMeta& ma,
                                    const uint8_t* qb_u8,
                                    const QMeta& mb,
                                    uint64_t dim,
                                    uint64_t /*q_stride*/,
                                    MetricKind metric) {
    const uint64_t dim_pad4 = align_pad(dim, 4);
    const __m512i flip = _mm512_set1_epi8(static_cast<char>(0x80));
    __m512i acc = _mm512_setzero_si512();
    uint64_t k = 0;
    for (; k + 64 <= dim_pad4; k += 64) {
        const __m512i va = _mm512_loadu_si512(reinterpret_cast<const void*>(qa_u8 + k));
        const __m512i vb =
            _mm512_xor_si512(_mm512_loadu_si512(reinterpret_cast<const void*>(qb_u8 + k)), flip);
        acc = _mm512_dpbusd_epi32(acc, va, vb);
    }
    int32_t sum = _mm512_reduce_add_epi32(acc);
    for (; k < dim_pad4; ++k) {
        const auto sb = static_cast<int8_t>(qb_u8[k] ^ 0x80U);
        sum += static_cast<int32_t>(qa_u8[k]) * static_cast<int32_t>(sb);
    }
    const float c_b = mb.min_val + 128.0F * mb.step;
    const float sum_x_b = static_cast<float>(dim) * mb.min_val + mb.su;
    const float dot =
        sq8_dot_from_signed_acc(sum, ma.step, ma.min_val, ma.su, mb.step, c_b, sum_x_b);
    return finalize_scalar_distance(dot, ma.norm, mb.norm, metric);
}

// =============================================================================
// Batched (4 x 2-panel) AVX-512 VNNI RobustPrune
// =============================================================================
template <MetricKind metric_kind>
PIPNN_FORCE_INLINE void
prune_check_panel_4(const __m512i acc[4],
                    const VnniScratch& prune_scratch,
                    uint32_t pb,
                    uint16_t vm,
                    __m512 v_alpha,
                    const QMeta c_meta[4],
                    const __m512 vsd[4],
                    uint32_t& alive) {
    const __m512 vc = _mm512_load_ps(prune_scratch.c_vals + pb);
    const __m512 vx = _mm512_load_ps(prune_scratch.sum_x + pb);
    const __m512 vs = _mm512_load_ps(prune_scratch.steps + pb);
    const __m512 vn = _mm512_load_ps(prune_scratch.norms + pb);
    for (uint32_t b = 0; b < 4; ++b) {
        if ((alive & (1U << b)) != 0 and
            (_mm512_cmp_ps_mask(
                 _mm512_mul_ps(v_alpha,
                               compute_panel_distance_avx512_t<metric_kind>(acc[b],
                                                                            vc,
                                                                            vx,
                                                                            vs,
                                                                            vn,
                                                                            c_meta[b].step,
                                                                            c_meta[b].min_val,
                                                                            c_meta[b].su,
                                                                            c_meta[b].norm)),
                 vsd[b],
                 _CMP_LT_OQ) &
             vm) != 0) {
            alive &= ~(1U << b);
        }
    }
}

template <MetricKind metric_kind>
uint32_t
quantized_robust_prune_panels_avx512_vnni_impl(const uint8_t* q_data_u8,
                                               const QMeta* q_meta,
                                               uint64_t dim,
                                               uint64_t dim_pad4,
                                               uint64_t q_stride,
                                               const uint32_t* ordered_cand_ids,
                                               const float* ordered_cand_dists,
                                               uint32_t num_cands,
                                               uint32_t max_degree,
                                               float alpha,
                                               uint32_t* out_selected) {
    if (num_cands == 0 or max_degree == 0) {
        return 0;
    }

    const auto dim_f = static_cast<float>(dim);
    const uint64_t total_tiles = dim_pad4 / 4;
    const uint32_t max_panels = (max_degree + 15U) / 16U;
    const uint32_t padded_surv = max_panels * 16U;
    const size_t panel_bytes = total_tiles * 64;

    thread_local VnniScratch prune_scratch;
    prune_scratch.EnsurePanels(static_cast<size_t>(max_panels) * panel_bytes);
    prune_scratch.EnsureMeta(padded_surv);

    for (uint32_t i = 0; i < padded_surv; ++i) {
        prune_scratch.steps[i] = 0.0F;
        prune_scratch.c_vals[i] = 0.0F;
        prune_scratch.sum_x[i] = 0.0F;
        prune_scratch.norms[i] = 0.0F;
    }

    auto insert_survivor = [&](uint32_t surv_id, const uint8_t* surv_u8, uint32_t slot) {
        out_selected[slot] = surv_id;
        const uint32_t p = slot / 16U;
        const uint32_t lane = slot % 16U;
        const QMeta& m = q_meta[surv_id];
        prune_scratch.steps[slot] = m.step;
        prune_scratch.c_vals[slot] = m.min_val + 128.0F * m.step;
        prune_scratch.sum_x[slot] = dim_f * m.min_val + m.su;
        prune_scratch.norms[slot] = m.norm;
        auto* panel_u32 = reinterpret_cast<uint32_t*>(prune_scratch.panel_buf +
                                                      static_cast<size_t>(p) * panel_bytes);
        const auto* s_u32 = reinterpret_cast<const uint32_t*>(surv_u8);
        for (uint64_t t = 0; t < total_tiles; ++t) {
            panel_u32[t * 16 + lane] = s_u32[t] ^ FLIP_U32;
        }
    };

    for (uint32_t k = 0; k < 8U and k < num_cands; ++k) {
        const uint32_t pf_id = ordered_cand_ids[k];
        prefetch_vec_u8(q_data_u8 + static_cast<size_t>(pf_id) * q_stride, dim_pad4);
        _mm_prefetch(reinterpret_cast<const char*>(q_meta + pf_id), _MM_HINT_T0);
    }

    uint32_t selected_count = 0;
    {
        const uint32_t c0 = ordered_cand_ids[0];
        insert_survivor(c0, q_data_u8 + static_cast<size_t>(c0) * q_stride, 0);
        selected_count = 1;
        if (selected_count == max_degree) {
            return selected_count;
        }
    }

    const __m512 v_alpha = _mm512_set1_ps(alpha);

    uint32_t c = 1;
    while (c < num_cands) {
        const uint32_t batch = std::min<uint32_t>(4U, num_cands - c);
        for (uint32_t k = 0; k < 4U and c + 8U + k < num_cands; ++k) {
            const uint32_t pf_id = ordered_cand_ids[c + 8U + k];
            prefetch_vec_u8(q_data_u8 + static_cast<size_t>(pf_id) * q_stride, dim_pad4);
            _mm_prefetch(reinterpret_cast<const char*>(q_meta + pf_id), _MM_HINT_T0);
        }

        uint32_t cands[4];
        float src_dists[4];
        QMeta c_meta[4];
        const uint8_t* c_u8[4];
        const int32_t* qp[4];

        for (uint32_t b = 0; b < batch; ++b) {
            const uint32_t cid = ordered_cand_ids[c + b];
            cands[b] = cid;
            src_dists[b] = ordered_cand_dists[c + b];
            c_meta[b] = q_meta[cid];
            c_u8[b] = q_data_u8 + static_cast<size_t>(cid) * q_stride;
            qp[b] = reinterpret_cast<const int32_t*>(c_u8[b]);
        }

        uint32_t alive = (1U << batch) - 1U;
        const uint32_t active_panels = (selected_count + 15U) / 16U;

        if (batch == 4U) {
            const __m512 vsd[4] = {_mm512_set1_ps(src_dists[0]),
                                   _mm512_set1_ps(src_dists[1]),
                                   _mm512_set1_ps(src_dists[2]),
                                   _mm512_set1_ps(src_dists[3])};

            uint32_t p = 0;
            for (; p + 2U <= active_panels and alive != 0; p += 2U) {
                const uint32_t pb0 = p * 16U;
                const uint32_t pb1 = (p + 1U) * 16U;
                const uint32_t v1 = std::min<uint32_t>(16U, selected_count - pb1);
                constexpr uint16_t vm0 = 0xFFFFU;
                const auto vm1 = static_cast<uint16_t>((1ULL << v1) - 1ULL);
                const int8_t* p0 = prune_scratch.panel_buf + static_cast<size_t>(p) * panel_bytes;
                const int8_t* p1 =
                    prune_scratch.panel_buf + static_cast<size_t>(p + 1U) * panel_bytes;

                __m512i acc2[4][2];
                vnni_gemm_4x2(qp, p0, p1, total_tiles, acc2);

                const __m512i col0[4] = {acc2[0][0], acc2[1][0], acc2[2][0], acc2[3][0]};
                prune_check_panel_4<metric_kind>(
                    col0, prune_scratch, pb0, vm0, v_alpha, c_meta, vsd, alive);
                if (alive != 0) {
                    const __m512i col1[4] = {acc2[0][1], acc2[1][1], acc2[2][1], acc2[3][1]};
                    prune_check_panel_4<metric_kind>(
                        col1, prune_scratch, pb1, vm1, v_alpha, c_meta, vsd, alive);
                }
            }

            if (p < active_panels and alive != 0) {
                const uint32_t pb = p * 16U;
                const uint32_t valid = std::min<uint32_t>(16U, selected_count - pb);
                const auto vm = static_cast<uint16_t>((1ULL << valid) - 1ULL);
                const int8_t* p0 = prune_scratch.panel_buf + static_cast<size_t>(p) * panel_bytes;
                __m512i acc[4];
                vnni_gemm_4x1(qp, p0, total_tiles, acc);
                prune_check_panel_4<metric_kind>(
                    acc, prune_scratch, pb, vm, v_alpha, c_meta, vsd, alive);
            }
        } else {
            for (uint32_t p = 0; p < active_panels and alive != 0; ++p) {
                const uint32_t pb = p * 16U;
                const uint32_t valid = std::min<uint32_t>(16U, selected_count - pb);
                const auto vm = static_cast<uint16_t>((1ULL << valid) - 1ULL);
                const int8_t* p0 = prune_scratch.panel_buf + static_cast<size_t>(p) * panel_bytes;
                const __m512 vc = _mm512_load_ps(prune_scratch.c_vals + pb);
                const __m512 vx = _mm512_load_ps(prune_scratch.sum_x + pb);
                const __m512 vs = _mm512_load_ps(prune_scratch.steps + pb);
                const __m512 vn = _mm512_load_ps(prune_scratch.norms + pb);
                for (uint32_t b = 0; b < batch; ++b) {
                    if ((alive & (1U << b)) == 0) {
                        continue;
                    }
                    const __m512i acc = vnni_gemm_1x1(qp[b], p0, total_tiles);
                    const __m512 d = compute_panel_distance_avx512_t<metric_kind>(acc,
                                                                                  vc,
                                                                                  vx,
                                                                                  vs,
                                                                                  vn,
                                                                                  c_meta[b].step,
                                                                                  c_meta[b].min_val,
                                                                                  c_meta[b].su,
                                                                                  c_meta[b].norm);
                    if ((_mm512_cmp_ps_mask(
                             _mm512_mul_ps(v_alpha, d), _mm512_set1_ps(src_dists[b]), _CMP_LT_OQ) &
                         vm) != 0) {
                        alive &= ~(1U << b);
                    }
                }
            }
        }

        uint32_t batch_new[4];
        uint32_t batch_new_cnt = 0;
        for (uint32_t b = 0; b < batch; ++b) {
            if ((alive & (1U << b)) == 0) {
                continue;
            }
            bool pruned_intra = false;
            for (uint32_t s = 0; s < batch_new_cnt; ++s) {
                const uint32_t sb = batch_new[s];
                const float d = quantized_pair_distance_avx512_vnni(
                    c_u8[b], c_meta[b], c_u8[sb], c_meta[sb], dim, q_stride, metric_kind);
                if (alpha * d < src_dists[b]) {
                    pruned_intra = true;
                    break;
                }
            }
            if (not pruned_intra) {
                insert_survivor(cands[b], c_u8[b], selected_count);
                batch_new[batch_new_cnt++] = b;
                ++selected_count;
                if (selected_count == max_degree) {
                    return selected_count;
                }
            }
        }
        c += batch;
    }
    return selected_count;
}

// =============================================================================
// Fused Leaf Lower-Triangle 4 x 4 AVX-512 VNNI + 4-Way Register-Resident Top-K
// =============================================================================
template <MetricKind metric_kind, uint32_t k_const>
void
fused_leaf_topk_simd_avx512_vnni_impl(const uint32_t* leaf_points,
                                      uint64_t point_count,
                                      const uint8_t* q_data_u8,
                                      const QMeta* q_meta,
                                      const uint32_t* global_ids_map,
                                      bool ids_is_identity,
                                      uint64_t dim,
                                      uint64_t dim_pad4,
                                      uint64_t q_stride,
                                      uint32_t neighbor_count,
                                      VnniScratch& scratch) {
    const uint32_t k = (k_const > 0) ? k_const : std::clamp(neighbor_count, 1U, 8U);
    const uint64_t total_tiles = dim_pad4 / 4;
    const uint64_t num_panels = (point_count + 15) / 16;
    const uint64_t padded_pts = num_panels * 16;
    const size_t panel_bytes = total_tiles * 64;

    scratch.EnsureTopK(padded_pts, k);
    scratch.EnsureDbTopK(num_panels, k);
    pack_leaf_u8_and_panels_avx512(leaf_points,
                                   point_count,
                                   q_data_u8,
                                   q_meta,
                                   global_ids_map,
                                   ids_is_identity,
                                   dim,
                                   dim_pad4,
                                   q_stride,
                                   false,
                                   scratch);

    const __m512 v_inf = _mm512_set1_ps(INF_DIST);
    const __m512i v_invalid = _mm512_set1_epi32(-1);
    const __m512i v_lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const size_t total_db_vecs = num_panels * k;
    for (size_t v = 0; v < total_db_vecs; ++v) {
        _mm512_store_ps(scratch.db_topk_d + v * 16, v_inf);
        _mm512_store_si512(reinterpret_cast<void*>(scratch.db_topk_i + v * 16), v_invalid);
    }

    const uint64_t full_interior_end = point_count / 16;
    alignas(64) float block_d[4][4][16];
    alignas(64) float q_d[4][8][16];
    alignas(64) uint32_t q_i[4][8][16];

    for (uint64_t q0 = 0; q0 < point_count; q0 += 4) {
        const uint64_t mq = std::min<uint64_t>(4, point_count - q0);
        const uint64_t first_panel = q0 / 16;

        for (uint64_t r = 0; r < mq; ++r) {
            for (uint32_t s = 0; s < k; ++s) {
                _mm512_store_ps(q_d[r][s], v_inf);
                _mm512_store_si512(reinterpret_cast<void*>(q_i[r][s]), v_invalid);
            }
        }

        if (mq == 4) {
            const int32_t* qp[4];
            QMeta qm[4];
            __m512i v_q[4];
            for (uint64_t r = 0; r < 4; ++r) {
                qp[r] = reinterpret_cast<const int32_t*>(scratch.u8_buf + (q0 + r) * dim_pad4);
                qm[r] = {scratch.steps[q0 + r],
                         scratch.min_vals[q0 + r],
                         scratch.su[q0 + r],
                         scratch.norms[q0 + r]};
                v_q[r] = _mm512_set1_epi32(static_cast<int32_t>(q0 + r));
            }

            auto process_single_panel_4 = [&](uint64_t p, bool diagonal) {
                const uint64_t pb = p * 16;
                const int8_t* p_ptr = scratch.panel_buf + p * panel_bytes;
                __m512i acc[4];
                vnni_gemm_4x1(qp, p_ptr, total_tiles, acc);
                const __m512 vc = _mm512_load_ps(scratch.c_vals + pb);
                const __m512 vx = _mm512_load_ps(scratch.sum_x + pb);
                const __m512 vs = _mm512_load_ps(scratch.steps + pb);
                const __m512 vn = _mm512_load_ps(scratch.norms + pb);
                const uint64_t hi = std::min<uint64_t>(16, point_count - pb);
                const auto tail_mask = static_cast<__mmask16>((1ULL << hi) - 1ULL);
                const __m512i v_db_idx =
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>(pb)), v_lanes);
                __m512 dv[4];
                for (uint64_t r = 0; r < 4; ++r) {
                    __mmask16 vmask = tail_mask;
                    if (diagonal) {
                        const uint64_t qi = q0 + r;
                        const uint64_t lo = qi - pb + 1;
                        vmask =
                            (lo >= hi)
                                ? 0
                                : static_cast<__mmask16>(((1U << hi) - 1U) & ~((1U << lo) - 1U));
                    }
                    dv[r] = _mm512_mask_mov_ps(
                        v_inf,
                        vmask,
                        compute_panel_distance_avx512_t<metric_kind>(acc[r],
                                                                     vc,
                                                                     vx,
                                                                     vs,
                                                                     vn,
                                                                     qm[r].step,
                                                                     qm[r].min_val,
                                                                     qm[r].su,
                                                                     qm[r].norm));
                    simd_topk_insert<k_const>(k, q_d[r][0], q_i[r][0], dv[r], v_db_idx);
                }
                simd_topk_insert_batch<k_const, 4>(
                    k, scratch.db_topk_d + p * k * 16, scratch.db_topk_i + p * k * 16, dv, v_q);
            };

            uint64_t p = first_panel;
            while (p < num_panels and p * 16 <= q0 + 3) {
                process_single_panel_4(p, true);
                ++p;
            }

            for (; p + 4 <= full_interior_end; p += 4) {
                __m512i c[4][4];
                vnni_gemm_4x4(qp,
                              scratch.panel_buf + (p + 0) * panel_bytes,
                              scratch.panel_buf + (p + 1) * panel_bytes,
                              scratch.panel_buf + (p + 2) * panel_bytes,
                              scratch.panel_buf + (p + 3) * panel_bytes,
                              total_tiles,
                              c);
                eval_panel_block_4xn<metric_kind, 4>(c, scratch, p, qm, block_d);

                const __m512i vi[4] = {
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 0) * 16)),
                                     v_lanes),
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 1) * 16)),
                                     v_lanes),
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 2) * 16)),
                                     v_lanes),
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 3) * 16)),
                                     v_lanes),
                };
                for (uint64_t r = 0; r < 4; ++r) {
                    const __m512 dv[4] = {_mm512_load_ps(block_d[r][0]),
                                          _mm512_load_ps(block_d[r][1]),
                                          _mm512_load_ps(block_d[r][2]),
                                          _mm512_load_ps(block_d[r][3])};
                    simd_topk_insert_batch<k_const, 4>(k, q_d[r][0], q_i[r][0], dv, vi);
                }
                for (uint64_t j = 0; j < 4; ++j) {
                    const uint64_t pj = p + j;
                    const __m512 dv[4] = {_mm512_load_ps(block_d[0][j]),
                                          _mm512_load_ps(block_d[1][j]),
                                          _mm512_load_ps(block_d[2][j]),
                                          _mm512_load_ps(block_d[3][j])};
                    simd_topk_insert_batch<k_const, 4>(k,
                                                       scratch.db_topk_d + pj * k * 16,
                                                       scratch.db_topk_i + pj * k * 16,
                                                       dv,
                                                       v_q);
                }
            }

            for (; p < num_panels; ++p) {
                process_single_panel_4(p, false);
            }
        } else {
            for (uint64_t p = first_panel; p < num_panels; ++p) {
                const uint64_t pb = p * 16;
                const int8_t* p_ptr = scratch.panel_buf + p * panel_bytes;
                const __m512 vc = _mm512_load_ps(scratch.c_vals + pb);
                const __m512 vx = _mm512_load_ps(scratch.sum_x + pb);
                const __m512 vs = _mm512_load_ps(scratch.steps + pb);
                const __m512 vn = _mm512_load_ps(scratch.norms + pb);
                const __m512i v_db_idx =
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>(pb)), v_lanes);
                float* db_d = scratch.db_topk_d + p * k * 16;
                uint32_t* db_i = scratch.db_topk_i + p * k * 16;
                const uint64_t hi = std::min<uint64_t>(16, point_count - pb);
                for (uint64_t r = 0; r < mq; ++r) {
                    const uint64_t qi = q0 + r;
                    const uint64_t lo = qi - pb + 1;
                    if (lo >= hi) {
                        continue;
                    }
                    const auto* qp =
                        reinterpret_cast<const int32_t*>(scratch.u8_buf + qi * dim_pad4);
                    const __m512i acc = vnni_gemm_1x1(qp, p_ptr, total_tiles);
                    const auto vmask =
                        static_cast<__mmask16>(((1U << hi) - 1U) & ~((1U << lo) - 1U));
                    const __m512 dv = _mm512_mask_mov_ps(
                        v_inf,
                        vmask,
                        compute_panel_distance_avx512_t<metric_kind>(acc,
                                                                     vc,
                                                                     vx,
                                                                     vs,
                                                                     vn,
                                                                     scratch.steps[qi],
                                                                     scratch.min_vals[qi],
                                                                     scratch.su[qi],
                                                                     scratch.norms[qi]));
                    simd_topk_insert<k_const>(k, q_d[r][0], q_i[r][0], dv, v_db_idx);
                    simd_topk_insert<k_const>(
                        k, db_d, db_i, dv, _mm512_set1_epi32(static_cast<int32_t>(qi)));
                }
            }
        }

        for (uint64_t r = 0; r < mq; ++r) {
            const uint64_t qi = q0 + r;
            scratch.topk_count[qi] = horizontal_reduce_simd_topk(
                q_d[r][0], q_i[r][0], k, scratch.topk_dists + qi * k, scratch.topk_idx + qi * k);
        }
    }

    for (uint64_t i = 0; i < point_count; ++i) {
        const uint64_t p = i / 16;
        const uint64_t lane = i % 16;
        const float* db_d_panel = scratch.db_topk_d + p * k * 16;
        const uint32_t* db_i_panel = scratch.db_topk_i + p * k * 16;

        float qd[8];
        uint32_t qi_arr[8];
        const uint32_t q_cnt = scratch.topk_count[i];
        float* out_d = scratch.topk_dists + i * k;
        uint32_t* out_i = scratch.topk_idx + i * k;
        for (uint32_t a = 0; a < q_cnt; ++a) {
            qd[a] = out_d[a];
            qi_arr[a] = out_i[a];
        }

        uint32_t a = 0;
        uint32_t b = 0;
        uint32_t out = 0;
        float db_d_cur = db_d_panel[lane];
        bool db_valid = (k > 0) and is_finite_f32(db_d_cur);
        while (out < k) {
            const bool a_ok = (a < q_cnt);
            if (not a_ok and not db_valid) {
                break;
            }
            if (a_ok and (not db_valid or qd[a] <= db_d_cur)) {
                out_d[out] = qd[a];
                out_i[out] = qi_arr[a];
                ++a;
            } else {
                out_d[out] = db_d_cur;
                out_i[out] = db_i_panel[static_cast<size_t>(b) * 16 + lane];
                ++b;
                if (b < k) {
                    db_d_cur = db_d_panel[static_cast<size_t>(b) * 16 + lane];
                    db_valid = is_finite_f32(db_d_cur);
                } else {
                    db_valid = false;
                }
            }
            ++out;
        }
        const auto target_cnt = static_cast<uint32_t>(std::min<uint64_t>(k, point_count - 1));
        if (out < target_cnt) [[unlikely]] {
            fill_overflow_leaf_topk_fallback(
                i, point_count, target_cnt, scratch.global_ids, out, out_d, out_i);
        }
        scratch.topk_count[i] = out;
    }
}

template <MetricKind metric_kind>
void
fused_leaf_topk_scalar_fallback_impl(const uint32_t* leaf_points,
                                     uint64_t point_count,
                                     const uint8_t* q_data_u8,
                                     const QMeta* q_meta,
                                     const uint32_t* global_ids_map,
                                     bool ids_is_identity,
                                     uint64_t dim,
                                     uint64_t dim_pad4,
                                     uint64_t q_stride,
                                     uint32_t neighbor_count,
                                     VnniScratch& scratch) {
    const uint64_t total_tiles = dim_pad4 / 4;
    const uint64_t num_panels = (point_count + 15) / 16;
    const uint64_t padded_pts = num_panels * 16;
    const size_t panel_bytes = total_tiles * 64;

    scratch.EnsureTopK(padded_pts, neighbor_count);
    pack_leaf_u8_and_panels_avx512(leaf_points,
                                   point_count,
                                   q_data_u8,
                                   q_meta,
                                   global_ids_map,
                                   ids_is_identity,
                                   dim,
                                   dim_pad4,
                                   q_stride,
                                   true,
                                   scratch);

    for (uint64_t q0 = 0; q0 < point_count; ++q0) {
        const auto* qp = reinterpret_cast<const int32_t*>(scratch.u8_buf + q0 * dim_pad4);
        const float st = scratch.steps[q0];
        const float mn = scratch.min_vals[q0];
        const float su = scratch.su[q0];
        const float nq = scratch.norms[q0];
        for (uint64_t p = q0 / 16; p < num_panels; ++p) {
            const uint64_t pb = p * 16;
            const __m512i acc = vnni_gemm_1x1(qp, scratch.panel_buf + p * panel_bytes, total_tiles);
            const __m512 vc = _mm512_load_ps(scratch.c_vals + pb);
            const __m512 vx = _mm512_load_ps(scratch.sum_x + pb);
            const __m512 vs = _mm512_load_ps(scratch.steps + pb);
            const __m512 vn = _mm512_load_ps(scratch.norms + pb);
            check_and_scatter_leaf_masked_avx512(
                q0,
                pb,
                point_count,
                neighbor_count,
                compute_panel_distance_avx512_t<metric_kind>(acc, vc, vx, vs, vn, st, mn, su, nq),
                scratch);
        }
    }
    for (uint64_t i = 0; i < point_count; ++i) {
        sort_leaf_topk_row(static_cast<uint32_t>(i), neighbor_count, scratch.global_ids, scratch);
    }
}

template <MetricKind metric_kind>
void
dispatch_leaf_topk_by_k(const uint32_t* leaf_points,
                        uint64_t point_count,
                        const uint8_t* q_data_u8,
                        const QMeta* q_meta,
                        const uint32_t* global_ids_map,
                        bool ids_is_identity,
                        uint64_t dim,
                        uint64_t dim_pad4,
                        uint64_t q_stride,
                        uint32_t neighbor_count,
                        VnniScratch& scratch) {
    auto run_const = [&](auto k_tag) {
        fused_leaf_topk_simd_avx512_vnni_impl<metric_kind, k_tag.value>(leaf_points,
                                                                        point_count,
                                                                        q_data_u8,
                                                                        q_meta,
                                                                        global_ids_map,
                                                                        ids_is_identity,
                                                                        dim,
                                                                        dim_pad4,
                                                                        q_stride,
                                                                        neighbor_count,
                                                                        scratch);
    };
    if (neighbor_count == 5) {
        run_const(std::integral_constant<uint32_t, 5>{});
    } else if (neighbor_count == 2) {
        run_const(std::integral_constant<uint32_t, 2>{});
    } else if (neighbor_count == 3) {
        run_const(std::integral_constant<uint32_t, 3>{});
    } else if (neighbor_count == 4) {
        run_const(std::integral_constant<uint32_t, 4>{});
    } else if (neighbor_count >= 1 and neighbor_count <= 8) {
        run_const(std::integral_constant<uint32_t, 0>{});
    } else {
        fused_leaf_topk_scalar_fallback_impl<metric_kind>(leaf_points,
                                                          point_count,
                                                          q_data_u8,
                                                          q_meta,
                                                          global_ids_map,
                                                          ids_is_identity,
                                                          dim,
                                                          dim_pad4,
                                                          q_stride,
                                                          neighbor_count,
                                                          scratch);
    }
}

// =============================================================================
// Zero-copy Fused Leader Assignment AVX-512 VNNI
// =============================================================================
template <MetricKind metric_kind, uint32_t k_const>
void
assign_stripe_small_fanout_avx512_impl(const uint32_t* points,
                                       uint64_t stripe_size,
                                       const VnniScratch& leader_scratch,
                                       uint64_t leader_count,
                                       const uint8_t* q_data_u8,
                                       const QMeta* q_meta,
                                       uint64_t dim_pad4,
                                       uint64_t q_stride,
                                       uint32_t fanout,
                                       uint32_t* out_assignments) {
    const uint32_t k = (k_const > 0) ? k_const : fanout;
    const uint64_t total_tiles = dim_pad4 / 4;
    const uint64_t num_panels = (leader_count + 15) / 16;
    const uint64_t full_panels = leader_count / 16;
    const size_t panel_bytes = total_tiles * 64;

    const __m512 v_inf = _mm512_set1_ps(INF_DIST);
    const __m512i v_invalid = _mm512_set1_epi32(-1);
    const __m512i v_lanes = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    alignas(64) float block_d[4][4][16];
    alignas(64) float q_d[4][4][16];
    alignas(64) uint32_t q_i[4][4][16];

    for (uint64_t q0 = 0; q0 < stripe_size; q0 += 4) {
        const uint64_t mq = std::min<uint64_t>(4, stripe_size - q0);
        for (uint64_t r = 0; r < 4 and q0 + 4 + r < stripe_size; ++r) {
            const uint32_t pf = points[q0 + 4 + r];
            prefetch_vec_u8(q_data_u8 + static_cast<size_t>(pf) * q_stride, dim_pad4);
            _mm_prefetch(reinterpret_cast<const char*>(q_meta + pf), _MM_HINT_T0);
        }

        for (uint64_t r = 0; r < mq; ++r) {
            for (uint32_t s = 0; s < k; ++s) {
                _mm512_store_ps(q_d[r][s], v_inf);
                _mm512_store_si512(reinterpret_cast<void*>(q_i[r][s]), v_invalid);
            }
        }

        if (mq == 4) {
            const int32_t* qp[4];
            QMeta qm[4];
            for (uint64_t r = 0; r < 4; ++r) {
                const uint32_t pid = points[q0 + r];
                qp[r] = reinterpret_cast<const int32_t*>(q_data_u8 +
                                                         static_cast<size_t>(pid) * q_stride);
                qm[r] = q_meta[pid];
            }

            uint64_t p = 0;
            for (; p + 4 <= full_panels; p += 4) {
                __m512i c[4][4];
                vnni_gemm_4x4(qp,
                              leader_scratch.panel_buf + (p + 0) * panel_bytes,
                              leader_scratch.panel_buf + (p + 1) * panel_bytes,
                              leader_scratch.panel_buf + (p + 2) * panel_bytes,
                              leader_scratch.panel_buf + (p + 3) * panel_bytes,
                              total_tiles,
                              c);
                eval_panel_block_4xn<metric_kind, 4>(c, leader_scratch, p, qm, block_d);

                const __m512i vi[4] = {
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 0) * 16)),
                                     v_lanes),
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 1) * 16)),
                                     v_lanes),
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 2) * 16)),
                                     v_lanes),
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 3) * 16)),
                                     v_lanes),
                };
                for (uint64_t r = 0; r < 4; ++r) {
                    const __m512 dv[4] = {_mm512_load_ps(block_d[r][0]),
                                          _mm512_load_ps(block_d[r][1]),
                                          _mm512_load_ps(block_d[r][2]),
                                          _mm512_load_ps(block_d[r][3])};
                    simd_topk_insert_batch<k_const, 4>(k, q_d[r][0], q_i[r][0], dv, vi);
                }
            }

            for (; p + 2 <= full_panels; p += 2) {
                __m512i c[4][2];
                vnni_gemm_4x2(qp,
                              leader_scratch.panel_buf + (p + 0) * panel_bytes,
                              leader_scratch.panel_buf + (p + 1) * panel_bytes,
                              total_tiles,
                              c);
                eval_panel_block_4xn<metric_kind, 2>(c, leader_scratch, p, qm, block_d);

                const __m512i vi[2] = {
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 0) * 16)),
                                     v_lanes),
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>((p + 1) * 16)),
                                     v_lanes),
                };
                for (uint64_t r = 0; r < 4; ++r) {
                    const __m512 dv[2] = {_mm512_load_ps(block_d[r][0]),
                                          _mm512_load_ps(block_d[r][1])};
                    simd_topk_insert_batch<k_const, 2>(k, q_d[r][0], q_i[r][0], dv, vi);
                }
            }

            for (; p < num_panels; ++p) {
                const uint64_t pb = p * 16;
                const uint64_t valid = std::min<uint64_t>(16, leader_count - pb);
                const auto vmask = static_cast<__mmask16>((1ULL << valid) - 1ULL);
                __m512i acc[4];
                vnni_gemm_4x1(qp, leader_scratch.panel_buf + p * panel_bytes, total_tiles, acc);
                const __m512 vc = _mm512_load_ps(leader_scratch.c_vals + pb);
                const __m512 vx = _mm512_load_ps(leader_scratch.sum_x + pb);
                const __m512 vs = _mm512_load_ps(leader_scratch.steps + pb);
                const __m512 vn = _mm512_load_ps(leader_scratch.norms + pb);
                const __m512i v_idx =
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>(pb)), v_lanes);
                for (uint64_t r = 0; r < 4; ++r) {
                    const __m512 dv = _mm512_mask_mov_ps(
                        v_inf,
                        vmask,
                        compute_panel_distance_avx512_t<metric_kind>(acc[r],
                                                                     vc,
                                                                     vx,
                                                                     vs,
                                                                     vn,
                                                                     qm[r].step,
                                                                     qm[r].min_val,
                                                                     qm[r].su,
                                                                     qm[r].norm));
                    simd_topk_insert<k_const>(k, q_d[r][0], q_i[r][0], dv, v_idx);
                }
            }
        } else {
            for (uint64_t p = 0; p < num_panels; ++p) {
                const uint64_t pb = p * 16;
                const uint64_t valid = std::min<uint64_t>(16, leader_count - pb);
                const auto vmask = static_cast<__mmask16>((1ULL << valid) - 1ULL);
                const int8_t* p_ptr = leader_scratch.panel_buf + p * panel_bytes;
                const __m512 vc = _mm512_load_ps(leader_scratch.c_vals + pb);
                const __m512 vx = _mm512_load_ps(leader_scratch.sum_x + pb);
                const __m512 vs = _mm512_load_ps(leader_scratch.steps + pb);
                const __m512 vn = _mm512_load_ps(leader_scratch.norms + pb);
                const __m512i v_idx =
                    _mm512_add_epi32(_mm512_set1_epi32(static_cast<int32_t>(pb)), v_lanes);
                for (uint64_t r = 0; r < mq; ++r) {
                    const uint32_t pid = points[q0 + r];
                    const QMeta& mq_meta = q_meta[pid];
                    const auto* qp = reinterpret_cast<const int32_t*>(
                        q_data_u8 + static_cast<size_t>(pid) * q_stride);
                    const __m512i acc = vnni_gemm_1x1(qp, p_ptr, total_tiles);
                    const __m512 dv = _mm512_mask_mov_ps(
                        v_inf,
                        vmask,
                        compute_panel_distance_avx512_t<metric_kind>(acc,
                                                                     vc,
                                                                     vx,
                                                                     vs,
                                                                     vn,
                                                                     mq_meta.step,
                                                                     mq_meta.min_val,
                                                                     mq_meta.su,
                                                                     mq_meta.norm));
                    simd_topk_insert<k_const>(k, q_d[r][0], q_i[r][0], dv, v_idx);
                }
            }
        }

        float tmp_d[4];
        const auto target_cnt = static_cast<uint32_t>(std::min<uint64_t>(k, leader_count));
        for (uint64_t r = 0; r < mq; ++r) {
            const uint64_t qi = q0 + r;
            uint32_t* dst = out_assignments + qi * k;
            uint32_t filled = horizontal_reduce_simd_topk(q_d[r][0], q_i[r][0], k, tmp_d, dst);
            if (filled < target_cnt) [[unlikely]] {
                fill_overflow_leader_fallback(
                    leader_count, target_cnt, leader_scratch.global_ids, filled, dst);
            }
        }
    }
}

template <MetricKind metric_kind>
void
assign_stripe_large_fanout_avx512_impl(const uint32_t* points,
                                       uint64_t stripe_size,
                                       const VnniScratch& leader_scratch,
                                       uint64_t leader_count,
                                       const uint8_t* q_data_u8,
                                       const QMeta* q_meta,
                                       uint64_t dim_pad4,
                                       uint64_t q_stride,
                                       uint32_t fanout,
                                       uint32_t* out_assignments,
                                       VnniScratch& worker_scratch) {
    const uint64_t total_tiles = dim_pad4 / 4;
    const uint64_t num_panels = (leader_count + 15) / 16;
    const uint64_t full_panels = leader_count / 16;
    const size_t panel_bytes = total_tiles * 64;

    worker_scratch.EnsureTopK(stripe_size, fanout);
    for (uint64_t i = 0; i < stripe_size; ++i) {
        worker_scratch.farthest_dist[i] = INF_DIST;
        worker_scratch.topk_count[i] = 0;
        worker_scratch.topk_farthest_pos[i] = 0;
    }

    alignas(64) float block_d[4][4][16];

    for (uint64_t q0 = 0; q0 < stripe_size; q0 += 4) {
        const uint64_t mq = std::min<uint64_t>(4, stripe_size - q0);
        for (uint64_t r = 0; r < 4 and q0 + 4 + r < stripe_size; ++r) {
            const uint32_t pf = points[q0 + 4 + r];
            prefetch_vec_u8(q_data_u8 + static_cast<size_t>(pf) * q_stride, dim_pad4);
            _mm_prefetch(reinterpret_cast<const char*>(q_meta + pf), _MM_HINT_T0);
        }
        if (mq == 4) {
            const int32_t* qp[4];
            QMeta qm[4];
            for (uint64_t r = 0; r < 4; ++r) {
                const uint32_t pid = points[q0 + r];
                qp[r] = reinterpret_cast<const int32_t*>(q_data_u8 +
                                                         static_cast<size_t>(pid) * q_stride);
                qm[r] = q_meta[pid];
            }

            uint64_t p = 0;
            for (; p + 4 <= full_panels; p += 4) {
                __m512i c[4][4];
                vnni_gemm_4x4(qp,
                              leader_scratch.panel_buf + (p + 0) * panel_bytes,
                              leader_scratch.panel_buf + (p + 1) * panel_bytes,
                              leader_scratch.panel_buf + (p + 2) * panel_bytes,
                              leader_scratch.panel_buf + (p + 3) * panel_bytes,
                              total_tiles,
                              c);
                eval_panel_block_4xn<metric_kind, 4>(c, leader_scratch, p, qm, block_d);

                for (uint64_t r = 0; r < 4; ++r) {
                    const uint64_t qi = q0 + r;
                    __m512 v_far = _mm512_set1_ps(worker_scratch.farthest_dist[qi]);
                    for (uint64_t j = 0; j < 4; ++j) {
                        const __mmask16 mask =
                            (worker_scratch.topk_count[qi] < fanout or
                             not is_finite_f32(worker_scratch.farthest_dist[qi]))
                                ? 0xFFFFU
                                : _mm512_cmp_ps_mask(
                                      _mm512_load_ps(block_d[r][j]), v_far, _CMP_LE_OQ);
                        if (mask != 0) {
                            flush_leader_mask_hits(qi,
                                                   (p + j) * 16,
                                                   fanout,
                                                   mask,
                                                   block_d[r][j],
                                                   leader_scratch,
                                                   worker_scratch);
                            v_far = _mm512_set1_ps(worker_scratch.farthest_dist[qi]);
                        }
                    }
                }
            }

            for (; p < num_panels; ++p) {
                const uint64_t pb = p * 16;
                const uint64_t valid = std::min<uint64_t>(16, leader_count - pb);
                const auto valid_mask = static_cast<uint16_t>((1ULL << valid) - 1ULL);
                __m512i acc[4];
                vnni_gemm_4x1(qp, leader_scratch.panel_buf + p * panel_bytes, total_tiles, acc);
                const __m512 vc = _mm512_load_ps(leader_scratch.c_vals + pb);
                const __m512 vx = _mm512_load_ps(leader_scratch.sum_x + pb);
                const __m512 vs = _mm512_load_ps(leader_scratch.steps + pb);
                const __m512 vn = _mm512_load_ps(leader_scratch.norms + pb);
                for (uint64_t r = 0; r < 4; ++r) {
                    check_and_update_leader_avx512(
                        q0 + r,
                        pb,
                        valid_mask,
                        fanout,
                        compute_panel_distance_avx512_t<metric_kind>(acc[r],
                                                                     vc,
                                                                     vx,
                                                                     vs,
                                                                     vn,
                                                                     qm[r].step,
                                                                     qm[r].min_val,
                                                                     qm[r].su,
                                                                     qm[r].norm),
                        leader_scratch,
                        worker_scratch);
                }
            }
        } else {
            for (uint64_t p = 0; p < num_panels; ++p) {
                const uint64_t pb = p * 16;
                const uint64_t valid = std::min<uint64_t>(16, leader_count - pb);
                const auto valid_mask = static_cast<uint16_t>((1ULL << valid) - 1ULL);
                const int8_t* p_ptr = leader_scratch.panel_buf + p * panel_bytes;
                const __m512 vc = _mm512_load_ps(leader_scratch.c_vals + pb);
                const __m512 vx = _mm512_load_ps(leader_scratch.sum_x + pb);
                const __m512 vs = _mm512_load_ps(leader_scratch.steps + pb);
                const __m512 vn = _mm512_load_ps(leader_scratch.norms + pb);
                for (uint64_t r = 0; r < mq; ++r) {
                    const uint32_t pid = points[q0 + r];
                    const QMeta& mq_meta = q_meta[pid];
                    const auto* qp = reinterpret_cast<const int32_t*>(
                        q_data_u8 + static_cast<size_t>(pid) * q_stride);
                    const __m512i acc = vnni_gemm_1x1(qp, p_ptr, total_tiles);
                    check_and_update_leader_avx512(
                        q0 + r,
                        pb,
                        valid_mask,
                        fanout,
                        compute_panel_distance_avx512_t<metric_kind>(acc,
                                                                     vc,
                                                                     vx,
                                                                     vs,
                                                                     vn,
                                                                     mq_meta.step,
                                                                     mq_meta.min_val,
                                                                     mq_meta.su,
                                                                     mq_meta.norm),
                        leader_scratch,
                        worker_scratch);
                }
            }
        }
    }
    write_sorted_assignments(stripe_size, fanout, leader_scratch, worker_scratch, out_assignments);
}

template <MetricKind metric_kind>
void
dispatch_assign_by_fanout(const uint32_t* points,
                          uint64_t stripe_size,
                          const VnniScratch& leader_scratch,
                          uint64_t leader_count,
                          const uint8_t* q_data_u8,
                          const QMeta* q_meta,
                          uint64_t dim_pad4,
                          uint64_t q_stride,
                          uint32_t fanout,
                          uint32_t* out_assignments,
                          VnniScratch& worker_scratch) {
    auto run_small = [&](auto k_tag) {
        assign_stripe_small_fanout_avx512_impl<metric_kind, k_tag.value>(points,
                                                                         stripe_size,
                                                                         leader_scratch,
                                                                         leader_count,
                                                                         q_data_u8,
                                                                         q_meta,
                                                                         dim_pad4,
                                                                         q_stride,
                                                                         fanout,
                                                                         out_assignments);
    };
    if (fanout == 2) {
        run_small(std::integral_constant<uint32_t, 2>{});
    } else if (fanout == 1) {
        run_small(std::integral_constant<uint32_t, 1>{});
    } else if (fanout == 3) {
        run_small(std::integral_constant<uint32_t, 3>{});
    } else if (fanout == 4) {
        run_small(std::integral_constant<uint32_t, 4>{});
    } else {
        assign_stripe_large_fanout_avx512_impl<metric_kind>(points,
                                                            stripe_size,
                                                            leader_scratch,
                                                            leader_count,
                                                            q_data_u8,
                                                            q_meta,
                                                            dim_pad4,
                                                            q_stride,
                                                            fanout,
                                                            out_assignments,
                                                            worker_scratch);
    }
}

}  // namespace

#undef PIPNN_FORCE_INLINE

namespace avx512_vnni {

uint32_t
quantized_robust_prune_panels(const uint8_t* q_data_u8,
                              const QMeta* q_meta,
                              uint64_t dim,
                              uint64_t dim_pad4,
                              uint64_t q_stride,
                              MetricKind metric,
                              const uint32_t* ordered_cand_ids,
                              const float* ordered_cand_dists,
                              uint32_t num_cands,
                              uint32_t max_degree,
                              float alpha,
                              uint32_t* out_selected) {
    return dispatch_metric(metric, [&](auto kind) {
        return quantized_robust_prune_panels_avx512_vnni_impl<kind.value>(q_data_u8,
                                                                          q_meta,
                                                                          dim,
                                                                          dim_pad4,
                                                                          q_stride,
                                                                          ordered_cand_ids,
                                                                          ordered_cand_dists,
                                                                          num_cands,
                                                                          max_degree,
                                                                          alpha,
                                                                          out_selected);
    });
}

void
fused_leaf_topk_sq8_local(const uint32_t* leaf_points,
                          uint64_t point_count,
                          const uint8_t* q_data_u8,
                          const QMeta* q_meta,
                          const uint32_t* global_ids_map,
                          bool ids_is_identity,
                          uint64_t dim,
                          uint64_t dim_pad4,
                          uint64_t q_stride,
                          MetricKind metric,
                          uint32_t neighbor_count,
                          VnniScratch& scratch) {
    dispatch_metric(metric, [&](auto kind) {
        dispatch_leaf_topk_by_k<kind.value>(leaf_points,
                                            point_count,
                                            q_data_u8,
                                            q_meta,
                                            global_ids_map,
                                            ids_is_identity,
                                            dim,
                                            dim_pad4,
                                            q_stride,
                                            neighbor_count,
                                            scratch);
    });
}

void
pack_leader_panels_sq8_local(const uint32_t* leaders,
                             uint64_t leader_count,
                             const uint8_t* q_data_u8,
                             const QMeta* q_meta,
                             const uint32_t* global_ids_map,
                             bool ids_is_identity,
                             uint64_t dim,
                             uint64_t dim_pad4,
                             uint64_t q_stride,
                             VnniScratch& leader_scratch) {
    pack_leader_meta(
        leaders, leader_count, q_meta, global_ids_map, ids_is_identity, dim, leader_scratch);

    const uint64_t num_panels = (leader_count + 15) / 16;
    const uint64_t total_tiles = dim_pad4 / 4;
    const size_t panel_bytes = total_tiles * 64;
    leader_scratch.EnsurePanels(num_panels * panel_bytes);
    for (uint64_t p = 0; p < num_panels; ++p) {
        const uint64_t base = p * 16;
        const uint64_t valid = std::min<uint64_t>(16, leader_count - base);
        const uint32_t* ptrs[16];
        for (uint64_t lane = 0; lane < valid; ++lane) {
            ptrs[lane] = reinterpret_cast<const uint32_t*>(
                q_data_u8 + static_cast<size_t>(leaders[base + lane]) * q_stride);
        }
        transpose_panel_16_u8_to_i8(
            ptrs, valid, total_tiles, leader_scratch.panel_buf + p * panel_bytes);
    }
}

void
assign_stripe_to_leaders_sq8_local(const uint32_t* points,
                                   uint64_t stripe_size,
                                   const VnniScratch& leader_scratch,
                                   uint64_t leader_count,
                                   const uint8_t* q_data_u8,
                                   const QMeta* q_meta,
                                   uint64_t /*dim*/,
                                   uint64_t dim_pad4,
                                   uint64_t q_stride,
                                   MetricKind metric,
                                   uint32_t fanout,
                                   uint32_t* out_assignments,
                                   VnniScratch& worker_scratch) {
    dispatch_metric(metric, [&](auto kind) {
        dispatch_assign_by_fanout<kind.value>(points,
                                              stripe_size,
                                              leader_scratch,
                                              leader_count,
                                              q_data_u8,
                                              q_meta,
                                              dim_pad4,
                                              q_stride,
                                              fanout,
                                              out_assignments,
                                              worker_scratch);
    });
}

struct RaBitQVnniBackend {
    static constexpr bool SIGNED_B = true;
    static constexpr uint64_t COL_TILE = 4;
    static constexpr uint64_t PAD_ALIGN = 64;
    using AccType = int32_t;
    using BPtr = const int8_t*;

    static int32_t
    Dot1x1RawB(const uint8_t* a, const uint8_t* b, uint64_t /*dim*/, uint64_t pad) {
        auto acc = _mm512_setzero_si512();
        const auto flip = _mm512_set1_epi32(static_cast<int32_t>(FLIP_U32));
        for (uint64_t d = 0; d < pad; d += 64) {
            const auto rhs = _mm512_xor_si512(_mm512_loadu_si512(b + d), flip);
            acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(a + d), rhs);
        }
        return _mm512_reduce_add_epi32(acc);
    }

    static int32_t
    Dot1x1(const uint8_t* a, BPtr b, uint64_t /*dim*/, uint64_t pad) {
        auto acc = _mm512_setzero_si512();
        for (uint64_t d = 0; d < pad; d += 64) {
            acc = _mm512_dpbusd_epi32(acc, _mm512_loadu_si512(a + d), _mm512_loadu_si512(b + d));
        }
        return _mm512_reduce_add_epi32(acc);
    }

    static void
    Dot4xN(const uint8_t* const a[4],
           const BPtr b[4],
           uint64_t /*dim*/,
           uint64_t pad,
           int32_t out[4][4]) {
        __m512i acc[4][4]{};
        for (uint64_t d = 0; d < pad; d += 64) {
            __m512i cols[4];
            for (int c = 0; c < 4; ++c) {
                cols[c] = _mm512_loadu_si512(b[c] + d);
            }
            for (int r = 0; r < 4; ++r) {
                const auto row = _mm512_loadu_si512(a[r] + d);
                for (int c = 0; c < 4; ++c) {
                    acc[r][c] = _mm512_dpbusd_epi32(acc[r][c], row, cols[c]);
                }
            }
        }
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                out[r][c] = _mm512_reduce_add_epi32(acc[r][c]);
            }
        }
    }
};

PIPNN_CONSTINIT const Sq8OverlayDispatch OVERLAY = {
    &quantized_pair_distance_avx512_vnni,
    &quantized_robust_prune_panels,
    &fused_leaf_topk_sq8_local,
    &pack_leader_panels_sq8_local,
    &assign_stripe_to_leaders_sq8_local,
    &rabitq_topk<RaBitQVnniBackend>,
    &rabitq_pair<RaBitQVnniBackend>,
    &rabitq_robust_prune<RaBitQVnniBackend>,
};

}  // namespace avx512_vnni

}  // namespace vsag::pipnn_simd::detail
