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

#include <cstdint>
#include <cstring>

#include "pipnn_sq8_common.h"

namespace vsag::pipnn_simd::detail {

namespace {

template <typename T>
inline uint16_t
relative_hash16_scalar_t(const T* sketch_u,
                         const T* sketch_v,
                         uint64_t planes,
                         uint16_t coincident_flag) {
    uint16_t hash = 0;
    bool coincident = true;
    for (uint64_t plane = 0; plane < planes; ++plane) {
        if (sketch_v[plane] >= sketch_u[plane]) {
            hash |= static_cast<uint16_t>(1U << plane);
        }
        coincident = coincident and (sketch_v[plane] == sketch_u[plane]);
    }
    if (coincident) {
        hash |= coincident_flag;
    }
    return hash;
}

template <typename SketchT>
struct scalar_hasher {
    static void
    Gather(const uint32_t* leaf_points,
           uint64_t point_count,
           const SketchT* global_sketches,
           SketchT* leaf_sk) {
        for (uint64_t i = 0; i < point_count; ++i) {
            std::memcpy(leaf_sk + i * 16,
                        global_sketches + static_cast<uint64_t>(leaf_points[i]) * 16,
                        16 * sizeof(SketchT));
        }
    }

    static const SketchT*
    Load(const SketchT* leaf_sk, uint64_t idx) {
        return leaf_sk + static_cast<size_t>(idx) * 16;
    }

    static void
    HashPair(const SketchT* su,
             const SketchT* sv,
             uint16_t plane_mask,
             uint16_t coincident_flag,
             uint16_t& fwd_h,
             uint16_t& rev_h) {
        uint16_t fwd = 0;
        uint16_t rev = 0;
        bool coincident = true;
        for (uint32_t p = 0; (static_cast<uint32_t>(plane_mask) & (1U << p)) != 0; ++p) {
            const auto bit = static_cast<uint16_t>(1U << p);
            if (sv[p] >= su[p]) {
                fwd |= bit;
            }
            if (su[p] >= sv[p]) {
                rev |= bit;
            }
            coincident = coincident and (sv[p] == su[p]);
        }
        if (coincident) {
            fwd |= coincident_flag;
            rev |= coincident_flag;
        }
        fwd_h = fwd;
        rev_h = rev;
    }
};

uint32_t
sq8_dot_1x1_scalar(const uint8_t* a, const uint8_t* b_u8, uint64_t dim) {
    uint32_t acc = 0;
    for (uint64_t k = 0; k < dim; ++k) {
        acc += static_cast<uint32_t>(a[k]) * static_cast<uint32_t>(b_u8[k]);
    }
    return acc;
}

void
sq8_dot_4x2_scalar(const uint8_t* const a[4],
                   const uint8_t* const b_u8[2],
                   uint64_t dim,
                   uint32_t out[4][2]) {
    uint32_t c[4][2] = {};
    for (uint64_t k = 0; k < dim; ++k) {
        const uint32_t b0 = b_u8[0][k];
        const uint32_t b1 = b_u8[1][k];
        for (uint32_t r = 0; r < 4; ++r) {
            const uint32_t ar = a[r][k];
            c[r][0] += ar * b0;
            c[r][1] += ar * b1;
        }
    }
    for (uint32_t r = 0; r < 4; ++r) {
        out[r][0] = c[r][0];
        out[r][1] = c[r][1];
    }
}

struct scalar_backend {
    static constexpr bool SIGNED_B = false;
    static constexpr uint64_t COL_TILE = 2;
    static constexpr uint64_t PAD_ALIGN = 1;
    using AccType = uint32_t;
    using BPtr = const uint8_t*;

    static uint32_t
    Dot1x1(const uint8_t* a, const uint8_t* b, uint64_t dim, uint64_t /*pad*/) {
        return sq8_dot_1x1_scalar(a, b, dim);
    }

    static uint32_t
    Dot1x1RawB(const uint8_t* a, const uint8_t* b_u8, uint64_t dim, uint64_t /*pad*/) {
        return sq8_dot_1x1_scalar(a, b_u8, dim);
    }

    static void
    Dot4xN(const uint8_t* const a[4],
           const uint8_t* const b[2],
           uint64_t dim,
           uint64_t /*pad*/,
           uint32_t out[4][2]) {
        sq8_dot_4x2_scalar(a, b, dim, out);
    }
};

}  // namespace

namespace scalar {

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
    float min_val = src[0] * pre_scale;
    float max_val = min_val;
    bool has_non_finite = not is_finite_f32(min_val);
    quantize_tail_minmax(src, 1, dim, pre_scale, min_val, max_val, has_non_finite);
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
    quantize_tail_and_finalize(
        src, 0, dim, stride, pre_scale, min_val, step, inv_step, 0, 0, metric, dst_u8, out_meta);
}

uint16_t
relative_hash16(const float* sketch_u,
                const float* sketch_v,
                uint64_t planes,
                uint16_t coincident_flag) {
    return relative_hash16_scalar_t(sketch_u, sketch_v, planes, coincident_flag);
}

uint16_t
relative_hash16_u16(const uint16_t* sketch_u,
                    const uint16_t* sketch_v,
                    uint64_t planes,
                    uint16_t coincident_flag) {
    return relative_hash16_scalar_t(sketch_u, sketch_v, planes, coincident_flag);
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
    init_fp32_leaf_topk_scratch(leaf_points,
                                point_count,
                                global_norms,
                                global_ids_map,
                                ids_is_identity,
                                neighbor_count,
                                scratch);
    for (uint64_t src = 0; src < point_count; ++src) {
        select_leaf_topk_fp32_tail(src,
                                   0,
                                   point_count,
                                   dot_matrix + src * point_count,
                                   scratch.norms[src],
                                   metric,
                                   neighbor_count,
                                   scratch);
    }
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
    return group_and_hash_leaf_edges_impl<float, scalar_hasher<float>>(leaf_points,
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
    return group_and_hash_leaf_edges_impl<uint16_t, scalar_hasher<uint16_t>>(leaf_points,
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
    for (uint32_t i = 0; i < deg; ++i) {
        if (hashes[i] == target) {
            return static_cast<uint16_t>(i);
        }
    }
    return deg;
}

uint16_t
find_id_u32(const uint32_t* ids, uint16_t deg, uint32_t target) {
    for (uint32_t i = 0; i < deg; ++i) {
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
    if (deg == 0) {
        out_farthest_dist = 0;
        return 0;
    }
    uint16_t best_idx = 0;
    uint16_t best_dist = dists[0];
    bool have_best = true;
    uint32_t far_id = ids_is_identity ? neighbors[0] : ids[neighbors[0]];
    uint16_t far_hash = hashes[0];
    for (uint32_t i = 1; i < deg; ++i) {
        const uint16_t cd = dists[i];
        if (cd > best_dist) {
            best_idx = static_cast<uint16_t>(i);
            best_dist = cd;
            far_id = ids_is_identity ? neighbors[i] : ids[neighbors[i]];
            far_hash = hashes[i];
        } else if (cd == best_dist) {
            update_farthest_tie_break(static_cast<uint16_t>(i),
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
    out_farthest_dist = best_dist;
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
                       make_generic_sq8_overlay<scalar_backend>());

}  // namespace scalar

}  // namespace vsag::pipnn_simd::detail
