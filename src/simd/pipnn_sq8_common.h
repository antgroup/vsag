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

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

#include "pipnn_sq8_simd.h"

namespace vsag::pipnn_simd::detail {

constexpr uint32_t FLIP_U32 = 0x80808080U;
constexpr float SENTINEL = std::numeric_limits<float>::max();
constexpr float INF_DIST = std::numeric_limits<float>::infinity();

inline uint32_t
id_gap(uint32_t a, uint32_t b) {
    return a >= b ? (a - b) : (b - a);
}

inline bool
better_leaf(float lhs_dist, uint32_t src_id, uint32_t lhs_id, float rhs_dist, uint32_t rhs_id) {
    if (lhs_dist != rhs_dist) {
        return lhs_dist < rhs_dist;
    }
    const uint32_t lhs_gap = id_gap(src_id, lhs_id);
    const uint32_t rhs_gap = id_gap(src_id, rhs_id);
    if (lhs_gap != rhs_gap) {
        return lhs_gap < rhs_gap;
    }
    return lhs_id < rhs_id;
}

inline bool
better_leader(float lhs_dist, uint32_t lhs_id, float rhs_dist, uint32_t rhs_id) {
    if (lhs_dist != rhs_dist) {
        return lhs_dist < rhs_dist;
    }
    return lhs_id < rhs_id;
}

inline uint64_t
align_pad(uint64_t dim, uint64_t align) {
    if (align <= 1) {
        return dim;
    }
    return (dim + align - 1ULL) & ~(align - 1ULL);
}

inline void
copy_and_flip_u8_to_i8(const uint8_t* src, int8_t* dst, uint64_t bytes) {
    uint64_t k = 0;
    constexpr uint64_t flip64 = 0x8080808080808080ULL;
    for (; k + 8 <= bytes; k += 8) {
        uint64_t v = 0;
        std::memcpy(&v, src + k, sizeof(v));
        v ^= flip64;
        std::memcpy(dst + k, &v, sizeof(v));
    }
    for (; k < bytes; ++k) {
        dst[k] = static_cast<int8_t>(src[k] ^ 0x80U);
    }
}

inline float
sq8_dot_from_signed_acc(
    int32_t acc, float step_a, float min_a, float su_a, float step_b, float c_b, float sum_x_b) {
    return (step_a * step_b) * static_cast<float>(acc) + su_a * c_b + min_a * sum_x_b;
}

inline float
sq8_dot_from_unsigned_acc(
    uint32_t acc, float step_a, float min_a, float su_a, float step_b, float min_b, float sum_x_b) {
    return (step_a * step_b) * static_cast<float>(acc) + su_a * min_b + min_a * sum_x_b;
}

inline float
finalize_scalar_distance(float dot, float norm_a, float norm_b, MetricKind metric) {
    if (metric == MetricKind::L2_SQR) {
        const float d = sanitize_distance(norm_a + norm_b - dot - dot);
        return std::max(0.0F, d);
    }
    if (metric == MetricKind::IP) {
        return sanitize_distance(1.0F - dot);
    }
    const float sim = std::clamp(dot, -1.0F, 1.0F);
    return sanitize_distance(1.0F - sim);
}

inline float
finalize_scalar_distance_fp32(float dot, float norm_a, float norm_b, MetricKind metric) {
    if (metric == MetricKind::L2_SQR) {
        const float sum = norm_a + norm_b;
        const float d = sanitize_distance(sum - dot - dot);
        return std::max(0.0F, d);
    }
    if (metric == MetricKind::IP) {
        return sanitize_distance(1.0F - dot);
    }
    const float sim = std::clamp(dot * norm_a * norm_b, -1.0F, 1.0F);
    return sanitize_distance(1.0F - sim);
}

inline void
finalize_quantize_meta(uint64_t dim,
                       float min_val,
                       float step,
                       uint64_t sum_u,
                       uint64_t sum_u2,
                       MetricKind metric,
                       QMeta& out_meta) {
    const auto d_step = static_cast<double>(step);
    const auto d_min = static_cast<double>(min_val);
    const double d_su = d_step * static_cast<double>(sum_u);
    out_meta.step = step;
    out_meta.min_val = min_val;
    out_meta.su = static_cast<float>(d_su);
    if (metric == MetricKind::L2_SQR) {
        const double norm_hat = static_cast<double>(dim) * d_min * d_min + 2.0 * d_min * d_su +
                                d_step * d_step * static_cast<double>(sum_u2);
        out_meta.norm = static_cast<float>(norm_hat > 0.0 ? norm_hat : 0.0);
    } else {
        out_meta.norm = 0.0F;
    }
}

inline void
quantize_tail_minmax(const float* src,
                     uint64_t start_k,
                     uint64_t dim,
                     float pre_scale,
                     float& min_val,
                     float& max_val,
                     bool& has_non_finite) {
    for (uint64_t k = start_k; k < dim and not has_non_finite; ++k) {
        const float v = src[k] * pre_scale;
        if (not is_finite_f32(v)) {
            has_non_finite = true;
            break;
        }
        if (v < min_val) {
            min_val = v;
        }
        if (v > max_val) {
            max_val = v;
        }
    }
}

inline void
quantize_tail_and_finalize(const float* src,
                           uint64_t start_k,
                           uint64_t dim,
                           uint64_t stride,
                           float pre_scale,
                           float min_val,
                           float step,
                           float inv_step,
                           uint64_t sum_u,
                           uint64_t sum_u2,
                           MetricKind metric,
                           uint8_t* dst_u8,
                           QMeta& out_meta) {
    for (uint64_t k = start_k; k < dim; ++k) {
        const float scaled = std::clamp((src[k] * pre_scale - min_val) * inv_step, 0.0F, 255.0F);
        const auto q = static_cast<uint32_t>(std::nearbyint(scaled));
        dst_u8[k] = static_cast<uint8_t>(q);
        sum_u += q;
        sum_u2 += static_cast<uint64_t>(q) * static_cast<uint64_t>(q);
    }
    if (dim < stride) {
        std::memset(dst_u8 + dim, 0, stride - dim);
    }
    finalize_quantize_meta(dim, min_val, step, sum_u, sum_u2, metric, out_meta);
}

inline void
quantize_tail_and_finalize_f64(const float* src,
                               uint64_t dim,
                               uint64_t stride,
                               float pre_scale,
                               float min_val,
                               float step,
                               double inv_step,
                               MetricKind metric,
                               uint8_t* dst_u8,
                               QMeta& out_meta) {
    const auto d_min = static_cast<double>(min_val);
    uint64_t sum_u = 0;
    uint64_t sum_u2 = 0;
    for (uint64_t k = 0; k < dim; ++k) {
        const auto v = static_cast<double>(src[k] * pre_scale);
        const double scaled = std::clamp((v - d_min) * inv_step, 0.0, 255.0);
        const auto q = static_cast<uint32_t>(std::nearbyint(scaled));
        dst_u8[k] = static_cast<uint8_t>(q);
        sum_u += q;
        sum_u2 += static_cast<uint64_t>(q) * static_cast<uint64_t>(q);
    }
    if (dim < stride) {
        std::memset(dst_u8 + dim, 0, stride - dim);
    }
    finalize_quantize_meta(dim, min_val, step, sum_u, sum_u2, metric, out_meta);
}

inline bool
prepare_quantize_scale(const float* src,
                       uint64_t dim,
                       uint64_t stride,
                       float pre_scale,
                       float min_val,
                       float max_val,
                       bool has_non_finite,
                       MetricKind metric,
                       uint8_t* dst_u8,
                       QMeta& out_meta,
                       float& out_step,
                       float& out_inv_step) {
    if (has_non_finite or not is_finite_f32(min_val) or not is_finite_f32(max_val)) {
        std::memset(dst_u8, 0, stride);
        out_meta = QMeta{};
        return false;
    }
    const double range = static_cast<double>(max_val) - static_cast<double>(min_val);
    const auto step = static_cast<float>(range / 255.0);
    if (range <= 0.0 or step <= 0.0F or not is_finite_f32(step)) {
        std::memset(dst_u8, 0, stride);
        finalize_quantize_meta(dim, min_val, 0.0F, 0, 0, metric, out_meta);
        return false;
    }
    const double inv_step_d = 255.0 / range;
    const auto inv_step = static_cast<float>(inv_step_d);
    if (not is_finite_f32(inv_step) or not is_finite_f32(static_cast<float>(range))) {
        quantize_tail_and_finalize_f64(
            src, dim, stride, pre_scale, min_val, step, inv_step_d, metric, dst_u8, out_meta);
        return false;
    }
    out_step = step;
    out_inv_step = inv_step;
    return true;
}

template <typename Fn>
inline decltype(auto)
dispatch_metric(MetricKind metric, Fn&& fn) {
    if (metric == MetricKind::L2_SQR) {
        return fn(std::integral_constant<MetricKind, MetricKind::L2_SQR>{});
    }
    if (metric == MetricKind::IP) {
        return fn(std::integral_constant<MetricKind, MetricKind::IP>{});
    }
    return fn(std::integral_constant<MetricKind, MetricKind::COSINE>{});
}

inline void
update_farthest_tie_break(uint16_t idx,
                          const uint16_t* hashes,
                          const uint32_t* neighbors,
                          const uint32_t* ids,
                          bool ids_is_identity,
                          bool& have_best,
                          uint16_t& best_idx,
                          uint32_t& far_id,
                          uint16_t& far_hash) {
    const uint32_t cid = ids_is_identity ? neighbors[idx] : ids[neighbors[idx]];
    const uint16_t chash = hashes[idx];
    if (not have_best or cid > far_id or (cid == far_id and chash > far_hash)) {
        best_idx = idx;
        far_id = cid;
        far_hash = chash;
        have_best = true;
    }
}

template <typename BetterFn>
inline void
update_topk_row(uint32_t point_idx,
                uint32_t cand_idx,
                float cand_dist,
                uint32_t k,
                VnniScratch& scratch,
                BetterFn&& is_better) {
    float* dists = scratch.topk_dists + static_cast<size_t>(point_idx) * k;
    uint32_t* idxs = scratch.topk_idx + static_cast<size_t>(point_idx) * k;
    uint32_t cnt = scratch.topk_count[point_idx];

    if (cnt < k) {
        dists[cnt] = cand_dist;
        idxs[cnt] = cand_idx;
        if (cnt == 0) {
            scratch.topk_farthest_pos[point_idx] = 0;
        } else {
            const uint32_t fpos = scratch.topk_farthest_pos[point_idx];
            const float fdist = dists[fpos];
            if (cand_dist > fdist or
                (cand_dist == fdist and is_better(fdist, idxs[fpos], cand_dist, cand_idx))) {
                scratch.topk_farthest_pos[point_idx] = cnt;
            }
        }
        ++cnt;
        scratch.topk_count[point_idx] = cnt;
        if (cnt == k) {
            scratch.farthest_dist[point_idx] = dists[scratch.topk_farthest_pos[point_idx]];
        }
        return;
    }

    const uint32_t fpos = scratch.topk_farthest_pos[point_idx];
    const float fdist = dists[fpos];
    if (cand_dist > fdist) {
        return;
    }
    if (cand_dist == fdist and not is_better(cand_dist, cand_idx, fdist, idxs[fpos])) {
        return;
    }
    dists[fpos] = cand_dist;
    idxs[fpos] = cand_idx;

    uint32_t new_fpos = 0;
    float max_d = dists[0];
    for (uint32_t s = 1; s < cnt; ++s) {
        const float sd = dists[s];
        if (sd > max_d) {
            new_fpos = s;
            max_d = sd;
        } else if (sd == max_d) [[unlikely]] {
            if (is_better(max_d, idxs[new_fpos], sd, idxs[s])) {
                new_fpos = s;
            }
        }
    }
    scratch.topk_farthest_pos[point_idx] = new_fpos;
    scratch.farthest_dist[point_idx] = max_d;
}

inline void
update_leaf_topk(uint32_t point_idx,
                 uint32_t cand_local_idx,
                 float cand_dist,
                 uint32_t k,
                 const uint32_t* global_ids,
                 VnniScratch& scratch) {
    const uint32_t src_id = global_ids[point_idx];
    update_topk_row(point_idx,
                    cand_local_idx,
                    cand_dist,
                    k,
                    scratch,
                    [&](float ld, uint32_t li, float rd, uint32_t ri) {
                        return better_leaf(ld, src_id, global_ids[li], rd, global_ids[ri]);
                    });
}

inline void
update_leader_topk(uint32_t point_idx,
                   uint32_t leader_idx,
                   float cand_dist,
                   uint32_t fanout,
                   const uint32_t* leader_ids,
                   VnniScratch& scratch) {
    update_topk_row(point_idx,
                    leader_idx,
                    cand_dist,
                    fanout,
                    scratch,
                    [&](float ld, uint32_t li, float rd, uint32_t ri) {
                        return better_leader(ld, leader_ids[li], rd, leader_ids[ri]);
                    });
}

inline void
sort_leaf_topk_row(uint32_t point_idx,
                   uint32_t k,
                   const uint32_t* global_ids,
                   VnniScratch& scratch) {
    const uint32_t cnt = scratch.topk_count[point_idx];
    if (cnt <= 1) {
        return;
    }
    float* dists = scratch.topk_dists + static_cast<size_t>(point_idx) * k;
    uint32_t* idxs = scratch.topk_idx + static_cast<size_t>(point_idx) * k;
    const uint32_t src_id = global_ids[point_idx];
    if (cnt <= 32) {
        for (uint32_t i = 1; i < cnt; ++i) {
            const float kd = dists[i];
            const uint32_t ki = idxs[i];
            const uint32_t kid = global_ids[ki];
            uint32_t j = i;
            while (j > 0 and better_leaf(kd, src_id, kid, dists[j - 1], global_ids[idxs[j - 1]])) {
                dists[j] = dists[j - 1];
                idxs[j] = idxs[j - 1];
                --j;
            }
            dists[j] = kd;
            idxs[j] = ki;
        }
        return;
    }
    std::vector<std::pair<float, uint32_t>> entries(cnt);
    for (uint32_t i = 0; i < cnt; ++i) {
        entries[i] = {dists[i], idxs[i]};
    }
    std::sort(entries.begin(),
              entries.end(),
              [&](const std::pair<float, uint32_t>& lhs, const std::pair<float, uint32_t>& rhs) {
                  return better_leaf(
                      lhs.first, src_id, global_ids[lhs.second], rhs.first, global_ids[rhs.second]);
              });
    for (uint32_t i = 0; i < cnt; ++i) {
        dists[i] = entries[i].first;
        idxs[i] = entries[i].second;
    }
}

inline void
write_sorted_assignments(uint64_t stripe_size,
                         uint32_t fanout,
                         const VnniScratch& leader_scratch,
                         const VnniScratch& worker_scratch,
                         uint32_t* out_assignments) {
    for (uint64_t i = 0; i < stripe_size; ++i) {
        const uint32_t* idxs = worker_scratch.topk_idx + i * fanout;
        const float* dists = worker_scratch.topk_dists + i * fanout;
        const uint32_t cnt = worker_scratch.topk_count[i];
        auto cmp = [&](uint32_t a, uint32_t b) {
            return better_leader(dists[a],
                                 leader_scratch.global_ids[idxs[a]],
                                 dists[b],
                                 leader_scratch.global_ids[idxs[b]]);
        };
        if (cnt <= 64) {
            uint32_t order[64];
            for (uint32_t s = 0; s < cnt; ++s) {
                order[s] = s;
            }
            std::sort(order, order + cnt, cmp);
            for (uint32_t s = 0; s < cnt; ++s) {
                out_assignments[i * fanout + s] = idxs[order[s]];
            }
        } else {
            std::vector<uint32_t> order(cnt);
            for (uint32_t s = 0; s < cnt; ++s) {
                order[s] = s;
            }
            std::sort(order.begin(), order.end(), cmp);
            for (uint32_t s = 0; s < cnt; ++s) {
                out_assignments[i * fanout + s] = idxs[order[s]];
            }
        }
    }
}

inline void
init_fp32_leaf_topk_scratch(const uint32_t* leaf_points,
                            uint64_t point_count,
                            const float* global_norms,
                            const uint32_t* global_ids_map,
                            bool ids_is_identity,
                            uint32_t neighbor_count,
                            VnniScratch& scratch) {
    const uint64_t padded_pts = (point_count + 15ULL) & ~15ULL;
    scratch.EnsureMeta(padded_pts);
    scratch.EnsureTopK(padded_pts, neighbor_count);

    for (uint64_t i = 0; i < point_count; ++i) {
        const uint32_t pid = leaf_points[i];
        scratch.norms[i] = (global_norms != nullptr) ? global_norms[pid] : 0.0F;
        scratch.global_ids[i] = ids_is_identity ? pid : global_ids_map[pid];
        scratch.farthest_dist[i] = INF_DIST;
        scratch.topk_count[i] = 0;
        scratch.topk_farthest_pos[i] = 0;
    }
    for (uint64_t i = point_count; i < padded_pts; ++i) {
        scratch.norms[i] = 0.0F;
        scratch.global_ids[i] = 0;
    }
}

inline void
select_leaf_topk_fp32_tail(uint64_t src,
                           uint64_t start_j,
                           uint64_t point_count,
                           const float* row,
                           float n_src,
                           MetricKind metric,
                           uint32_t neighbor_count,
                           VnniScratch& scratch) {
    for (uint64_t j = start_j; j < point_count; ++j) {
        if (j == src) {
            continue;
        }
        const float d = finalize_scalar_distance_fp32(row[j], n_src, scratch.norms[j], metric);
        if (scratch.topk_count[src] < neighbor_count or d <= scratch.farthest_dist[src] or
            not is_finite_f32(scratch.farthest_dist[src])) {
            update_leaf_topk(static_cast<uint32_t>(src),
                             static_cast<uint32_t>(j),
                             d,
                             neighbor_count,
                             scratch.global_ids,
                             scratch);
        }
    }
    sort_leaf_topk_row(static_cast<uint32_t>(src), neighbor_count, scratch.global_ids, scratch);
}

inline void
pack_leader_meta(const uint32_t* leaders,
                 uint64_t leader_count,
                 const QMeta* q_meta,
                 const uint32_t* global_ids_map,
                 bool ids_is_identity,
                 uint64_t dim,
                 VnniScratch& leader_scratch) {
    const auto dim_f = static_cast<float>(dim);
    const uint64_t num_panels = (leader_count + 15) / 16;
    const uint64_t padded_leaders = num_panels * 16;

    leader_scratch.EnsureMeta(padded_leaders);
    for (uint64_t i = 0; i < leader_count; ++i) {
        const uint32_t pid = leaders[i];
        const QMeta& m = q_meta[pid];
        leader_scratch.steps[i] = m.step;
        leader_scratch.min_vals[i] = m.min_val;
        leader_scratch.su[i] = m.su;
        leader_scratch.c_vals[i] = m.min_val + 128.0F * m.step;
        leader_scratch.sum_x[i] = dim_f * m.min_val + m.su;
        leader_scratch.norms[i] = m.norm;
        leader_scratch.global_ids[i] = ids_is_identity ? pid : global_ids_map[pid];
    }
    for (uint64_t i = leader_count; i < padded_leaders; ++i) {
        leader_scratch.steps[i] = 0.0F;
        leader_scratch.min_vals[i] = 0.0F;
        leader_scratch.su[i] = 0.0F;
        leader_scratch.c_vals[i] = 0.0F;
        leader_scratch.sum_x[i] = 0.0F;
        leader_scratch.norms[i] = INF_DIST;
        leader_scratch.global_ids[i] = 0;
    }
}

// =============================================================================
// Shared Counting-Sort Edge Grouping + SimHash Template (FP32 & U16 Sketches)
// =============================================================================
template <typename SketchT, typename Hasher>
inline uint64_t
group_and_hash_leaf_edges_impl(const uint32_t* leaf_points,
                               uint64_t point_count,
                               uint32_t neighbor_count,
                               const uint32_t* topk_idx,
                               const float* topk_dists,
                               const uint32_t* topk_count,
                               const SketchT* global_sketches,
                               uint64_t hash_planes,
                               uint16_t coincident_flag,
                               VnniScratch& scratch,
                               uint64_t* offsets,
                               uint32_t* g_targets,
                               uint16_t* g_dist_keys,
                               uint16_t* g_hashes) {
    SketchT* leaf_sk = nullptr;
    if constexpr (std::is_same_v<SketchT, float>) {
        scratch.EnsureLeafSketchesF32(point_count * 16);
        leaf_sk = scratch.leaf_sketches_f32;
    } else {
        scratch.EnsureLeafSketchesU16(point_count * 16);
        leaf_sk = scratch.leaf_sketches_u16;
    }
    Hasher::Gather(leaf_points, point_count, global_sketches, leaf_sk);

    std::memset(offsets, 0, (point_count + 1) * sizeof(uint64_t));
    for (uint64_t src = 0; src < point_count; ++src) {
        const uint32_t cnt = topk_count[src];
        offsets[src] += cnt;
        const uint32_t* row_idx = topk_idx + src * neighbor_count;
        for (uint32_t r = 0; r < cnt; ++r) {
            ++offsets[row_idx[r]];
        }
    }
    uint64_t total_edges = 0;
    for (uint64_t i = 0; i < point_count; ++i) {
        const uint64_t deg = offsets[i];
        offsets[i] = total_edges;
        total_edges += deg;
    }
    offsets[point_count] = total_edges;

    const auto plane_mask = static_cast<uint16_t>((1U << hash_planes) - 1U);
    for (uint64_t src = 0; src < point_count; ++src) {
        const uint32_t cnt = topk_count[src];
        const uint32_t src_global = leaf_points[src];
        const auto su = Hasher::Load(leaf_sk, src);
        const uint32_t* row_idx = topk_idx + src * neighbor_count;
        const float* row_d = topk_dists + src * neighbor_count;
        for (uint32_t r = 0; r < cnt; ++r) {
            const uint32_t dst_local = row_idx[r];
            const uint32_t dst_global = leaf_points[dst_local];
            const uint16_t dkey = float_to_order_key(row_d[r]);
            const auto sv = Hasher::Load(leaf_sk, dst_local);
            uint16_t fwd_h = 0;
            uint16_t rev_h = 0;
            Hasher::HashPair(su, sv, plane_mask, coincident_flag, fwd_h, rev_h);
            const uint64_t fwd_pos = offsets[src]++;
            g_targets[fwd_pos] = dst_global;
            g_dist_keys[fwd_pos] = dkey;
            g_hashes[fwd_pos] = fwd_h;
            const uint64_t rev_pos = offsets[dst_local]++;
            g_targets[rev_pos] = src_global;
            g_dist_keys[rev_pos] = dkey;
            g_hashes[rev_pos] = rev_h;
        }
    }
    return total_edges;
}

// =============================================================================
// Shared Generic Blocked Drivers for All Non-AVX512-VNNI Backends
// (AVX-512BW, AVX-VNNI, AVX2, NEON DotProd, Baseline NEON, Portable Scalar)
// =============================================================================
template <typename Backend>
inline float
eval_backend_dist(typename Backend::AccType acc,
                  float step_a,
                  float min_a,
                  float su_a,
                  float norm_a,
                  float step_b,
                  float c_or_min_b,
                  float sum_x_b,
                  float norm_b,
                  MetricKind metric) {
    float dot = 0.0F;
    if constexpr (Backend::SIGNED_B) {
        dot = sq8_dot_from_signed_acc(acc, step_a, min_a, su_a, step_b, c_or_min_b, sum_x_b);
    } else {
        dot = sq8_dot_from_unsigned_acc(acc, step_a, min_a, su_a, step_b, c_or_min_b, sum_x_b);
    }
    return finalize_scalar_distance(dot, norm_a, norm_b, metric);
}

template <typename Backend>
inline float
quantized_pair_distance_generic(const uint8_t* qa_u8,
                                const QMeta& ma,
                                const uint8_t* qb_u8,
                                const QMeta& mb,
                                uint64_t dim,
                                uint64_t /*q_stride*/,
                                MetricKind metric) {
    const uint64_t pad = align_pad(dim, Backend::PAD_ALIGN);
    const auto acc = Backend::Dot1x1RawB(qa_u8, qb_u8, dim, pad);
    const float sum_x_b = static_cast<float>(dim) * mb.min_val + mb.su;
    const float c_or_min_b = Backend::SIGNED_B ? (mb.min_val + 128.0F * mb.step) : mb.min_val;
    return eval_backend_dist<Backend>(
        acc, ma.step, ma.min_val, ma.su, ma.norm, mb.step, c_or_min_b, sum_x_b, mb.norm, metric);
}

template <typename Backend>
inline void
pack_leader_panels_generic(const uint32_t* leaders,
                           uint64_t leader_count,
                           const uint8_t* q_data_u8,
                           const QMeta* q_meta,
                           const uint32_t* global_ids_map,
                           bool ids_is_identity,
                           uint64_t dim,
                           uint64_t /*dim_pad4*/,
                           uint64_t q_stride,
                           VnniScratch& leader_scratch) {
    pack_leader_meta(
        leaders, leader_count, q_meta, global_ids_map, ids_is_identity, dim, leader_scratch);

    const uint64_t row_stride = align_pad(dim, 32);
    if constexpr (Backend::SIGNED_B) {
        leader_scratch.EnsurePanels(leader_count * row_stride);
        for (uint64_t i = 0; i < leader_count; ++i) {
            const uint8_t* src = q_data_u8 + static_cast<size_t>(leaders[i]) * q_stride;
            copy_and_flip_u8_to_i8(src, leader_scratch.panel_buf + i * row_stride, row_stride);
        }
    } else {
        leader_scratch.EnsureU8(leader_count * row_stride);
        for (uint64_t i = 0; i < leader_count; ++i) {
            const uint8_t* src = q_data_u8 + static_cast<size_t>(leaders[i]) * q_stride;
            std::memcpy(leader_scratch.u8_buf + i * row_stride, src, row_stride);
        }
    }
}

template <typename Backend>
inline void
fused_leaf_topk_generic(const uint32_t* leaf_points,
                        uint64_t point_count,
                        const uint8_t* q_data_u8,
                        const QMeta* q_meta,
                        const uint32_t* global_ids_map,
                        bool ids_is_identity,
                        uint64_t dim,
                        uint64_t /*dim_pad4*/,
                        uint64_t q_stride,
                        MetricKind metric,
                        uint32_t neighbor_count,
                        VnniScratch& scratch) {
    const auto dim_f = static_cast<float>(dim);
    const uint64_t pad = align_pad(dim, Backend::PAD_ALIGN);
    const uint64_t padded_pts = (point_count + 15ULL) & ~15ULL;

    scratch.EnsureU8(point_count * pad);
    if constexpr (Backend::SIGNED_B) {
        scratch.EnsurePanels(point_count * pad);
    }
    scratch.EnsureMeta(padded_pts);
    scratch.EnsureTopK(padded_pts, neighbor_count);

    for (uint64_t i = 0; i < point_count; ++i) {
        const uint32_t pid = leaf_points[i];
        const uint8_t* src = q_data_u8 + static_cast<size_t>(pid) * q_stride;
        std::memcpy(scratch.u8_buf + i * pad, src, pad);
        if constexpr (Backend::SIGNED_B) {
            copy_and_flip_u8_to_i8(src, scratch.panel_buf + i * pad, pad);
        }
        const QMeta& m = q_meta[pid];
        scratch.steps[i] = m.step;
        scratch.min_vals[i] = m.min_val;
        scratch.su[i] = m.su;
        scratch.c_vals[i] = Backend::SIGNED_B ? (m.min_val + 128.0F * m.step) : m.min_val;
        scratch.sum_x[i] = dim_f * m.min_val + m.su;
        scratch.norms[i] = m.norm;
        scratch.global_ids[i] = ids_is_identity ? pid : global_ids_map[pid];
        scratch.farthest_dist[i] = INF_DIST;
        scratch.topk_count[i] = 0;
        scratch.topk_farthest_pos[i] = 0;
    }

    auto get_b_ptr = [&](uint64_t idx) -> typename Backend::BPtr {
        if constexpr (Backend::SIGNED_B) {
            return scratch.panel_buf + idx * pad;
        } else {
            return scratch.u8_buf + idx * pad;
        }
    };

    auto update_pair = [&](uint64_t i, uint64_t j, typename Backend::AccType acc) {
        const float d = eval_backend_dist<Backend>(acc,
                                                   scratch.steps[i],
                                                   scratch.min_vals[i],
                                                   scratch.su[i],
                                                   scratch.norms[i],
                                                   scratch.steps[j],
                                                   scratch.c_vals[j],
                                                   scratch.sum_x[j],
                                                   scratch.norms[j],
                                                   metric);
        if (scratch.topk_count[i] < neighbor_count or d <= scratch.farthest_dist[i] or
            not is_finite_f32(scratch.farthest_dist[i])) {
            update_leaf_topk(static_cast<uint32_t>(i),
                             static_cast<uint32_t>(j),
                             d,
                             neighbor_count,
                             scratch.global_ids,
                             scratch);
        }
        if (scratch.topk_count[j] < neighbor_count or d <= scratch.farthest_dist[j] or
            not is_finite_f32(scratch.farthest_dist[j])) {
            update_leaf_topk(static_cast<uint32_t>(j),
                             static_cast<uint32_t>(i),
                             d,
                             neighbor_count,
                             scratch.global_ids,
                             scratch);
        }
    };

    constexpr uint64_t col_tile = Backend::COL_TILE;
    for (uint64_t i0 = 0; i0 < point_count; i0 += 4) {
        const uint64_t mi = std::min<uint64_t>(4, point_count - i0);
        for (uint64_t r = 0; r < mi; ++r) {
            const uint64_t i = i0 + r;
            const uint8_t* a_ptr = scratch.u8_buf + i * pad;
            for (uint64_t c = r + 1; c < mi; ++c) {
                const uint64_t j = i0 + c;
                update_pair(i, j, Backend::Dot1x1(a_ptr, get_b_ptr(j), dim, pad));
            }
        }
        if (mi == 4) {
            const uint8_t* a_ptrs[4] = {
                scratch.u8_buf + (i0 + 0) * pad,
                scratch.u8_buf + (i0 + 1) * pad,
                scratch.u8_buf + (i0 + 2) * pad,
                scratch.u8_buf + (i0 + 3) * pad,
            };
            uint64_t j0 = i0 + 4;
            for (; j0 + col_tile <= point_count; j0 += col_tile) {
                typename Backend::BPtr b_ptrs[col_tile];
                for (uint64_t c = 0; c < col_tile; ++c) {
                    b_ptrs[c] = get_b_ptr(j0 + c);
                }
                typename Backend::AccType acc_out[4][col_tile];
                Backend::Dot4xN(a_ptrs, b_ptrs, dim, pad, acc_out);
                for (uint64_t r = 0; r < 4; ++r) {
                    for (uint64_t c = 0; c < col_tile; ++c) {
                        update_pair(i0 + r, j0 + c, acc_out[r][c]);
                    }
                }
            }
            for (; j0 < point_count; ++j0) {
                const auto b_ptr = get_b_ptr(j0);
                for (uint64_t r = 0; r < 4; ++r) {
                    update_pair(i0 + r, j0, Backend::Dot1x1(a_ptrs[r], b_ptr, dim, pad));
                }
            }
        }
    }

    for (uint64_t i = 0; i < point_count; ++i) {
        sort_leaf_topk_row(static_cast<uint32_t>(i), neighbor_count, scratch.global_ids, scratch);
    }
}

template <typename Backend>
inline void
assign_stripe_to_leaders_generic(const uint32_t* points,
                                 uint64_t stripe_size,
                                 const VnniScratch& leader_scratch,
                                 uint64_t leader_count,
                                 const uint8_t* q_data_u8,
                                 const QMeta* q_meta,
                                 uint64_t dim,
                                 uint64_t /*dim_pad4*/,
                                 uint64_t q_stride,
                                 MetricKind metric,
                                 uint32_t fanout,
                                 uint32_t* out_assignments,
                                 VnniScratch& worker_scratch) {
    const uint64_t pad = align_pad(dim, Backend::PAD_ALIGN);
    const uint64_t leader_row_stride = align_pad(dim, 32);

    worker_scratch.EnsureTopK(stripe_size, fanout);
    for (uint64_t i = 0; i < stripe_size; ++i) {
        worker_scratch.farthest_dist[i] = INF_DIST;
        worker_scratch.topk_count[i] = 0;
        worker_scratch.topk_farthest_pos[i] = 0;
    }

    auto get_b_ptr = [&](uint64_t leader_idx) -> typename Backend::BPtr {
        if constexpr (Backend::SIGNED_B) {
            return leader_scratch.panel_buf + leader_idx * leader_row_stride;
        } else {
            return leader_scratch.u8_buf + leader_idx * leader_row_stride;
        }
    };

    auto consider = [&](uint64_t qi, const QMeta& mq, uint64_t li, typename Backend::AccType acc) {
        const float c_or_min =
            Backend::SIGNED_B ? leader_scratch.c_vals[li] : leader_scratch.min_vals[li];
        const float d = eval_backend_dist<Backend>(acc,
                                                   mq.step,
                                                   mq.min_val,
                                                   mq.su,
                                                   mq.norm,
                                                   leader_scratch.steps[li],
                                                   c_or_min,
                                                   leader_scratch.sum_x[li],
                                                   leader_scratch.norms[li],
                                                   metric);
        if (worker_scratch.topk_count[qi] < fanout or d <= worker_scratch.farthest_dist[qi] or
            not is_finite_f32(worker_scratch.farthest_dist[qi])) {
            update_leader_topk(static_cast<uint32_t>(qi),
                               static_cast<uint32_t>(li),
                               d,
                               fanout,
                               leader_scratch.global_ids,
                               worker_scratch);
        }
    };

    constexpr uint64_t col_tile = Backend::COL_TILE;
    for (uint64_t q0 = 0; q0 < stripe_size; q0 += 4) {
        const uint64_t mq_cnt = std::min<uint64_t>(4, stripe_size - q0);
        if (mq_cnt == 4) {
            const uint32_t pids[4] = {
                points[q0 + 0], points[q0 + 1], points[q0 + 2], points[q0 + 3]};
            const QMeta metas[4] = {
                q_meta[pids[0]], q_meta[pids[1]], q_meta[pids[2]], q_meta[pids[3]]};
            const uint8_t* a_ptrs[4] = {
                q_data_u8 + static_cast<size_t>(pids[0]) * q_stride,
                q_data_u8 + static_cast<size_t>(pids[1]) * q_stride,
                q_data_u8 + static_cast<size_t>(pids[2]) * q_stride,
                q_data_u8 + static_cast<size_t>(pids[3]) * q_stride,
            };
            uint64_t l0 = 0;
            for (; l0 + col_tile <= leader_count; l0 += col_tile) {
                typename Backend::BPtr b_ptrs[col_tile];
                for (uint64_t c = 0; c < col_tile; ++c) {
                    b_ptrs[c] = get_b_ptr(l0 + c);
                }
                typename Backend::AccType acc_out[4][col_tile];
                Backend::Dot4xN(a_ptrs, b_ptrs, dim, pad, acc_out);
                for (uint64_t r = 0; r < 4; ++r) {
                    for (uint64_t c = 0; c < col_tile; ++c) {
                        consider(q0 + r, metas[r], l0 + c, acc_out[r][c]);
                    }
                }
            }
            for (; l0 < leader_count; ++l0) {
                const auto b_ptr = get_b_ptr(l0);
                for (uint64_t r = 0; r < 4; ++r) {
                    consider(q0 + r, metas[r], l0, Backend::Dot1x1(a_ptrs[r], b_ptr, dim, pad));
                }
            }
        } else {
            for (uint64_t r = 0; r < mq_cnt; ++r) {
                const uint32_t pid = points[q0 + r];
                const QMeta& mq = q_meta[pid];
                const uint8_t* a_ptr = q_data_u8 + static_cast<size_t>(pid) * q_stride;
                for (uint64_t li = 0; li < leader_count; ++li) {
                    consider(q0 + r, mq, li, Backend::Dot1x1(a_ptr, get_b_ptr(li), dim, pad));
                }
            }
        }
    }
    write_sorted_assignments(stripe_size, fanout, leader_scratch, worker_scratch, out_assignments);
}

template <typename Backend>
inline uint32_t
quantized_robust_prune_generic(const uint8_t* q_data_u8,
                               const QMeta* q_meta,
                               uint64_t dim,
                               uint64_t /*dim_pad4*/,
                               uint64_t q_stride,
                               MetricKind metric,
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
    const uint64_t pad = align_pad(dim, Backend::PAD_ALIGN);

    thread_local VnniScratch prune_scratch;
    if constexpr (Backend::SIGNED_B) {
        prune_scratch.EnsurePanels(static_cast<size_t>(max_degree) * pad);
    } else {
        prune_scratch.EnsureU8(static_cast<size_t>(max_degree) * pad);
    }
    prune_scratch.EnsureMeta(max_degree);

    auto get_surv_ptr = [&](uint32_t slot) -> typename Backend::BPtr {
        if constexpr (Backend::SIGNED_B) {
            return prune_scratch.panel_buf + static_cast<size_t>(slot) * pad;
        } else {
            return prune_scratch.u8_buf + static_cast<size_t>(slot) * pad;
        }
    };

    auto insert_survivor = [&](uint32_t surv_id, const uint8_t* surv_u8, uint32_t slot) {
        out_selected[slot] = surv_id;
        const QMeta& m = q_meta[surv_id];
        prune_scratch.steps[slot] = m.step;
        prune_scratch.min_vals[slot] = m.min_val;
        prune_scratch.c_vals[slot] = Backend::SIGNED_B ? (m.min_val + 128.0F * m.step) : m.min_val;
        prune_scratch.sum_x[slot] = dim_f * m.min_val + m.su;
        prune_scratch.norms[slot] = m.norm;
        if constexpr (Backend::SIGNED_B) {
            copy_and_flip_u8_to_i8(
                surv_u8, prune_scratch.panel_buf + static_cast<size_t>(slot) * pad, pad);
        } else {
            std::memcpy(prune_scratch.u8_buf + static_cast<size_t>(slot) * pad, surv_u8, pad);
        }
    };

    uint32_t selected_count = 0;
    {
        const uint32_t c0 = ordered_cand_ids[0];
        insert_survivor(c0, q_data_u8 + static_cast<size_t>(c0) * q_stride, 0);
        selected_count = 1;
        if (selected_count == max_degree) {
            return selected_count;
        }
    }

    constexpr uint64_t col_tile = Backend::COL_TILE;
    uint32_t c = 1;
    while (c < num_cands) {
        const uint32_t batch = std::min<uint32_t>(4U, num_cands - c);
        uint32_t cands[4];
        float src_dists[4];
        QMeta c_meta[4];
        const uint8_t* c_u8[4];
        for (uint32_t b = 0; b < batch; ++b) {
            const uint32_t cid = ordered_cand_ids[c + b];
            cands[b] = cid;
            src_dists[b] = ordered_cand_dists[c + b];
            c_meta[b] = q_meta[cid];
            c_u8[b] = q_data_u8 + static_cast<size_t>(cid) * q_stride;
        }

        uint32_t alive = (1U << batch) - 1U;
        if (batch == 4U) {
            uint32_t s = 0;
            for (; s + col_tile <= selected_count and alive != 0;
                 s += static_cast<uint32_t>(col_tile)) {
                typename Backend::BPtr b_ptrs[col_tile];
                for (uint64_t col = 0; col < col_tile; ++col) {
                    b_ptrs[col] = get_surv_ptr(s + static_cast<uint32_t>(col));
                }
                typename Backend::AccType acc_out[4][col_tile];
                Backend::Dot4xN(c_u8, b_ptrs, dim, pad, acc_out);
                for (uint32_t b = 0; b < 4; ++b) {
                    if ((alive & (1U << b)) == 0) {
                        continue;
                    }
                    for (uint64_t col = 0; col < col_tile; ++col) {
                        const uint32_t slot = s + static_cast<uint32_t>(col);
                        const float d = eval_backend_dist<Backend>(acc_out[b][col],
                                                                   c_meta[b].step,
                                                                   c_meta[b].min_val,
                                                                   c_meta[b].su,
                                                                   c_meta[b].norm,
                                                                   prune_scratch.steps[slot],
                                                                   prune_scratch.c_vals[slot],
                                                                   prune_scratch.sum_x[slot],
                                                                   prune_scratch.norms[slot],
                                                                   metric);
                        if (alpha * d < src_dists[b]) {
                            alive &= ~(1U << b);
                            break;
                        }
                    }
                }
            }
            for (; s < selected_count and alive != 0; ++s) {
                const auto s_ptr = get_surv_ptr(s);
                for (uint32_t b = 0; b < 4; ++b) {
                    if ((alive & (1U << b)) == 0) {
                        continue;
                    }
                    const auto acc = Backend::Dot1x1(c_u8[b], s_ptr, dim, pad);
                    const float d = eval_backend_dist<Backend>(acc,
                                                               c_meta[b].step,
                                                               c_meta[b].min_val,
                                                               c_meta[b].su,
                                                               c_meta[b].norm,
                                                               prune_scratch.steps[s],
                                                               prune_scratch.c_vals[s],
                                                               prune_scratch.sum_x[s],
                                                               prune_scratch.norms[s],
                                                               metric);
                    if (alpha * d < src_dists[b]) {
                        alive &= ~(1U << b);
                    }
                }
            }
        } else {
            for (uint32_t s = 0; s < selected_count and alive != 0; ++s) {
                const auto s_ptr = get_surv_ptr(s);
                for (uint32_t b = 0; b < batch; ++b) {
                    if ((alive & (1U << b)) == 0) {
                        continue;
                    }
                    const auto acc = Backend::Dot1x1(c_u8[b], s_ptr, dim, pad);
                    const float d = eval_backend_dist<Backend>(acc,
                                                               c_meta[b].step,
                                                               c_meta[b].min_val,
                                                               c_meta[b].su,
                                                               c_meta[b].norm,
                                                               prune_scratch.steps[s],
                                                               prune_scratch.c_vals[s],
                                                               prune_scratch.sum_x[s],
                                                               prune_scratch.norms[s],
                                                               metric);
                    if (alpha * d < src_dists[b]) {
                        alive &= ~(1U << b);
                    }
                }
            }
        }

        uint32_t batch_new_slots[4];
        uint32_t batch_new_cnt = 0;
        for (uint32_t b = 0; b < batch; ++b) {
            if ((alive & (1U << b)) == 0) {
                continue;
            }
            bool pruned_intra = false;
            for (uint32_t s = 0; s < batch_new_cnt; ++s) {
                const uint32_t slot = batch_new_slots[s];
                const auto acc = Backend::Dot1x1(c_u8[b], get_surv_ptr(slot), dim, pad);
                const float d = eval_backend_dist<Backend>(acc,
                                                           c_meta[b].step,
                                                           c_meta[b].min_val,
                                                           c_meta[b].su,
                                                           c_meta[b].norm,
                                                           prune_scratch.steps[slot],
                                                           prune_scratch.c_vals[slot],
                                                           prune_scratch.sum_x[slot],
                                                           prune_scratch.norms[slot],
                                                           metric);
                if (alpha * d < src_dists[b]) {
                    pruned_intra = true;
                    break;
                }
            }
            if (not pruned_intra) {
                insert_survivor(cands[b], c_u8[b], selected_count);
                batch_new_slots[batch_new_cnt++] = selected_count;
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

inline float
rabitq_distance(const RaBitQBuildRow& a,
                const RaBitQBuildRow& b,
                int64_t dot,
                uint64_t dim,
                MetricKind metric) {
    if (a.fused != nullptr) {
        if (metric == MetricKind::COSINE) [[unlikely]] {
            throw std::invalid_argument("fused RaBitQ distances require L2 or IP");
        }
        return sanitize_distance(a.FusedDistance(b, dot, dim, metric == MetricKind::IP));
    }
    const float squared = a.SquaredDistance(b, dot, dim);
    if (metric == MetricKind::L2_SQR) {
        return std::max(0.F, sanitize_distance(squared));
    }
    return sanitize_distance(a.RecoverDistance(b, squared, metric == MetricKind::COSINE));
}

template <typename Backend>
float
rabitq_pair(const RaBitQBuildRow& a, const RaBitQBuildRow& b, uint64_t dim, MetricKind metric) {
    // Scalar metadata follows the last code byte, so only issue full SIMD loads.
    const auto end = dim - dim % Backend::PAD_ALIGN;
    int64_t dot = Backend::Dot1x1RawB(a.code, b.code, end, end);
    if constexpr (Backend::SIGNED_B) {
        dot += 128LL * a.sum;
    }
    for (auto d = end; d < dim; ++d) {
        dot += a.code[d] * (static_cast<int>(b.code[d]) - (Backend::SIGNED_B ? 128 : 0));
    }
    return rabitq_distance(a, b, dot, dim, metric);
}

// Compare four candidates against the immutable prefix of accepted neighbors.
// Finish the tail and the dependencies within this batch in the original greedy order.
template <typename Backend>
uint32_t
rabitq_robust_prune(const RaBitQBuildRow* rows,
                    uint64_t dim,
                    MetricKind metric,
                    const uint32_t* ids,
                    const float* distances,
                    uint32_t count,
                    uint32_t max_degree,
                    float alpha,
                    uint32_t* selected) {
    const uint64_t capacity = std::min(count, max_degree);
    if (capacity == 0) {
        return 0;
    }
    const auto pad = align_pad(dim, Backend::PAD_ALIGN);
    constexpr uint32_t tile = Backend::COL_TILE;
    thread_local VnniScratch scratch;
    if constexpr (Backend::SIGNED_B) {
        scratch.EnsurePanels(capacity * pad);
    }
    const uint64_t slots = Backend::SIGNED_B ? 0 : capacity;
    if (slots || dim != pad) {
        scratch.EnsureU8((slots + (dim != pad ? 4 : 0)) * pad);
    }
    auto neighbor = [&](uint32_t slot) -> typename Backend::BPtr {
        if constexpr (Backend::SIGNED_B) {
            return scratch.panel_buf + slot * pad;
        } else {
            return scratch.u8_buf + slot * pad;
        }
    };
    uint32_t kept = 0;
    for (uint32_t begin = 0; begin < count; begin += 4) {
        const uint32_t batch = std::min(4U, count - begin);
        const uint8_t* codes[4];
        for (uint32_t b = 0; b < batch; ++b) {
            const auto* code = rows[ids[begin + b]].code;
            if (dim != pad) {
                // The borrowed scalar record ends in metadata, not zero padding.
                auto* dst = scratch.u8_buf + (slots + b) * pad;
                std::memcpy(dst, code, dim);
                std::memset(dst + dim, 0, pad - dim);
                code = dst;
            }
            codes[b] = code;
        }
        auto rejects = [&](uint32_t b, uint32_t slot, int64_t dot) {
            const auto& candidate = rows[ids[begin + b]];
            if constexpr (Backend::SIGNED_B) {
                dot += 128LL * candidate.sum;
            }
            // Keep the same argument order and strict comparison as pair_distance.
            const float d = rabitq_distance(rows[selected[slot]], candidate, dot, dim, metric);
            return alpha * d < distances[begin + b];
        };
        uint32_t alive = (1U << batch) - 1U;
        uint32_t first = 0;
        if (batch == 4) {
            for (; first + tile <= kept && alive; first += tile) {
                typename Backend::BPtr panel[tile];
                for (uint32_t j = 0; j < tile; ++j) {
                    panel[j] = neighbor(first + j);
                }
                typename Backend::AccType dots[4][tile];
                Backend::Dot4xN(codes, panel, dim, pad, dots);
                for (uint32_t b = 0; b < 4; ++b) {
                    if (!(alive & (1U << b))) {
                        continue;
                    }
                    for (uint32_t j = 0; j < tile; ++j) {
                        if (rejects(b, first + j, dots[b][j])) {
                            alive &= ~(1U << b);
                            break;
                        }
                    }
                }
            }
        }
        for (uint32_t b = 0; b < batch; ++b) {
            if (!(alive & (1U << b))) {
                continue;
            }
            uint32_t slot = first;
            for (; slot < kept; ++slot) {
                if (rejects(b, slot, Backend::Dot1x1(codes[b], neighbor(slot), dim, pad))) {
                    break;
                }
            }
            if (slot != kept) {
                continue;
            }
            selected[kept] = ids[begin + b];
            if (++kept == capacity) {
                return kept;
            }
            if constexpr (Backend::SIGNED_B) {
                copy_and_flip_u8_to_i8(codes[b], scratch.panel_buf + slot * pad, pad);
            } else {
                std::memcpy(scratch.u8_buf + slot * pad, codes[b], pad);
            }
        }
    }
    return kept;
}

// Reuse the ISA's blocked dot products and Top-K storage. The scalar records have
// metadata immediately after the code, so never include padding from the record.
template <typename Backend, bool leaf>
void
rabitq_topk_impl(const RaBitQBuildRow* rows,
                 const uint32_t* global_ids,
                 const uint32_t* sources,
                 uint64_t count,
                 const uint32_t* targets,
                 uint64_t width,
                 uint64_t dim,
                 MetricKind metric,
                 uint32_t k,
                 VnniScratch& scratch,
                 uint32_t* assignments) {
    const uint64_t pad = align_pad(dim, Backend::PAD_ALIGN);
    scratch.EnsureMeta(width);
    scratch.EnsureTopK(count, k);
    std::fill_n(scratch.topk_count, count, 0);
    std::fill_n(scratch.farthest_dist, count, INF_DIST);
    if constexpr (Backend::SIGNED_B) {
        scratch.EnsurePanels(width * pad);
    }
    // Gather only the current leaf/leader set, so each tile streams contiguous
    // code bytes without the interleaved scalar metadata. Keep four tail rows.
    scratch.EnsureU8((width + 4) * pad);
    auto gather = [&](uint64_t index, const uint8_t* code) {
        auto* dst = scratch.u8_buf + index * pad;
        std::memcpy(dst, code, dim);
        if (pad != dim)
            std::memset(dst + dim, 0, pad - dim);
        return dst;
    };
    thread_local std::vector<RaBitQBuildRow> packed;
    packed.resize(width);
    for (uint64_t j = 0; j < width; ++j) {
        scratch.global_ids[j] = global_ids[targets[j]];
        packed[j] = rows[targets[j]];
        packed[j].code = gather(j, packed[j].code);
        if constexpr (Backend::SIGNED_B) {
            copy_and_flip_u8_to_i8(packed[j].code, scratch.panel_buf + j * pad, pad);
        }
    }
    auto target = [&](uint64_t j) -> typename Backend::BPtr {
        if constexpr (Backend::SIGNED_B) {
            return scratch.panel_buf + j * pad;
        } else {
            return scratch.u8_buf + j * pad;
        }
    };
    auto consider = [&](uint32_t i, uint32_t j, int64_t dot) {
        const auto& a = leaf ? packed[i] : rows[sources[i]];
        if constexpr (Backend::SIGNED_B) {
            dot += 128LL * a.sum;
        }
        const float d = rabitq_distance(a, packed[j], dot, dim, metric);
        if (leaf) {
            if (d <= scratch.farthest_dist[i])
                update_leaf_topk(i, j, d, k, scratch.global_ids, scratch);
            if (d <= scratch.farthest_dist[j])
                update_leaf_topk(j, i, d, k, scratch.global_ids, scratch);
        } else if (d <= scratch.farthest_dist[i]) {
            update_leader_topk(i, j, d, k, scratch.global_ids, scratch);
        }
    };
    constexpr uint64_t tile = Backend::COL_TILE;
    for (uint64_t i = 0; i < count; i += 4) {
        const auto nr = std::min<uint64_t>(4, count - i);
        const uint8_t* a[4];
        for (uint64_t r = 0; r < nr; ++r) {
            if constexpr (leaf) {
                a[r] = packed[i + r].code;
            } else {
                const auto* code = rows[sources[i + r]].code;
                a[r] = dim == pad ? code : gather(width + r, code);
            }
            if (leaf) {
                for (uint64_t j = i + r + 1; j < i + nr; ++j)
                    consider(i + r, j, Backend::Dot1x1(a[r], target(j), dim, pad));
            }
        }
        uint64_t j = leaf ? i + nr : 0;
        if (nr == 4) {
            for (; j + tile <= width; j += tile) {
                typename Backend::BPtr b[tile];
                for (uint64_t c = 0; c < tile; ++c) b[c] = target(j + c);
                typename Backend::AccType dots[4][tile];
                Backend::Dot4xN(a, b, dim, pad, dots);
                for (uint64_t r = 0; r < 4; ++r)
                    for (uint64_t c = 0; c < tile; ++c) consider(i + r, j + c, dots[r][c]);
            }
        }
        for (; j < width; ++j)
            for (uint64_t r = 0; r < nr; ++r)
                consider(i + r, j, Backend::Dot1x1(a[r], target(j), dim, pad));
    }
    if (leaf) {
        for (uint64_t i = 0; i < count; ++i) sort_leaf_topk_row(i, k, scratch.global_ids, scratch);
    } else {
        write_sorted_assignments(count, k, scratch, scratch, assignments);
    }
}

template <typename Backend>
void
rabitq_topk(const RaBitQBuildRow* rows,
            const uint32_t* global_ids,
            const uint32_t* sources,
            uint64_t count,
            const uint32_t* targets,
            uint64_t width,
            uint64_t dim,
            MetricKind metric,
            uint32_t k,
            VnniScratch& scratch,
            uint32_t* assignments) {
    auto fn = assignments == nullptr ? &rabitq_topk_impl<Backend, true>
                                     : &rabitq_topk_impl<Backend, false>;
    fn(rows, global_ids, sources, count, targets, width, dim, metric, k, scratch, assignments);
}

#ifdef __cpp_constinit
#define PIPNN_CONSTINIT constinit
#else
#define PIPNN_CONSTINIT
#endif

/// Quantized distance and panel kernels overridden by dot-product ISA overlays.
struct Sq8OverlayDispatch {
    QuantizedPairDistanceType quantized_pair_distance;
    QuantizedRobustPruneType quantized_robust_prune_panels;
    FusedLeafTopkType fused_leaf_topk_sq8_local;
    PackLeaderPanelsType pack_leader_panels_sq8_local;
    AssignStripeToLeadersType assign_stripe_to_leaders_sq8_local;
    RaBitQTopKType rabitq_topk;
    RaBitQPairType rabitq_pair;
    RaBitQRobustPruneType rabitq_robust_prune;
};

template <typename Backend>
constexpr Sq8OverlayDispatch
make_generic_sq8_overlay() {
    return {
        &quantized_pair_distance_generic<Backend>,
        &quantized_robust_prune_generic<Backend>,
        &fused_leaf_topk_generic<Backend>,
        &pack_leader_panels_generic<Backend>,
        &assign_stripe_to_leaders_generic<Backend>,
        &rabitq_topk<Backend>,
        &rabitq_pair<Backend>,
        &rabitq_robust_prune<Backend>,
    };
}

constexpr Dispatch
make_full_dispatch(QuantizeRowType quantize_row,
                   RelativeHash16Type rel_hash16,
                   RelativeHash16U16Type rel_hash16_u16,
                   SelectLeafTopkFp32Type select_leaf_fp32,
                   GroupAndHashLeafEdgesFp32Type group_fp32,
                   GroupAndHashLeafEdgesU16Type group_u16,
                   FindHashU16Type find_h16,
                   FindIdU32Type find_i32,
                   FindFarthestSlotU16Type find_far,
                   Sq8OverlayDispatch sq8) {
    return Dispatch{
        quantize_row,
        sq8.quantized_pair_distance,
        rel_hash16,
        rel_hash16_u16,
        select_leaf_fp32,
        group_fp32,
        group_u16,
        find_h16,
        find_i32,
        find_far,
        sq8.quantized_robust_prune_panels,
        sq8.fused_leaf_topk_sq8_local,
        sq8.pack_leader_panels_sq8_local,
        sq8.assign_stripe_to_leaders_sq8_local,
        sq8.rabitq_topk,
        sq8.rabitq_pair,
        sq8.rabitq_robust_prune,
    };
}

// Each ISA TU exports purely static constant pointer tables (no executable binder code
// compiled with ISA-specific flags), so resolve_dispatch() never executes ISA instructions.
namespace scalar {
extern const Dispatch DISPATCH;
}

#ifdef ENABLE_AVX2
namespace avx2 {
extern const Dispatch DISPATCH;
}
#ifdef ENABLE_PIPNN_AVX_VNNI
namespace avx_vnni {
extern const Sq8OverlayDispatch OVERLAY;
}
#endif
#endif

#ifdef ENABLE_AVX512
namespace avx512 {
extern const Dispatch DISPATCH;
}
#ifdef ENABLE_PIPNN_AVX512_VNNI
namespace avx512_vnni {
extern const Sq8OverlayDispatch OVERLAY;
}
#endif
#endif

#ifdef ENABLE_NEON
namespace neon {
void
quantize_row_sq8_local(const float* src,
                       uint64_t dim,
                       uint64_t stride,
                       float pre_scale,
                       MetricKind metric,
                       uint8_t* dst_u8,
                       QMeta& out_meta);
extern const Sq8OverlayDispatch OVERLAY;
}  // namespace neon
#ifdef ENABLE_PIPNN_NEON_DOTPROD
namespace neon_dotprod {
extern const Sq8OverlayDispatch OVERLAY;
}
#endif
#endif

}  // namespace vsag::pipnn_simd::detail
