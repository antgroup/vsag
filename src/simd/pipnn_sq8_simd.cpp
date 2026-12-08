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

#include "pipnn_sq8_simd.h"

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <new>

#include "pipnn_sq8_common.h"
#include "simd_status.h"

namespace vsag::pipnn_simd {

namespace {

void*
alloc_aligned64(size_t bytes) {
    if (bytes == 0) {
        return nullptr;
    }
    const size_t aligned_bytes = (bytes + 63ULL) & ~63ULL;
    void* ptr = std::aligned_alloc(64, aligned_bytes);
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    return ptr;
}

template <typename T>
void
ensure_aligned_buffer(T*& buf, size_t& cap, size_t elems) {
    if (elems > cap) {
        auto* next = static_cast<T*>(alloc_aligned64(elems * sizeof(T)));
        std::free(buf);
        buf = next;
        cap = elems;
    }
}

void
apply_sq8_overlay(Dispatch& d, const detail::Sq8OverlayDispatch& overlay) {
    d.quantized_pair_distance = overlay.quantized_pair_distance;
    d.quantized_robust_prune_panels = overlay.quantized_robust_prune_panels;
    d.fused_leaf_topk_sq8_local = overlay.fused_leaf_topk_sq8_local;
    d.pack_leader_panels_sq8_local = overlay.pack_leader_panels_sq8_local;
    d.assign_stripe_to_leaders_sq8_local = overlay.assign_stripe_to_leaders_sq8_local;
    d.rabitq_topk = overlay.rabitq_topk;
    d.rabitq_pair = overlay.rabitq_pair;
    d.rabitq_robust_prune = overlay.rabitq_robust_prune;
}

}  // namespace

// =============================================================================
// VnniScratch Lifecycle
// =============================================================================
VnniScratch::~VnniScratch() {
    std::free(u8_buf);
    std::free(panel_buf);
    std::free(steps);
    std::free(min_vals);
    std::free(su);
    std::free(c_vals);
    std::free(sum_x);
    std::free(norms);
    std::free(global_ids);
    std::free(farthest_dist);
    std::free(topk_dists);
    std::free(topk_idx);
    std::free(topk_count);
    std::free(topk_farthest_pos);
    std::free(db_topk_d);
    std::free(db_topk_i);
    std::free(leaf_sketches_u16);
    std::free(leaf_sketches_f32);
}

void
VnniScratch::EnsureU8(size_t bytes) {
    ensure_aligned_buffer(u8_buf, u8_cap, bytes);
}

void
VnniScratch::EnsurePanels(size_t bytes) {
    ensure_aligned_buffer(panel_buf, panel_cap, bytes);
}

void
VnniScratch::EnsureMeta(size_t padded_pts) {
    if (padded_pts > meta_cap) {
        using Guard = std::unique_ptr<void, decltype(&std::free)>;
        auto alloc_guard = [](size_t bytes) { return Guard(alloc_aligned64(bytes), &std::free); };
        Guard new_steps = alloc_guard(padded_pts * sizeof(float));
        Guard new_min_vals = alloc_guard(padded_pts * sizeof(float));
        Guard new_su = alloc_guard(padded_pts * sizeof(float));
        Guard new_c_vals = alloc_guard(padded_pts * sizeof(float));
        Guard new_sum_x = alloc_guard(padded_pts * sizeof(float));
        Guard new_norms = alloc_guard(padded_pts * sizeof(float));
        Guard new_global_ids = alloc_guard(padded_pts * sizeof(uint32_t));
        std::free(steps);
        std::free(min_vals);
        std::free(su);
        std::free(c_vals);
        std::free(sum_x);
        std::free(norms);
        std::free(global_ids);
        steps = static_cast<float*>(new_steps.release());
        min_vals = static_cast<float*>(new_min_vals.release());
        su = static_cast<float*>(new_su.release());
        c_vals = static_cast<float*>(new_c_vals.release());
        sum_x = static_cast<float*>(new_sum_x.release());
        norms = static_cast<float*>(new_norms.release());
        global_ids = static_cast<uint32_t*>(new_global_ids.release());
        meta_cap = padded_pts;
    }
}

void
VnniScratch::EnsureTopK(size_t padded_pts, size_t k) {
    if (padded_pts > topk_pts_cap or k > topk_k_cap) {
        const size_t new_pts = std::max(padded_pts, topk_pts_cap);
        const size_t new_k = std::max(k, topk_k_cap);
        using Guard = std::unique_ptr<void, decltype(&std::free)>;
        auto alloc_guard = [](size_t bytes) { return Guard(alloc_aligned64(bytes), &std::free); };
        Guard new_farthest_dist = alloc_guard(new_pts * sizeof(float));
        Guard new_topk_dists = alloc_guard(new_pts * new_k * sizeof(float));
        Guard new_topk_idx = alloc_guard(new_pts * new_k * sizeof(uint32_t));
        Guard new_topk_count = alloc_guard(new_pts * sizeof(uint32_t));
        Guard new_topk_farthest_pos = alloc_guard(new_pts * sizeof(uint32_t));
        std::free(farthest_dist);
        std::free(topk_dists);
        std::free(topk_idx);
        std::free(topk_count);
        std::free(topk_farthest_pos);
        farthest_dist = static_cast<float*>(new_farthest_dist.release());
        topk_dists = static_cast<float*>(new_topk_dists.release());
        topk_idx = static_cast<uint32_t*>(new_topk_idx.release());
        topk_count = static_cast<uint32_t*>(new_topk_count.release());
        topk_farthest_pos = static_cast<uint32_t*>(new_topk_farthest_pos.release());
        topk_pts_cap = new_pts;
        topk_k_cap = new_k;
    }
}

void
VnniScratch::EnsureDbTopK(size_t num_panels, size_t k) {
    const size_t elems = num_panels * k * 16;
    if (elems > db_topk_elems_cap) {
        using Guard = std::unique_ptr<void, decltype(&std::free)>;
        auto alloc_guard = [](size_t bytes) { return Guard(alloc_aligned64(bytes), &std::free); };
        Guard new_d = alloc_guard(elems * sizeof(float));
        Guard new_i = alloc_guard(elems * sizeof(uint32_t));
        std::free(db_topk_d);
        std::free(db_topk_i);
        db_topk_d = static_cast<float*>(new_d.release());
        db_topk_i = static_cast<uint32_t*>(new_i.release());
        db_topk_elems_cap = elems;
    }
}

void
VnniScratch::EnsureLeafSketchesU16(size_t elems) {
    ensure_aligned_buffer(leaf_sketches_u16, leaf_sketches_u16_cap, elems);
}

void
VnniScratch::EnsureLeafSketchesF32(size_t elems) {
    ensure_aligned_buffer(leaf_sketches_f32, leaf_sketches_f32_cap, elems);
}

// =============================================================================
// Runtime Capabilities, ISA Selection, and Dispatch Resolution
// =============================================================================
Capabilities
host_capabilities() {
    static const Capabilities caps = []() {
        Capabilities out{};
#ifdef ENABLE_AVX512
        out.compiled_avx512 = true;
        out.cpu_avx512 = SimdStatus::SupportAVX512();
#ifdef ENABLE_PIPNN_AVX512_VNNI
        out.compiled_avx512_vnni = true;
        out.cpu_avx512_vnni = SimdStatus::SupportAVX512VNNI();
#endif
#endif
#ifdef ENABLE_AVX2
        out.compiled_avx2 = true;
        out.cpu_avx2 = SimdStatus::SupportAVXAndAVX2();
#ifdef ENABLE_PIPNN_AVX_VNNI
        out.compiled_avx_vnni = true;
        out.cpu_avx_vnni = SimdStatus::SupportAVXVNNI();
#endif
#endif
#ifdef ENABLE_NEON
        out.compiled_neon = true;
        out.cpu_neon = SimdStatus::SupportNEON();
#ifdef ENABLE_PIPNN_NEON_DOTPROD
        out.compiled_neon_dotprod = true;
        out.cpu_neon_dotprod = SimdStatus::SupportNEONDotProd();
#endif
#endif
        return out;
    }();
    return caps;
}

Sq8Isa
active_sq8_isa() {
    static const Sq8Isa active = select_sq8_isa(host_capabilities());
    return active;
}

bool
is_sq8_isa_supported(Sq8Isa isa) {
    const Capabilities caps = host_capabilities();
    auto both = [](bool a, bool b) {
        return (static_cast<unsigned>(a) & static_cast<unsigned>(b)) != 0U;
    };
    switch (isa) {
        case Sq8Isa::SCALAR:
            return true;
        case Sq8Isa::AVX2:
            return both(caps.compiled_avx2, caps.cpu_avx2);
        case Sq8Isa::AVX_VNNI:
            return both(both(caps.compiled_avx2, caps.cpu_avx2),
                        both(caps.compiled_avx_vnni, caps.cpu_avx_vnni));
        case Sq8Isa::AVX512_BW:
            return both(caps.compiled_avx512, caps.cpu_avx512);
        case Sq8Isa::AVX512_VNNI:
            return both(both(caps.compiled_avx512, caps.cpu_avx512),
                        both(caps.compiled_avx512_vnni, caps.cpu_avx512_vnni));
        case Sq8Isa::NEON:
            return both(caps.compiled_neon, caps.cpu_neon);
        case Sq8Isa::NEON_DOTPROD:
            return both(both(caps.compiled_neon, caps.cpu_neon),
                        both(caps.compiled_neon_dotprod, caps.cpu_neon_dotprod));
    }
    return false;
}

const char*
sq8_isa_name(Sq8Isa isa) {
    switch (isa) {
        case Sq8Isa::SCALAR:
            return "scalar";
        case Sq8Isa::AVX2:
            return "avx2";
        case Sq8Isa::AVX_VNNI:
            return "avx_vnni";
        case Sq8Isa::AVX512_BW:
            return "avx512bw";
        case Sq8Isa::AVX512_VNNI:
            return "avx512_vnni";
        case Sq8Isa::NEON:
            return "neon";
        case Sq8Isa::NEON_DOTPROD:
            return "neon_dotprod";
    }
    return "unknown";
}

Dispatch
resolve_dispatch(Sq8Isa isa) {
    Dispatch d = detail::scalar::DISPATCH;

#ifdef ENABLE_AVX512
    if (isa == Sq8Isa::AVX512_VNNI or isa == Sq8Isa::AVX512_BW) {
        d = detail::avx512::DISPATCH;
#ifdef ENABLE_PIPNN_AVX512_VNNI
        if (isa == Sq8Isa::AVX512_VNNI) {
            apply_sq8_overlay(d, detail::avx512_vnni::OVERLAY);
        }
#endif
        return d;
    }
#endif

#ifdef ENABLE_AVX2
    if (isa == Sq8Isa::AVX_VNNI or isa == Sq8Isa::AVX2) {
        d = detail::avx2::DISPATCH;
#ifdef ENABLE_PIPNN_AVX_VNNI
        if (isa == Sq8Isa::AVX_VNNI) {
            apply_sq8_overlay(d, detail::avx_vnni::OVERLAY);
        }
#endif
        return d;
    }
#endif

#ifdef ENABLE_NEON
    if (isa == Sq8Isa::NEON_DOTPROD or isa == Sq8Isa::NEON) {
        d.quantize_row_sq8_local = &detail::neon::quantize_row_sq8_local;
        apply_sq8_overlay(d, detail::neon::OVERLAY);
#ifdef ENABLE_PIPNN_NEON_DOTPROD
        if (isa == Sq8Isa::NEON_DOTPROD) {
            apply_sq8_overlay(d, detail::neon_dotprod::OVERLAY);
        }
#endif
        return d;
    }
#endif

    (void)isa;
    return d;
}

const Dispatch&
get_dispatch() {
    static const Dispatch dispatch = resolve_dispatch(active_sq8_isa());
    return dispatch;
}

float
quantized_pair_distance_with_isa(const uint8_t* qa_u8,
                                 const QMeta& ma,
                                 const uint8_t* qb_u8,
                                 const QMeta& mb,
                                 uint64_t dim,
                                 uint64_t q_stride,
                                 MetricKind metric,
                                 Sq8Isa isa) {
    const Sq8Isa target = is_sq8_isa_supported(isa) ? isa : Sq8Isa::SCALAR;
    return resolve_dispatch(target).quantized_pair_distance(
        qa_u8, ma, qb_u8, mb, dim, q_stride, metric);
}

void
convert_sketch_row_to_u16(const float* src16, uint16_t* dst16) {
    for (uint64_t p = 0; p < 16; ++p) {
        dst16[p] = float_to_order_key(src16[p]);
    }
}

void
quantize_row_sq8_local(const float* src,
                       uint64_t dim,
                       uint64_t stride,
                       float pre_scale,
                       MetricKind metric,
                       uint8_t* dst_u8,
                       QMeta& out_meta) {
    get_dispatch().quantize_row_sq8_local(src, dim, stride, pre_scale, metric, dst_u8, out_meta);
}

float
quantized_pair_distance(const uint8_t* qa_u8,
                        const QMeta& ma,
                        const uint8_t* qb_u8,
                        const QMeta& mb,
                        uint64_t dim,
                        uint64_t q_stride,
                        MetricKind metric) {
    return get_dispatch().quantized_pair_distance(qa_u8, ma, qb_u8, mb, dim, q_stride, metric);
}

uint16_t
relative_hash16(const float* sketch_u,
                const float* sketch_v,
                uint64_t planes,
                uint16_t coincident_flag) {
    return get_dispatch().relative_hash16(sketch_u, sketch_v, planes, coincident_flag);
}

uint16_t
relative_hash16_u16(const uint16_t* sketch_u,
                    const uint16_t* sketch_v,
                    uint64_t planes,
                    uint16_t coincident_flag) {
    return get_dispatch().relative_hash16_u16(sketch_u, sketch_v, planes, coincident_flag);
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
    get_dispatch().select_leaf_topk_from_dots_fp32(leaf_points,
                                                   point_count,
                                                   dot_matrix,
                                                   global_norms,
                                                   global_ids_map,
                                                   ids_is_identity,
                                                   metric,
                                                   neighbor_count,
                                                   scratch);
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
    return get_dispatch().group_and_hash_leaf_edges_fp32(leaf_points,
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
    return get_dispatch().group_and_hash_leaf_edges_u16(leaf_points,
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
    return get_dispatch().find_hash_u16(hashes, deg, target);
}

uint16_t
find_id_u32(const uint32_t* ids, uint16_t deg, uint32_t target) {
    return get_dispatch().find_id_u32(ids, deg, target);
}

uint16_t
find_farthest_slot_u16(const uint16_t* dists,
                       const uint16_t* hashes,
                       const uint32_t* neighbors,
                       const uint32_t* ids,
                       bool ids_is_identity,
                       uint16_t deg,
                       uint16_t& out_farthest_dist) {
    return get_dispatch().find_farthest_slot_u16(
        dists, hashes, neighbors, ids, ids_is_identity, deg, out_farthest_dist);
}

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
    return get_dispatch().quantized_robust_prune_panels(q_data_u8,
                                                        q_meta,
                                                        dim,
                                                        dim_pad4,
                                                        q_stride,
                                                        metric,
                                                        ordered_cand_ids,
                                                        ordered_cand_dists,
                                                        num_cands,
                                                        max_degree,
                                                        alpha,
                                                        out_selected);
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
    get_dispatch().fused_leaf_topk_sq8_local(leaf_points,
                                             point_count,
                                             q_data_u8,
                                             q_meta,
                                             global_ids_map,
                                             ids_is_identity,
                                             dim,
                                             dim_pad4,
                                             q_stride,
                                             metric,
                                             neighbor_count,
                                             scratch);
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
    get_dispatch().pack_leader_panels_sq8_local(leaders,
                                                leader_count,
                                                q_data_u8,
                                                q_meta,
                                                global_ids_map,
                                                ids_is_identity,
                                                dim,
                                                dim_pad4,
                                                q_stride,
                                                leader_scratch);
}

void
assign_stripe_to_leaders_sq8_local(const uint32_t* points,
                                   uint64_t stripe_size,
                                   const VnniScratch& leader_scratch,
                                   uint64_t leader_count,
                                   const uint8_t* q_data_u8,
                                   const QMeta* q_meta,
                                   uint64_t dim,
                                   uint64_t dim_pad4,
                                   uint64_t q_stride,
                                   MetricKind metric,
                                   uint32_t fanout,
                                   uint32_t* out_assignments,
                                   VnniScratch& worker_scratch) {
    get_dispatch().assign_stripe_to_leaders_sq8_local(points,
                                                      stripe_size,
                                                      leader_scratch,
                                                      leader_count,
                                                      q_data_u8,
                                                      q_meta,
                                                      dim,
                                                      dim_pad4,
                                                      q_stride,
                                                      metric,
                                                      fanout,
                                                      out_assignments,
                                                      worker_scratch);
}

}  // namespace vsag::pipnn_simd
