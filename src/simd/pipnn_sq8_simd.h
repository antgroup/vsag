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

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#include "bf16_simd.h"
#include "quantization/rabitq_quantization/rabitq_build_row.h"

namespace vsag::pipnn_simd {

/// Metric identifier mirrored from MetricType so SIMD kernels stay decoupled.
enum class MetricKind : uint8_t {
    L2_SQR = 0,
    IP = 1,
    COSINE = 2,
};

/// Active hardware SIMD backend for `sq8_local` quantized distance kernels.
enum class Sq8Isa : uint8_t {
    SCALAR = 0,
    AVX2 = 1,
    AVX_VNNI = 2,
    AVX512_BW = 3,
    AVX512_VNNI = 4,
    NEON = 5,
    NEON_DOTPROD = 6,
};

/// Compact 16-byte per-vector metadata for asymmetric per-vector `sq8_local` quantization:
///   x_hat[d] = min_val + step * u[d],   u[d] in [0, 255],   u[d >= dim] = 0.
/// Inner product identity (exact across unsigned u*u and signed-B u*(u^0x80) ISAs):
///   <x_hat_a, x_hat_b> = (step_a * step_b) * <u_a, u_b> + min_b * su_a + min_a * sum_x_b
///                      = (step_a * step_b) * <u_a, u_b - 128> + c_b * su_a + min_a * sum_x_b
/// where su_a = step_a * sum(u_a), c_b = min_b + 128 * step_b, sum_x_b = dim * min_b + su_b.
struct alignas(16) QMeta {
    float step{0.0F};
    float min_val{0.0F};
    float su{0.0F};
    float norm{0.0F};  // L2Sqr: ||x_hat||^2; IP/Cosine: 0.0F
};
static_assert(sizeof(QMeta) == 16, "QMeta must be 16 bytes");

/// Workspace reused per worker thread across leaves and partition stripes (zero heap alloc).
struct VnniScratch {
    // Packed uint8 row-major vectors for leaf queries or unsigned-dot leaders
    uint8_t* u8_buf{nullptr};
    size_t u8_cap{0};
    // Transposed 16-point x 4-byte int8 panels (AVX-512 VNNI) or row-major XOR-flipped int8 rows
    int8_t* panel_buf{nullptr};
    size_t panel_cap{0};
    // Per-point padded scalar metadata for SIMD loads (aligned to 64B)
    float* steps{nullptr};
    float* min_vals{nullptr};
    float* su{nullptr};
    float* c_vals{nullptr};  // min_val + 128.0f * step
    float* sum_x{nullptr};   // dim * min_val + su
    float* norms{nullptr};
    uint32_t* global_ids{nullptr};
    size_t meta_cap{0};
    // Leaf Top-K SoA buffers: farthest distance per point + topk arrays
    float* farthest_dist{nullptr};
    float* topk_dists{nullptr};
    uint32_t* topk_idx{nullptr};
    uint32_t* topk_count{nullptr};
    uint32_t* topk_farthest_pos{nullptr};
    size_t topk_pts_cap{0};
    size_t topk_k_cap{0};
    // Panel-major SIMD DB-side Top-K buffers (num_panels * k * 16 elements, 64B aligned)
    float* db_topk_d{nullptr};
    uint32_t* db_topk_i{nullptr};
    size_t db_topk_elems_cap{0};
    // Leaf-local gathered uint16_t sketches (point_count * 16 uint16_t, 64B aligned)
    uint16_t* leaf_sketches_u16{nullptr};
    size_t leaf_sketches_u16_cap{0};
    // Leaf-local gathered FP32 sketches (point_count * 16 float, 64B aligned)
    float* leaf_sketches_f32{nullptr};
    size_t leaf_sketches_f32_cap{0};

    VnniScratch() = default;
    ~VnniScratch();
    VnniScratch(const VnniScratch&) = delete;
    VnniScratch&
    operator=(const VnniScratch&) = delete;

    void
    EnsureU8(size_t bytes);
    void
    EnsurePanels(size_t bytes);
    void
    EnsureMeta(size_t padded_pts);
    void
    EnsureTopK(size_t padded_pts, size_t k);
    void
    EnsureDbTopK(size_t num_panels, size_t k);
    void
    EnsureLeafSketchesU16(size_t elems);
    void
    EnsureLeafSketchesF32(size_t elems);
};

// Explicit inputs allow unit-testing dispatch selection without relying on the host CPU.
struct Capabilities {
    bool compiled_avx512{false};
    bool compiled_avx512_vnni{false};
    bool compiled_avx2{false};
    bool compiled_avx_vnni{false};
    bool compiled_neon{false};
    bool compiled_neon_dotprod{false};
    bool cpu_avx512{false};
    bool cpu_avx512_vnni{false};
    bool cpu_avx2{false};
    bool cpu_avx_vnni{false};
    bool cpu_neon{false};
    bool cpu_neon_dotprod{false};
};

constexpr Sq8Isa
select_sq8_isa(Capabilities caps) {
    auto both = [](bool a, bool b) constexpr {
        return (static_cast<unsigned>(a) & static_cast<unsigned>(b)) != 0U;
    };
    const bool avx512 = both(caps.compiled_avx512, caps.cpu_avx512);
    const bool avx512_vnni = both(avx512, both(caps.compiled_avx512_vnni, caps.cpu_avx512_vnni));
    const bool avx2 = both(caps.compiled_avx2, caps.cpu_avx2);
    const bool avx_vnni = both(avx2, both(caps.compiled_avx_vnni, caps.cpu_avx_vnni));
    const bool neon = both(caps.compiled_neon, caps.cpu_neon);
    const bool neon_dp = both(neon, both(caps.compiled_neon_dotprod, caps.cpu_neon_dotprod));
    Sq8Isa result = Sq8Isa::SCALAR;
    result = neon ? Sq8Isa::NEON : result;
    result = neon_dp ? Sq8Isa::NEON_DOTPROD : result;
    result = avx2 ? Sq8Isa::AVX2 : result;
    result = avx_vnni ? Sq8Isa::AVX_VNNI : result;
    result = avx512 ? Sq8Isa::AVX512_BW : result;
    result = avx512_vnni ? Sq8Isa::AVX512_VNNI : result;
    return result;
}

using QuantizeRowType =
    void (*)(const float*, uint64_t, uint64_t, float, MetricKind, uint8_t*, QMeta&);
using QuantizedPairDistanceType = float (*)(
    const uint8_t*, const QMeta&, const uint8_t*, const QMeta&, uint64_t, uint64_t, MetricKind);
using RelativeHash16Type = uint16_t (*)(const float*, const float*, uint64_t, uint16_t);
using RelativeHash16U16Type = uint16_t (*)(const uint16_t*, const uint16_t*, uint64_t, uint16_t);
using SelectLeafTopkFp32Type = void (*)(const uint32_t*,
                                        uint64_t,
                                        const float*,
                                        const float*,
                                        const uint32_t*,
                                        bool,
                                        MetricKind,
                                        uint32_t,
                                        VnniScratch&);
using GroupAndHashLeafEdgesFp32Type = uint64_t (*)(const uint32_t*,
                                                   uint64_t,
                                                   uint32_t,
                                                   const uint32_t*,
                                                   const float*,
                                                   const uint32_t*,
                                                   const float*,
                                                   uint64_t,
                                                   uint16_t,
                                                   VnniScratch&,
                                                   uint64_t*,
                                                   uint32_t*,
                                                   uint16_t*,
                                                   uint16_t*);
using GroupAndHashLeafEdgesU16Type = uint64_t (*)(const uint32_t*,
                                                  uint64_t,
                                                  uint32_t,
                                                  const uint32_t*,
                                                  const float*,
                                                  const uint32_t*,
                                                  const uint16_t*,
                                                  uint64_t,
                                                  uint16_t,
                                                  VnniScratch&,
                                                  uint64_t*,
                                                  uint32_t*,
                                                  uint16_t*,
                                                  uint16_t*);
using FindHashU16Type = uint16_t (*)(const uint16_t*, uint16_t, uint16_t);
using FindIdU32Type = uint16_t (*)(const uint32_t*, uint16_t, uint32_t);
using FindFarthestSlotU16Type = uint16_t (*)(
    const uint16_t*, const uint16_t*, const uint32_t*, const uint32_t*, bool, uint16_t, uint16_t&);
using QuantizedRobustPruneType = uint32_t (*)(const uint8_t*,
                                              const QMeta*,
                                              uint64_t,
                                              uint64_t,
                                              uint64_t,
                                              MetricKind,
                                              const uint32_t*,
                                              const float*,
                                              uint32_t,
                                              uint32_t,
                                              float,
                                              uint32_t*);
using FusedLeafTopkType = void (*)(const uint32_t*,
                                   uint64_t,
                                   const uint8_t*,
                                   const QMeta*,
                                   const uint32_t*,
                                   bool,
                                   uint64_t,
                                   uint64_t,
                                   uint64_t,
                                   MetricKind,
                                   uint32_t,
                                   VnniScratch&);
using PackLeaderPanelsType = void (*)(const uint32_t*,
                                      uint64_t,
                                      const uint8_t*,
                                      const QMeta*,
                                      const uint32_t*,
                                      bool,
                                      uint64_t,
                                      uint64_t,
                                      uint64_t,
                                      VnniScratch&);
using AssignStripeToLeadersType = void (*)(const uint32_t*,
                                           uint64_t,
                                           const VnniScratch&,
                                           uint64_t,
                                           const uint8_t*,
                                           const QMeta*,
                                           uint64_t,
                                           uint64_t,
                                           uint64_t,
                                           MetricKind,
                                           uint32_t,
                                           uint32_t*,
                                           VnniScratch&);

// A null assignments pointer requests symmetric leaf Top-K. Otherwise each source
// selects k leaders, returning positions in targets.
using RaBitQTopKType = void (*)(const RaBitQBuildRow*,
                                const uint32_t*,
                                const uint32_t*,
                                uint64_t,
                                const uint32_t*,
                                uint64_t,
                                uint64_t,
                                MetricKind,
                                uint32_t,
                                VnniScratch&,
                                uint32_t*);

using RaBitQRobustPruneType = uint32_t (*)(const RaBitQBuildRow*,
                                           uint64_t,
                                           MetricKind,
                                           const uint32_t*,
                                           const float*,
                                           uint32_t,
                                           uint32_t,
                                           float,
                                           uint32_t*);

using RaBitQPairType = float (*)(const RaBitQBuildRow&,
                                 const RaBitQBuildRow&,
                                 uint64_t,
                                 MetricKind);

struct Dispatch {
    QuantizeRowType quantize_row_sq8_local;
    QuantizedPairDistanceType quantized_pair_distance;
    RelativeHash16Type relative_hash16;
    RelativeHash16U16Type relative_hash16_u16;
    SelectLeafTopkFp32Type select_leaf_topk_from_dots_fp32;
    GroupAndHashLeafEdgesFp32Type group_and_hash_leaf_edges_fp32;
    GroupAndHashLeafEdgesU16Type group_and_hash_leaf_edges_u16;
    FindHashU16Type find_hash_u16;
    FindIdU32Type find_id_u32;
    FindFarthestSlotU16Type find_farthest_slot_u16;
    QuantizedRobustPruneType quantized_robust_prune_panels;
    FusedLeafTopkType fused_leaf_topk_sq8_local;
    PackLeaderPanelsType pack_leader_panels_sq8_local;
    AssignStripeToLeadersType assign_stripe_to_leaders_sq8_local;
    RaBitQTopKType rabitq_topk;
    RaBitQPairType rabitq_pair;
    RaBitQRobustPruneType rabitq_robust_prune;
};

/// Returns compiled and runtime CPU capabilities probed via SimdStatus.
Capabilities
host_capabilities();

/// Returns the best `sq8_local` ISA backend supported on the host CPU.
Sq8Isa
active_sq8_isa();

/// Returns whether a specific `Sq8Isa` backend is compiled in and supported on the host CPU.
bool
is_sq8_isa_supported(Sq8Isa isa);

/// Returns a human-readable backend name for logging and diagnostics.
const char*
sq8_isa_name(Sq8Isa isa);

/// Resolves a kernel dispatch table for `isa` using only implementations present in this build.
/// Does not execute any selected function; callers must ensure the host CPU supports `isa`.
Dispatch
resolve_dispatch(Sq8Isa isa);

/// Returns the cached production dispatch table initialized once on first use.
const Dispatch&
get_dispatch();

/// Computes `sq8_local` pairwise distance forcing a specific supported `Sq8Isa` (for testing).
float
quantized_pair_distance_with_isa(const uint8_t* qa_u8,
                                 const QMeta& ma,
                                 const uint8_t* qb_u8,
                                 const QMeta& mb,
                                 uint64_t dim,
                                 uint64_t q_stride,
                                 MetricKind metric,
                                 Sq8Isa isa);

inline bool
is_finite_f32(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7F800000U) != 0x7F800000U;
}

inline float
sanitize_distance(float distance) {
    if (not is_finite_f32(distance)) {
        return std::numeric_limits<float>::infinity();
    }
    return distance == 0.0F ? 0.0F : distance;
}

/// Encodes a float distance or sketch projection into an order-preserving uint16_t BF16 key.
inline uint16_t
float_to_order_key(float value) {
    const uint16_t bits = generic::FloatToBF16(sanitize_distance(value));
    if ((bits & 0x8000U) != 0) {
        return static_cast<uint16_t>(~bits);
    }
    return static_cast<uint16_t>(bits ^ 0x8000U);
}

/// Converts a 16-float SimHash sketch row into 16 order-preserving uint16_t BF16 keys
/// (32 bytes per vector, halving sketch memory footprint so 1M sketches fit in L3).
void
convert_sketch_row_to_u16(const float* src16, uint16_t* dst16);

// =============================================================================
// Public Forwarding Entrypoints (dispatched via cached `get_dispatch()`)
// =============================================================================
void
quantize_row_sq8_local(const float* src,
                       uint64_t dim,
                       uint64_t stride,
                       float pre_scale,
                       MetricKind metric,
                       uint8_t* dst_u8,
                       QMeta& out_meta);

float
quantized_pair_distance(const uint8_t* qa_u8,
                        const QMeta& ma,
                        const uint8_t* qb_u8,
                        const QMeta& mb,
                        uint64_t dim,
                        uint64_t q_stride,
                        MetricKind metric);

uint16_t
relative_hash16(const float* sketch_u,
                const float* sketch_v,
                uint64_t planes,
                uint16_t coincident_flag);

uint16_t
relative_hash16_u16(const uint16_t* sketch_u,
                    const uint16_t* sketch_v,
                    uint64_t planes,
                    uint16_t coincident_flag);

void
select_leaf_topk_from_dots_fp32(const uint32_t* leaf_points,
                                uint64_t point_count,
                                const float* dot_matrix,
                                const float* global_norms,
                                const uint32_t* global_ids_map,
                                bool ids_is_identity,
                                MetricKind metric,
                                uint32_t neighbor_count,
                                VnniScratch& scratch);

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
                               uint16_t* g_hashes);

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
                              uint16_t* g_hashes);

uint16_t
find_hash_u16(const uint16_t* hashes, uint16_t deg, uint16_t target);

uint16_t
find_id_u32(const uint32_t* ids, uint16_t deg, uint32_t target);

uint16_t
find_farthest_slot_u16(const uint16_t* dists,
                       const uint16_t* hashes,
                       const uint32_t* neighbors,
                       const uint32_t* ids,
                       bool ids_is_identity,
                       uint16_t deg,
                       uint16_t& out_farthest_dist);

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
                              uint32_t* out_selected);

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
                          VnniScratch& scratch);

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
                             VnniScratch& leader_scratch);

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
                                   VnniScratch& worker_scratch);

}  // namespace vsag::pipnn_simd
