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
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "pipnn_sq8_common.h"
#include "simd_status.h"
#include "unittest.h"

namespace vsag::pipnn_simd {

TEST_CASE("PiPNN RaBitQ tiles preserve centered distances and sparse leader IDs",
          "[ut][simd][pipnn_rabitq]") {
    const uint64_t dim = GENERATE(17, 64, 960, 65535);
    const auto metric = GENERATE(MetricKind::L2_SQR, MetricKind::IP, MetricKind::COSINE);
    constexpr uint32_t n = 13;
    constexpr uint32_t k = 3;
    std::vector<uint32_t> ids(n), points(n);
    std::vector<uint8_t> codes(n * dim);
    std::vector<RaBitQBuildRow> rows(n);
    const bool fused = GENERATE(false, true);
    std::vector<RaBitQFusedBuildMeta> metadata(n);
    std::mt19937 rng(3479);
    for (uint32_t i = 0; i < n; ++i) {
        ids[i] = 500 - 7 * i;
        points[i] = (i * 5) % n;
        auto* q = codes.data() + i * dim;
        double norm = 0;
        uint32_t sum = 0;
        for (uint64_t d = 0; d < dim; ++d) {
            q[d] = i < 2 ? 255 : rng() % 256;
            sum += q[d];
            norm += (q[d] - 127.5) * (q[d] - 127.5);
        }
        rows[i] = {q, nullptr, sum, 1.F, static_cast<float>(std::sqrt(norm)), i == 2 ? 0.F : 1.F};
        if (fused) {
            // Three centroids differ only in coordinate zero. The first two rows have
            // identical scalar codes but belong to different clusters.
            auto& m = metadata[i];
            rows[i].fused = &m;
            m.cluster = i % 3;
            m.scale = i == 2 ? 0.F : 1.F / rows[i].code_norm;
            m.norm_sq = static_cast<float>(norm * m.scale * m.scale);
            for (uint32_t j = 0; j < 3; ++j) {
                const float delta = static_cast<float>(m.cluster) - j;
                const float residual = m.scale * (q[0] - 127.5F);
                m.terms[j] = metric == MetricKind::IP ? (0.5F * m.cluster + residual) * j
                                                      : delta * (0.5F * delta + 2.F * residual);
            }
        }
    }
    for (const auto isa : {Sq8Isa::SCALAR,
                           Sq8Isa::NEON,
                           Sq8Isa::NEON_DOTPROD,
                           Sq8Isa::AVX2,
                           Sq8Isa::AVX_VNNI,
                           Sq8Isa::AVX512_BW,
                           Sq8Isa::AVX512_VNNI}) {
        if (!is_sq8_isa_supported(isa))
            continue;
        const auto& dispatch = resolve_dispatch(isa);
        if (fused && metric == MetricKind::COSINE) {
            REQUIRE_THROWS_AS(dispatch.rabitq_pair(rows[0], rows[1], dim, metric),
                              std::invalid_argument);
            continue;
        }
        // Derive exact boundary distances from the old pair kernel. Equal distances
        // must survive, while the next representable threshold must reject.
        for (const auto alpha : {1.F, 1.2F}) {
            std::vector<float> thresholds(n, -std::numeric_limits<float>::max());
            std::vector<uint32_t> prefix_sizes(n + 1);
            std::vector<uint32_t> expected;
            for (uint32_t i = 0; i < n; ++i) {
                const auto id = points[i];
                float closest = std::numeric_limits<float>::max();
                for (auto prev : expected) {
                    const float d = dispatch.rabitq_pair(rows[prev], rows[id], dim, metric);
                    closest = std::min(closest, alpha * d);
                }
                if (i >= 4 || i == 2) {
                    thresholds[i] = i % 3 == 2 ? std::nextafter(closest, INFINITY) : closest;
                }
                if (closest >= thresholds[i]) {
                    expected.push_back(id);
                }
                prefix_sizes[i + 1] = static_cast<uint32_t>(expected.size());
            }
            for (uint32_t count : {0U, 1U, 10U, 11U, 12U, 13U}) {
                for (uint32_t degree : {0U, 1U, 5U, n}) {
                    CAPTURE(isa, dim, metric, fused, alpha, count, degree);
                    std::vector<uint32_t> actual(degree);
                    const auto kept = dispatch.rabitq_robust_prune(rows.data(),
                                                                   dim,
                                                                   metric,
                                                                   points.data(),
                                                                   thresholds.data(),
                                                                   count,
                                                                   degree,
                                                                   alpha,
                                                                   actual.data());
                    REQUIRE(kept == std::min(degree, prefix_sizes[count]));
                    REQUIRE(std::equal(actual.begin(), actual.begin() + kept, expected.begin()));
                }
            }
        }
        VnniScratch scratch;
        for (bool leaf : {true, false}) {
            const uint32_t width = leaf ? n : 7;
            std::vector<uint32_t> out(n * k);
            resolve_dispatch(isa).rabitq_topk(rows.data(),
                                              ids.data(),
                                              points.data(),
                                              n,
                                              points.data(),
                                              width,
                                              dim,
                                              metric,
                                              k,
                                              scratch,
                                              leaf ? nullptr : out.data());
            for (uint32_t i = 0; i < n; ++i) {
                const auto& a = rows[points[i]];
                std::vector<std::pair<float, uint32_t>> expected;
                for (uint32_t j = 0; j < width; ++j) {
                    if (leaf && i == j)
                        continue;
                    const auto& b = rows[points[j]];
                    double dot = 0;
                    for (uint64_t d = 0; d < dim; ++d)
                        dot += (a.code[d] - 127.5) * (b.code[d] - 127.5);
                    float ip =
                        std::clamp(float(dot / (double(a.code_norm) * b.code_norm)), -1.F, 1.F);
                    float dist = 2.F - 2.F * ip;
                    if (metric != MetricKind::L2_SQR) {
                        dist = a.raw_norm == 0 || b.raw_norm == 0 ? 1.F : 1.F - (2.F - dist) * 0.5F;
                    }
                    if (fused) {
                        double reference = metric == MetricKind::IP ? 1.0 : 0.0;
                        for (uint64_t d = 0; d < dim; ++d) {
                            const double x =
                                (d ? 0 : a.fused->cluster) + a.fused->scale * (a.code[d] - 127.5);
                            const double y =
                                (d ? 0 : b.fused->cluster) + b.fused->scale * (b.code[d] - 127.5);
                            reference += metric == MetricKind::IP ? -x * y : (x - y) * (x - y);
                        }
                        dist = static_cast<float>(reference);
                    }
                    const auto pair = resolve_dispatch(isa).rabitq_pair(a, b, dim, metric);
                    REQUIRE(std::abs(pair - dist) < 1e-5F);
                    // An IP self-match and a zero-residual leader can be tied within
                    // one float ULP. Check ranking against the validated pair kernel.
                    expected.emplace_back(fused ? pair : dist, j);
                }
                std::sort(expected.begin(), expected.end(), [&](auto l, auto r) {
                    const auto x = ids[points[l.second]];
                    const auto y = ids[points[r.second]];
                    return leaf ? detail::better_leaf(l.first, ids[points[i]], x, r.first, y)
                                : detail::better_leader(l.first, x, r.first, y);
                });
                REQUIRE(scratch.topk_count[i] == k);
                for (uint32_t j = 0; j < k; ++j) {
                    const auto pos = i * k + j;
                    const auto actual = leaf ? scratch.topk_idx[pos] : out[pos];
                    CAPTURE(dim,
                            metric,
                            fused,
                            isa,
                            leaf,
                            i,
                            j,
                            points[i],
                            expected[j].first,
                            expected[j].second,
                            actual);
                    REQUIRE(actual == expected[j].second);
                    if (leaf)
                        REQUIRE(std::abs(scratch.topk_dists[pos] - expected[j].first) < 1e-5F);
                }
            }
        }
    }
}

TEST_CASE("PiPNN sq8_local dispatch capability combinations", "[ut][simd]") {
    const auto require_non_null = [](const Dispatch& d) {
        REQUIRE(d.quantize_row_sq8_local != nullptr);
        REQUIRE(d.quantized_pair_distance != nullptr);
        REQUIRE(d.rabitq_topk != nullptr);
        REQUIRE(d.rabitq_pair != nullptr);
        REQUIRE(d.rabitq_robust_prune != nullptr);
        REQUIRE(d.relative_hash16 != nullptr);
        REQUIRE(d.relative_hash16_u16 != nullptr);
        REQUIRE(d.select_leaf_topk_from_dots_fp32 != nullptr);
        REQUIRE(d.group_and_hash_leaf_edges_fp32 != nullptr);
        REQUIRE(d.group_and_hash_leaf_edges_u16 != nullptr);
        REQUIRE(d.find_hash_u16 != nullptr);
        REQUIRE(d.find_id_u32 != nullptr);
        REQUIRE(d.find_farthest_slot_u16 != nullptr);
        REQUIRE(d.quantized_robust_prune_panels != nullptr);
        REQUIRE(d.fused_leaf_topk_sq8_local != nullptr);
        REQUIRE(d.pack_leader_panels_sq8_local != nullptr);
        REQUIRE(d.assign_stripe_to_leaders_sq8_local != nullptr);
    };

    const auto scalar = resolve_dispatch(Sq8Isa::SCALAR);
    require_non_null(scalar);

    // Verify priority hierarchy and compiled/runtime gating across all 2^12 combinations.
    for (unsigned mask = 0; mask < (1U << 12); ++mask) {
        const Capabilities caps{
            static_cast<bool>(mask & (1U << 0)),
            static_cast<bool>(mask & (1U << 1)),
            static_cast<bool>(mask & (1U << 2)),
            static_cast<bool>(mask & (1U << 3)),
            static_cast<bool>(mask & (1U << 4)),
            static_cast<bool>(mask & (1U << 5)),
            static_cast<bool>(mask & (1U << 6)),
            static_cast<bool>(mask & (1U << 7)),
            static_cast<bool>(mask & (1U << 8)),
            static_cast<bool>(mask & (1U << 9)),
            static_cast<bool>(mask & (1U << 10)),
            static_cast<bool>(mask & (1U << 11)),
        };
        const bool avx512 = caps.compiled_avx512 && caps.cpu_avx512;
        const bool avx512_vnni = avx512 && caps.compiled_avx512_vnni && caps.cpu_avx512_vnni;
        const bool avx2 = caps.compiled_avx2 && caps.cpu_avx2;
        const bool avx_vnni = avx2 && caps.compiled_avx_vnni && caps.cpu_avx_vnni;
        const bool neon = caps.compiled_neon && caps.cpu_neon;
        const bool neon_dp = neon && caps.compiled_neon_dotprod && caps.cpu_neon_dotprod;

        const Sq8Isa expected = avx512_vnni ? Sq8Isa::AVX512_VNNI
                                : avx512    ? Sq8Isa::AVX512_BW
                                : avx_vnni  ? Sq8Isa::AVX_VNNI
                                : avx2      ? Sq8Isa::AVX2
                                : neon_dp   ? Sq8Isa::NEON_DOTPROD
                                : neon      ? Sq8Isa::NEON
                                            : Sq8Isa::SCALAR;
        REQUIRE(select_sq8_isa(caps) == expected);
    }

    // Verify resolve_dispatch binds distinct compiled kernels without executing them.
    {
        const auto d_avx512 = resolve_dispatch(Sq8Isa::AVX512_BW);
        const auto d_avx512_vnni = resolve_dispatch(Sq8Isa::AVX512_VNNI);
        require_non_null(d_avx512);
        require_non_null(d_avx512_vnni);
#if defined(ENABLE_AVX512)
        REQUIRE(d_avx512.quantized_pair_distance != scalar.quantized_pair_distance);
        REQUIRE(d_avx512.find_hash_u16 != scalar.find_hash_u16);
        REQUIRE(d_avx512_vnni.find_hash_u16 == d_avx512.find_hash_u16);
#if defined(ENABLE_PIPNN_AVX512_VNNI)
        REQUIRE(d_avx512_vnni.quantized_pair_distance != d_avx512.quantized_pair_distance);
        REQUIRE(d_avx512_vnni.fused_leaf_topk_sq8_local != d_avx512.fused_leaf_topk_sq8_local);
#else
        REQUIRE(d_avx512_vnni.quantized_pair_distance == d_avx512.quantized_pair_distance);
#endif
#else
        REQUIRE(d_avx512.quantized_pair_distance == scalar.quantized_pair_distance);
        REQUIRE(d_avx512_vnni.quantized_pair_distance == scalar.quantized_pair_distance);
#endif
    }
    {
        const auto d_avx2 = resolve_dispatch(Sq8Isa::AVX2);
        const auto d_avx_vnni = resolve_dispatch(Sq8Isa::AVX_VNNI);
        require_non_null(d_avx2);
        require_non_null(d_avx_vnni);
#if defined(ENABLE_AVX2)
        REQUIRE(d_avx2.quantized_pair_distance != scalar.quantized_pair_distance);
        REQUIRE(d_avx2.find_hash_u16 != scalar.find_hash_u16);
        REQUIRE(d_avx_vnni.find_hash_u16 == d_avx2.find_hash_u16);
#if defined(ENABLE_PIPNN_AVX_VNNI)
        REQUIRE(d_avx_vnni.quantized_pair_distance != d_avx2.quantized_pair_distance);
#else
        REQUIRE(d_avx_vnni.quantized_pair_distance == d_avx2.quantized_pair_distance);
#endif
#else
        REQUIRE(d_avx2.quantized_pair_distance == scalar.quantized_pair_distance);
        REQUIRE(d_avx_vnni.quantized_pair_distance == scalar.quantized_pair_distance);
#endif
    }
    {
        const auto d_neon = resolve_dispatch(Sq8Isa::NEON);
        const auto d_neon_dp = resolve_dispatch(Sq8Isa::NEON_DOTPROD);
        require_non_null(d_neon);
        require_non_null(d_neon_dp);
#if defined(ENABLE_NEON)
        REQUIRE(d_neon.quantized_pair_distance != scalar.quantized_pair_distance);
        REQUIRE(d_neon.quantize_row_sq8_local != scalar.quantize_row_sq8_local);
        REQUIRE(d_neon_dp.quantize_row_sq8_local == d_neon.quantize_row_sq8_local);
#if defined(ENABLE_PIPNN_NEON_DOTPROD)
        REQUIRE(d_neon_dp.quantized_pair_distance != d_neon.quantized_pair_distance);
#else
        REQUIRE(d_neon_dp.quantized_pair_distance == d_neon.quantized_pair_distance);
#endif
#else
        REQUIRE(d_neon.quantized_pair_distance == scalar.quantized_pair_distance);
        REQUIRE(d_neon_dp.quantized_pair_distance == scalar.quantized_pair_distance);
#endif
    }

    // Verify cached production dispatch matches SimdStatus on the running host.
    const auto& actual = get_dispatch();
    const auto expected_dispatch = resolve_dispatch(active_sq8_isa());
    REQUIRE(actual.quantize_row_sq8_local == expected_dispatch.quantize_row_sq8_local);
    REQUIRE(actual.quantized_pair_distance == expected_dispatch.quantized_pair_distance);
    REQUIRE(actual.fused_leaf_topk_sq8_local == expected_dispatch.fused_leaf_topk_sq8_local);
    REQUIRE(actual.find_hash_u16 == expected_dispatch.find_hash_u16);
    REQUIRE(is_sq8_isa_supported(active_sq8_isa()));
    REQUIRE_FALSE(is_sq8_isa_supported(static_cast<Sq8Isa>(255)));

    // Exercise sq8_isa_name across every enum value plus unknown fallback.
    REQUIRE(std::string(sq8_isa_name(Sq8Isa::SCALAR)) == "scalar");
    REQUIRE(std::string(sq8_isa_name(Sq8Isa::AVX2)) == "avx2");
    REQUIRE(std::string(sq8_isa_name(Sq8Isa::AVX_VNNI)) == "avx_vnni");
    REQUIRE(std::string(sq8_isa_name(Sq8Isa::AVX512_BW)) == "avx512bw");
    REQUIRE(std::string(sq8_isa_name(Sq8Isa::AVX512_VNNI)) == "avx512_vnni");
    REQUIRE(std::string(sq8_isa_name(Sq8Isa::NEON)) == "neon");
    REQUIRE(std::string(sq8_isa_name(Sq8Isa::NEON_DOTPROD)) == "neon_dotprod");
    REQUIRE(std::string(sq8_isa_name(static_cast<Sq8Isa>(255))) == "unknown");
}

TEST_CASE("PiPNN sq8_local SIMD backends agree across supported ISAs", "[ut][simd]") {
    const Sq8Isa all_isas[] = {
        Sq8Isa::SCALAR,
        Sq8Isa::AVX2,
        Sq8Isa::AVX_VNNI,
        Sq8Isa::AVX512_BW,
        Sq8Isa::AVX512_VNNI,
        Sq8Isa::NEON,
        Sq8Isa::NEON_DOTPROD,
    };
    std::vector<Sq8Isa> supported;
    for (const auto isa : all_isas) {
        if (is_sq8_isa_supported(isa)) {
            supported.push_back(isa);
        }
    }
    REQUIRE(not supported.empty());
    REQUIRE(is_sq8_isa_supported(active_sq8_isa()));

    std::mt19937 rng(20261124);
    std::normal_distribution<float> dist(0.0F, 3.0F);
    const uint64_t dims[] = {1, 7, 13, 32, 100, 128, 384};
    const MetricKind metrics[] = {MetricKind::L2_SQR, MetricKind::IP, MetricKind::COSINE};

    for (const uint64_t dim : dims) {
        const uint64_t stride = (dim + 63ULL) & ~63ULL;
        std::vector<std::vector<float>> vecs(6, std::vector<float>(dim, 0.0F));
        for (uint64_t d = 0; d < dim; ++d) {
            vecs[0][d] = dist(rng);
            vecs[1][d] = dist(rng);
            vecs[2][d] = 0.0F;
            vecs[3][d] = -4.25F;
            vecs[4][d] = -std::abs(dist(rng)) - 0.1F;
            vecs[5][d] = dist(rng);
        }
        vecs[5][0] = 50.0F;
        if (dim > 1) {
            vecs[5][dim - 1] = -40.0F;
        }

        for (const auto metric : metrics) {
            std::vector<std::vector<uint8_t>> codes(vecs.size(), std::vector<uint8_t>(stride, 0));
            std::vector<QMeta> metas(vecs.size());
            for (size_t i = 0; i < vecs.size(); ++i) {
                float pre_scale = 1.0F;
                if (metric == MetricKind::COSINE) {
                    float sq = 0.0F;
                    for (float v : vecs[i]) {
                        sq += v * v;
                    }
                    const float len = std::sqrt(std::max(0.0F, sq));
                    pre_scale = len > 0.0F ? (1.0F / len) : 0.0F;
                }
                quantize_row_sq8_local(
                    vecs[i].data(), dim, stride, pre_scale, metric, codes[i].data(), metas[i]);
                for (uint64_t p = dim; p < stride; ++p) {
                    REQUIRE(codes[i][p] == 0);
                }
            }

            for (size_t i = 0; i < vecs.size(); ++i) {
                for (size_t j = 0; j < vecs.size(); ++j) {
                    const float ref = quantized_pair_distance_with_isa(codes[i].data(),
                                                                       metas[i],
                                                                       codes[j].data(),
                                                                       metas[j],
                                                                       dim,
                                                                       stride,
                                                                       metric,
                                                                       Sq8Isa::SCALAR);
                    REQUIRE(std::isfinite(ref));
                    const float sum_x_i = static_cast<float>(dim) * metas[i].min_val + metas[i].su;
                    const float sum_x_j = static_cast<float>(dim) * metas[j].min_val + metas[j].su;
                    const float term_mag = std::abs(metas[j].min_val * metas[i].su) +
                                           std::abs(metas[i].min_val * sum_x_j) +
                                           std::abs(metas[i].min_val * metas[j].su) +
                                           std::abs(metas[j].min_val * sum_x_i);
                    const float scale_mag =
                        std::max({1.0F, std::abs(ref), metas[i].norm + metas[j].norm, term_mag});
                    const float tol = 1e-4F + 1e-5F * scale_mag;
                    for (const auto isa : supported) {
                        const float actual = quantized_pair_distance_with_isa(codes[i].data(),
                                                                              metas[i],
                                                                              codes[j].data(),
                                                                              metas[j],
                                                                              dim,
                                                                              stride,
                                                                              metric,
                                                                              isa);
                        CAPTURE(
                            dim, static_cast<int>(metric), i, j, sq8_isa_name(isa), ref, actual);
                        REQUIRE(std::isfinite(actual));
                        REQUIRE(std::abs(actual - ref) <= tol);
                    }
                }
            }
        }
    }

    // Non-finite elements (NaN or +/-Inf in SIMD or scalar tail positions, or non-finite pre_scale)
    // must be sanitized consistently across every ISA into zeroed codes and metadata.
    constexpr uint64_t bad_dim = 37;
    constexpr uint64_t bad_stride = 64;
    const std::vector<float> bad_values{
        std::numeric_limits<float>::quiet_NaN(),
        std::numeric_limits<float>::infinity(),
        -std::numeric_limits<float>::infinity(),
    };
    for (const uint64_t bad_pos : {uint64_t{0}, uint64_t{7}, uint64_t{16}, uint64_t{36}}) {
        for (const float bad_val : bad_values) {
            std::vector<float> vec(bad_dim);
            for (uint64_t d = 0; d < bad_dim; ++d) {
                vec[d] = static_cast<float>(d) * 0.25F - 2.0F;
            }
            vec[bad_pos] = bad_val;
            std::vector<uint8_t> code(bad_stride, 0xAAU);
            QMeta meta{1.0F, 2.0F, 3.0F, 4.0F};
            quantize_row_sq8_local(
                vec.data(), bad_dim, bad_stride, 1.0F, MetricKind::L2_SQR, code.data(), meta);
            REQUIRE(meta.step == 0.0F);
            REQUIRE(meta.min_val == 0.0F);
            REQUIRE(meta.su == 0.0F);
            REQUIRE(meta.norm == 0.0F);
            for (const uint8_t b : code) {
                REQUIRE(b == 0);
            }
        }
    }
    {
        std::vector<float> vec(bad_dim, 1.0F);
        std::vector<uint8_t> code(bad_stride, 0xAAU);
        QMeta meta{1.0F, 2.0F, 3.0F, 4.0F};
        quantize_row_sq8_local(vec.data(),
                               bad_dim,
                               bad_stride,
                               std::numeric_limits<float>::quiet_NaN(),
                               MetricKind::COSINE,
                               code.data(),
                               meta);
        REQUIRE(meta.step == 0.0F);
        REQUIRE(meta.min_val == 0.0F);
        REQUIRE(meta.su == 0.0F);
        REQUIRE(meta.norm == 0.0F);
        for (const uint8_t b : code) {
            REQUIRE(b == 0);
        }
    }
}

TEST_CASE("PiPNN sq8_local dispatched and scalar kernels agree", "[ut][simd]") {
    const Sq8Isa all_isas[] = {
        Sq8Isa::AVX2,
        Sq8Isa::AVX_VNNI,
        Sq8Isa::AVX512_BW,
        Sq8Isa::AVX512_VNNI,
        Sq8Isa::NEON,
        Sq8Isa::NEON_DOTPROD,
    };
    std::vector<Sq8Isa> simd_isas;
    for (const auto isa : all_isas) {
        if (is_sq8_isa_supported(isa)) {
            simd_isas.push_back(isa);
        }
    }
    if (simd_isas.empty()) {
        simd_isas.push_back(Sq8Isa::SCALAR);
    }

    const auto scalar = resolve_dispatch(Sq8Isa::SCALAR);
    std::mt19937 rng(20261201);
    std::uniform_real_distribution<float> udist(-10.0F, 10.0F);

    // Pre-generate shared dataset once across all supported ISAs.
    // N=87 (odd -> hits COL_TILE=2 & COL_TILE=4 Dot1x1 tails; 87%4=3 -> hits mq=3 lo<hi & lo>=hi)
    // and L=101 (full_panels=6: 4x4 + 4x2 + 4x1 + 1x1) with DIM=132 (dim_pad4=132 > 128,
    // non-multiple of 64) exercise every SIMD tile & tail path.
    constexpr uint64_t N = 87;
    constexpr uint64_t L = 101;
    constexpr uint64_t TOTAL_PTS = L;
    constexpr uint64_t DIM = 132;
    constexpr uint64_t DIM_PAD4 = (DIM + 3ULL) & ~3ULL;
    constexpr uint64_t STRIDE = (DIM + 63ULL) & ~63ULL;
    std::vector<float> raw(TOTAL_PTS * DIM);
    for (float& v : raw) {
        v = udist(rng);
    }
    std::vector<uint32_t> points(N);
    std::vector<uint32_t> leaders(L);
    std::vector<uint32_t> id_map(TOTAL_PTS);
    for (uint64_t i = 0; i < TOTAL_PTS; ++i) {
        leaders[i] = static_cast<uint32_t>(i);
        id_map[i] = static_cast<uint32_t>(TOTAL_PTS - i);
        if (i < N) {
            points[i] = static_cast<uint32_t>(i);
        }
    }

    // Sketches for edge grouping tests (inject coincident pair at indices 0 and 1).
    std::vector<float> sketches_f32(N * 16);
    std::vector<uint16_t> sketches_u16(N * 16);
    for (uint64_t i = 0; i < N; ++i) {
        for (uint64_t p = 0; p < 16; ++p) {
            sketches_f32[i * 16 + p] = (i == 1) ? sketches_f32[p] : udist(rng);
        }
        convert_sketch_row_to_u16(sketches_f32.data() + i * 16, sketches_u16.data() + i * 16);
    }

    for (const auto isa : simd_isas) {
        CAPTURE(sq8_isa_name(isa));
        const auto simd = resolve_dispatch(isa);

        // 1. Relative SimHash (FP32 and U16), including coincident rows.
        {
            constexpr uint16_t COINCIDENT = 1U << 15;
            alignas(64) float su[16];
            alignas(64) float sv[16];
            alignas(64) uint16_t su16[16];
            alignas(64) uint16_t sv16[16];
            for (int trial = 0; trial < 16; ++trial) {
                for (int i = 0; i < 16; ++i) {
                    su[i] = udist(rng);
                    sv[i] = (trial % 4 == 0) ? su[i] : udist(rng);
                }
                convert_sketch_row_to_u16(su, su16);
                convert_sketch_row_to_u16(sv, sv16);
                for (uint64_t planes : {uint64_t{1}, uint64_t{8}, uint64_t{15}}) {
                    REQUIRE(simd.relative_hash16(su, sv, planes, COINCIDENT) ==
                            scalar.relative_hash16(su, sv, planes, COINCIDENT));
                    REQUIRE(simd.relative_hash16_u16(su16, sv16, planes, COINCIDENT) ==
                            scalar.relative_hash16_u16(su16, sv16, planes, COINCIDENT));
                }
            }
        }

        // 2. Reservoir searches: find_hash_u16, find_id_u32, find_farthest_slot_u16 (incl. ties).
        {
            for (uint16_t deg : {uint16_t{1},
                                 uint16_t{7},
                                 uint16_t{16},
                                 uint16_t{31},
                                 uint16_t{32},
                                 uint16_t{45},
                                 uint16_t{64},
                                 uint16_t{83}}) {
                alignas(64) uint16_t hashes[128] = {};
                alignas(64) uint16_t dists[128] = {};
                alignas(64) uint32_t neighbors[128] = {};
                std::vector<uint32_t> rev_ids(256);
                for (uint32_t i = 0; i < 256; ++i) {
                    rev_ids[i] = 1000U - i;
                }
                for (uint16_t i = 0; i < deg; ++i) {
                    hashes[i] = static_cast<uint16_t>(i * 7U + 3U);
                    neighbors[i] = static_cast<uint32_t>(i * 2U + 1U);
                    dists[i] = static_cast<uint16_t>((i * 13U) % 50U);
                }
                // First test unique max (likely single-hit fast path), then injected ties
                // (including equal neighbor ID with differing hashes to cover hash tie-break).
                dists[deg - 1] = 999U;
                for (int tie_mode : {0, 1, 2}) {
                    if (tie_mode == 1) {
                        dists[deg / 2] = 999U;
                        if (deg > 2) {
                            dists[0] = 999U;
                        }
                    } else if (tie_mode == 2 and deg > 2) {
                        neighbors[0] = neighbors[deg - 1];
                        neighbors[deg / 2] = neighbors[deg - 1];
                        hashes[0] = 10U;
                        hashes[deg / 2] = 50U;
                        hashes[deg - 1] = 30U;
                    }
                    for (bool identity : {true, false}) {
                        uint16_t d_simd = 0;
                        uint16_t d_scalar = 0;
                        const uint16_t idx_simd = simd.find_farthest_slot_u16(
                            dists, hashes, neighbors, rev_ids.data(), identity, deg, d_simd);
                        const uint16_t idx_scalar = scalar.find_farthest_slot_u16(
                            dists, hashes, neighbors, rev_ids.data(), identity, deg, d_scalar);
                        REQUIRE(d_simd == d_scalar);
                        REQUIRE(idx_simd == idx_scalar);
                    }
                }
                for (uint16_t pos : {uint16_t{0},
                                     static_cast<uint16_t>(deg / 2),
                                     static_cast<uint16_t>(deg - 1)}) {
                    REQUIRE(simd.find_hash_u16(hashes, deg, hashes[pos]) ==
                            scalar.find_hash_u16(hashes, deg, hashes[pos]));
                    REQUIRE(simd.find_id_u32(neighbors, deg, neighbors[pos]) ==
                            scalar.find_id_u32(neighbors, deg, neighbors[pos]));
                }
                REQUIRE(simd.find_hash_u16(hashes, deg, 65000U) == deg);
                REQUIRE(simd.find_id_u32(neighbors, deg, 99999U) == deg);
            }
        }

        // 3. Leaf Top-K (sq8_local & FP32), edge grouping+hashing, leader assignment, RobustPrune.
        for (MetricKind metric : {MetricKind::L2_SQR, MetricKind::IP, MetricKind::COSINE}) {
            std::vector<uint8_t> codes(TOTAL_PTS * STRIDE, 0);
            std::vector<QMeta> metas(TOTAL_PTS);
            std::vector<float> norms(TOTAL_PTS, 0.0F);
            for (uint64_t i = 0; i < TOTAL_PTS; ++i) {
                float sq = 0.0F;
                for (uint64_t d = 0; d < DIM; ++d) {
                    sq += raw[i * DIM + d] * raw[i * DIM + d];
                }
                const float pre_scale =
                    (metric == MetricKind::COSINE and sq > 0.0F) ? (1.0F / std::sqrt(sq)) : 1.0F;
                norms[i] = (metric == MetricKind::COSINE) ? pre_scale : sq;
                simd.quantize_row_sq8_local(raw.data() + i * DIM,
                                            DIM,
                                            STRIDE,
                                            pre_scale,
                                            metric,
                                            codes.data() + i * STRIDE,
                                            metas[i]);
            }

            // 3a. fused_leaf_topk_sq8_local across all k dispatch paths (1,2,3,4,5,6,10) for every
            // metric (plus k=40 on L2_SQR to cover the O(K log K) sort_leaf_topk_row path > 32).
            const std::vector<uint32_t> ks = (metric == MetricKind::L2_SQR)
                                                 ? std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 10, 40}
                                                 : std::vector<uint32_t>{1, 2, 3, 4, 5, 6, 10};
            for (uint32_t k : ks) {
                const bool ids_identity = (k % 2U == 0U);
                VnniScratch sc_simd;
                VnniScratch sc_scalar;
                simd.fused_leaf_topk_sq8_local(points.data(),
                                               N,
                                               codes.data(),
                                               metas.data(),
                                               id_map.data(),
                                               ids_identity,
                                               DIM,
                                               DIM_PAD4,
                                               STRIDE,
                                               metric,
                                               k,
                                               sc_simd);
                scalar.fused_leaf_topk_sq8_local(points.data(),
                                                 N,
                                                 codes.data(),
                                                 metas.data(),
                                                 id_map.data(),
                                                 ids_identity,
                                                 DIM,
                                                 DIM_PAD4,
                                                 STRIDE,
                                                 metric,
                                                 k,
                                                 sc_scalar);
                for (uint64_t i = 0; i < N; ++i) {
                    REQUIRE(sc_simd.topk_count[i] == k);
                    REQUIRE(sc_scalar.topk_count[i] == k);
                    for (uint32_t r = 0; r < k; ++r) {
                        const uint32_t idx_s = sc_simd.topk_idx[i * k + r];
                        const uint32_t idx_r = sc_scalar.topk_idx[i * k + r];
                        REQUIRE(idx_s < N);
                        REQUIRE(idx_s != i);
                        REQUIRE(std::abs(sc_simd.topk_dists[i * k + r] -
                                         sc_scalar.topk_dists[i * k + r]) <= 1e-2F);
                        if (idx_s != idx_r) {
                            const float d_s = scalar.quantized_pair_distance(
                                codes.data() + static_cast<size_t>(points[i]) * STRIDE,
                                metas[points[i]],
                                codes.data() + static_cast<size_t>(points[idx_s]) * STRIDE,
                                metas[points[idx_s]],
                                DIM,
                                STRIDE,
                                metric);
                            const float d_r = scalar.quantized_pair_distance(
                                codes.data() + static_cast<size_t>(points[i]) * STRIDE,
                                metas[points[i]],
                                codes.data() + static_cast<size_t>(points[idx_r]) * STRIDE,
                                metas[points[idx_r]],
                                DIM,
                                STRIDE,
                                metric);
                            REQUIRE(std::abs(d_s - d_r) <= 1e-2F);
                        }
                    }
                }

                // 3b. group_and_hash_leaf_edges_{fp32,u16} (ensure coincident pair 0<->1 included)
                if (k == 5) {
                    sc_scalar.topk_idx[0] = 1;
                    sc_scalar.topk_idx[k] = 0;
                    const size_t max_edges = N * k * 2;
                    std::vector<uint64_t> off_a(N + 1), off_b(N + 1);
                    std::vector<uint32_t> tgt_a(max_edges), tgt_b(max_edges);
                    std::vector<uint16_t> dk_a(max_edges), dk_b(max_edges);
                    std::vector<uint16_t> h_a(max_edges), h_b(max_edges);
                    const uint64_t e_a = simd.group_and_hash_leaf_edges_u16(points.data(),
                                                                            N,
                                                                            k,
                                                                            sc_scalar.topk_idx,
                                                                            sc_scalar.topk_dists,
                                                                            sc_scalar.topk_count,
                                                                            sketches_u16.data(),
                                                                            14,
                                                                            1U << 15,
                                                                            sc_simd,
                                                                            off_a.data(),
                                                                            tgt_a.data(),
                                                                            dk_a.data(),
                                                                            h_a.data());
                    const uint64_t e_b = scalar.group_and_hash_leaf_edges_u16(points.data(),
                                                                              N,
                                                                              k,
                                                                              sc_scalar.topk_idx,
                                                                              sc_scalar.topk_dists,
                                                                              sc_scalar.topk_count,
                                                                              sketches_u16.data(),
                                                                              14,
                                                                              1U << 15,
                                                                              sc_scalar,
                                                                              off_b.data(),
                                                                              tgt_b.data(),
                                                                              dk_b.data(),
                                                                              h_b.data());
                    REQUIRE(e_a == e_b);
                    REQUIRE(off_a == off_b);
                    REQUIRE(tgt_a == tgt_b);
                    REQUIRE(dk_a == dk_b);
                    REQUIRE(h_a == h_b);

                    const uint64_t f_a = simd.group_and_hash_leaf_edges_fp32(points.data(),
                                                                             N,
                                                                             k,
                                                                             sc_scalar.topk_idx,
                                                                             sc_scalar.topk_dists,
                                                                             sc_scalar.topk_count,
                                                                             sketches_f32.data(),
                                                                             14,
                                                                             1U << 15,
                                                                             sc_simd,
                                                                             off_a.data(),
                                                                             tgt_a.data(),
                                                                             dk_a.data(),
                                                                             h_a.data());
                    const uint64_t f_b = scalar.group_and_hash_leaf_edges_fp32(points.data(),
                                                                               N,
                                                                               k,
                                                                               sc_scalar.topk_idx,
                                                                               sc_scalar.topk_dists,
                                                                               sc_scalar.topk_count,
                                                                               sketches_f32.data(),
                                                                               14,
                                                                               1U << 15,
                                                                               sc_scalar,
                                                                               off_b.data(),
                                                                               tgt_b.data(),
                                                                               dk_b.data(),
                                                                               h_b.data());
                    REQUIRE(f_a == f_b);
                    REQUIRE(off_a == off_b);
                    REQUIRE(tgt_a == tgt_b);
                    REQUIRE(dk_a == dk_b);
                    REQUIRE(h_a == h_b);
                }
            }

            // 3c. select_leaf_topk_from_dots_fp32 (also exercise nullptr norms for IP & non-identity)
            {
                std::vector<float> dots(N * N, 0.0F);
                for (uint64_t i = 0; i < N; ++i) {
                    for (uint64_t j = 0; j < N; ++j) {
                        float acc = 0.0F;
                        for (uint64_t d = 0; d < DIM; ++d) {
                            acc += raw[i * DIM + d] * raw[j * DIM + d];
                        }
                        dots[i * N + j] = acc;
                    }
                }
                const float* norms_ptr = (metric == MetricKind::IP) ? nullptr : norms.data();
                const bool ids_identity = (metric != MetricKind::IP);
                VnniScratch sc_simd;
                VnniScratch sc_scalar;
                simd.select_leaf_topk_from_dots_fp32(points.data(),
                                                     N,
                                                     dots.data(),
                                                     norms_ptr,
                                                     id_map.data(),
                                                     ids_identity,
                                                     metric,
                                                     5,
                                                     sc_simd);
                scalar.select_leaf_topk_from_dots_fp32(points.data(),
                                                       N,
                                                       dots.data(),
                                                       norms_ptr,
                                                       id_map.data(),
                                                       ids_identity,
                                                       metric,
                                                       5,
                                                       sc_scalar);
                for (uint64_t i = 0; i < N; ++i) {
                    REQUIRE(sc_simd.topk_count[i] == 5);
                    for (uint32_t r = 0; r < 5; ++r) {
                        REQUIRE(sc_simd.topk_idx[i * 5 + r] == sc_scalar.topk_idx[i * 5 + r]);
                    }
                }
            }

            // 3d. pack_leader_panels_sq8_local + assign_stripe_to_leaders_sq8_local
            // L=101 hits 4x4, 4x2, 4x1, 1x1 panels; fanout={1,2,3,4,6,68} hits all paths + >64 sort.
            {
                const bool ids_identity = (metric != MetricKind::COSINE);
                VnniScratch l_simd;
                VnniScratch l_scalar;
                VnniScratch w_simd;
                VnniScratch w_scalar;
                simd.pack_leader_panels_sq8_local(leaders.data(),
                                                  L,
                                                  codes.data(),
                                                  metas.data(),
                                                  id_map.data(),
                                                  ids_identity,
                                                  DIM,
                                                  DIM_PAD4,
                                                  STRIDE,
                                                  l_simd);
                scalar.pack_leader_panels_sq8_local(leaders.data(),
                                                    L,
                                                    codes.data(),
                                                    metas.data(),
                                                    id_map.data(),
                                                    ids_identity,
                                                    DIM,
                                                    DIM_PAD4,
                                                    STRIDE,
                                                    l_scalar);
                const std::vector<uint32_t> fanouts = (metric == MetricKind::L2_SQR)
                                                          ? std::vector<uint32_t>{1, 2, 3, 4, 6, 68}
                                                          : std::vector<uint32_t>{1, 2, 3, 4, 6};
                for (uint32_t fanout : fanouts) {
                    std::vector<uint32_t> out_simd(N * fanout);
                    std::vector<uint32_t> out_scalar(N * fanout);
                    simd.assign_stripe_to_leaders_sq8_local(points.data(),
                                                            N,
                                                            l_simd,
                                                            L,
                                                            codes.data(),
                                                            metas.data(),
                                                            DIM,
                                                            DIM_PAD4,
                                                            STRIDE,
                                                            metric,
                                                            fanout,
                                                            out_simd.data(),
                                                            w_simd);
                    scalar.assign_stripe_to_leaders_sq8_local(points.data(),
                                                              N,
                                                              l_scalar,
                                                              L,
                                                              codes.data(),
                                                              metas.data(),
                                                              DIM,
                                                              DIM_PAD4,
                                                              STRIDE,
                                                              metric,
                                                              fanout,
                                                              out_scalar.data(),
                                                              w_scalar);
                    for (uint64_t i = 0; i < N; ++i) {
                        for (uint32_t s = 0; s < fanout; ++s) {
                            const uint32_t ls = out_simd[i * fanout + s];
                            const uint32_t lr = out_scalar[i * fanout + s];
                            REQUIRE(ls < L);
                            if (ls != lr) {
                                const float d_s = scalar.quantized_pair_distance(
                                    codes.data() + static_cast<size_t>(points[i]) * STRIDE,
                                    metas[points[i]],
                                    codes.data() + static_cast<size_t>(leaders[ls]) * STRIDE,
                                    metas[leaders[ls]],
                                    DIM,
                                    STRIDE,
                                    metric);
                                const float d_r = scalar.quantized_pair_distance(
                                    codes.data() + static_cast<size_t>(points[i]) * STRIDE,
                                    metas[points[i]],
                                    codes.data() + static_cast<size_t>(leaders[lr]) * STRIDE,
                                    metas[leaders[lr]],
                                    DIM,
                                    STRIDE,
                                    metric);
                                REQUIRE(std::abs(d_s - d_r) <= 1e-2F);
                            }
                        }
                    }
                }
            }

            // 3e. quantized_robust_prune_panels (empty, max_degree=1, multi-panel & tail batches)
            {
                std::vector<std::pair<float, uint32_t>> cands;
                for (uint32_t i = 1; i < TOTAL_PTS; ++i) {
                    const float d = scalar.quantized_pair_distance(codes.data(),
                                                                   metas[0],
                                                                   codes.data() + i * STRIDE,
                                                                   metas[i],
                                                                   DIM,
                                                                   STRIDE,
                                                                   metric);
                    cands.emplace_back(d, i);
                }
                std::sort(cands.begin(), cands.end());
                // Duplicate candidate 2 right after candidate 1 to trigger intra-batch pruning.
                if (cands.size() >= 4) {
                    cands[2] = cands[1];
                }
                std::vector<uint32_t> c_ids(cands.size());
                std::vector<float> c_dists(cands.size());
                for (size_t i = 0; i < cands.size(); ++i) {
                    c_dists[i] = cands[i].first;
                    c_ids[i] = cands[i].second;
                }
                std::vector<uint32_t> sel_simd(64, 0);
                std::vector<uint32_t> sel_scalar(64, 0);
                // Degenerate zero-count and max_degree=0/1 boundaries.
                REQUIRE(simd.quantized_robust_prune_panels(codes.data(),
                                                           metas.data(),
                                                           DIM,
                                                           DIM_PAD4,
                                                           STRIDE,
                                                           metric,
                                                           c_ids.data(),
                                                           c_dists.data(),
                                                           0,
                                                           16,
                                                           1.2F,
                                                           sel_simd.data()) == 0);
                REQUIRE(simd.quantized_robust_prune_panels(codes.data(),
                                                           metas.data(),
                                                           DIM,
                                                           DIM_PAD4,
                                                           STRIDE,
                                                           metric,
                                                           c_ids.data(),
                                                           c_dists.data(),
                                                           static_cast<uint32_t>(c_ids.size()),
                                                           0,
                                                           1.2F,
                                                           sel_simd.data()) == 0);
                REQUIRE(simd.quantized_robust_prune_panels(codes.data(),
                                                           metas.data(),
                                                           DIM,
                                                           DIM_PAD4,
                                                           STRIDE,
                                                           metric,
                                                           c_ids.data(),
                                                           c_dists.data(),
                                                           static_cast<uint32_t>(c_ids.size()),
                                                           1,
                                                           1.2F,
                                                           sel_simd.data()) == 1);

                // Exercise small max_degree (mid-batch early return), normal alpha=1.0, and low
                // alpha=0.01 (guarantees >32 survivors so 4x2 + 4x1 + 1x1 panels all execute).
                for (float alpha : {1.0F, 0.01F}) {
                    for (uint32_t max_deg : {uint32_t{4}, uint32_t{48}}) {
                        for (uint32_t num_c : {uint32_t{7}, static_cast<uint32_t>(c_ids.size())}) {
                            sel_simd.assign(max_deg, 0);
                            sel_scalar.assign(max_deg, 0);
                            const uint32_t k_simd =
                                simd.quantized_robust_prune_panels(codes.data(),
                                                                   metas.data(),
                                                                   DIM,
                                                                   DIM_PAD4,
                                                                   STRIDE,
                                                                   metric,
                                                                   c_ids.data(),
                                                                   c_dists.data(),
                                                                   num_c,
                                                                   max_deg,
                                                                   alpha,
                                                                   sel_simd.data());
                            const uint32_t k_scalar =
                                scalar.quantized_robust_prune_panels(codes.data(),
                                                                     metas.data(),
                                                                     DIM,
                                                                     DIM_PAD4,
                                                                     STRIDE,
                                                                     metric,
                                                                     c_ids.data(),
                                                                     c_dists.data(),
                                                                     num_c,
                                                                     max_deg,
                                                                     alpha,
                                                                     sel_scalar.data());
                            REQUIRE(k_simd == k_scalar);
                            sel_simd.resize(k_simd);
                            sel_scalar.resize(k_scalar);
                            REQUIRE(sel_simd == sel_scalar);
                        }
                    }
                }

                // Multi-panel survivor & tail-batch mixed-alive test across every metric:
                // negative src_dists keep the first 37 candidates alive (active_panels >= 3,
                // exercising vnni_gemm_4x2), then tail batch (c=37, batch=3) prunes slot 0 on
                // panel 0 while slot 1 stays alive into panel 1 (exercising dead-slot continue).
                {
                    constexpr uint32_t num_c = 40;
                    std::vector<uint32_t> mp_ids(c_ids.begin(), c_ids.begin() + num_c);
                    std::vector<float> mp_dists(num_c, -1e6F);
                    mp_dists[37] = 1e6F;  // pruned at panel 0 in tail batch (c=37, batch=3)
                    sel_simd.assign(48, 0);
                    sel_scalar.assign(48, 0);
                    const uint32_t k_simd = simd.quantized_robust_prune_panels(codes.data(),
                                                                               metas.data(),
                                                                               DIM,
                                                                               DIM_PAD4,
                                                                               STRIDE,
                                                                               metric,
                                                                               mp_ids.data(),
                                                                               mp_dists.data(),
                                                                               num_c,
                                                                               48,
                                                                               1.0F,
                                                                               sel_simd.data());
                    const uint32_t k_scalar =
                        scalar.quantized_robust_prune_panels(codes.data(),
                                                             metas.data(),
                                                             DIM,
                                                             DIM_PAD4,
                                                             STRIDE,
                                                             metric,
                                                             mp_ids.data(),
                                                             mp_dists.data(),
                                                             num_c,
                                                             48,
                                                             1.0F,
                                                             sel_scalar.data());
                    REQUIRE(k_simd == k_scalar);
                    REQUIRE(k_simd >= 35U);
                    sel_simd.resize(k_simd);
                    sel_scalar.resize(k_scalar);
                    REQUIRE(sel_simd == sel_scalar);
                }
            }
        }
    }
}

TEST_CASE("PiPNN sq8_local edge cases, P2 regressions, and public wrappers", "[ut][simd]") {
    const Sq8Isa all_isas[] = {
        Sq8Isa::SCALAR,
        Sq8Isa::AVX2,
        Sq8Isa::AVX_VNNI,
        Sq8Isa::AVX512_BW,
        Sq8Isa::AVX512_VNNI,
        Sq8Isa::NEON,
        Sq8Isa::NEON_DOTPROD,
    };
    std::vector<Sq8Isa> supported;
    for (const auto isa : all_isas) {
        if (is_sq8_isa_supported(isa)) {
            supported.push_back(isa);
        }
    }
    const auto scalar = resolve_dispatch(Sq8Isa::SCALAR);

    // 1. P2 regression: quantization reciprocal overflow ({0, 1e-37}) and huge span ({-3e38, 3e38})
    //    plus dim==0, constant rows, and non-finite inputs across every supported ISA.
    for (const auto isa : supported) {
        const auto d = resolve_dispatch(isa);
        constexpr uint64_t stride = 64;
        std::vector<uint8_t> code(stride, 0xCCU);
        QMeta meta{1.0F, 2.0F, 3.0F, 4.0F};

        // dim == 0
        d.quantize_row_sq8_local(nullptr, 0, stride, 1.0F, MetricKind::L2_SQR, code.data(), meta);
        REQUIRE(meta.step == 0.0F);
        REQUIRE(code[0] == 0);

        // Normal finite non-constant vector (exercises fast path on every ISA including scalar).
        std::vector<float> normal(35, 0.0F);
        for (size_t i = 0; i < normal.size(); ++i) {
            normal[i] = static_cast<float>(i) * 0.5F - 8.0F;
        }
        d.quantize_row_sq8_local(
            normal.data(), normal.size(), stride, 1.0F, MetricKind::L2_SQR, code.data(), meta);
        REQUIRE(code[0] == 0);
        REQUIRE(code[normal.size() - 1] == 255);
        REQUIRE(meta.step > 0.0F);

        // Tiny subnormal range: range = 1e-37, step > 0 finite, float(255.0 / range) == +inf.
        std::vector<float> tiny(33, 0.0F);
        tiny[0] = 0.0F;
        tiny[1] = 1e-37F;
        tiny[32] = 0.5e-37F;
        d.quantize_row_sq8_local(
            tiny.data(), tiny.size(), stride, 1.0F, MetricKind::L2_SQR, code.data(), meta);
        REQUIRE(code[0] == 0);
        REQUIRE(code[1] == 255);
        REQUIRE(code[32] == 128);
        REQUIRE(std::isfinite(meta.step));
        REQUIRE(std::isfinite(meta.su));
        REQUIRE(code[33] == 0);

        // Huge span: max - min overflows float32, handled safely by double-precision fallback.
        std::vector<float> huge(16, 0.0F);
        huge[0] = -3e38F;
        huge[1] = 3e38F;
        d.quantize_row_sq8_local(
            huge.data(), huge.size(), 16, 1.0F, MetricKind::IP, code.data(), meta);
        REQUIRE(code[0] == 0);
        REQUIRE(code[1] == 255);
        REQUIRE(code[2] == 128);

        // Constant non-zero row across full SIMD + tail lengths.
        std::vector<float> constant(19, 3.5F);
        d.quantize_row_sq8_local(
            constant.data(), constant.size(), stride, 1.0F, MetricKind::L2_SQR, code.data(), meta);
        REQUIRE(meta.step == 0.0F);
        REQUIRE(meta.min_val == 3.5F);
        REQUIRE(code[0] == 0);

        // Non-finite element in SIMD lane and tail lane.
        constant[3] = std::numeric_limits<float>::quiet_NaN();
        d.quantize_row_sq8_local(
            constant.data(), constant.size(), stride, 1.0F, MetricKind::L2_SQR, code.data(), meta);
        REQUIRE(meta.min_val == 0.0F);
        constant[3] = 3.5F;
        constant[18] = std::numeric_limits<float>::infinity();
        d.quantize_row_sq8_local(
            constant.data(), constant.size(), stride, 1.0F, MetricKind::L2_SQR, code.data(), meta);
        REQUIRE(meta.min_val == 0.0F);
    }

    // 2. P2 regression: deg = 65535 must not wrap uint16_t induction variables into an infinite loop.
    {
        constexpr uint16_t max_deg = 65535U;
        std::vector<uint16_t> hashes(max_deg, 1U);
        std::vector<uint16_t> dists(max_deg, 10U);
        std::vector<uint32_t> neighbors(max_deg);
        for (uint32_t i = 0; i < max_deg; ++i) {
            neighbors[i] = i;
        }
        hashes[65534] = 4242U;
        dists[65530] = 60000U;
        dists[65534] = 60000U;
        for (const auto isa : supported) {
            const auto d = resolve_dispatch(isa);
            REQUIRE(d.find_hash_u16(hashes.data(), max_deg, 4242U) == 65534U);
            REQUIRE(d.find_hash_u16(hashes.data(), max_deg, 9999U) == max_deg);
            REQUIRE(d.find_id_u32(neighbors.data(), max_deg, 65534U) == 65534U);
            REQUIRE(d.find_id_u32(neighbors.data(), max_deg, 70000U) == max_deg);
            uint16_t out_dist = 0;
            const uint16_t far_slot = d.find_farthest_slot_u16(
                dists.data(), hashes.data(), neighbors.data(), nullptr, true, max_deg, out_dist);
            REQUIRE(out_dist == 60000U);
            REQUIRE(far_slot == 65534U);
        }
    }

    // 3. P2 regression: +inf / -inf IP distance overflow in leader assignment and leaf Top-K must
    //    produce valid, distinct, deterministic assignments matching scalar (never uninitialized).
    {
        constexpr uint64_t N = 20;
        constexpr uint64_t DIM = 16;
        constexpr uint64_t STRIDE = 64;
        std::vector<uint8_t> codes(N * STRIDE, 0);
        std::vector<QMeta> metas(N);
        std::vector<uint32_t> pts(N);
        for (uint64_t i = 0; i < N; ++i) {
            pts[i] = static_cast<uint32_t>(i);
            std::vector<float> v(DIM, (i % 2 == 0) ? 1e20F : -1e20F);
            v[0] = (i % 2 == 0) ? 1.5e20F : -1.5e20F;
            quantize_row_sq8_local(
                v.data(), DIM, STRIDE, 1.0F, MetricKind::IP, codes.data() + i * STRIDE, metas[i]);
        }

        // Verify exact IP pair distance overflows to +inf consistently on every ISA.
        for (const auto isa : supported) {
            const float d01 = quantized_pair_distance_with_isa(codes.data(),
                                                               metas[0],
                                                               codes.data() + STRIDE,
                                                               metas[1],
                                                               DIM,
                                                               STRIDE,
                                                               MetricKind::IP,
                                                               isa);
            REQUIRE(std::isinf(d01));
            REQUIRE(d01 > 0.0F);
        }

        // Verify leader assignment (small fanout=2 and large fanout=6) and leaf Top-K (k=2, 5, 10).
        VnniScratch l_ref;
        VnniScratch w_ref;
        scalar.pack_leader_panels_sq8_local(
            pts.data(), N, codes.data(), metas.data(), nullptr, true, DIM, DIM, STRIDE, l_ref);
        for (uint32_t fanout : {uint32_t{2}, uint32_t{6}}) {
            std::vector<uint32_t> ref_out(N * fanout, UINT32_MAX);
            scalar.assign_stripe_to_leaders_sq8_local(pts.data(),
                                                      N,
                                                      l_ref,
                                                      N,
                                                      codes.data(),
                                                      metas.data(),
                                                      DIM,
                                                      DIM,
                                                      STRIDE,
                                                      MetricKind::IP,
                                                      fanout,
                                                      ref_out.data(),
                                                      w_ref);
            for (uint64_t i = 0; i < N; ++i) {
                for (uint32_t s = 0; s < fanout; ++s) {
                    REQUIRE(ref_out[i * fanout + s] < N);
                }
            }
            for (const auto isa : supported) {
                const auto d = resolve_dispatch(isa);
                VnniScratch l_isa;
                VnniScratch w_isa;
                d.pack_leader_panels_sq8_local(pts.data(),
                                               N,
                                               codes.data(),
                                               metas.data(),
                                               nullptr,
                                               true,
                                               DIM,
                                               DIM,
                                               STRIDE,
                                               l_isa);
                std::vector<uint32_t> isa_out(N * fanout, UINT32_MAX);
                d.assign_stripe_to_leaders_sq8_local(pts.data(),
                                                     N,
                                                     l_isa,
                                                     N,
                                                     codes.data(),
                                                     metas.data(),
                                                     DIM,
                                                     DIM,
                                                     STRIDE,
                                                     MetricKind::IP,
                                                     fanout,
                                                     isa_out.data(),
                                                     w_isa);
                REQUIRE(isa_out == ref_out);
            }
        }
        for (uint32_t k : {uint32_t{2}, uint32_t{5}, uint32_t{10}}) {
            VnniScratch sc_ref;
            scalar.fused_leaf_topk_sq8_local(pts.data(),
                                             N,
                                             codes.data(),
                                             metas.data(),
                                             nullptr,
                                             true,
                                             DIM,
                                             DIM,
                                             STRIDE,
                                             MetricKind::IP,
                                             k,
                                             sc_ref);
            for (const auto isa : supported) {
                const auto d = resolve_dispatch(isa);
                VnniScratch sc_isa;
                d.fused_leaf_topk_sq8_local(pts.data(),
                                            N,
                                            codes.data(),
                                            metas.data(),
                                            nullptr,
                                            true,
                                            DIM,
                                            DIM,
                                            STRIDE,
                                            MetricKind::IP,
                                            k,
                                            sc_isa);
                for (uint64_t i = 0; i < N; ++i) {
                    REQUIRE(sc_isa.topk_count[i] == k);
                    for (uint32_t r = 0; r < k; ++r) {
                        REQUIRE(sc_isa.topk_idx[i * k + r] == sc_ref.topk_idx[i * k + r]);
                        REQUIRE(sc_isa.topk_idx[i * k + r] < N);
                        REQUIRE(sc_isa.topk_idx[i * k + r] != i);
                    }
                }
            }
        }
        // Also test FP32 select_leaf_topk_from_dots_fp32 under +inf / NaN dot products.
        std::vector<float> inf_dots(N * N, -std::numeric_limits<float>::infinity());
        inf_dots[1] = std::numeric_limits<float>::quiet_NaN();
        VnniScratch fp_ref;
        scalar.select_leaf_topk_from_dots_fp32(
            pts.data(), N, inf_dots.data(), nullptr, nullptr, true, MetricKind::IP, 3, fp_ref);
        for (const auto isa : supported) {
            const auto d = resolve_dispatch(isa);
            VnniScratch fp_isa;
            d.select_leaf_topk_from_dots_fp32(
                pts.data(), N, inf_dots.data(), nullptr, nullptr, true, MetricKind::IP, 3, fp_isa);
            for (uint64_t i = 0; i < N; ++i) {
                REQUIRE(fp_isa.topk_count[i] == 3);
                for (uint32_t r = 0; r < 3; ++r) {
                    REQUIRE(fp_isa.topk_idx[i * 3 + r] == fp_ref.topk_idx[i * 3 + r]);
                }
            }
        }
    }

    // 4. P2 regression: wide uint32_t topk_count & VnniScratch zero-byte + growth paths.
    {
        VnniScratch sc;
        sc.EnsureTopK(16, 0);  // exercises alloc_aligned64(0)
        sc.EnsureTopK(16, 4);
        sc.topk_count[0] = 70000U;
        REQUIRE(sc.topk_count[0] == 70000U);
        sc.EnsureU8(64);
        sc.EnsureU8(128);  // grow
        sc.EnsurePanels(64);
        sc.EnsurePanels(128);  // grow
        sc.EnsureMeta(16);
        sc.EnsureMeta(32);  // grow
        sc.EnsureDbTopK(2, 4);
        sc.EnsureDbTopK(4, 4);  // grow
        sc.EnsureLeafSketchesU16(32);
        sc.EnsureLeafSketchesU16(64);
        sc.EnsureLeafSketchesF32(32);
        sc.EnsureLeafSketchesF32(64);
    }

    // 5. Exercise detail tie-breakers, odd-byte copy_and_flip, and all 14 public inline wrappers.
    {
        // better_leaf: equal dist -> gap tie-break -> smaller ID tie-break
        REQUIRE(detail::better_leaf(1.0F, 10, 9, 1.0F, 13));  // gap 1 < gap 3
        REQUIRE(detail::better_leaf(1.0F, 10, 8, 1.0F, 12));  // gap 2 == gap 2, id 8 < 12
        REQUIRE_FALSE(detail::better_leaf(1.0F, 10, 12, 1.0F, 8));
        REQUIRE(detail::better_leader(1.0F, 3, 1.0F, 5));
        REQUIRE_FALSE(detail::better_leader(1.0F, 5, 1.0F, 3));

        // copy_and_flip_u8_to_i8 with non-multiple-of-8 length (13 bytes)
        uint8_t src_b[13];
        int8_t dst_b[13] = {};
        for (int i = 0; i < 13; ++i) {
            src_b[i] = static_cast<uint8_t>(i * 19U);
        }
        detail::copy_and_flip_u8_to_i8(src_b, dst_b, 13);
        for (int i = 0; i < 13; ++i) {
            REQUIRE(dst_b[i] == static_cast<int8_t>(src_b[i] ^ 0x80U));
        }

        // sanitize_distance / float_to_order_key edge values (-0.0F, negative, +inf, NaN)
        REQUIRE(sanitize_distance(-0.0F) == 0.0F);
        REQUIRE(std::isinf(sanitize_distance(std::numeric_limits<float>::quiet_NaN())));
        REQUIRE(float_to_order_key(-5.0F) < float_to_order_key(-0.0F));
        REQUIRE(float_to_order_key(0.0F) < float_to_order_key(5.0F));
        REQUIRE(float_to_order_key(5.0F) <
                float_to_order_key(std::numeric_limits<float>::infinity()));

        // All 14 public inline forwarding entrypoints in pipnn_sq8_simd.h + unsupported ISA fallback
        constexpr uint64_t N = 6;
        constexpr uint64_t DIM = 16;
        constexpr uint64_t STRIDE = 64;
        std::vector<uint8_t> codes(N * STRIDE, 0);
        std::vector<QMeta> metas(N);
        std::vector<uint32_t> pts{0, 1, 2, 3, 4, 5};
        std::vector<float> norms(N, 0.0F);
        std::vector<float> dots(N * N, 0.0F);
        for (uint64_t i = 0; i < N; ++i) {
            std::vector<float> v(DIM);
            for (uint64_t d = 0; d < DIM; ++d) {
                v[d] = static_cast<float>(i + 1) * 0.5F + static_cast<float>(d) * 0.1F;
                norms[i] += v[d] * v[d];
            }
            quantize_row_sq8_local(v.data(),
                                   DIM,
                                   STRIDE,
                                   1.0F,
                                   MetricKind::L2_SQR,
                                   codes.data() + i * STRIDE,
                                   metas[i]);
        }
        const float pair_d = quantized_pair_distance(codes.data(),
                                                     metas[0],
                                                     codes.data() + STRIDE,
                                                     metas[1],
                                                     DIM,
                                                     STRIDE,
                                                     MetricKind::L2_SQR);
        const float fallback_d = quantized_pair_distance_with_isa(codes.data(),
                                                                  metas[0],
                                                                  codes.data() + STRIDE,
                                                                  metas[1],
                                                                  DIM,
                                                                  STRIDE,
                                                                  MetricKind::L2_SQR,
                                                                  static_cast<Sq8Isa>(255));
        REQUIRE(std::abs(pair_d - fallback_d) <= 1e-3F);

        std::vector<float> sk_f(N * 16, 1.0F);
        std::vector<uint16_t> sk_u(N * 16, 0);
        for (uint64_t i = 0; i < N; ++i) {
            sk_f[i * 16] = static_cast<float>(i);
            convert_sketch_row_to_u16(sk_f.data() + i * 16, sk_u.data() + i * 16);
        }
        REQUIRE(relative_hash16(sk_f.data(), sk_f.data() + 16, 12, 1U << 15) ==
                scalar.relative_hash16(sk_f.data(), sk_f.data() + 16, 12, 1U << 15));
        REQUIRE(relative_hash16_u16(sk_u.data(), sk_u.data() + 16, 12, 1U << 15) ==
                scalar.relative_hash16_u16(sk_u.data(), sk_u.data() + 16, 12, 1U << 15));

        VnniScratch sc;
        select_leaf_topk_from_dots_fp32(
            pts.data(), N, dots.data(), norms.data(), nullptr, true, MetricKind::L2_SQR, 2, sc);
        REQUIRE(sc.topk_count[0] == 2);

        fused_leaf_topk_sq8_local(pts.data(),
                                  N,
                                  codes.data(),
                                  metas.data(),
                                  nullptr,
                                  true,
                                  DIM,
                                  DIM,
                                  STRIDE,
                                  MetricKind::L2_SQR,
                                  2,
                                  sc);
        REQUIRE(sc.topk_count[0] == 2);

        std::vector<uint64_t> offs(N + 1);
        std::vector<uint32_t> tgts(N * 4);
        std::vector<uint16_t> dks(N * 4);
        std::vector<uint16_t> hs(N * 4);
        REQUIRE(group_and_hash_leaf_edges_fp32(pts.data(),
                                               N,
                                               2,
                                               sc.topk_idx,
                                               sc.topk_dists,
                                               sc.topk_count,
                                               sk_f.data(),
                                               12,
                                               1U << 15,
                                               sc,
                                               offs.data(),
                                               tgts.data(),
                                               dks.data(),
                                               hs.data()) == N * 4);
        REQUIRE(group_and_hash_leaf_edges_u16(pts.data(),
                                              N,
                                              2,
                                              sc.topk_idx,
                                              sc.topk_dists,
                                              sc.topk_count,
                                              sk_u.data(),
                                              12,
                                              1U << 15,
                                              sc,
                                              offs.data(),
                                              tgts.data(),
                                              dks.data(),
                                              hs.data()) == N * 4);

        const uint16_t h_arr[4] = {10, 20, 30, 40};
        const uint32_t id_arr[4] = {100, 200, 300, 400};
        const uint16_t d_arr[4] = {5, 50, 20, 50};
        uint16_t out_far = 0;
        REQUIRE(find_hash_u16(h_arr, 4, 30) == 2);
        REQUIRE(find_id_u32(id_arr, 4, 200) == 1);
        REQUIRE(find_farthest_slot_u16(d_arr, h_arr, id_arr, nullptr, true, 4, out_far) == 3);
        REQUIRE(out_far == 50);

        const uint32_t c_ids[4] = {1, 2, 3, 4};
        const float c_dists[4] = {1.0F, 2.0F, 3.0F, 4.0F};
        uint32_t out_sel[4] = {};
        REQUIRE(quantized_robust_prune_panels(codes.data(),
                                              metas.data(),
                                              DIM,
                                              DIM,
                                              STRIDE,
                                              MetricKind::L2_SQR,
                                              c_ids,
                                              c_dists,
                                              4,
                                              3,
                                              1.2F,
                                              out_sel) >= 1);

        VnniScratch l_sc;
        VnniScratch w_sc;
        pack_leader_panels_sq8_local(
            pts.data(), N, codes.data(), metas.data(), nullptr, true, DIM, DIM, STRIDE, l_sc);
        std::vector<uint32_t> assigns(N * 2, UINT32_MAX);
        assign_stripe_to_leaders_sq8_local(pts.data(),
                                           N,
                                           l_sc,
                                           N,
                                           codes.data(),
                                           metas.data(),
                                           DIM,
                                           DIM,
                                           STRIDE,
                                           MetricKind::L2_SQR,
                                           2,
                                           assigns.data(),
                                           w_sc);
        for (uint32_t a : assigns) {
            REQUIRE(a < N);
        }
    }
}

}  // namespace vsag::pipnn_simd
