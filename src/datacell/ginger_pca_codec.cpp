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

// Adapted from Google Ginger's turboquant/{rotation,codebooks,datapoint,query},
// internal/portable_random.h and projection/pca_turboquant.cc (google/ginger
// a340425, Copyright 2026 Google LLC, Apache-2.0). This implements the math
// with VSAG's Hadamard transform and a local QR, not Ginger's index format.

#include "ginger_pca_codec.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VSAG_GINGER_PCA_AVX2 1
#endif

#include "common.h"
#include "simd/rabitq_simd.h"
#include "utils/float_utils.h"

namespace vsag {
namespace {

constexpr uint32_t SEED = 0;  // TurboQuantConfig.seed
constexpr uint64_t MAX_MIX_DIM = 255;
constexpr float DEBIAS = 1.0047848F;
constexpr float QUERY_CAP = 3.91724F;
constexpr float BOUNDARIES[] = {
    0.2581972F, 0.5271527F, 0.806866F, 1.097338F, 1.430843F, 1.839655F, 2.399083F};
constexpr int8_t CENTROIDS[] = {
    6, 18, 31, 44, 58, 75, 96, 127, -6, -18, -31, -44, -58, -75, -96, -127};

struct Header {
    float squared_norm;
    float scale;
};
static_assert(sizeof(Header) == 8);

Header
read_header(const uint8_t* data) {
    Header h;
    std::memcpy(&h, data, sizeof(h));
    return h;
}

void
write_header(uint8_t* dst, Header h) {
    std::memcpy(dst, &h, sizeof(h));
}

// Draw the same row-major Gaussian matrix as Ginger, using the Marsaglia
// polar method. The two products must round before the rejection test.
void
fill_gaussian(Vector<float>& matrix) {
    std::mt19937 rng(SEED);
    const auto uniform = [&]() { return static_cast<float>(rng()) * 0x1p-31F - 1.0F; };
    for (uint64_t i = 0; i < matrix.size();) {
        const float u = uniform();
        const float v = uniform();
        const volatile float uu = u * u;
        const volatile float vv = v * v;
        const float s = uu + vv;
        if (s == 0 || s > 1) {
            continue;
        }
        const float factor = std::sqrt(-2 * std::log(s) / s);
        matrix[i++] = u * factor;
        if (i < matrix.size()) {
            matrix[i++] = v * factor;
        }
    }
}

// A = QR. Apply Householder reflectors on the left of A and on the right of Q.
// Store sqrt(n) * Q transposed, so the mixing loop reads one contiguous row.
void
make_rotation(Vector<float>& matrix, uint64_t n) {
    Vector<float> a(n * n, matrix.get_allocator());
    fill_gaussian(a);
    matrix.resize(n * n, 0);
    for (uint64_t i = 0; i < n; ++i) {
        matrix[i * n + i] = 1;
    }
    for (uint64_t k = 0; k + 1 < n; ++k) {
        float tail = 0;
        for (uint64_t i = k + 1; i < n; ++i) {
            tail += a[i * n + k] * a[i * n + k];
        }
        if (tail == 0) {
            continue;
        }
        const float x = a[k * n + k];
        const float beta = -std::copysign(std::sqrt(x * x + tail), x);
        const float tau = (beta - x) / beta;
        a[k * n + k] = 1;
        for (uint64_t i = k + 1; i < n; ++i) {
            a[i * n + k] /= x - beta;
        }
        // The eliminated column holds the reflector rather than R.
        for (uint64_t j = k + 1; j < n; ++j) {
            float dot = 0;
            for (uint64_t i = k; i < n; ++i) {
                dot += a[i * n + k] * a[i * n + j];
            }
            for (uint64_t i = k; i < n; ++i) {
                a[i * n + j] -= (tau * dot) * a[i * n + k];
            }
        }
        for (uint64_t i = 0; i < n; ++i) {
            float dot = 0;
            for (uint64_t j = k; j < n; ++j) {
                dot += matrix[i * n + j] * a[j * n + k];
            }
            for (uint64_t j = k; j < n; ++j) {
                matrix[i * n + j] -= (tau * dot) * a[j * n + k];
            }
        }
    }
    for (uint64_t i = 0; i < n; ++i) {
        for (uint64_t j = 0; j < i; ++j) {
            std::swap(matrix[i * n + j], matrix[j * n + i]);
        }
    }
    const float scale = std::sqrt(static_cast<float>(n));
    for (float& value : matrix) {
        value *= scale;
    }
}

// For unusual dimensions with a large odd factor, avoid cubic initialization
// and quadratic storage. Two overlapping orthonormal FHTs preserve the norm.
void
rotate_large_odd_factor(float* values, uint64_t dim) {
    uint64_t block = 1;
    while (block <= dim / 2) {
        block *= 2;
    }
    const float scale = 1 / std::sqrt(static_cast<float>(block));
    for (auto* start : {values, values + dim - block}) {
        FHTRotate(start, block);
        for (uint64_t i = 0; i < block; ++i) {
            start[i] *= scale;
        }
    }
    const float gain = std::sqrt(static_cast<float>(dim));
    for (uint64_t i = 0; i < dim; ++i) {
        values[i] *= gain;
    }
}

template <uint64_t fixed_width = 0>
void
mix(const float* values, const float* weights, uint64_t count, uint64_t width, float* dst) {
    const auto size = fixed_width == 0 ? width : fixed_width;
    for (uint64_t i = 0; i < count; ++i) {
        const auto* row = weights + i * count;
        auto* out = dst + i * size;
        std::fill_n(out, size, 0.0F);
        for (uint64_t j = 0; j < count; ++j) {
            const float weight = row[j];
            const auto* block = values + j * size;
            for (uint64_t k = 0; k < size; ++k) {
                out[k] += weight * block[k];
            }
        }
    }
}

uint8_t
bucket(float value) {
    const float magnitude = std::abs(value);
    uint8_t idx = magnitude >= BOUNDARIES[3] ? 4 : 0;
    idx += magnitude >= BOUNDARIES[idx + 1] ? 2 : 0;
    idx += magnitude >= BOUNDARIES[idx] ? 1 : 0;
    return idx | (value > 0 ? 0 : 8);
}

#ifdef VSAG_GINGER_PCA_AVX512
// The absolute IEEE-754 bit patterns are ordered as unsigned integers.
// NaN and infinity both sort above all finite values.
__attribute__((target("avx512f"))) void
encode_projection_avx512(const float* input, uint64_t dim, uint8_t* dst) {
    auto peak = _mm512_setzero_si512();
    const auto magnitude = _mm512_set1_epi32(0x7fffffff);
    for (uint64_t i = 0; i < dim; i += 16) {
        const auto bits = _mm512_castps_si512(_mm512_loadu_ps(input + i));
        peak = _mm512_max_epu32(peak, _mm512_and_si512(bits, magnitude));
    }
    const auto abs_bits = _mm512_reduce_max_epu32(peak);
    CHECK_ARGUMENT(abs_bits < 0x7f800000U, "nonfinite Ginger PCA coordinate");
    float max_abs;
    std::memcpy(&max_abs, &abs_bits, sizeof(float));
    if (max_abs <= 1e-12F) {
        std::memset(dst, 0, GingerPcaCodec::QuerySize(dim));
        return;
    }
    write_header(dst, {0, max_abs / 127.0F});
    const auto scale = _mm512_set1_ps(127.0F / max_abs);
    const auto lower = _mm512_set1_ps(-127.0F);
    const auto upper = _mm512_set1_ps(127.0F);
    for (uint64_t i = 0; i < dim; i += 16) {
        const auto f = _mm512_mul_ps(_mm512_loadu_ps(input + i), scale);
        const auto bounded = _mm512_min_ps(upper, _mm512_max_ps(lower, f));
        const auto q = _mm512_roundscale_ps(bounded, _MM_FROUND_CUR_DIRECTION | _MM_FROUND_NO_EXC);
        const auto bytes = _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(q));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + sizeof(Header) + i), bytes);
    }
}
#endif

float
max_abs_value(const float* input, uint64_t dim) {
    float max_abs = 0;
    bool valid = true;
    for (uint64_t i = 0; i < dim; ++i) {
        valid &= std::isfinite(input[i]);
        max_abs = std::max(max_abs, std::abs(input[i]));
    }
    CHECK_ARGUMENT(valid, "nonfinite Ginger PCA coordinate");
    return max_abs;
}

void
pack_navigation(const float* values, uint64_t dim, float squared_norm, bool query, uint8_t* dst) {
    const uint64_t pairs = (dim + 1) / 2;
    uint8_t* codes = dst + sizeof(Header);
    uint64_t quantized_norm = 0;
    if (query) {
        const float multiplier = 127.0F / std::min(QUERY_CAP, max_abs_value(values, dim));
        codes[2 * pairs - 1] = 0;
        for (uint64_t i = 0; i < dim; ++i) {
            const auto q = static_cast<int8_t>(
                std::clamp(std::round(values[i] * multiplier), -127.0F, 127.0F));
            codes[i / 2 + (i % 2) * pairs] = static_cast<uint8_t>(q);
            quantized_norm += static_cast<uint64_t>(q * q);
        }
    } else {
        for (uint64_t i = 0; i < dim; i += 2) {
            const uint8_t lo = bucket(values[i]);
            quantized_norm += static_cast<uint64_t>(CENTROIDS[lo] * CENTROIDS[lo]);
            uint8_t hi = 0;
            if (i + 1 < dim) {
                hi = bucket(values[i + 1]);
                quantized_norm += static_cast<uint64_t>(CENTROIDS[hi] * CENTROIDS[hi]);
            }
            codes[i / 2] = lo | (hi << 4);
        }
    }
    float scale = std::sqrt(squared_norm) / std::sqrt(static_cast<float>(quantized_norm));
    write_header(dst, {squared_norm, query ? scale : scale * DEBIAS});
}

#ifdef VSAG_GINGER_PCA_AVX2
#ifdef VSAG_GINGER_PCA_AVX512
// Mask the header of a two-cache-line row, or the overlap of a short
// final block. Neither the query nor the packed codes need read padding.
template <bool two_lines>
__attribute__((target("avx512f,avx512bw"))) inline uint64_t
load_query_block(const uint8_t* query, uint64_t pairs, uint64_t i, __m512i& q0, __m512i& q1) {
    const auto start = two_lines ? i : sizeof(Header) + std::min(i, pairs - 64);
    const auto skip = two_lines ? (i == 0 ? sizeof(Header) : 0) : i + sizeof(Header) - start;
    const __mmask64 active = ~uint64_t{0} << skip;
    const auto* row = query - sizeof(Header) + start;
    q0 = _mm512_maskz_loadu_epi8(active, row);
    q1 = _mm512_maskz_loadu_epi8(active, row + pairs);
    return start;
}

template <uint64_t count>
__attribute__((target("avx512f,avx512bw"))) inline void
reduce_avx512(const __m512i* sums, float* out) {
    if constexpr (count == 4) {
        // Each 128-bit lane holds one partial sum per base. Fold the four
        // lanes together once, keeping the same integer accumulation.
        const auto ab = _mm512_add_epi32(_mm512_unpacklo_epi32(sums[0], sums[1]),
                                         _mm512_unpackhi_epi32(sums[0], sums[1]));
        const auto cd = _mm512_add_epi32(_mm512_unpacklo_epi32(sums[2], sums[3]),
                                         _mm512_unpackhi_epi32(sums[2], sums[3]));
        const auto lanes =
            _mm512_add_epi32(_mm512_unpacklo_epi64(ab, cd), _mm512_unpackhi_epi64(ab, cd));
        const auto halves =
            _mm256_add_epi32(_mm512_castsi512_si256(lanes), _mm512_extracti64x4_epi64(lanes, 1));
        const auto total =
            _mm_add_epi32(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
        _mm_storeu_ps(out, _mm_cvtepi32_ps(total));
    } else {
        out[0] = static_cast<float>(_mm512_reduce_add_epi32(sums[0]));
    }
}

// Fold the query signs into the centroid indices for unsigned magnitudes.
// Each adjacent pair is bounded by 2 * 127 * 127, so maddubs never saturates.
template <uint64_t count, bool two_lines>
__attribute__((target("avx512f,avx512bw"))) void
dot_avx512(const uint8_t* query, const uint8_t* const* bases, uint64_t pairs, float* out) {
    const auto lut =
        _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(CENTROIDS)));
    const auto mask = _mm512_set1_epi8(15);
    const auto ones = _mm512_set1_epi16(1);
    __m512i sums[count]{};
    if constexpr (two_lines) {
        pairs = 128 - sizeof(Header);
    }
    for (uint64_t i = 0; i < pairs; i += 64) {
        __m512i q0, q1;
        const auto start = load_query_block<two_lines>(query, pairs, i, q0, q1);
        const auto flip =
            _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi16(q0, 4), _mm512_set1_epi8(8)),
                            _mm512_and_si512(q1, _mm512_set1_epi8(-128)));
        const auto mag0 = _mm512_abs_epi8(q0);
        const auto mag1 = _mm512_abs_epi8(q1);
        for (uint64_t b = 0; b < count; ++b) {
            const auto code = _mm512_loadu_si512(bases[b] + start);
            const auto bits = _mm512_xor_si512(code, flip);
            const auto lo = _mm512_shuffle_epi8(lut, _mm512_and_si512(bits, mask));
            const auto hi =
                _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(bits, 4), mask));
            const auto even = _mm512_madd_epi16(_mm512_maddubs_epi16(mag0, lo), ones);
            const auto odd = _mm512_madd_epi16(_mm512_maddubs_epi16(mag1, hi), ones);
            sums[b] = _mm512_add_epi32(sums[b], _mm512_add_epi32(even, odd));
        }
    }
    reduce_avx512<count>(sums, out);
}

#ifdef VSAG_GINGER_PCA_AVX512_VNNI
// VPDPBUSD takes unsigned bytes times signed bytes. Bias the centroid table
// by 128, then subtract 128 * sum(query) once per result. All bases share
// the correction, and the masked lanes contribute zero to both terms.
template <uint64_t count, bool two_lines>
__attribute__((target("avx512f,avx512bw,avx512vnni"))) void
dot_avx512_vnni(const uint8_t* query, const uint8_t* const* bases, uint64_t pairs, float* out) {
    const auto lut =
        _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(CENTROIDS)));
    const auto offset = _mm512_set1_epi8(-128);
    const auto biased_lut = _mm512_xor_si512(lut, offset);
    auto correction = _mm512_setzero_si512();
    const auto mask = _mm512_set1_epi8(15);
    __m512i sums[count]{};
    if constexpr (two_lines) {
        pairs = 128 - sizeof(Header);
    }
    for (uint64_t i = 0; i < pairs; i += 64) {
        __m512i q0, q1;
        const auto start = load_query_block<two_lines>(query, pairs, i, q0, q1);
        correction = _mm512_dpbusd_epi32(correction, offset, q0);
        correction = _mm512_dpbusd_epi32(correction, offset, q1);
        for (uint64_t b = 0; b < count; ++b) {
            const auto bits = _mm512_loadu_si512(bases[b] + start);
            const auto lo = _mm512_shuffle_epi8(biased_lut, _mm512_and_si512(bits, mask));
            const auto hi =
                _mm512_shuffle_epi8(biased_lut, _mm512_and_si512(_mm512_srli_epi16(bits, 4), mask));
            sums[b] = _mm512_dpbusd_epi32(sums[b], lo, q0);
            sums[b] = _mm512_dpbusd_epi32(sums[b], hi, q1);
        }
    }
    // Remove the bias before reducing. Each int32 lane holds only a
    // sixteenth of the products, so even the biased sums fit at max_dim.
    for (uint64_t b = 0; b < count; ++b) {
        sums[b] = _mm512_sub_epi32(sums[b], correction);
    }
    reduce_avx512<count>(sums, out);
}
#endif

template <uint64_t count, bool two_lines>
void
dispatch_avx512(const uint8_t* query, const uint8_t* const* bases, uint64_t pairs, float* out) {
#ifdef VSAG_GINGER_PCA_AVX512_VNNI
    if (__builtin_cpu_supports("avx512vnni")) {
        return dot_avx512_vnni<count, two_lines>(query, bases, pairs, out);
    }
#endif
    dot_avx512<count, two_lines>(query, bases, pairs, out);
}
#endif

// No VNNI needed. Move the query sign to the centroid so VPMADDUBSW
// accumulates exact signed products. A pair is bounded by 2 * 127 * 127.
__attribute__((target("avx2"))) inline __m256i
dot_bytes(__m256i query, __m256i centroids) {
    const auto pairs =
        _mm256_maddubs_epi16(_mm256_abs_epi8(query), _mm256_sign_epi8(centroids, query));
    return _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
}

template <uint64_t count>
__attribute__((target("avx2"))) void
dot_avx2(const uint8_t* query, const uint8_t* const* bases, uint64_t pairs, float* out) {
    const auto lut =
        _mm256_broadcastsi128_si256(_mm_loadu_si128(reinterpret_cast<const __m128i*>(CENTROIDS)));
    const auto mask = _mm256_set1_epi8(15);
    __m256i sums[count]{};
    for (uint64_t i = 0; i < pairs; i += 32) {
        // The final partial chunk overlaps an earlier load. Zero the duplicate
        // query lanes once per batch. Neither query nor base needs read padding.
        const auto offset = std::min(i, pairs - 32);
        auto q0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(query + offset));
        auto q1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(query + offset + pairs));
        if (offset != i) {
            constexpr uint8_t lane_ids[] = {1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11,
                                            12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22,
                                            23, 24, 25, 26, 27, 28, 29, 30, 31, 32};
            const auto lanes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lane_ids));
            const auto keep =
                _mm256_cmpgt_epi8(lanes, _mm256_set1_epi8(static_cast<char>(i - offset)));
            q0 = _mm256_and_si256(q0, keep);
            q1 = _mm256_and_si256(q1, keep);
        }
        for (uint64_t b = 0; b < count; ++b) {
            const auto packed = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(bases[b] + sizeof(Header) + offset));
            const auto lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(packed, mask));
            const auto hi =
                _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(packed, 4), mask));
            const auto partial = _mm256_add_epi32(dot_bytes(q0, lo), dot_bytes(q1, hi));
            sums[b] = _mm256_add_epi32(sums[b], partial);
        }
    }
    for (uint64_t b = 0; b < count; ++b) {
        auto sum =
            _mm_add_epi32(_mm256_castsi256_si128(sums[b]), _mm256_extracti128_si256(sums[b], 1));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 8));
        sum = _mm_add_epi32(sum, _mm_srli_si128(sum, 4));
        out[b] = static_cast<float>(_mm_cvtsi128_si32(sum));
    }
}
#endif

template <uint64_t count, bool l2>
void
score(const uint8_t* query, const uint8_t* const* bases, uint64_t dim, float* out) {
    const auto qh = read_header(query);
    const auto* q = query + sizeof(Header);
    const uint64_t pairs = (dim + 1) / 2;
#ifdef VSAG_GINGER_PCA_AVX2
    constexpr auto max_dim = std::numeric_limits<int32_t>::max() / (127 * 127);
    if (pairs >= 32 && dim <= max_dim && __builtin_cpu_supports("avx2")) {
#ifdef VSAG_GINGER_PCA_AVX512
        if (pairs >= 64 && __builtin_cpu_supports("avx512f") &&
            __builtin_cpu_supports("avx512bw")) {
            if (pairs == 128 - sizeof(Header)) {
                dispatch_avx512<count, true>(q, bases, pairs, out);
            } else {
                dispatch_avx512<count, false>(q, bases, pairs, out);
            }
        } else
#endif
        {
            dot_avx2<count>(q, bases, pairs, out);
        }
    } else
#endif
    {
        for (uint64_t b = 0; b < count; ++b) {
            const auto* codes = bases[b] + sizeof(Header);
            int64_t dot = 0;
            for (uint64_t i = 0; i < pairs; ++i) {
                dot += static_cast<int64_t>(static_cast<int8_t>(q[i]) * CENTROIDS[codes[i] & 15]);
                dot += static_cast<int64_t>(static_cast<int8_t>(q[i + pairs]) *
                                            CENTROIDS[codes[i] >> 4]);
            }
            out[b] = static_cast<float>(dot);
        }
    }
    for (uint64_t b = 0; b < count; ++b) {
        const auto base = read_header(bases[b]);
        const float dot = out[b] * base.scale * qh.scale;
        out[b] = l2 ? base.squared_norm - 2 * dot + qh.squared_norm : dot;
    }
}

}  // namespace

uint64_t
GingerPcaCodec::EstimateMemoryUsage(uint64_t dim) {
    if (dim == 0) {
        return 0;
    }
    const auto count = dim / (dim & (0 - dim));
    const auto rotation = count > 1 && count <= MAX_MIX_DIM ? count * count : 0;
    return sizeof(GingerPcaCodec) + (dim + rotation) * sizeof(float);
}

GingerPcaCodec::GingerPcaCodec(Allocator* allocator, uint64_t dim)
    : allocator_(allocator),
      dim_(dim),
      sub_dim_(dim & (0 - dim)),
      signs_(allocator),
      rotation_(allocator) {
    CHECK_ARGUMENT(allocator != nullptr, "missing Ginger PCA allocator");
    const bool valid_dim = dim > 0 && dim <= std::numeric_limits<int32_t>::max();
    CHECK_ARGUMENT(valid_dim, "invalid Ginger PCA dimension");
    std::mt19937 rng(SEED);
    signs_.resize(dim);
    for (float& sign : signs_) {
        sign = (rng() & 1) != 0 ? 1.0F : -1.0F;
    }
    const uint64_t count = dim / sub_dim_;
    if (count > 1 && count <= MAX_MIX_DIM) {
        make_rotation(rotation_, count);
    }
}

void
GingerPcaCodec::EncodeNavigation(const float* projected, uint8_t* dst, bool query) const {
    float squared_norm = 0;
    for (uint64_t i = 0; i < dim_; ++i) {
        squared_norm += projected[i] * projected[i];
    }
    CHECK_ARGUMENT(std::isfinite(squared_norm), "nonfinite Ginger PCA norm");
    if (squared_norm == 0) {
        std::memset(dst, 0, query ? QuerySize(dim_) : CodeSize(dim_));
        return;
    }

    // Stack scratch covers the common 240- and 368-dimensional encodings.
    constexpr uint64_t stack_dim = 512;
    std::array<float, 2 * stack_dim> local;
    Vector<float> scratch(allocator_);
    float* values = local.data();
    if (dim_ > stack_dim) {
        scratch.resize(dim_ * 2);
        values = scratch.data();
    }
    const float inv_norm = 1.0F / std::sqrt(squared_norm);
    for (uint64_t i = 0; i < dim_; ++i) {
        values[i] = projected[i] * signs_[i] * inv_norm;
    }

    const uint64_t count = dim_ / sub_dim_;
    if (count > MAX_MIX_DIM) {
        rotate_large_odd_factor(values, dim_);
    } else {
        if (sub_dim_ > 1) {
            for (uint64_t i = 0; i < dim_; i += sub_dim_) {
                FHTRotate(values + i, sub_dim_);
            }
        }
        if (count > 1) {
            auto* mixed = values + dim_;
            if (sub_dim_ == 16) {
                mix<16>(values, rotation_.data(), count, sub_dim_, mixed);
            } else {
                mix(values, rotation_.data(), count, sub_dim_, mixed);
            }
            values = mixed;
        }
    }
    pack_navigation(values, dim_, squared_norm, query, dst);
}

void
GingerPcaCodec::Encode(const float* projected, uint8_t* dst) const {
    EncodeNavigation(projected, dst, false);
}

void
GingerPcaCodec::EncodeQuery(const float* projected, uint8_t* dst) const {
    EncodeNavigation(projected, dst, true);
}

bool
GingerPcaCodec::EncodePseudoQuery(const uint8_t* base, uint8_t* query, float& regularizer) const {
    const auto header = read_header(base);
    if (!IsFiniteFloatBits(header.squared_norm) || !IsFiniteFloatBits(header.scale) ||
        header.squared_norm <= 0 || header.scale <= 0) {
        return false;
    }
    // Centroids are already rotated signed bytes. Preserve the projected norm
    // and leave the TurboQuant debias factor on the database side only.
    const auto pairs = (dim_ + 1) / 2;
    const auto* packed = base + sizeof(Header);
    auto* values = query + sizeof(Header);
    uint64_t quantized_norm = 0;
    for (uint64_t i = 0; i < pairs; ++i) {
        const int lo = CENTROIDS[packed[i] & 15];
        const int hi = 2 * i + 1 < dim_ ? CENTROIDS[packed[i] >> 4] : 0;
        values[i] = static_cast<uint8_t>(lo);
        values[i + pairs] = static_cast<uint8_t>(hi);
        quantized_norm += lo * lo + hi * hi;
    }
    const float scale =
        std::sqrt(header.squared_norm) / std::sqrt(static_cast<float>(quantized_norm));
    // Treat 1 / DEBIAS as the mean cosine between an original direction
    // and its normalized reconstruction. Use their RMS chord length as a
    // relative uncertainty estimate only for synthetic probes.
    regularizer = header.squared_norm * std::sqrt(2.0F * (1.0F - 1.0F / DEBIAS));
    write_header(query, {header.squared_norm, scale});
    return true;
}

void
GingerPcaCodec::EncodeAxis(const float* axis, uint64_t dim, uint8_t* dst) {
    const float max_abs = max_abs_value(axis, dim);
    if (max_abs <= 1e-12F) {
        std::memset(dst, 0, CodeSize(dim));
        return;
    }
    const float scale = 127.0F / max_abs;
    const auto nearest = [scale](float x) {
        const float value = x * scale;
        const float magnitude = std::abs(value);
        uint8_t index = 0;
        // Ties go to the earlier centroid in table order, including +6 at zero.
        while (index < 7 &&
               2 * magnitude > static_cast<float>(CENTROIDS[index] + CENTROIDS[index + 1])) {
            ++index;
        }
        return index | (value < 0 ? 8 : 0);
    };
    const auto pairs = (dim + 1) / 2;
    write_header(dst, {0, max_abs / 127.0F});
    auto* codes = dst + sizeof(Header);
    for (uint64_t i = 0; i < pairs; ++i) {
        const auto hi = i + pairs < dim ? nearest(axis[i + pairs]) : 0;
        codes[i] = nearest(axis[i]) | (hi << 4);
    }
}

float
GingerPcaCodec::PackAxisLane(const uint8_t* axis, uint64_t dim, uint8_t* lane) {
    // Projection nibbles encode the first and second halves, not adjacent coordinates.
    const auto* codes = axis + sizeof(Header);
    for (uint64_t i = 0; i < dim / 2; ++i) {
        const auto pos = (i / 4) * 256 + i % 4;
        lane[pos] = static_cast<uint8_t>(128 + CENTROIDS[codes[i] & 15]);
        lane[pos + (dim / 2) * 64] = static_cast<uint8_t>(128 + CENTROIDS[codes[i] >> 4]);
    }
    return read_header(axis).scale;
}

void
GingerPcaCodec::EncodeProjectionQuery(const float* input, uint64_t dim, uint8_t* dst) {
#ifdef VSAG_GINGER_PCA_AVX512
    if (dim >= 64 && dim % 16 == 0 && __builtin_cpu_supports("avx512f")) {
        return encode_projection_avx512(input, dim, dst);
    }
#endif
    const float max_abs = max_abs_value(input, dim);
    if (max_abs <= 1e-12F) {
        std::memset(dst, 0, QuerySize(dim));
        return;
    }
    const float scale = 127.0F / max_abs;
    write_header(dst, {0, max_abs / 127.0F});
    auto* codes = dst + sizeof(Header);
    for (uint64_t i = 0; i < dim; ++i) {
        const float q = std::clamp(std::nearbyint(input[i] * scale), -127.0F, 127.0F);
        codes[i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
    if (dim % 2 != 0) {
        codes[dim] = 0;
    }
}

float
GingerPcaCodec::Dot(const uint8_t* query, const uint8_t* base) const {
    float result;
    score<1, false>(query, &base, dim_, &result);
    return result;
}

void
GingerPcaCodec::DotBatch4(const uint8_t* query, const uint8_t* const* bases, float* out) const {
    score<4, false>(query, bases, dim_, out);
}

float
GingerPcaCodec::Distance(const uint8_t* query, const uint8_t* base) const {
    float result;
    score<1, true>(query, &base, dim_, &result);
    return result;
}

void
GingerPcaCodec::DistanceBatch4(const uint8_t* query,
                               const uint8_t* const* bases,
                               float* out) const {
    score<4, true>(query, bases, dim_, out);
}

}  // namespace vsag
