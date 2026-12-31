// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define VSAG_GDAQ_VBMI __attribute__((target("avx512f,avx512bw,avx512vbmi,avx512dq,fma")))
#endif

namespace vsag::gdaq {

// Each 16-lane block consumes at most 24 contiguous bytes. Clamp the final
// load to the record, not the allocation: an IO lease may end on a page edge.
class PackedDistance {
public:
    void
    Prepare(const std::vector<uint8_t>& prefix,
            const std::vector<uint8_t>& leaf,
            uint64_t base_size,
            uint64_t tail_size,
            const std::vector<uint64_t>& offsets) {
#ifdef VSAG_GDAQ_VBMI
        if (prefix.size() % 2 || base_size < 32 || tail_size < 32 ||
            offsets.back() > INT32_MAX - 8192 || !__builtin_cpu_supports("avx512vbmi") ||
            !__builtin_cpu_supports("avx512bw") || !__builtin_cpu_supports("avx512dq") ||
            !__builtin_cpu_supports("fma")) {
            return;
        }
        high_.resize(prefix.size() / 2);
        low_.resize(high_.size());
        uint64_t a = 0, b = 0;
        for (uint64_t i = 0; i < offsets.size(); ++i) {
            const auto bits = prefix[i / 8];
            const auto extra = leaf[i / 8] - bits;
            auto& high = high_[i / 16];
            auto& low = low_[i / 16];
            const auto lane = i % 16;
            if (bits)
                active_blocks_ = i / 16 + 1;
            high.Set(lane, a, bits, base_size, offsets[i]);
            low.Set(lane, b, extra, tail_size, offsets[i] + (1U << bits));
            low.width[lane] = extra;
            a += bits;
            b += extra;
        }
#endif
    }

    bool
    Enabled() const {
        return !high_.empty();
    }

    // Zero-width trailing axes contribute only the squared query norm.
    float
    Bias(const float* q) const {
        float bias = 0;
        for (uint64_t i = active_blocks_ * 16; i < high_.size() * 16; ++i) {
            bias += q[i] * q[i];
        }
        return bias;
    }
#ifdef VSAG_GDAQ_VBMI
    template <int Count>
    VSAG_GDAQ_VBMI void
    Polynomial(const float* q,
               const uint8_t* const* rows,
               const float* coeff,
               float bias,
               float* out) const {
        const auto dim = high_.size() * 16;
        __m512 sums[Count] = {};
        for (uint64_t k = 0; k < active_blocks_; ++k) {
            const auto i = k * 16;
            const auto& plan = high_[k];
            const auto a = _mm512_loadu_ps(coeff + i);
            const auto b = _mm512_loadu_ps(coeff + dim + i);
            const auto c = _mm512_loadu_ps(coeff + 2 * dim + i);
            const auto y = _mm512_loadu_ps(q + i);
#pragma GCC unroll 4
            for (int j = 0; j < Count; ++j) {
                auto code = plan.Decode(rows[j]);
                auto x = _mm512_cvtepi32_ps(
                    _mm512_sub_epi32(_mm512_add_epi32(code, code), _mm512_load_si512(plan.mask)));
                auto z = _mm512_mul_ps(x, x);
                auto h = _mm512_fmadd_ps(_mm512_fmadd_ps(c, z, b), z, a);
                const auto delta = _mm512_fnmadd_ps(h, x, y);
                sums[j] = _mm512_fmadd_ps(delta, delta, sums[j]);
            }
        }
        for (int j = 0; j < Count; ++j) {
            out[j] = bias + _mm512_reduce_add_ps(sums[j]);
        }
    }

    template <bool Fine>
    VSAG_GDAQ_VBMI float
    Score(const float* q, const uint8_t* base, const uint8_t* tail, const float* lut) const {
        auto sum = _mm256_setzero_ps();
        for (uint64_t k = 0; k < high_.size(); ++k) {
            auto code = high_[k].Decode(base);
            if constexpr (Fine) {
                const auto& low = low_[k];
                code = _mm512_sllv_epi32(code, _mm512_load_si512(low.width));
                code = _mm512_add_epi32(code, low.Decode(tail));
                code = _mm512_add_epi32(code, _mm512_load_si512(low.offset));
            } else {
                code = _mm512_add_epi32(code, _mm512_load_si512(high_[k].offset));
            }
            const auto value = _mm512_mask_i32gather_ps(_mm512_setzero_ps(), 0xffff, code, lut, 4);
            auto delta = _mm512_sub_ps(_mm512_loadu_ps(q + 16 * k), value);
            auto lo = _mm512_castps512_ps256(delta);
            auto hi = _mm512_extractf32x8_ps(delta, 1);
            sum = _mm256_fmadd_ps(lo, lo, sum);
            sum = _mm256_fmadd_ps(hi, hi, sum);
        }
        auto v = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
        v = _mm_hadd_ps(v, v);
        return _mm_cvtss_f32(_mm_hadd_ps(v, v));
    }
#endif

private:
    struct alignas(64) Plan {
        uint8_t permute[64];
        uint32_t shift[16], mask[16], offset[16], width[16];
        uint64_t start;

        void
        Set(uint32_t lane, uint64_t bit, uint32_t bits, uint64_t size, uint32_t index) {
            if (!lane)
                start = std::min(bit / 8, size - 32);
            shift[lane] = bit % 8;
            mask[lane] = (1U << bits) - 1;
            offset[lane] = index;
            for (uint32_t j = 0; j < 4; ++j) {
                permute[4 * lane + j] = (bit / 8 - start + j) & 31;
            }
        }
#ifdef VSAG_GDAQ_VBMI
        VSAG_GDAQ_VBMI __m512i
        Decode(const uint8_t* row) const {
            const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + start));
            auto codes =
                _mm512_permutexvar_epi8(_mm512_load_si512(permute), _mm512_castsi256_si512(bytes));
            codes = _mm512_srlv_epi32(codes, _mm512_load_si512(shift));
            return _mm512_and_si512(codes, _mm512_load_si512(mask));
        }
#endif
    };
    uint64_t active_blocks_{0};
    std::vector<Plan> high_, low_;
};
}  // namespace vsag::gdaq
