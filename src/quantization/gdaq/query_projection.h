// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <vector>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#define VSAG_GDAQ_PROJECT __attribute__((target("avx512f,fma")))
#endif

namespace vsag::gdaq {

// Query-only cache. Training, encoding and persistence retain the FP32 basis.
class QueryProjection {
public:
    void
    Prepare(const float* rotation, uint64_t dim) {
        striped_.clear();
#ifdef VSAG_GDAQ_PROJECT
        if (dim % 16 == 0 && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("fma")) {
            striped_.resize(dim * dim);
            Pack(rotation, dim);
        }
#endif
    }

    bool
    Project(const float* input, const std::vector<float>& mean, float* output) const {
#ifdef VSAG_GDAQ_PROJECT
        if (!striped_.empty()) {
            // Scratch is local to the calling thread and never escapes Multiply.
            thread_local std::vector<float> centered;
            centered.resize(mean.size());
            for (uint64_t i = 0; i < mean.size(); ++i) {
                centered[i] = input[i] - mean[i];
            }
            Multiply(centered.data(), mean.size(), output);
            return true;
        }
#endif
        return false;
    }

private:
#ifdef VSAG_GDAQ_PROJECT
    VSAG_GDAQ_PROJECT void
    Pack(const float* rotation, uint64_t dim) {
        auto* dest = striped_.data();
        for (uint64_t i = 0; i < dim; i += 8) {
            for (uint64_t j = 0; j < dim; j += 16) {
                for (uint64_t r = 0; r < 8; ++r) {
                    auto row = _mm512_loadu_ps(rotation + (i + r) * dim + j);
                    auto half = _mm512_cvtps_ph(row, _MM_FROUND_TO_NEAREST_INT);
                    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dest), half);
                    dest += 16;
                }
            }
        }
    }

    VSAG_GDAQ_PROJECT void
    Multiply(const float* centered, uint64_t dim, float* output) const {
        const auto* src = striped_.data();
        for (uint64_t i = 0; i < dim; i += 8) {
            __m512 sums[8] = {};
            for (uint64_t j = 0; j < dim; j += 16) {
                auto x = _mm512_loadu_ps(centered + j);
#pragma GCC unroll 8
                for (uint64_t r = 0; r < 8; ++r) {
                    auto half = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                    sums[r] = _mm512_fmadd_ps(x, _mm512_cvtph_ps(half), sums[r]);
                    src += 16;
                }
            }
            for (uint64_t r = 0; r < 8; ++r) {
                output[i + r] = _mm512_reduce_add_ps(sums[r]);
            }
        }
    }
#endif
    std::vector<uint16_t> striped_;
};
}  // namespace vsag::gdaq
#undef VSAG_GDAQ_PROJECT
