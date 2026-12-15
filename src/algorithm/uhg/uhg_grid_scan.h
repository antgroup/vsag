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
#include <cstdint>

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#endif

namespace vsag::uhg_detail {

// A block has at most 64 bytes. Bit j in the result selects lane j, including in a short tail.
using GridCng8Scan = uint64_t (*)(const uint8_t*, uint32_t, uint8_t);

inline uint64_t
ScanGridCng8Scalar(const uint8_t* masks, uint32_t n, uint8_t bit) {
    uint64_t active = 0;
    for (uint32_t j = 0; j < n; ++j) {
        active |= static_cast<uint64_t>((masks[j] & bit) != 0) << j;
    }
    return active;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) inline uint64_t
ScanGridCng8Avx2(const uint8_t* masks, uint32_t n, uint8_t bit) {
    const auto select = _mm256_set1_epi8(static_cast<char>(bit));
    uint64_t active = 0;
    uint32_t j = 0;
    for (; j + 32 <= n; j += 32) {
        const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(masks + j));
        const auto hits = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, select), select);
        const auto lanes = static_cast<uint32_t>(_mm256_movemask_epi8(hits));
        active |= static_cast<uint64_t>(lanes) << j;
    }
    if (j + 16 <= n) {
        const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(masks + j));
        const auto mask = _mm256_castsi256_si128(select);
        const auto hits = _mm_cmpeq_epi8(_mm_and_si128(bytes, mask), mask);
        active |= static_cast<uint64_t>(_mm_movemask_epi8(hits)) << j;
        j += 16;
    }
    if (j < n) {
        active |= ScanGridCng8Scalar(masks + j, n - j, bit) << j;
    }
    return active;
}

__attribute__((target("avx512f,avx512bw"))) inline uint64_t
ScanGridCng8Avx512(const uint8_t* masks, uint32_t n, uint8_t bit) {
    const uint64_t live = n == 64 ? UINT64_MAX : (uint64_t{1} << n) - 1;
    const auto bytes = _mm512_maskz_loadu_epi8(live, masks);
    return _mm512_test_epi8_mask(bytes, _mm512_set1_epi8(static_cast<char>(bit)));
}
#endif

inline GridCng8Scan
SelectGridCng8Scan() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
        return ScanGridCng8Avx512;
    }
    if (__builtin_cpu_supports("avx2")) {
        return ScanGridCng8Avx2;
    }
#endif
    return ScanGridCng8Scalar;
}

template <typename Visitor>
inline void
VisitGridCng8(const uint32_t* nodes,
              const uint8_t* masks,
              uint64_t degree,
              uint8_t bit,
              GridCng8Scan scan,
              Visitor&& visit) {
    for (uint64_t i = 0; i < degree; i += 64) {
        const auto n = static_cast<uint32_t>(std::min<uint64_t>(degree - i, 64));
        uint64_t active = scan(masks + i, n, bit);
        // Preserve the scalar ID order and perform visited checks only for active edges.
        while (active != 0) {
            visit(nodes[i + __builtin_ctzll(active)]);
            active &= active - 1;
        }
    }
}

}  // namespace vsag::uhg_detail
