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

#include "basic_types.h"
#include "mci_packed_filter_simd.h"

namespace vsag::avx2 {

uint64_t
filter_packed(const uint32_t* words,
              InnerIdType* selected,
              const InnerIdType* members,
              uint64_t count,
              uint64_t total,
              uint64_t& selected_count) {
    uint64_t offset = 0;
    const auto ones = _mm256_set1_epi32(1);
    const auto low = _mm256_set1_epi32(31);
    for (; offset + 8 <= count; offset += 8) {
        const auto ids = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(members + offset));
        const auto sign = _mm256_set1_epi32(static_cast<int32_t>(0x80000000U));
        const auto upper = _mm256_set1_epi32(static_cast<int32_t>(total));
        const auto in_range =
            _mm256_cmpgt_epi32(_mm256_xor_si256(upper, sign), _mm256_xor_si256(ids, sign));
        const auto gathered = _mm256_mask_i32gather_epi32(_mm256_setzero_si256(),
                                                          reinterpret_cast<const int*>(words),
                                                          _mm256_srli_epi32(ids, 5),
                                                          in_range,
                                                          4);
        const auto shifted = _mm256_srlv_epi32(gathered, _mm256_and_si256(ids, low));
        const auto valid = _mm256_cmpeq_epi32(_mm256_and_si256(shifted, ones), ones);
        auto mask = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(valid)));
        while (mask != 0) {
            selected[selected_count++] = members[offset + __builtin_ctz(mask)];
            mask &= mask - 1;
        }
    }
    return offset;
}

}  // namespace vsag::avx2
