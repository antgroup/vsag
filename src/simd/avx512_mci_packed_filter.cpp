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

namespace vsag::avx512 {

uint64_t
filter_packed(const uint32_t* words,
              InnerIdType* selected,
              const InnerIdType* members,
              uint64_t count,
              uint64_t total,
              uint64_t& selected_count) {
    uint64_t offset = 0;
    const auto ones = _mm512_set1_epi32(1);
    const auto low = _mm512_set1_epi32(31);
    const auto upper = _mm512_set1_epi32(static_cast<int32_t>(total));
    for (; offset + 16 <= count; offset += 16) {
        const auto ids = _mm512_loadu_si512(members + offset);
        const auto in_range = _mm512_cmplt_epu32_mask(ids, upper);
        const auto gathered = _mm512_mask_i32gather_epi32(
            _mm512_setzero_si512(), in_range, _mm512_srli_epi32(ids, 5), words, 4);
        const auto shifted = _mm512_srlv_epi32(gathered, _mm512_and_si512(ids, low));
        auto mask = static_cast<uint32_t>(_mm512_test_epi32_mask(shifted, ones) & in_range);
        while (mask != 0) {
            selected[selected_count++] = members[offset + __builtin_ctz(mask)];
            mask &= mask - 1;
        }
    }
    return offset;
}

}  // namespace vsag::avx512
