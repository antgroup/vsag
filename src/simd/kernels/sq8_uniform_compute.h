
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

#include <cstdint>

namespace vsag::simd {

// T must satisfy UniformCodeTraits: IntVec, ByteWidth, loadu, zero, set1_epi16,
// and_si, srli_epi16, madd_epi16, add_epi32, reduce_add_epi32.
template <typename T>
inline float
SQ8UniformComputeCodesIPImpl(const uint8_t* codes1,
                             const uint8_t* codes2,
                             uint64_t dim,
                             float (*fallback)(const uint8_t*, const uint8_t*, uint64_t)) {
    if (dim == 0) {
        return 0.0f;
    }

    constexpr uint64_t kElemsPerIter = T::ByteWidth;
    uint64_t d = 0;
    auto sum = T::zero();
    auto mask = T::set1_epi16(0xff);

    for (; d + kElemsPerIter - 1 < dim; d += kElemsPerIter) {
        auto xx = T::loadu(codes1 + d);
        auto yy = T::loadu(codes2 + d);

        auto xx1 = T::and_si(xx, mask);
        auto xx2 = T::srli_epi16(xx, 8);
        auto yy1 = T::and_si(yy, mask);
        auto yy2 = T::srli_epi16(yy, 8);

        sum = T::add_epi32(sum, T::madd_epi16(xx1, yy1));
        sum = T::add_epi32(sum, T::madd_epi16(xx2, yy2));
    }

    int32_t result = T::reduce_add_epi32(sum);

    if (d < dim) {
        result += static_cast<int32_t>(fallback(codes1 + d, codes2 + d, dim - d));
    }

    return static_cast<float>(result);
}

// Default adapter for the x86 integer traits. Keep the query unpack shared
// across the four rows without requiring other ISAs to emulate x86 operations.
template <typename T>
struct SQ8UniformBatchOps {
    using Acc = typename T::IntVec;
    static constexpr uint64_t Width = T::ByteWidth;

    struct Query {
        Acc lo;
        Acc hi;
    };

    static inline Acc
    zero() {
        return T::zero();
    }

    static inline Query
    load_query(const uint8_t* query) {
        const auto q = T::loadu(query);
        return {T::and_si(q, T::set1_epi16(0xff)), T::srli_epi16(q, 8)};
    }

    static inline Acc
    accumulate(Acc sum, Query q, const uint8_t* codes) {
        const auto c = T::loadu(codes);
        sum = T::add_epi32(sum, T::madd_epi16(q.lo, T::and_si(c, T::set1_epi16(0xff))));
        return T::add_epi32(sum, T::madd_epi16(q.hi, T::srli_epi16(c, 8)));
    }

    static inline int32_t
    reduce(Acc sum) {
        return T::reduce_add_epi32(sum);
    }
};

// Four candidate rows share query load, unpacking and lane masks.
template <typename Ops>
inline void
SQ8UniformComputeCodesIPBatchImpl(const uint8_t* query,
                                  const uint8_t* codes,
                                  uint64_t dim,
                                  uint64_t n_codes,
                                  uint64_t code_stride,
                                  float* out,
                                  float (*single)(const uint8_t*, const uint8_t*, uint64_t)) {
    constexpr uint64_t width = Ops::Width;
    uint64_t row = 0;
    if (dim >= width) {
        for (; n_codes - row >= 4; row += 4) {
            const uint8_t* rows[] = {codes + row * code_stride,
                                     codes + (row + 1) * code_stride,
                                     codes + (row + 2) * code_stride,
                                     codes + (row + 3) * code_stride};
            typename Ops::Acc sums[] = {Ops::zero(), Ops::zero(), Ops::zero(), Ops::zero()};
            uint64_t d = 0;
            for (; dim - d >= width; d += width) {
                const auto q = Ops::load_query(query + d);
                for (uint64_t j = 0; j < 4; ++j) {
                    sums[j] = Ops::accumulate(sums[j], q, rows[j] + d);
                }
            }
            for (uint64_t j = 0; j < 4; ++j) {
                auto result = Ops::reduce(sums[j]);
                if (d < dim) {
                    result += static_cast<int32_t>(single(query + d, rows[j] + d, dim - d));
                }
                out[row + j] = static_cast<float>(result);
            }
        }
    }
    for (; row < n_codes; ++row) {
        out[row] = single(query, codes + row * code_stride, dim);
    }
}

}  // namespace vsag::simd
