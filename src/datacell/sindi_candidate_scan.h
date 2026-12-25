// Copyright 2026-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "container_types.h"
#include "impl/inner_search_param.h"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace vsag::sindi_detail {

// A full heap's cutoff can only decrease. Compare a block against its initial
// cutoff, then replay potential hits in ID order with the updated cutoff.
// Equal scores still go through the original push/pop for both tie policies.
inline void
Consider(float dist, InnerIdType id, MaxHeap& heap, float& cutoff) {
    if (!(dist > cutoff)) {
        heap.emplace(dist, id);
        heap.pop();
        cutoff = heap.top().first;
    }
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
__attribute__((target("avx512f"))) inline uint32_t
ScanAvx512(
    float* dists, uint32_t id, uint32_t count, uint32_t offset, MaxHeap& heap, float& cutoff) {
    const auto zero = _mm512_setzero_ps();
    for (; count - id >= 16; id += 16) {
        const auto scores = _mm512_loadu_ps(dists + id);
        const auto bound = _mm512_set1_ps(cutoff);
        uint32_t mask = _mm512_cmp_ps_mask(scores, bound, _CMP_NGT_UQ);
        if (mask != 0) {
            if (_mm512_cmp_ps_mask(scores, bound, _CMP_UNORD_Q) != 0) {
                break;
            }
            do {
                const auto doc = id + static_cast<uint32_t>(__builtin_ctz(mask));
                mask &= mask - 1;
                Consider(dists[doc], offset + doc, heap, cutoff);
            } while (mask != 0);
        }
        _mm512_storeu_ps(dists + id, zero);
    }
    return id;
}
#endif

// Return the first unconsumed ID for the DataCell's scalar implementation.
inline uint32_t
ScanFullHeap(float* dists,
             uint32_t id,
             uint32_t count,
             uint32_t offset,
             MaxHeap& heap,
             float& cutoff,
             const InnerSearchParam& param) {
    if (count - id < 64 || heap.empty() || heap.size() != param.ef || param.scan_cancelled ||
        param.reasoning_ctx != nullptr || param.distance_threshold.has_value()) {
        return id;
    }
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(_MSC_VER)
    if (__builtin_cpu_supports("avx512f")) {
        return ScanAvx512(dists, id, count, offset, heap, cutoff);
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const auto zero = vdupq_n_f32(0.0F);
    for (; count - id >= 16; id += 16) {
        const auto a = vminq_f32(vld1q_f32(dists + id), vld1q_f32(dists + id + 4));
        const auto b = vminq_f32(vld1q_f32(dists + id + 8), vld1q_f32(dists + id + 12));
        if (!(vminvq_f32(vminq_f32(a, b)) > cutoff)) {
            for (uint32_t j = id; j < id + 16; ++j) {
                Consider(dists[j], offset + j, heap, cutoff);
            }
        }
        vst1q_f32(dists + id, zero);
        vst1q_f32(dists + id + 4, zero);
        vst1q_f32(dists + id + 8, zero);
        vst1q_f32(dists + id + 12, zero);
    }
#endif
    return id;
}

}  // namespace vsag::sindi_detail
