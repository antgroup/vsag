// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "impl/searcher/guide_distance_cache.h"
#include "simd/fp32_simd.h"
namespace vsag::uhg_detail {
inline void
score_dense_rows(const float* matrix,
                 size_t stride,
                 const float* query,
                 size_t dim,
                 const std::vector<uint32_t>& ids,
                 float* out) {
    auto row = [&](size_t i) { return matrix + size_t(ids[i]) * stride; };
    auto prefetch = [&](size_t i) {
        auto p = row(i);
        for (size_t j = 0; j < std::min<size_t>(dim, 64); j += 16) __builtin_prefetch(p + j, 0, 3);
    };
    size_t i = 0;
    for (; i < std::min<size_t>(8, ids.size()); ++i) prefetch(i);
    for (i = 0; i + 3 < ids.size(); i += 4) {
        for (size_t j = i + 8; j < std::min(i + 12, ids.size()); ++j) prefetch(j);
        FP32ComputeIPBatch4(query,
                            dim,
                            row(i),
                            row(i + 1),
                            row(i + 2),
                            row(i + 3),
                            out[i],
                            out[i + 1],
                            out[i + 2],
                            out[i + 3]);
        for (size_t j = i; j < i + 4; ++j) out[j] = 1.0f - out[j];
    }
    for (; i < ids.size(); ++i) out[i] = 1.0f - FP32ComputeIP(row(i), query, dim);
}

struct DenseMisses {
    struct Row {
        const float* data;
        size_t position;
    };
    std::vector<Row> rows;
};

inline void
score_with_guide_cache(const GuideDistanceCache& cache,
                       DenseMisses& scratch,
                       const float* matrix,
                       size_t stride,
                       const float* query,
                       size_t dim,
                       const std::vector<uint32_t>& ids,
                       float* out) {
    const size_t prefix = ids.size() / 4 * 4;
    auto& missing = scratch.rows;
    missing.clear();
    for (size_t i = 0; i < prefix; ++i) {
        if (!cache.Lookup(ids[i], true, out[i])) {
            const float* row = matrix + size_t(ids[i]) * stride;
            for (size_t line = 0; line < std::min<size_t>(dim, 64); line += 16)
                __builtin_prefetch(row + line, 0, 3);
            missing.push_back({row, i});
        }
    }
    for (size_t i = 0; i < missing.size(); i += 4) {
        const size_t count = std::min<size_t>(4, missing.size() - i);
        const auto* lanes = missing.data() + i;
        // The batch kernel adds to its outputs. Initialize every lane, including padding.
        float distance[4]{};
        FP32ComputeIPBatch4(query,
                            dim,
                            lanes[0].data,
                            lanes[std::min<size_t>(1, count - 1)].data,
                            lanes[std::min<size_t>(2, count - 1)].data,
                            lanes[count - 1].data,
                            distance[0],
                            distance[1],
                            distance[2],
                            distance[3]);
        for (size_t k = 0; k < count; ++k) out[lanes[k].position] = 1.0f - distance[k];
    }
    for (size_t i = prefix; i < ids.size(); ++i) {
        if (!cache.Lookup(ids[i], false, out[i]))
            out[i] = 1.0f - FP32ComputeIP(matrix + size_t(ids[i]) * stride, query, dim);
    }
}

}  // namespace vsag::uhg_detail
