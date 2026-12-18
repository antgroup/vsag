// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <numeric>

#include "impl/blas/blas_function.h"
#include "joint_codec.h"

namespace vsag::gdaq {

// Use database rows as pseudoqueries; exclude the query itself. The omitted
// query norm is constant across candidates. Bound the score tile to 32 MiB.
inline std::vector<uint32_t>
TrainingNeighbors(const std::vector<float>& x, uint32_t dim, uint32_t k) {
    if (dim == 0 || x.size() % dim || x.size() / dim > 32768 || k == 0 || k >= x.size() / dim) {
        throw std::invalid_argument("invalid GDAQ neighborhood sample");
    }
    const uint32_t count = x.size() / dim;
    const auto queries = std::min(4096U, count);
    std::vector<float> norms(count);
    for (uint32_t i = 0; i < count; ++i) {
        const auto* row = x.data() + static_cast<uint64_t>(i) * dim;
        norms[i] = std::inner_product(row, row + dim, row, 0.0F);
        if (!std::isfinite(norms[i])) {
            throw std::invalid_argument("invalid GDAQ projected norm");
        }
    }
    std::vector<uint32_t> result(queries * k);
    std::vector<uint32_t> ids(count);
    std::vector<float> scores(256 * count);
    using Blas = BlasFunction;
    for (uint32_t i = 0; i < queries; i += 256) {
        const auto rows = std::min(256U, queries - i);
        Blas::Sgemm(Blas::RowMajor,
                    Blas::NoTrans,
                    Blas::Trans,
                    rows,
                    count,
                    dim,
                    -2.0F,
                    x.data() + static_cast<uint64_t>(i) * dim,
                    dim,
                    x.data(),
                    dim,
                    0.0F,
                    scores.data(),
                    count);
        for (uint32_t j = 0; j < rows; ++j) {
            float* score = scores.data() + j * count;
            for (uint32_t m = 0; m < count; ++m) {
                score[m] += norms[m];
            }
            std::iota(ids.begin(), ids.end(), 0U);
            ids[i + j] = count - 1;
            std::partial_sort(
                ids.begin(), ids.begin() + k, ids.end() - 1, [score](uint32_t a, uint32_t b) {
                    return score[a] == score[b] ? a < b : score[a] < score[b];
                });
            std::copy_n(ids.begin(), k, result.begin() + (i + j) * k);
        }
    }
    return result;
}

inline std::vector<GroupCost>
LocalCosts(const float* standardized,
           uint32_t count,
           const std::vector<Axis>& axes,
           const std::vector<uint8_t>& upper) {
    if (!standardized || count < 2 || count > 32768 || axes.empty() || axes.size() % 8 ||
        axes.size() / 8 != upper.size() || axes.size() > 65536) {
        throw std::invalid_argument("invalid GDAQ local training inputs");
    }
    const uint32_t dim = axes.size();
    const auto k = std::min(16U, count - 1);
    const auto queries = std::min(4096U, count);
    std::vector<float> x(static_cast<uint64_t>(count) * dim);
    for (uint32_t i = 0; i < count; ++i) {
        for (uint32_t j = 0; j < dim; ++j) {
            x[i * dim + j] = standardized[i * dim + j] * axes[j].scale;
        }
    }
    const auto ids = TrainingNeighbors(x, dim, k);
    std::vector<GroupCost> costs(upper.size());
    for (uint32_t g = 0; g < upper.size(); ++g) {
        if (upper[g] > kMaxBits) {
            throw std::invalid_argument("invalid GDAQ maximum group width");
        }
        costs[g].fill(std::numeric_limits<double>::infinity());
        std::vector<float> reconstructed(8 * count);
        for (uint8_t bits = 0; bits <= upper[g]; ++bits) {
            for (uint32_t j = 0; j < 8; ++j) {
                const auto& axis = axes[8 * g + j];
                std::vector<float> lut(1U << bits);
                for (uint32_t h = 0; h < lut.size(); ++h) {
                    lut[h] = axis.Decode(h, bits);
                }
                for (uint32_t i = 0; i < count; ++i) {
                    const auto code = axis.Encode(standardized[i * dim + 8 * g + j], bits);
                    reconstructed[8 * i + j] = lut[code];
                }
            }
            double loss = 0;
            for (uint32_t i = 0; i < queries; ++i) {
                const auto* query = x.data() + i * dim + 8 * g;
                double sum = 0;
                double squares = 0;
                for (uint32_t n = 0; n < k; ++n) {
                    const auto id = ids[i * k + n];
                    const auto* row = x.data() + id * dim + 8 * g;
                    float error = 0;
                    for (uint32_t j = 0; j < 8; ++j) {
                        const float exact = query[j] - row[j];
                        const float approx = query[j] - reconstructed[8 * id + j];
                        error += approx * approx - exact * exact;
                    }
                    sum += error;
                    squares += static_cast<double>(error) * error;
                }
                loss += std::max(0.0, squares - sum * sum / k);
            }
            costs[g][bits] = loss / (queries * k);
        }
    }
    return costs;
}

}  // namespace vsag::gdaq
