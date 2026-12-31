// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "bit_allocator.h"
#include "impl/blas/blas_function.h"

namespace vsag::gdaq {

struct Projection {
    std::vector<float> mean;
    std::vector<float> rotation;
    std::vector<float> scales;

    // Rotation rows are the principal axes in descending eigenvalue order.
    void
    Project(const float* input, uint32_t rows, float* output, bool normalize) const {
        using B = BlasFunction;
        const uint64_t dim = mean.size();
        std::vector<float> centered(std::min(rows, 512U) * dim);
        for (uint64_t start = 0; start < rows; start += 512) {
            const auto n = std::min<uint64_t>(512, rows - start);
            for (uint64_t i = 0; i < n; ++i) {
                for (uint64_t j = 0; j < dim; ++j) {
                    centered[i * dim + j] = input[(start + i) * dim + j] - mean[j];
                }
            }
            auto* dest = output + start * dim;
            B::Sgemm(B::RowMajor,
                     B::NoTrans,
                     B::Trans,
                     n,
                     dim,
                     dim,
                     1.0F,
                     centered.data(),
                     dim,
                     rotation.data(),
                     dim,
                     0.0F,
                     dest,
                     dim);
            if (normalize) {
                for (uint64_t i = 0; i < n; ++i) {
                    for (uint64_t j = 0; j < dim; ++j) {
                        dest[i * dim + j] /= scales[j];
                    }
                }
            }
        }
    }

    void
    Fit(const float* input, uint64_t rows, uint64_t dim, std::vector<float>& sample) {
        if (!input || rows < 2 || rows > 131072 || !dim || dim % 8 || dim > 65536) {
            throw std::invalid_argument("invalid GDAQ PCA sample");
        }
        using B = BlasFunction;
        mean.assign(dim, 0);
        rotation.resize(dim * dim);
        scales.assign(dim, 0);
        sample.resize(rows * dim);
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < dim; ++j) {
                mean[j] += input[i * dim + j];
            }
        }
        for (auto& v : mean) {
            if (!std::isfinite(v)) {
                throw std::invalid_argument("nonfinite GDAQ training data");
            }
            v /= rows;
        }
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < dim; ++j) {
                sample[i * dim + j] = input[i * dim + j] - mean[j];
            }
        }
        B::Sgemm(B::RowMajor,
                 B::Trans,
                 B::NoTrans,
                 dim,
                 dim,
                 rows,
                 1.0F,
                 sample.data(),
                 dim,
                 sample.data(),
                 dim,
                 0.0F,
                 rotation.data(),
                 dim);
        // Column-major output from LAPACK is already row-oriented for our GEMM.
        if (B::Ssyev(B::ColMajor, 'V', 'L', dim, rotation.data(), dim, scales.data()) != 0) {
            throw std::runtime_error("GDAQ eigendecomposition failed");
        }
        for (uint64_t i = 0; i < dim / 2; ++i) {
            std::swap_ranges(rotation.begin() + i * dim,
                             rotation.begin() + (i + 1) * dim,
                             rotation.begin() + (dim - 1 - i) * dim);
        }
        Project(input, rows, sample.data(), false);
        std::vector<float> center(dim);
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < dim; ++j) {
                center[j] += sample[i * dim + j];
            }
        }
        for (auto& v : center) {
            v /= rows;
        }
        std::fill(scales.begin(), scales.end(), 0);
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < dim; ++j) {
                const auto delta = sample[i * dim + j] - center[j];
                scales[j] += delta * delta;
            }
        }
        for (auto& v : scales) {
            v = std::max(1e-8F, std::sqrt(v / rows));
            if (!std::isfinite(v)) {
                throw std::invalid_argument("invalid GDAQ training variance");
            }
        }
        for (uint64_t i = 0; i < rows; ++i) {
            for (uint64_t j = 0; j < dim; ++j) {
                sample[i * dim + j] /= scales[j];
            }
        }
    }
};

// Estimate clipping by integrating the tail of each absolute-value histogram.
// Only one histogram is resident, rather than a 65536 x dimension matrix.
inline std::vector<GroupCost>
GlobalCosts(const std::vector<float>& sample, const std::vector<float>& scales) {
    const auto dim = scales.size();
    if (dim == 0 || dim % 8 || sample.empty() || sample.size() % dim) {
        throw std::invalid_argument("invalid GDAQ distortion sample");
    }
    const auto rows = sample.size() / dim;
    float maximum = 0;
    for (float v : sample) {
        if (!std::isfinite(v)) {
            throw std::invalid_argument("nonfinite GDAQ coordinate");
        }
        maximum = std::max(maximum, std::abs(v));
    }
    std::array<uint32_t, 300> cuts{};
    for (uint64_t i = 0; i < cuts.size(); ++i) {
        const auto bound = 0.65 * std::pow((maximum + 1.0) / 0.65, i / 299.0);
        cuts[i] = static_cast<uint32_t>(std::min(65535.0, bound * 256));
    }
    std::vector<GroupCost> costs(dim / 8);
    std::vector<float> column(rows);
    std::vector<uint32_t> hist(65536);
    for (uint64_t j = 0; j < dim; ++j) {
        std::fill(hist.begin(), hist.end(), 0);
        for (uint64_t i = 0; i < rows; ++i) {
            column[i] = sample[i * dim + j];
            ++hist[static_cast<uint32_t>(std::min(65535.0F, std::abs(column[i]) * 256))];
        }
        GroupCost best;
        best.fill(std::numeric_limits<double>::infinity());
        std::array<float, kMaxBits + 1> steps{0, 1.59577F, 0.996F};
        double count = 0, first = 0, second = 0;
        uint32_t cursor = hist.size() - 1;
        for (auto it = cuts.rbegin(); it != cuts.rend(); ++it) {
            while (cursor > *it) {
                const double v = (cursor + 0.5) / 256;
                count += hist[cursor];
                first += hist[cursor] * v;
                second += hist[cursor] * v * v;
                --cursor;
            }
            const double m = (*it + 0.5) / 256;
            const double clip = second - 2 * m * first + m * m * count;
            for (uint32_t b = 3; b <= kMaxBits; ++b) {
                const double step = m / ((1U << (b - 1)) - 0.5);
                const double loss = clip + (rows - count) * step * step / 12;
                if (loss <= best[b]) {
                    best[b] = loss;
                    steps[b] = static_cast<float>(step);
                }
            }
        }
        const double weight = std::pow(static_cast<double>(scales[j]), 4) / rows;
        for (uint32_t b = 0; b <= kMaxBits; ++b) {
            const float levels = (1U << b) * 0.5F;
            float error = 0;
            for (float v : column) {
                const float index =
                    b ? std::clamp(std::floor(v / steps[b]), -levels, levels - 1) : 0;
                const float diff = v - (index + 0.5F) * steps[b];
                error += diff * diff;
            }
            costs[j / 8][b] += error * weight;
        }
    }
    return costs;
}

}  // namespace vsag::gdaq
