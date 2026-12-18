// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "local_loss.h"
#include "prefix_fit.h"
#include "projection.h"

namespace vsag::gdaq {

// Fit both nested resolutions on the same axis. The normalized loss weights
// compensate for the expected 4^-bits decay in mean squared error.
inline Axis
FitAxis(const std::vector<float>& values, float scale, uint8_t coarse, uint8_t fine) {
    const float maximum = *std::max_element(values.begin(), values.end());
    // Zero bits reconstruct zero. Use the empirical second moment (4^0 = 1),
    // even for clipped or low-variance axes. Widths are fixed before this fit.
    double zero_loss = 0;
    if (coarse == 0 || fine == 0) {
        for (double value : values) zero_loss += value * value;
        zero_loss /= values.size();
    }
    std::vector<float> warped(values.size());
    Axis best{scale, 0, 3};
    double minimum = std::numeric_limits<double>::infinity();
    for (float shape : {0.0F, 0.4F, 0.8F, 1.4F, 2.4F, 4.0F}) {
        for (uint64_t i = 0; i < values.size(); ++i) {
            warped[i] = shape ? std::asinh(values[i] * shape) : values[i];
        }
        for (float clip : {0.6F, 0.8F, 1.0F, 1.25F, 1.6F, 2.0F}) {
            const float range = std::max(3.0F, maximum * clip);
            const float radius = shape ? std::asinh(shape * range) : range;
            const auto loss = [&](uint8_t bits) -> double {
                if (bits == 0) {
                    return zero_loss;
                }
                const uint32_t levels = 1U << (bits - 1);
                std::vector<float> lut(levels);
                for (uint32_t j = 0; j < levels; ++j) {
                    const float v = (j + 0.5F) * (radius / levels);
                    lut[j] = shape ? std::sinh(v) / shape : v;
                }
                double error = 0;
                for (uint64_t i = 0; i < values.size(); ++i) {
                    const float u = std::min(warped[i] / radius, 0.9999999F);
                    const float diff = values[i] - lut[static_cast<uint32_t>(u * levels)];
                    error += diff * diff;
                }
                return error * (1U << (2 * bits)) / values.size();
            };
            // Both costs are rate-normalized MSE; favor the final joint score 4:1.
            const auto objective = loss(fine) + 0.25 * loss(coarse);
            if (objective < minimum) {
                best = {scale, shape, radius};
                minimum = objective;
            }
        }
    }
    return best;
}

struct Model {
    Projection projection;
    std::vector<Axis> axes;
    std::vector<uint8_t> prefix;
    std::vector<uint8_t> leaf;
    std::vector<float> coefficients;
};

// The reference uses disjoint PCA and neighborhood samples. Small builds can
// reuse the same rows for both. No query vectors or relevance labels are used.
inline Model
Train(const float* training,
      uint32_t rows,
      uint32_t dim,
      const float* local,
      uint32_t count,
      uint64_t corpus_rows = 0,
      const float* corpus = nullptr) {
    if (!local || count < 2 || count > 32768) {
        throw std::invalid_argument("invalid GDAQ local sample");
    }
    Model model;
    std::vector<float> sample;
    model.projection.Fit(training, rows, dim, sample);
    const auto global = GlobalCosts(sample, model.projection.scales);
    const std::vector<uint8_t> zero(dim / 8, 0);
    const std::vector<uint8_t> limit(dim / 8, kMaxBits);
    const auto upper = AllocateBits(global, zero, limit, 7 * dim / 8);
    const auto coarse = AllocateBits(global, zero, upper, 3 * dim / 8);
    std::vector<float> values(std::min(rows, 32768U));
    model.axes.reserve(dim);
    for (uint32_t j = 0; j < dim; ++j) {
        for (uint64_t i = 0; i < values.size(); ++i) {
            values[i] = std::abs(sample[i * dim + j]);
        }
        model.axes.push_back(
            FitAxis(values, model.projection.scales[j], coarse[j / 8], upper[j / 8]));
    }
    sample.resize(static_cast<uint64_t>(count) * dim);
    model.projection.Project(local, count, sample.data(), true);
    const auto costs = LocalCosts(sample.data(), count, model.axes, upper);
    model.prefix = AllocateBits(costs, zero, upper, 10 * dim / 32);
    model.leaf = AllocateBits(costs, model.prefix, upper, 26 * dim / 32);
    // Use bounded scratch space even if the source is a memory-mapped corpus.
    std::vector<std::vector<uint64_t>> histograms(dim);
    for (uint64_t i = 0; i < dim; ++i) {
        histograms[i].assign(1U << model.prefix[i / 8], 1);
    }
    if (!corpus) {
        corpus = training;
    }
    if (!corpus_rows) {
        corpus_rows = rows;
    }
    constexpr uint64_t batch = 512;
    std::vector<float> gathered(batch * dim);
    sample.resize(batch * dim);
    for (uint64_t start = 0; start < corpus_rows; start += batch * 13) {
        const auto n = std::min(batch, (corpus_rows - start + 12) / 13);
        for (uint64_t j = 0; j < n; ++j) {
            std::copy_n(corpus + (start + j * 13) * dim, dim, gathered.data() + j * dim);
        }
        model.projection.Project(gathered.data(), n, sample.data(), true);
        for (uint64_t j = 0; j < n; ++j) {
            for (uint64_t i = 0; i < dim; ++i) {
                const auto bits = model.leaf[i / 8];
                const auto code = model.axes[i].Encode(sample[j * dim + i], bits);
                ++histograms[i][code >> (bits - model.prefix[i / 8])];
            }
        }
    }
    model.coefficients = FitPrefix(model.axes, model.prefix, histograms);
    return model;
}

}  // namespace vsag::gdaq
