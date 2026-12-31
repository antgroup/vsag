// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "joint_codec.h"

namespace vsag::gdaq {
// Fit the decoded center as x*(a+b*x^2+c*x^4), x = 2*symbol-mask.
// Normalize x when solving to avoid powers of large integer symbols.
inline std::vector<float>
FitPrefix(const std::vector<Axis>& axes,
          const std::vector<uint8_t>& prefix,
          const std::vector<std::vector<uint64_t>>& histograms) {
    const auto dim = axes.size();
    std::vector<float> coeff(dim * 3, 0);
    for (uint64_t i = 0; i < dim; ++i) {
        const auto bits = prefix[i / 8];
        if (!bits)
            continue;
        const int mask = (1 << bits) - 1;
        const int m = std::min(3, (mask + 1) / 2);
        const auto& hist = histograms[i];
        double system[3][4] = {};
        for (int j = 0; j <= mask; ++j) {
            const double x = double(2 * j - mask) / mask;
            const double basis[] = {x, x * x * x, x * x * x * x * x};
            const double weight = hist[j];
            for (int l = 0; l < m; ++l) {
                for (int r = 0; r < m; ++r) {
                    system[l][r] += weight * basis[l] * basis[r];
                }
                system[l][m] += basis[l] * (weight * axes[i].Decode(j, bits));
            }
        }
        for (int l = 0; l < m; ++l) {
            const auto pivot = system[l][l];
            if (!(pivot > 1e-14))
                throw std::runtime_error("singular GDAQ prefix fit");
            for (int r = l; r <= m; ++r) system[l][r] /= pivot;
            for (int j = 0; j < m; ++j) {
                if (j == l)
                    continue;
                const auto factor = system[j][l];
                for (int r = l; r <= m; ++r) system[j][r] -= factor * system[l][r];
            }
        }
        for (int r = 0; r < m; ++r) {
            coeff[r * dim + i] = system[r][m] / std::pow(double(mask), 2 * r + 1);
        }
    }
    return coeff;
}
}  // namespace vsag::gdaq
