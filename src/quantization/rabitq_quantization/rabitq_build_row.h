// Copyright 2024-present the vsag project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace vsag {

inline constexpr uint32_t K_FUSED_CLUSTER_COUNT = 16;

// For x = c_i + r, each entry includes half of the centroid pair contribution.
// A pair needs just two lookups in addition to the integer residual dot product.
struct RaBitQFusedBuildMeta {
    std::array<float, K_FUSED_CLUSTER_COUNT> terms{};
    uint32_t cluster{0};
    float scale{0};
    float norm_sq{0};
    std::array<float, 3> filter{};
    std::array<float, 2> supplement{};
};

// Borrowed from the frozen scalar MemoryIO layout between Resize and FinalizeOptimizedBuild.
struct RaBitQBuildRow {
    const uint8_t* code;
    const float* centroid;
    uint32_t sum;
    float norm;
    float code_norm;
    float raw_norm;
    const RaBitQFusedBuildMeta* fused{nullptr};

    float
    FusedDistance(const RaBitQBuildRow& other, int64_t dot, int64_t dim, bool ip) const {
        const auto& a = *fused;
        const auto& b = *other.fused;
        const int64_t centered4 = 4 * dot - 510LL * (sum + other.sum) + 65025LL * dim;
        const double residual_ip = 0.25 * centered4 * a.scale * b.scale;
        const double correction = static_cast<double>(a.terms[b.cluster]) + b.terms[a.cluster];
        if (ip) {
            return static_cast<float>(1.0 - (residual_ip + correction));
        }
        return std::max(0.F,
                        static_cast<float>(static_cast<double>(a.norm_sq) + b.norm_sq -
                                           2.0 * residual_ip + correction));
    }

    // Use int64 for the intermediate even if the raw uint8 dot fits in uint32.
    float
    SquaredDistance(const RaBitQBuildRow& other, int64_t dot, int64_t dim) const {
        const int64_t centered4 = 4 * dot - 510LL * (sum + other.sum) + 65025LL * dim;
        const double denom = static_cast<double>(code_norm) * other.code_norm;
        const float ip =
            denom > 0 ? std::clamp(static_cast<float>(0.25 * centered4 / denom), -1.F, 1.F) : 0.F;
        return norm * norm + other.norm * other.norm - 2.F * norm * other.norm * ip;
    }

    float
    RecoverDistance(const RaBitQBuildRow& other, float squared, bool cosine) const {
        if (std::abs(raw_norm) < 1e-5F || std::abs(other.raw_norm) < 1e-5F) {
            return 1.F;
        }
        const float ip = (raw_norm * raw_norm + other.raw_norm * other.raw_norm - squared) * 0.5F;
        return 1.F - (cosine ? ip / (raw_norm * other.raw_norm) : ip);
    }
};

}  // namespace vsag
