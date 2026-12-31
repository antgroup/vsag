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
#include <vector>

namespace vsag {

// Balanced bisecting k-means on finite, row-major FP32 vectors. The caller validates
// 1 <= partitions <= count, dim > 0 and iterations > 0. Returns one zero-based label
// per input row. The first count % partitions leaves receive one extra row each.
std::vector<uint32_t>
balanced_kmeans(
    const float* data, uint64_t count, uint64_t dim, uint32_t partitions, uint32_t iterations);

}  // namespace vsag
