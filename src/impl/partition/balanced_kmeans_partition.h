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

#include "container_types.h"

namespace vsag {

/// Recursively partitions contiguous FP32 rows using 2-means with squared L2 distance.
/// Returns one label in [0, k) per row; every label occurs floor(count / k) or
/// ceil(count / k) times. The allocator must outlive the returned labels.
/// Throws INVALID_ARGUMENT for invalid sizes, null pointers, or data outside the
/// finite FP32 training range.
Vector<int32_t>
balanced_kmeans_partition(const float* data,
                          uint64_t count,
                          uint64_t dim,
                          uint64_t k,
                          uint64_t seed,
                          Allocator* allocator);

}  // namespace vsag
