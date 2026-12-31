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
#include "utils/training_rows.h"

namespace vsag::balanced_kmeans {

// For validated flat partitions. Writes k * dim centroids and returns the
// capacity-biased labels before exact quota repair.
Vector<int32_t>
train_e_means(const TrainingRows& rows,
              int32_t epochs,
              uint32_t k,
              uint64_t seed,
              Allocator* allocator,
              float* centroids);

}  // namespace vsag::balanced_kmeans
