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

#include "vsag/dataset.h"

namespace fixtures {

// The caller keeps the dense FP32 base dataset and its IDs alive while using the slice.
inline vsag::DatasetPtr
BorrowDenseBaseRows(const vsag::DatasetPtr& base, int64_t first, int64_t count) {
    const auto dim = base->GetDim();
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(dim)
        ->Ids(base->GetIds() + first)
        ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
        ->Owner(false);
}

}  // namespace fixtures
