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
namespace vsag::d2 {
// Both dimensions are multiples of 64. PCA columns are packed in tiles of 64.
struct Kernels {
    void (*project)(const uint16_t* packed, const float* centered, float* z, int d, int D);
    int (*dot)(const uint8_t* p, const int8_t* qc, int D);
    float (*rerank)(const int8_t* p,
                    const uint16_t* scales,
                    const float* centered,
                    const uint8_t* cp,
                    const float* z,
                    float scale,
                    int d,
                    int D);
};
const Kernels&
ScalarKernels();
const Kernels&
GetKernels();
}  // namespace vsag::d2
