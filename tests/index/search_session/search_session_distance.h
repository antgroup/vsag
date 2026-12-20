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

namespace search_session_test {
inline float
SquaredL2(const float* base, const float* query, int64_t dim) {
    float distance = 0;
    for (int64_t j = 0; j < dim; ++j) {
        const float delta = base[j] - query[j];
        distance += delta * delta;
    }
    return distance;
}
}  // namespace search_session_test
