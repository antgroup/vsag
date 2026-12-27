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

namespace vsag {

inline constexpr float kScalarQuantizationUpperClamp = 0.999F;

inline float
ClampScalarQuantizationDelta(float delta) {
    if (!(delta >= 0.0F)) {
        return 0.0F;
    }
    if (delta > kScalarQuantizationUpperClamp) {
        return 1.0F;
    }
    return delta;
}

inline uint8_t
RoundScalarQuantizationLevel(float level) {
    // Widen before adding: in float the value just below 0.5 plus 0.5F rounds to 1.
    return static_cast<uint8_t>(static_cast<double>(level) + 0.5);
}

}  // namespace vsag
