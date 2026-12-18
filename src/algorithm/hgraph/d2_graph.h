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
#include <utility>
#include <vector>
namespace vsag {
class D2Graph {
public:
    struct Meta {
        float scale, bias;
    };
    int count = 0, d = 0, D = 0;
    std::vector<int> offset, edges;
    std::vector<float> mu;
    std::vector<unsigned short> packed;
    std::vector<Meta> meta;
    std::vector<unsigned char> code;
    std::vector<signed char> residual;
    std::vector<unsigned short> scales;
    void
    Train(const float* x, const std::vector<int>& rows, int dim, int nav);
    std::vector<std::pair<float, int>>
    Search(const float* y, int ef, int R, int top) const;
};
}  // namespace vsag
