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
#include <mutex>
#include <utility>
#include <vector>

#include "datacell/graph_interface.h"
namespace vsag {
class D2Graph {
public:
    bool compact = false;
    bool narrow = false;
    int count = 0, d = 0, D = 0;
    std::vector<float> mu;
    std::vector<uint8_t> packed;
    std::vector<float> steps;
    std::vector<unsigned char> code;
    static void
    ValidateTrainingData(const float* data, uint64_t count, int dim);
    void
    Train(const float* x, const std::vector<int>& rows, int dim, int nav);
    // Only navigation uses PCA. Return internal IDs for HGraph's existing full-distance codes.
    Vector<InnerIdType>
    Candidates(const float* y,
               int ef,
               int limit,
               int top,
               const GraphInterface& graph,
               Allocator* allocator) const;

private:
    // A single idle buffer belongs to this index, not to each worker thread.
    struct Scratch {
        std::vector<unsigned char> marks;
        int generation = 0;
        std::vector<std::pair<float, int>> pending, candidates;
    };
    mutable std::mutex scratch_mutex_;
    mutable Scratch idle_;
};
}  // namespace vsag
