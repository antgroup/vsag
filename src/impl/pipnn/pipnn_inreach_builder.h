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

#include <cstdint>
#include <functional>
#include <span>

#include "container_types.h"

namespace vsag {

// Build a directed bottom graph using dense batch-local IDs. All graph phases
// share the caller's scheduler. Each parallel_for is a barrier before return.
class PiPNNInReachBuilder {
public:
    using ParallelFor =
        std::function<void(uint64_t, uint64_t, const std::function<void(uint64_t, uint64_t)>&)>;
    using Distance = std::function<float(uint32_t, uint32_t)>;
    using Seeds = std::function<std::span<const uint32_t>(uint32_t)>;

    PiPNNInReachBuilder(uint32_t count,
                        uint32_t degree,
                        uint32_t entry,
                        Allocator* allocator,
                        ParallelFor parallel_for,
                        Distance distance);

    // Each seed row contains distinct non-self IDs. Release the reservoir as
    // soon as the seed snapshot is complete. The result contains one flat row
    // of min(degree, count - 1) neighbors per point.
    Vector<uint32_t>
    Build(const Seeds& seeds, const std::function<void()>& release) const;

private:
    uint32_t count_;
    uint32_t degree_;
    uint32_t entry_;
    Allocator* allocator_;
    ParallelFor parallel_for_;
    Distance distance_;
};

}  // namespace vsag
