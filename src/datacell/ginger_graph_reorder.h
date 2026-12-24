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

#include "container_types.h"

namespace vsag {

class FusedCsrGraph;

// Returns old vertex ID -> new vertex ID. Flush first, then exclude writes for
// the duration of the call. No other index data or external permutation is used.
Vector<InnerIdType>
ComputeGingerOrder(const FusedCsrGraph& graph, uint32_t max_degree, Allocator* allocator);

}  // namespace vsag
