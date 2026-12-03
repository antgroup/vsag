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

#include <cstdint>

#include "mci_packed_filter_simd.h"
#include "basic_types.h"

namespace vsag::generic {

uint64_t
filter_packed(const uint32_t* words,
              InnerIdType* selected,
              const InnerIdType* members,
              uint64_t count,
              uint64_t total,
              uint64_t& selected_count) {
    // generic is a no-op: return 0 so caller falls through to its own scalar loop.
    (void)words;
    (void)selected;
    (void)members;
    (void)count;
    (void)total;
    (void)selected_count;
    return 0;
}

}  // namespace vsag::generic
