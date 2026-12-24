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

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Return the degree for a null destination. Otherwise write at most capacity
// IDs in nondecreasing order and return the degree. Return -1 on failure.
// The callback must not throw and the graph must remain unchanged.
typedef int64_t (*vsag_read_row)(void* ctx, uint32_t id, uint32_t* dst, uint32_t capacity);

// On success, writes n old-to-new IDs and returns 0. Negative values indicate
// invalid arguments (-1), a row read failure (-2), invalid IDs or order (-3),
// an invalid permutation (-4), or an exception in the adapter (-5).
int
vsag_ginger_rgp(
    void* ctx, vsag_read_row read_row, uint32_t n, uint32_t max_degree, uint32_t* old_to_new);

#ifdef __cplusplus
}
#endif
