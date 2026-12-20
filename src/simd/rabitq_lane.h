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

// Only use the packed representation for eligible in-memory records.
bool
CanUseRaBitQLane(uint64_t dim);

// Positive multiples of 64 only. Buffers must be disjoint and each contain
// exactly three planes (3 * dim / 8 bytes); metadata is not part of the code.
void
PackRaBitQLane(const uint8_t* src, uint8_t* dst, uint64_t dim);

void
UnpackRaBitQLane(const uint8_t* src, uint8_t* dst, uint64_t dim);

using RaBitQLaneIPType = float (*)(const float*, const uint8_t*, uint64_t);
using RaBitQLaneIPBatch4Type = void (*)(
    const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, uint64_t, float*);

// Operate on packed inputs only. Callers must check CanUseRaBitQLane first.
extern RaBitQLaneIPType RaBitQLaneIP;
extern RaBitQLaneIPBatch4Type RaBitQLaneIPBatch4;

namespace avx512 {
void
UnpackRaBitQLane(const uint8_t* src, uint8_t* dst, uint64_t dim);
void
PackRaBitQLane(const uint8_t* src, uint8_t* dst, uint64_t dim);

float
RaBitQLaneIP(const float* query, const uint8_t* code, uint64_t dim);
void
RaBitQLaneIPBatch4(const float* query,
                   const uint8_t* a,
                   const uint8_t* b,
                   const uint8_t* c,
                   const uint8_t* d,
                   uint64_t dim,
                   float* results);
}  // namespace avx512
}  // namespace vsag
