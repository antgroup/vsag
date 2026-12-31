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

#include "basic_types.h"
#include "container_types.h"

namespace vsag::ginger_graph {

// Append a sorted (nondecreasing) row in Google Ginger's default compressed CSR format.
// An empty row consists of one zero byte.
void
EncodeRow(const InnerIdType* sorted, uint32_t degree, Vector<uint8_t>& bytes);

// Parse only the prefixed degree, without reading the gap stream.
bool
ReadDegree(const uint8_t* data, uint64_t size, uint32_t& degree);

// Decode exactly one row without any padding after the last byte. On failure, discard
// the contents of output. The caller is responsible for checking IDs against the graph size.
bool
DecodeRow(
    const uint8_t* data, uint64_t size, InnerIdType* output, uint32_t max_degree, uint32_t& degree);

// Query fast path for rows produced by EncodeRow or already checked by DecodeRow.
// Retains input and output bounds checks, omits redundant gap validation.
bool
DecodeValidatedRow(
    const uint8_t* data, uint64_t size, InnerIdType* output, uint32_t max_degree, uint32_t& degree);

}  // namespace vsag::ginger_graph
