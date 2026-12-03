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

namespace vsag {

// Filters an array of member IDs through a packed bitset, writing matching IDs into `selected`
// and updating `selected_count`. Returns the member offset at which the kernel stopped; caller
// must process [offset, count) with scalar fallback.
//
// Each kernel specialisation is compiled with the target ISA and dispatched at runtime.

#define DECLARE_MCI_PACKED_FILTER_KERNELS(ns)                                   \
    namespace ns {                                                              \
    uint64_t                                                                     \
    filter_packed(const uint32_t* words,                                        \
                  InnerIdType* selected,                                        \
                  const InnerIdType* members,                                   \
                  uint64_t count,                                               \
                  uint64_t total,                                               \
                  uint64_t& selected_count);                                    \
    }  // namespace ns

DECLARE_MCI_PACKED_FILTER_KERNELS(generic)
DECLARE_MCI_PACKED_FILTER_KERNELS(avx2)
DECLARE_MCI_PACKED_FILTER_KERNELS(avx512)

#undef DECLARE_MCI_PACKED_FILTER_KERNELS

using MCIPackedFilterFunc = uint64_t (*)(const uint32_t* words,
                                         InnerIdType* selected,
                                         const InnerIdType* members,
                                         uint64_t count,
                                         uint64_t total,
                                         uint64_t& selected_count);

extern MCIPackedFilterFunc FilterPackedKernel;

}  // namespace vsag
