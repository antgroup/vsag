// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#include "fp32_simd.h"
#include "rabitq_simd.h"

namespace vsag {
// Return the number of complete query rows consumed. Other shapes use FP32ComputeIP.
uint32_t
ComputeMaxSimBlocks(const float* queries,
                    uint32_t rows,
                    const float* docs,
                    uint32_t count,
                    uint64_t dim,
                    float& total);

using SplitQueryBlock =
    void (*)(const float* const*, const uint8_t*, const uint8_t*, uint64_t, float*, float*);
SplitQueryBlock
GetSplitQueryBlock();

namespace maxsim_detail {
using BlockKernel = void (*)(const float*, uint32_t, const float*, uint32_t, float&);
// Keep registration selection independent of execution; a selected kernel requires its ISA.
BlockKernel
SelectMaxSim(FP32ComputeType ip);
SplitQueryBlock
SelectSplit(RaBitQFloatThreeBitCenteredType high, RaBitQFloatSupplementCodeType low);
uint32_t
RunBlocks(BlockKernel kernel,
          const float* queries,
          uint32_t rows,
          const float* docs,
          uint32_t count,
          uint64_t dim,
          float& total);
}  // namespace maxsim_detail

namespace avx512 {
void
MaxSim128(const float* queries, uint32_t rows, const float* docs, uint32_t count, float& total);
// Four queries against one standard (not lane-packed) 3+5 record. dim must be a multiple of 16.
void
SplitIPQuery4(const float* const* queries,
              const uint8_t* filter,
              const uint8_t* supplement,
              uint64_t dim,
              float* high,
              float* low);
}  // namespace avx512
}  // namespace vsag
