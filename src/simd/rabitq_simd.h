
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

#include "simd/kernels/rabitq_packed_supplement.h"

namespace vsag {

// A block contains 32 transposed binary codes (32 bytes per eight dimensions).
// Null on hosts without a specialized kernel. dim must be a multiple of eight.
// The generic and SIMD implementations share a fixed FP32 reduction order.
using RaBitQFloatBinaryBatch32Type =
    void (*)(const float*, const uint8_t*, uint64_t, float, float*);
extern RaBitQFloatBinaryBatch32Type RaBitQFloatBinaryIPBatch32;

namespace generic {
void
RaBitQFloatBinaryIPBatch32(
    const float* query, const uint8_t* block, uint64_t dim, float inv_sqrt_d, float* results);
}  // namespace generic

namespace avx512 {
void
RaBitQFloatBinaryIPBatch32(
    const float* query, const uint8_t* block, uint64_t dim, float inv_sqrt_d, float* results);
}  // namespace avx512

using RaBitQUnpackEightBitPlanesType = uint64_t (*)(const uint8_t* const*, uint64_t, uint8_t*);
// Null when the split scalar decoder should use its portable lookup-table path.
extern RaBitQUnpackEightBitPlanesType RaBitQUnpackEightBitPlanes;

namespace avx512vpopcntdq {

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results);

}  // namespace avx512vpopcntdq

namespace avx512 {
// Expand complete 64-dimension blocks from eight LSB-first planes and sum their bytes.
uint64_t
RaBitQUnpackEightBitPlanes(const uint8_t* const* planes, uint64_t dim, uint8_t* output);

float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim);

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d);

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results);

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results);

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results);

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results);

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results);

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits);

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits);

void
RaBitQFloatThreeBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    float* results);

void
RaBitQFloatMultiBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    uint32_t filter_bits,
                                    float* results);

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits);

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits);

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed_supplement_code,
                                  uint64_t dim,
                                  uint32_t supplement_bits);

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim);
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits);

void
RaBitQPackScalarToSplitCode(const uint8_t* scalar_codes,
                            uint8_t* filter_planes,
                            uint8_t* packed_supplement_code,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits);

void
KacsWalk(float* data, uint64_t len);

void
VecRescale(float* data, uint64_t dim, float val);

void
FHTRotate(float* data, uint64_t dim_);

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim);

void
RotateOp(float* data, int idx, int dim_, int step);
}  // namespace avx512

namespace avx2 {
uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results);

float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim);

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim);
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits);

void
RaBitQPackScalarToSplitCode(const uint8_t* scalar_codes,
                            uint8_t* filter_planes,
                            uint8_t* packed_supplement_code,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits);

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d);

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results);

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results);

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results);

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results);

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results);

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits);

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits);

void
RaBitQFloatThreeBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    float* results);

void
RaBitQFloatMultiBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    uint32_t filter_bits,
                                    float* results);

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits);

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits);

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed_supplement_code,
                                  uint64_t dim,
                                  uint32_t supplement_bits);

float
RaBitQFloatExCode7IP(const float* vector, const uint8_t* compact_code, uint64_t dim);

bool
RaBitQExCode7ToBytes(const uint8_t* one_bit_code,
                     const uint8_t* supplement_code,
                     uint64_t dim,
                     uint8_t* out,
                     uint64_t* code_sum,
                     uint64_t* code_sq_sum);

bool
RaBitQExCode7ToVector(const uint8_t* one_bit_code,
                      const uint8_t* supplement_code,
                      const float* centroid,
                      float residual_scale,
                      float full_center,
                      uint64_t dim,
                      float* out);

void
FHTRotate(float* data, uint64_t dim_);

void
RotateOp(float* data, int idx, int dim_, int step);

void
VecRescale(float* data, uint64_t dim, float val);

void
KacsWalk(float* data, uint64_t len);

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim);
}  // namespace avx2

namespace avx {
uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results);

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d);

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results);

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results);

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits);

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits);

void
VecRescale(float* data, uint64_t dim, float val);

void
FHTRotate(float* data, uint64_t dim_);

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim);

void
RotateOp(float* data, int idx, int dim_, int step);

void
KacsWalk(float* data, uint64_t len);
}  // namespace avx

namespace sse {
uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results);

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed_supplement_code,
                                  uint64_t dim,
                                  uint32_t supplement_bits);

float
RaBitQFloatExCode7IP(const float* vector, const uint8_t* compact_code, uint64_t dim);

bool
RaBitQExCode7ToBytes(const uint8_t* one_bit_code,
                     const uint8_t* supplement_code,
                     uint64_t dim,
                     uint8_t* out,
                     uint64_t* code_sum,
                     uint64_t* code_sq_sum);

bool
RaBitQExCode7ToVector(const uint8_t* one_bit_code,
                      const uint8_t* supplement_code,
                      const float* centroid,
                      float residual_scale,
                      float full_center,
                      uint64_t dim,
                      float* out);

void
RaBitQPackScalarToSplitCode(const uint8_t* scalar_codes,
                            uint8_t* filter_planes,
                            uint8_t* packed_supplement_code,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits);

void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits);

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d);

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results);

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results);

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits);

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits);

void
FHTRotate(float* data, uint64_t dim_);

void
RotateOp(float* data, int idx, int dim_, int step);

void
VecRescale(float* data, uint64_t dim, float val);

void
KacsWalk(float* data, uint64_t len);

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim);

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results);

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results);

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results);

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits);

void
RaBitQFloatThreeBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    float* results);

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits);

void
RaBitQFloatMultiBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    uint32_t filter_bits,
                                    float* results);
float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim);

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim);

}  // namespace sse

namespace generic {
float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d);

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results);

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results);

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results);

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results);

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results);

void
RaBitQFloatBuildByteIPLookupTable(const float* vector, uint64_t dim, float* lookup);

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits);

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits);

void
RaBitQFloatThreeBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    float* results);

void
RaBitQFloatMultiBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    uint32_t filter_bits,
                                    float* results);

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits);

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits);

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed_supplement_code,
                                  uint64_t dim,
                                  uint32_t supplement_bits);

float
RaBitQFloatExCode7IP(const float* vector, const uint8_t* compact_code, uint64_t dim);

bool
RaBitQExCode7ToBytes(const uint8_t* one_bit_code,
                     const uint8_t* supplement_code,
                     uint64_t dim,
                     uint8_t* out,
                     uint64_t* code_sum,
                     uint64_t* code_sq_sum);

bool
RaBitQExCode7ToVector(const uint8_t* one_bit_code,
                      const uint8_t* supplement_code,
                      const float* centroid,
                      float residual_scale,
                      float full_center,
                      uint64_t dim,
                      float* out);

float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim);

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results);

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim);
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits);

void
RaBitQPackScalarToSplitCode(const uint8_t* scalar_codes,
                            uint8_t* filter_planes,
                            uint8_t* packed_supplement_code,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits);

void
RaBitQPackSupplementPlanes(const uint8_t* supplement_planes,
                           uint8_t* packed_supplement_code,
                           uint64_t dim,
                           uint32_t supplement_bits);

void
RaBitQUnpackSupplementPlanes(const uint8_t* packed_supplement_code,
                             uint8_t* supplement_planes,
                             uint64_t dim,
                             uint32_t supplement_bits);

void
KacsWalk(float* data, uint64_t len);

void
VecRescale(float* data, uint64_t dim, float val);

void
FHTRotate(float* data, uint64_t dim_);

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim);

void
RotateOp(float* data, int idx, int dim_, int step);
}  // namespace generic

namespace neon {
uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results);

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed_supplement_code,
                                  uint64_t dim,
                                  uint32_t supplement_bits);

float
RaBitQFloatExCode7IP(const float* vector, const uint8_t* compact_code, uint64_t dim);

bool
RaBitQExCode7ToBytes(const uint8_t* one_bit_code,
                     const uint8_t* supplement_code,
                     uint64_t dim,
                     uint8_t* out,
                     uint64_t* code_sum,
                     uint64_t* code_sq_sum);

bool
RaBitQExCode7ToVector(const uint8_t* one_bit_code,
                      const uint8_t* supplement_code,
                      const float* centroid,
                      float residual_scale,
                      float full_center,
                      uint64_t dim,
                      float* out);

void
RaBitQPackScalarToSplitCode(const uint8_t* scalar_codes,
                            uint8_t* filter_planes,
                            uint8_t* packed_supplement_code,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits);

float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim);

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d);

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results);

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results);

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits);

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits);

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim);
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits);

void
KacsWalk(float* data, uint64_t len);

void
VecRescale(float* data, uint64_t dim, float val);

void
FHTRotate(float* data, uint64_t dim_);

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim);

void
RotateOp(float* data, int idx, int dim_, int step);

float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results);

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results);

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results);

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits);

void
RaBitQFloatThreeBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    float* results);

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits);

void
RaBitQFloatMultiBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    uint32_t filter_bits,
                                    float* results);
}  // namespace neon

namespace sve {
float
RaBitQFloatSQIP(const float* vector, const uint8_t* codes, uint64_t dim);

float
RaBitQFloatBinaryIP(const float* vector, const uint8_t* bits, uint64_t dim, float inv_sqrt_d);

void
RaBitQFloatBinaryIPBatch4(const float* vector,
                          const uint8_t* bits1,
                          const uint8_t* bits2,
                          const uint8_t* bits3,
                          const uint8_t* bits4,
                          uint64_t dim,
                          float inv_sqrt_d,
                          float* results);

void
RaBitQFloatThreeBitIPBatch4(const float* vector,
                            const uint8_t* bits1,
                            const uint8_t* bits2,
                            const uint8_t* bits3,
                            const uint8_t* bits4,
                            uint64_t dim,
                            uint32_t reorder_bits,
                            float* results);

float
RaBitQFloatSplitCodeIP(const float* vector,
                       const uint8_t* one_bit_code,
                       const uint8_t* supplement_code,
                       uint64_t dim,
                       uint32_t supplement_bits);

float
RaBitQFloatSupplementCodeIP(const float* vector,
                            const uint8_t* supplement_code,
                            uint64_t dim,
                            uint32_t supplement_bits);

uint32_t
RaBitQSQ4UBinaryIP(const uint8_t* codes, const uint8_t* bits, uint64_t dim);

uint64_t
RaBitQCodeCodeIP(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim);
void
RaBitQPackScalarToSplitPlanes(const uint8_t* scalar_codes,
                              uint8_t* filter_planes,
                              uint8_t* supplement_planes,
                              uint64_t dim,
                              uint32_t total_bits,
                              uint32_t filter_bits);

void
KacsWalk(float* data, uint64_t len);

void
VecRescale(float* data, uint64_t dim, float val);

void
FHTRotate(float* data, uint64_t dim_);

void
FlipSign(const uint8_t* flip, float* data, uint64_t dim);

void
RotateOp(float* data, int idx, int dim_, int step);
float
RaBitQFloatTwoBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatTwoBitCenteredIPBatch4(const float* vector,
                                  const uint8_t* bits1,
                                  const uint8_t* bits2,
                                  const uint8_t* bits3,
                                  const uint8_t* bits4,
                                  uint64_t dim,
                                  float* results);

float
RaBitQFloatThreeBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatThreeBitCenteredIPBatch4(const float* vector,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    float* results);

float
RaBitQFloatFourBitCenteredIP(const float* vector, const uint8_t* bits, uint64_t dim);

void
RaBitQFloatFourBitCenteredIPBatch4(const float* vector,
                                   const uint8_t* bits1,
                                   const uint8_t* bits2,
                                   const uint8_t* bits3,
                                   const uint8_t* bits4,
                                   uint64_t dim,
                                   float* results);

float
RaBitQFloatMultiBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits,
                              uint32_t filter_bits);

void
RaBitQFloatMultiBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    uint32_t filter_bits,
                                    float* results);

float
RaBitQFloatThreeBitIPByLookup(const float* lookup,
                              const uint8_t* bits,
                              uint64_t dim,
                              uint32_t reorder_bits);

void
RaBitQFloatThreeBitIPBatch4ByLookup(const float* lookup,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint32_t reorder_bits,
                                    float* results);

float
RaBitQFloatPackedSupplementCodeIP(const float* vector,
                                  const uint8_t* packed,
                                  uint64_t dim,
                                  uint32_t bits);
float
RaBitQFloatExCode7IP(const float* vector, const uint8_t* packed, uint64_t dim);

bool
RaBitQExCode7ToBytes(const uint8_t* filter,
                     const uint8_t* packed,
                     uint64_t dim,
                     uint8_t* out,
                     uint64_t* code_sum,
                     uint64_t* code_sq_sum);
bool
RaBitQExCode7ToVector(const uint8_t* filter,
                      const uint8_t* packed,
                      const float* centroid,
                      float residual_scale,
                      float full_center,
                      uint64_t dim,
                      float* out);

uint64_t
RaBitQSQ4UBinaryIPWithBaseSum(const uint8_t* codes, const uint8_t* bits, uint64_t dim);
void
RaBitQSQ4UBinaryIPWithBaseSumBatch4(const uint8_t* codes,
                                    const uint8_t* bits1,
                                    const uint8_t* bits2,
                                    const uint8_t* bits3,
                                    const uint8_t* bits4,
                                    uint64_t dim,
                                    uint64_t* results);

void
RaBitQPackScalarToSplitCode(const uint8_t* codes,
                            uint8_t* filter,
                            uint8_t* supplement,
                            uint64_t dim,
                            uint32_t total_bits,
                            uint32_t filter_bits);

}  // namespace sve

using RaBitQFloatBinaryType = float (*)(const float* vector,
                                        const uint8_t* bits,
                                        uint64_t dim,
                                        float inv_sqrt_d);

using RaBitQFloatBinaryBatch4Type = void (*)(const float* vector,
                                             const uint8_t* bits1,
                                             const uint8_t* bits2,
                                             const uint8_t* bits3,
                                             const uint8_t* bits4,
                                             uint64_t dim,
                                             float inv_sqrt_d,
                                             float* results);

using RaBitQFloatThreeBitBatch4Type = void (*)(const float* vector,
                                               const uint8_t* bits1,
                                               const uint8_t* bits2,
                                               const uint8_t* bits3,
                                               const uint8_t* bits4,
                                               uint64_t dim,
                                               uint32_t reorder_bits,
                                               float* results);

using RaBitQFloatTwoBitCenteredType = float (*)(const float* vector,
                                                const uint8_t* bits,
                                                uint64_t dim);

using RaBitQFloatTwoBitCenteredBatch4Type = void (*)(const float* vector,
                                                     const uint8_t* bits1,
                                                     const uint8_t* bits2,
                                                     const uint8_t* bits3,
                                                     const uint8_t* bits4,
                                                     uint64_t dim,
                                                     float* results);

using RaBitQFloatThreeBitCenteredType = float (*)(const float* vector,
                                                  const uint8_t* bits,
                                                  uint64_t dim);

using RaBitQFloatThreeBitCenteredBatch4Type = void (*)(const float* vector,
                                                       const uint8_t* bits1,
                                                       const uint8_t* bits2,
                                                       const uint8_t* bits3,
                                                       const uint8_t* bits4,
                                                       uint64_t dim,
                                                       float* results);

using RaBitQFloatFourBitCenteredType = float (*)(const float* vector,
                                                 const uint8_t* bits,
                                                 uint64_t dim);

using RaBitQFloatFourBitCenteredBatch4Type = void (*)(const float* vector,
                                                      const uint8_t* bits1,
                                                      const uint8_t* bits2,
                                                      const uint8_t* bits3,
                                                      const uint8_t* bits4,
                                                      uint64_t dim,
                                                      float* results);

using RaBitQFloatThreeBitByLookupType = float (*)(const float* lookup,
                                                  const uint8_t* bits,
                                                  uint64_t dim,
                                                  uint32_t reorder_bits);

using RaBitQFloatMultiBitByLookupType = float (*)(const float* lookup,
                                                  const uint8_t* bits,
                                                  uint64_t dim,
                                                  uint32_t reorder_bits,
                                                  uint32_t filter_bits);

using RaBitQFloatThreeBitBatch4ByLookupType = void (*)(const float* lookup,
                                                       const uint8_t* bits1,
                                                       const uint8_t* bits2,
                                                       const uint8_t* bits3,
                                                       const uint8_t* bits4,
                                                       uint64_t dim,
                                                       uint32_t reorder_bits,
                                                       float* results);

using RaBitQFloatMultiBitBatch4ByLookupType = void (*)(const float* lookup,
                                                       const uint8_t* bits1,
                                                       const uint8_t* bits2,
                                                       const uint8_t* bits3,
                                                       const uint8_t* bits4,
                                                       uint64_t dim,
                                                       uint32_t reorder_bits,
                                                       uint32_t filter_bits,
                                                       float* results);

using RaBitQFloatSplitCodeType = float (*)(const float* vector,
                                           const uint8_t* one_bit_code,
                                           const uint8_t* supplement_code,
                                           uint64_t dim,
                                           uint32_t supplement_bits);

using RaBitQFloatSupplementCodeType = float (*)(const float* vector,
                                                const uint8_t* supplement_code,
                                                uint64_t dim,
                                                uint32_t supplement_bits);
using RaBitQFloatExCode7Type = float (*)(const float* vector,
                                         const uint8_t* compact_code,
                                         uint64_t dim);

using RaBitQExCode7ToBytesType = bool (*)(const uint8_t* one_bit_code,
                                          const uint8_t* supplement_code,
                                          uint64_t dim,
                                          uint8_t* out,
                                          uint64_t* code_sum,
                                          uint64_t* code_sq_sum);

using RaBitQExCode7ToVectorType = bool (*)(const uint8_t* one_bit_code,
                                           const uint8_t* supplement_code,
                                           const float* centroid,
                                           float residual_scale,
                                           float full_center,
                                           uint64_t dim,
                                           float* out);
using RaBitQFloatPackedSupplementCodeType = float (*)(const float* vector,
                                                      const uint8_t* packed_supplement_code,
                                                      uint64_t dim,
                                                      uint32_t supplement_bits);
using RaBitQSQ4UBinaryType = uint32_t (*)(const uint8_t* codes, const uint8_t* bits, uint64_t dim);
using RaBitQSQ4UBinaryWithBaseSumType = uint64_t (*)(const uint8_t* codes,
                                                     const uint8_t* bits,
                                                     uint64_t dim);

using RaBitQSQ4UBinaryWithBaseSumBatch4Type = void (*)(const uint8_t* codes,
                                                       const uint8_t* bits1,
                                                       const uint8_t* bits2,
                                                       const uint8_t* bits3,
                                                       const uint8_t* bits4,
                                                       uint64_t dim,
                                                       uint64_t* results);

using RaBitQCodeCodeType = uint64_t (*)(const uint8_t* codes1, const uint8_t* codes2, uint64_t dim);
using RaBitQPackScalarToSplitPlanesType = void (*)(const uint8_t* scalar_codes,
                                                   uint8_t* filter_planes,
                                                   uint8_t* supplement_planes,
                                                   uint64_t dim,
                                                   uint32_t total_bits,
                                                   uint32_t filter_bits);

using RaBitQPackScalarToSplitCodeType = void (*)(const uint8_t* scalar_codes,
                                                 uint8_t* filter_planes,
                                                 uint8_t* packed_supplement_code,
                                                 uint64_t dim,
                                                 uint32_t total_bits,
                                                 uint32_t filter_bits);

using RaBitQFloatSQType = float (*)(const float* vector, const uint8_t* codes, uint64_t dim);

using FHTRotateType = void (*)(float* data, uint64_t dim_);

using KacsWalkType = void (*)(float* data, uint64_t len);

using VecRescaleType = void (*)(float* data, uint64_t dim, float val);

using FlipSignType = void (*)(const uint8_t* flip, float* data, uint64_t dim);

using RotateOpType = void (*)(float* data, int idx, int dim_, int step);

/// Precondition of the legacy 1+7 codec kernels: seven supplement bits per dimension are packed
/// into 56-byte blocks, one block per 64 dimensions, so a non-zero multiple of 64 is required.
/// Named once here instead of repeating the masking at every kernel and call site.
inline bool
RaBitQExCode7SupportedDim(uint64_t dim) {
    return dim != 0 and (dim & 63U) == 0U;
}

extern RaBitQFloatBinaryType RaBitQFloatBinaryIP;
extern RaBitQFloatBinaryBatch4Type RaBitQFloatBinaryIPBatch4;
extern RaBitQFloatThreeBitBatch4Type RaBitQFloatThreeBitIPBatch4;
extern RaBitQFloatTwoBitCenteredType RaBitQFloatTwoBitCenteredIP;
extern RaBitQFloatTwoBitCenteredBatch4Type RaBitQFloatTwoBitCenteredIPBatch4;
extern RaBitQFloatThreeBitCenteredType RaBitQFloatThreeBitCenteredIP;
extern RaBitQFloatThreeBitCenteredBatch4Type RaBitQFloatThreeBitCenteredIPBatch4;
extern RaBitQFloatFourBitCenteredType RaBitQFloatFourBitCenteredIP;
extern RaBitQFloatFourBitCenteredBatch4Type RaBitQFloatFourBitCenteredIPBatch4;
extern RaBitQFloatThreeBitByLookupType RaBitQFloatThreeBitIPByLookup;
extern RaBitQFloatThreeBitBatch4ByLookupType RaBitQFloatThreeBitIPBatch4ByLookup;
extern RaBitQFloatMultiBitByLookupType RaBitQFloatMultiBitIPByLookup;
extern RaBitQFloatMultiBitBatch4ByLookupType RaBitQFloatMultiBitIPBatch4ByLookup;
extern RaBitQFloatSplitCodeType RaBitQFloatSplitCodeIP;
extern RaBitQFloatSupplementCodeType RaBitQFloatSupplementCodeIP;
extern RaBitQFloatPackedSupplementCodeType RaBitQFloatPackedSupplementCodeIP;
extern RaBitQFloatExCode7Type RaBitQFloatExCode7IP;
extern RaBitQExCode7ToVectorType RaBitQExCode7ToVector;
extern RaBitQExCode7ToBytesType RaBitQExCode7ToBytes;
extern RaBitQFloatSQType RaBitQFloatSQIP;
extern RaBitQSQ4UBinaryType RaBitQSQ4UBinaryIP;
extern RaBitQSQ4UBinaryWithBaseSumType RaBitQSQ4UBinaryIPWithBaseSum;
extern RaBitQSQ4UBinaryWithBaseSumBatch4Type RaBitQSQ4UBinaryIPWithBaseSumBatch4;
extern RaBitQCodeCodeType RaBitQCodeCodeIP;
extern RaBitQPackScalarToSplitPlanesType RaBitQPackScalarToSplitPlanes;
extern RaBitQPackScalarToSplitCodeType RaBitQPackScalarToSplitCode;
// Exact centered inner products for up to four fused 3+5-bit records.
using RaBitQFloatThreePlusFiveBitBatch4Type = void (*)(
    const float*, const uint8_t* const*, const uint8_t* const*, uint64_t, uint32_t, float, float*);
namespace generic {
void
RaBitQFloatThreePlusFiveBitIPBatch4(const float* query,
                                    const uint8_t* const* filter_codes,
                                    const uint8_t* const* supplement_codes,
                                    uint64_t dim,
                                    uint32_t count,
                                    float query_sum,
                                    float* results);
}
namespace avx512 {
void
RaBitQFloatThreePlusFiveBitIPBatch4(const float* query,
                                    const uint8_t* const* filter_codes,
                                    const uint8_t* const* supplement_codes,
                                    uint64_t dim,
                                    uint32_t count,
                                    float query_sum,
                                    float* results);
}
extern RaBitQFloatThreePlusFiveBitBatch4Type RaBitQFloatThreePlusFiveBitIPBatch4;

extern FHTRotateType FHTRotate;
extern KacsWalkType KacsWalk;
extern VecRescaleType VecRescale;
extern FlipSignType FlipSign;
extern RotateOpType RotateOp;
}  // namespace vsag
