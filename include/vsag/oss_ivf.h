// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "vsag/oss.h"

namespace vsag {

/** Train one L2 IVF codebook across an ordered set of little-endian FP32 shards. */
struct OSSIVFOptions {
    uint32_t dim{0};
    uint32_t buckets_count{0};
    /** "raw", "fbin" (rows, dim header) or "fvecs" (dim before each row). */
    std::string format{"fbin"};
    /** Global reservoir capacity, at least buckets_count. */
    uint32_t sample_rows{65536};
    uint32_t iterations{25};
    uint32_t seed{42};
    /** Maximum bytes per input range GET. Must fit a record and any file header. */
    uint64_t block_bytes{8ULL * 1024 * 1024};
};

struct OSSIVFCentroids {
    uint64_t total_rows{0};
    uint32_t sampled_rows{0};
    /** Row-major FP32 matrix. Row i is the shared centroid of bucket i. */
    std::vector<float> values;
};

/** Scan each shard once, train VSAG K-means on a uniform row sample and publish
 * one fbin object. Keys are relative to oss.prefix. Supply distinct immutable
 * input keys and a fresh output key. Throws on malformed input or OSS failure.
 * Link vsag::agent. No index entries or per-shard codebooks are created. */
OSSIVFCentroids
TrainIVFCentroidsFromOSS(const OSSConfig& oss,
                         const std::vector<std::string>& shards,
                         const std::string& output_key,
                         const OSSIVFOptions& options);

/** Read and validate a published fbin matrix for Index::Train with
 * ivf_train_type="precomputed". The caller supplies the expected shape. */
std::vector<float>
LoadIVFCentroidsFromOSS(const OSSConfig& oss,
                        const std::string& key,
                        uint32_t dim,
                        uint32_t buckets_count);

}  // namespace vsag
