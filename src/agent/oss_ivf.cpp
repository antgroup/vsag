// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "vsag/oss_ivf.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/kmeans_cluster.h"
#include "oss_range.h"

namespace vsag {
namespace {

using agent::OSSRangeReader;

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4 &&
              std::numeric_limits<float>::is_iec559);
constexpr uint64_t HEADER_BYTES = 2 * sizeof(uint32_t);
constexpr uint64_t READ_BYTES = 8ULL * 1024 * 1024;

uint64_t
centroid_value_count(uint32_t dim, uint32_t buckets) {
    const uint64_t count = static_cast<uint64_t>(dim) * buckets;
    // Keep the single fbin object and the trainer's offsets within 32 bits.
    if (count == 0 || count > (UINT32_MAX - HEADER_BYTES) / sizeof(float)) {
        throw std::invalid_argument("Invalid IVF centroid matrix shape");
    }
    return count;
}

uint32_t
read_uint32(const char* data) {
    uint32_t value;
    std::memcpy(&value, data, sizeof(value));
    return value;
}

void
check_header(const char* header, uint64_t rows, uint32_t dim) {
    if (read_uint32(header) != rows || read_uint32(header + sizeof(uint32_t)) != dim) {
        throw std::invalid_argument("fbin row count or dimension mismatch");
    }
}

void
check_finite(const float* data, uint64_t count) {
    if (!std::all_of(data, data + count, [](float value) { return std::isfinite(value); })) {
        throw std::invalid_argument("IVF vectors must contain only finite FP32 values");
    }
}

struct Layout {
    uint64_t header;
    uint64_t stride;
    bool fvecs;
};

Layout
shard_layout(const OSSIVFOptions& options) {
    if (options.format != "fbin" && options.format != "raw" && options.format != "fvecs") {
        throw std::invalid_argument("Expected raw, fbin or fvecs");
    }
    const bool fvecs = options.format == "fvecs";
    const uint64_t header = options.format == "fbin" ? HEADER_BYTES : 0;
    const uint64_t stride = options.dim * sizeof(float) + (fvecs ? sizeof(uint32_t) : 0);
    if (options.block_bytes < std::max(header, stride)) {
        throw std::invalid_argument("block_bytes must fit a vector record and any file header");
    }
    return {header, stride, fvecs};
}

// Algorithm R operates on one logical stream. In particular, small shards do not
// get the same weight as large ones, and ranges never split a vector record.
class TrainingSample {
public:
    explicit TrainingSample(const OSSIVFOptions& options)
        : options_(options), layout_(shard_layout(options)), rng_(options.seed) {
    }

    void
    Scan(OSSRangeReader& reader, const std::string& key) {
        const auto size = reader.Open(key);
        const auto [header, stride, fvecs] = layout_;
        if (size < header || (size - header) % stride != 0) {
            throw std::invalid_argument("Invalid IVF shard size");
        }
        const auto rows = (size - header) / stride;
        if (rows > UINT64_MAX - seen_) {
            throw std::invalid_argument("Too many IVF input rows");
        }
        uint64_t offset = 0;
        while (offset < size) {
            const uint64_t prefix = offset == 0 ? header : 0;
            const auto available = std::min(size - offset, options_.block_bytes) - prefix;
            const auto length = prefix + available - available % stride;
            auto block = reader.Read(offset, length);
            if (prefix != 0) {
                check_header(block.data(), rows, options_.dim);
            }
            for (auto pos = prefix; pos < length; pos += stride) {
                const char* row = block.data() + pos;
                if (fvecs) {
                    if (read_uint32(row) != options_.dim) {
                        throw std::invalid_argument("fvecs row dimension mismatch");
                    }
                    row += sizeof(uint32_t);
                }
                consume(row);
            }
            offset += length;
        }
    }

    [[nodiscard]] OSSIVFCentroids
    Train() const {
        const auto rows = static_cast<uint32_t>(std::min<uint64_t>(seen_, options_.sample_rows));
        if (rows < options_.buckets_count) {
            throw std::invalid_argument("Need at least one training row per IVF bucket");
        }
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        KMeansCluster cluster(static_cast<int32_t>(options_.dim), allocator.get());
        cluster.Run(options_.buckets_count,
                    values_.data(),
                    rows,
                    static_cast<int>(options_.iterations),
                    nullptr,
                    false,
                    1e-6F,
                    KMeansInitMethod::KMEANS_PLUS_PLUS,
                    options_.seed,
                    true);  // Merge block sums in row order, independent of worker scheduling.
        const auto count = centroid_value_count(options_.dim, options_.buckets_count);
        check_finite(cluster.k_centroids_, count);
        return {seen_, rows, {cluster.k_centroids_, cluster.k_centroids_ + count}};
    }

private:
    void
    consume(const char* row) {
        const auto dim = options_.dim;
        auto slot = seen_;
        if (seen_ < options_.sample_rows) {
            values_.resize(values_.size() + dim);
        } else {
            slot = std::uniform_int_distribution<uint64_t>(0, seen_)(rng_);
        }
        ++seen_;
        // Copy selected rows directly to their final slot. Decode unselected
        // rows into aligned scratch space so corrupt data never goes unnoticed.
        if (slot >= options_.sample_rows && scratch_.empty()) {
            scratch_.resize(dim);
        }
        auto* target = slot < options_.sample_rows ? values_.data() + slot * dim : scratch_.data();
        std::memcpy(target, row, dim * sizeof(float));
        check_finite(target, dim);
    }

    const OSSIVFOptions& options_;
    const Layout layout_;
    std::mt19937_64 rng_;
    uint64_t seen_{0};
    std::vector<float> values_;
    std::vector<float> scratch_;
};

void
publish(OSSRangeReader& reader,
        const std::string& key,
        const OSSIVFOptions& options,
        const std::vector<float>& values) {
    const auto bytes = values.size() * sizeof(float);
    std::string data(HEADER_BYTES + bytes, '\0');
    std::memcpy(data.data(), &options.buckets_count, sizeof(uint32_t));
    std::memcpy(data.data() + sizeof(uint32_t), &options.dim, sizeof(uint32_t));
    std::memcpy(data.data() + HEADER_BYTES, values.data(), bytes);
    reader.Put(key, data);
    // Check the published bytes against our local copy before reporting success.
    if (reader.Open(key) != data.size()) {
        throw std::runtime_error("Invalid published IVF centroid size");
    }
    for (uint64_t offset = 0; offset < data.size(); offset += READ_BYTES) {
        const auto length = std::min<uint64_t>(READ_BYTES, data.size() - offset);
        if (data.compare(offset, length, reader.Read(offset, length)) != 0) {
            throw std::runtime_error("IVF centroid verification failed");
        }
    }
}

}  // namespace

OSSIVFCentroids
TrainIVFCentroidsFromOSS(const OSSConfig& oss,
                         const std::vector<std::string>& shards,
                         const std::string& output_key,
                         const OSSIVFOptions& options) {
    centroid_value_count(options.dim, options.buckets_count);
    if (options.sample_rows < options.buckets_count || options.sample_rows > INT32_MAX ||
        options.iterations == 0 || options.iterations > INT32_MAX) {
        throw std::invalid_argument("Invalid IVF sample_rows or iterations");
    }
    if (shards.empty() || output_key.empty()) {
        throw std::invalid_argument("IVF requires input shards and an output key");
    }
    std::unordered_set<std::string_view> keys{output_key};
    for (const auto& key : shards) {
        if (key.empty() || !keys.insert(key).second) {
            throw std::invalid_argument("Expected distinct nonempty IVF input and output keys");
        }
    }
    OSSRangeReader reader(oss);
    OSSIVFCentroids result;
    {
        TrainingSample sample(options);
        for (const auto& key : shards) {
            try {
                sample.Scan(reader, key);
            } catch (const std::invalid_argument& e) {
                throw std::invalid_argument("Invalid OSS shard '" + key + "': " + e.what());
            } catch (const std::runtime_error& e) {
                throw std::runtime_error("Failed to read OSS shard '" + key + "': " + e.what());
            }
        }
        result = sample.Train();
    }  // Release the sample before constructing the fbin payload.
    publish(reader, output_key, options, result.values);
    return result;
}

std::vector<float>
LoadIVFCentroidsFromOSS(const OSSConfig& oss,
                        const std::string& key,
                        uint32_t dim,
                        uint32_t buckets_count) {
    const auto count = centroid_value_count(dim, buckets_count);
    OSSRangeReader reader(oss);
    const auto size = reader.Open(key);
    if (size != HEADER_BYTES + count * sizeof(float)) {
        throw std::invalid_argument("Invalid IVF centroid object size");
    }
    std::vector<float> result(count);
    for (uint64_t offset = 0; offset < size; offset += READ_BYTES) {
        const auto block = reader.Read(offset, std::min(READ_BYTES, size - offset));
        const auto prefix = offset == 0 ? HEADER_BYTES : 0;
        if (prefix != 0) {
            check_header(block.data(), buckets_count, dim);
        }
        std::memcpy(result.data() + (offset + prefix - HEADER_BYTES) / sizeof(float),
                    block.data() + prefix,
                    block.size() - prefix);
    }
    check_finite(result.data(), count);
    return result;
}

}  // namespace vsag
