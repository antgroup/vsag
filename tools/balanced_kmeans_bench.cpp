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

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef __linux__
#include <sys/resource.h>
#endif

#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/kmeans_cluster.h"
#include "impl/cluster/nearest_centroid_assign.h"
#include "impl/partition/balanced_kmeans_partition.h"

namespace {

// Peak resident set of this process in KiB, or -1 where it cannot be measured.
int64_t
peak_rss_kib() {
#ifdef __linux__
    struct rusage usage = {};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        return usage.ru_maxrss;
    }
#endif
    return -1;
}

void
generate(const std::string& dataset, uint64_t n, uint64_t d, uint32_t seed, float* data) {
    std::mt19937 gen(seed);
    for (uint64_t i = 0; i < n; ++i) {
        for (uint64_t j = 0; j < d; ++j) {
            float x = static_cast<float>(gen() % 10000) / 10000;
            data[i * d + j] = dataset == "skewed" ? (i < n * 9 / 10 ? x * 0.01F : x + 2) : x;
        }
    }
}

}  // namespace

int
main(int argc, char** argv) try {
    using namespace vsag;
    if (argc < 3 || argc > 6) {
        std::cerr << "Usage: balanced_kmeans_bench uniform|skewed|remainder kmeans|balanced_kmeans "
                     "[SEED]\n"
                     "       balanced_kmeans_bench FP32_FILE kmeans|balanced_kmeans K DIM [SEED]\n";
        return 2;
    }
    std::string dataset = argv[1];
    const std::string method = argv[2];
    const bool synthetic = dataset == "uniform" || dataset == "skewed" || dataset == "remainder";
    if (synthetic != (argc < 5) || (method != "kmeans" && method != "balanced_kmeans")) {
        std::cerr << "unknown dataset or trainer, or K and DIM do not match the dataset\n";
        return 2;
    }
    const uint64_t k = synthetic ? 32 : std::stoull(argv[3]);
    const uint64_t d = synthetic ? 16 : std::stoull(argv[4]);
    if (k == 0 || d == 0 || d > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        std::cerr << "K and DIM must be positive\n";
        return 2;
    }
    // Synthetic rows stay the same for every training seed.
    constexpr uint32_t data_seed = 42;
    const int seed_arg = synthetic ? 3 : 5;
    const auto seed =
        argc > seed_arg ? static_cast<uint32_t>(std::stoul(argv[seed_arg])) : uint32_t{42};
    const uint64_t row_bytes = d * sizeof(float);
    uint64_t n = dataset == "remainder" ? 8195 : 8192;
    if (not synthetic) {
        const uint64_t bytes = std::filesystem::file_size(dataset);
        if (bytes == 0 || bytes % row_bytes != 0) {
            throw std::runtime_error("file size is not a multiple of DIM FP32 values");
        }
        n = bytes / row_bytes;
        if (k > n) {
            throw std::runtime_error("K exceeds the number of rows");
        }
    }
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto* alloc = allocator.get();
    Vector<float> data(n * d, alloc);
    if (synthetic) {
        generate(dataset, n, d, data_seed, data.data());
    } else {
        std::ifstream input(dataset, std::ios::binary);
        if (!input.read(reinterpret_cast<char*>(data.data()),
                        static_cast<std::streamsize>(n * row_bytes))) {
            throw std::runtime_error("failed to read the input file");
        }
        dataset = std::filesystem::path(dataset).stem().string();
    }
    TrainingRows rows(data.data(),
                      n,
                      static_cast<int32_t>(d),
                      DataTypes::DATA_TYPE_FLOAT,
                      row_bytes,
                      n * row_bytes);
    const auto rss_before = peak_rss_kib();
    auto start = std::chrono::steady_clock::now();
    auto run = [&]() -> balanced_kmeans::Result {
        if (method == "balanced_kmeans") {
            return balanced_kmeans::train(rows, k, seed, alloc);
        }
        KMeansCluster model(static_cast<int32_t>(d), alloc);
        auto labels = model.Run(
            k, data.data(), n, 25, nullptr, false, 1e-6F, KMeansInitMethod::KMEANS_PLUS_PLUS, seed);
        NearestCentroidAssign(model.k_centroids_,
                              k,
                              data.data(),
                              n,
                              d,
                              SafeThreadPool::FactoryDefaultThreadPool(),
                              alloc,
                              labels.data());
        return {std::move(labels),
                Vector<float>(model.k_centroids_, model.k_centroids_ + k * d, alloc)};
    };
    auto result = run();
    double ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    const auto rss_after = peak_rss_kib();
    const bool measured = rss_before >= 0 && rss_after >= 0;
    const std::string peak = measured ? std::to_string(rss_after) : "NA";
    const std::string growth = measured ? std::to_string(rss_after - rss_before) : "NA";
    std::vector<uint64_t> counts(k);
    double loss = 0;
    for (uint64_t i = 0; i < n; ++i) {
        auto label = result.labels.at(i);
        ++counts.at(label);
        for (uint64_t j = 0; j < d; ++j) {
            double delta = data[i * d + j] - result.centroids[label * d + j];
            loss += delta * delta;
        }
    }
    auto [lo, hi] = std::minmax_element(counts.begin(), counts.end());
    double mean = static_cast<double>(n) / static_cast<double>(k);
    double variance = 0;
    for (auto count : counts) {
        const double delta = static_cast<double>(count) - mean;
        variance += delta * delta / static_cast<double>(k);
    }
    std::cout
        << "dataset,method,n,k,dim,seed,min,max,mean,stddev,mean_squared_l2,train_ms,peak_rss_kib,"
           "peak_rss_growth_kib\n"
        << dataset << ',' << method << ',' << n << ',' << k << ',' << d << ',' << seed << ',' << *lo
        << ',' << *hi << ',' << mean << ',' << std::sqrt(variance) << ','
        << loss / static_cast<double>(n) << ',' << ms << ',' << peak << ',' << growth << '\n';
    return method == "balanced_kmeans" && *hi - *lo > 1 ? 1 : 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
} catch (...) {
    return 1;
}
