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

#include "balanced_e_means.h"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <random>

#include "impl/blas/blas_function.h"
#include "impl/cluster/e_means_cluster.h"
#include "impl/cluster/nearest_centroid_assign.h"

namespace vsag::balanced_kmeans {
namespace {

constexpr double INITIAL_COUNT = 1e-10;
// Keeps every EMA count strictly positive even when the step reaches 1, so an
// unassigned cluster never turns into 0 * inf = NaN when centroids are read.
constexpr double MIN_GAMMA = 1e-6;
constexpr uint64_t BLAS_CHUNK = 1ULL << 30;
constexpr double STEP_FLOOR_RATIO = 0.1;
constexpr uint64_t REVIVAL_PERIOD = 5;
constexpr double REVIVAL_THRESHOLD = 0.1;
constexpr float SPLIT_EPS = 1.0F / 1024.0F;

/// Splits donor clusters into dead ones, as Faiss does: the dead cluster takes
/// half of a donor's mass, with the two centroids perturbed in opposite
/// directions.
void
revive_dead_clusters(Vector<double>& counts,
                     Vector<float>& sums,
                     uint32_t k,
                     uint64_t dim,
                     Allocator* allocator,
                     std::mt19937& gen) {
    const double mean = std::accumulate(counts.begin(), counts.end(), 0.0) / k;
    Vector<double> weights(k, 0.0, allocator);
    for (uint32_t j = 0; j < k; ++j) {
        if (counts[j] >= REVIVAL_THRESHOLD * mean) {
            continue;
        }
        for (uint32_t p = 0; p < k; ++p) {
            weights[p] = std::max(counts[p] - 1.0, 0.0);
        }
        if (std::accumulate(weights.begin(), weights.end(), 0.0) <= 0.0) {
            return;
        }
        std::discrete_distribution<uint32_t> pick(weights.begin(), weights.end());
        const uint32_t donor = pick(gen);
        if (donor == j) {
            continue;
        }
        const double half = counts[donor] / 2.0;
        for (uint64_t i = 0; i < dim; ++i) {
            const auto c = static_cast<float>(sums[donor * dim + i] / counts[donor]);
            const float up = (i % 2 == 0) ? 1.0F + SPLIT_EPS : 1.0F - SPLIT_EPS;
            sums[j * dim + i] = static_cast<float>(half) * c * up;
            sums[donor * dim + i] = static_cast<float>(half) * c * (2.0F - up);
        }
        counts[j] = half;
        counts[donor] = half;
    }
}

}  // namespace

Vector<int32_t>
train_e_means(const TrainingRows& rows,
              int32_t epochs,
              uint32_t k,
              uint64_t seed,
              Allocator* allocator,
              float* centroids) {
    const uint64_t count = rows.Count();
    const uint64_t dim = rows.Dim();
    const auto batch_size = EMeansCluster::DefaultBatchSize(count, k, epochs);
    const auto peak_step = EMeansCluster::DefaultPeakStep(count, k, epochs, batch_size);
    const auto batches_per_epoch = (count + batch_size - 1) / batch_size;
    const auto total_updates = epochs * batches_per_epoch;
    const auto values = k * dim;
    const auto blas_dim = static_cast<int32_t>(dim);
    const auto pool = SafeThreadPool::FactoryDefaultThreadPool();
    std::mt19937_64 rng(seed);
    std::mt19937 gen(static_cast<uint32_t>(rng()));

    Vector<uint64_t> order(count, 0, allocator);
    std::iota(order.begin(), order.end(), uint64_t{0});
    Vector<double> counts(k, INITIAL_COUNT, allocator);
    Vector<float> sums(values, 0.0F, allocator);
    {
        // The first k entries of a shuffle are k distinct random points.
        std::shuffle(order.begin(), order.end(), gen);
        for (uint64_t j = 0; j < k; ++j) {
            rows.Read(order[j], sums.data() + j * dim);
            for (uint64_t i = 0; i < dim; ++i) {
                sums[j * dim + i] *= static_cast<float>(INITIAL_COUNT);
            }
        }
    }

    Vector<float> batch(batch_size * dim, 0.0F, allocator);
    Vector<int32_t> batch_labels(batch_size, 0, allocator);
    Vector<float> batch_sums(values, 0.0F, allocator);
    Vector<double> batch_counts(k, 0.0, allocator);
    Vector<int32_t> last_labels(count, -1, allocator);

    auto read_centroids = [&](const Vector<double>& weights, const Vector<float>& totals) {
        for (uint64_t j = 0; j < k; ++j) {
            if (weights[j] == 0.0) {
                continue;
            }
            const auto inv = static_cast<float>(1.0 / weights[j]);
            for (uint64_t i = 0; i < dim; ++i) {
                centroids[j * dim + i] = totals[j * dim + i] * inv;
            }
        }
    };

    auto accumulate_batch =
        [&](const float* points, uint64_t size, const int32_t* labels, bool reset = true) {
            if (reset) {
                std::fill(batch_counts.begin(), batch_counts.end(), 0.0);
                std::fill(batch_sums.begin(), batch_sums.end(), 0.0F);
            }
            for (uint64_t i = 0; i < size; ++i) {
                const auto label = static_cast<uint64_t>(labels[i]);
                batch_counts[label] += 1.0;
                BlasFunction::Saxpy(
                    blas_dim, 1.0F, points + i * dim, 1, batch_sums.data() + label * dim, 1);
            }
        };

    // Estimate occupancy from the EMA mass, using the same remainder rule as rebalance.
    Vector<float> penalties(k, 0.0F, allocator);
    const auto base = count / k;
    const auto extra = count % k;
    double scale = 0.0;
    auto update_bias = [&](double weight) {
        const double mass = std::accumulate(counts.begin(), counts.end(), 0.0);
        for (uint64_t j = 0; j < k; ++j) {
            const double target =
                static_cast<double>(base + (j < extra)) / static_cast<double>(count);
            penalties[j] = static_cast<float>(weight * scale * (counts[j] / mass / target - 1.0));
        }
    };

    // Bound distance scratch independently of the EMA update size.
    const uint64_t block = (64ULL << 20) / (sizeof(float) * k);
    auto assign = [&](uint64_t size, int32_t* labels, const float* bias) {
        double sum = 0;
        for (uint64_t first = 0; first < size; first += block) {
            auto n = std::min(block, size - first);
            sum += static_cast<double>(n) * NearestCentroidAssign(centroids,
                                                                  k,
                                                                  batch.data() + first * dim,
                                                                  n,
                                                                  dim,
                                                                  pool,
                                                                  allocator,
                                                                  labels + first,
                                                                  bias);
        }
        return sum / static_cast<double>(size);
    };
    uint64_t t = 0;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), gen);
        for (uint64_t b = 0; b < batches_per_epoch; ++b, ++t) {
            const uint64_t* ids = order.data() + b * batch_size;
            const uint64_t cur_size = std::min(batch_size, count - b * batch_size);
            for (uint64_t i = 0; i < cur_size; ++i) {
                rows.Read(ids[i], batch.data() + i * dim);
            }

            const double cosine = 0.5 * (1.0 + std::cos(std::numbers::pi * static_cast<double>(t) /
                                                        static_cast<double>(total_updates)));
            const double alpha =
                std::min(peak_step * (STEP_FLOOR_RATIO + (1.0 - STEP_FLOOR_RATIO) * cosine),
                         1.0 - MIN_GAMMA);
            const double gamma = 1.0 - alpha;

            read_centroids(counts, sums);
            const float* bias = nullptr;
            if (epoch > 0) {
                update_bias(0.05 * std::min(epoch, 2));
                bias = penalties.data();
            }
            double error = assign(cur_size, batch_labels.data(), bias);
            accumulate_batch(batch.data(), cur_size, batch_labels.data());
            if (epoch == epochs - 1) {
                for (uint64_t i = 0; i < cur_size; ++i) {
                    last_labels[ids[i]] = batch_labels[i];
                }
            }

            for (uint64_t j = 0; j < k; ++j) {
                // Remove the bias so the next batch uses the original L2 scale.
                error -= penalties[j] * batch_counts[j] / static_cast<double>(cur_size);
                counts[j] = gamma * counts[j] + alpha * batch_counts[j];
            }
            scale = std::max(0.0, error);
            for (uint64_t start = 0; start < values; start += BLAS_CHUNK) {
                const auto length = static_cast<int32_t>(std::min(BLAS_CHUNK, values - start));
                BlasFunction::Sscal(length, static_cast<float>(gamma), sums.data() + start, 1);
                BlasFunction::Saxpy(length,
                                    static_cast<float>(alpha),
                                    batch_sums.data() + start,
                                    1,
                                    sums.data() + start,
                                    1);
            }
            if ((t + 1) % REVIVAL_PERIOD == 0) {
                revive_dead_clusters(counts, sums, k, dim, allocator, gen);
            }
        }
    }

    // Last-epoch-mean finalization: the mean of the points assigned in the last
    // epoch; clusters it did not reach keep their EMA centroid.
    read_centroids(counts, sums);
    update_bias(0.1);
    for (uint64_t first = 0; first < count; first += batch_size) {
        auto n = std::min(count - first, static_cast<uint64_t>(batch_size));
        rows.ReadRows(first, n, batch.data());
        accumulate_batch(batch.data(), n, last_labels.data() + first, first == 0);
    }
    read_centroids(batch_counts, batch_sums);
    for (uint64_t first = 0; first < count; first += batch_size) {
        auto n = std::min(count - first, static_cast<uint64_t>(batch_size));
        rows.ReadRows(first, n, batch.data());
        assign(n, last_labels.data() + first, penalties.data());
    }
    return last_labels;
}

}  // namespace vsag::balanced_kmeans
