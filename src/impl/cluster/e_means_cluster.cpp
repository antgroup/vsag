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

#include "e_means_cluster.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <future>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <vector>

#include "impl/blas/blas_function.h"
#include "nearest_centroid_assign.h"
#include "simd/pipnn_half_simd.h"
#include "vsag_exception.h"

namespace vsag {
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

// Table 2 of the paper (fitted on DEEP); batch law for n <= 2M.
constexpr double BATCH_C = 0.035;
constexpr double BATCH_K = 0.13;
constexpr double BATCH_N = 0.88;
constexpr double BATCH_T = 0.81;
constexpr uint64_t LARGE_N = 2'000'000ULL;
constexpr uint64_t LARGE_N_BATCH_DIVISOR = 8;
constexpr double STEP_C = 0.824;
constexpr double STEP_K = -0.46;
constexpr double STEP_B = 0.90;
constexpr double STEP_N = -0.45;
constexpr double STEP_T = -0.11;

// BLAS lengths are int32_t, so very large k * dim arrays are processed in chunks.
void
scale_in_chunks(float* data, uint64_t length, float factor) {
    for (uint64_t offset = 0; offset < length; offset += BLAS_CHUNK) {
        BlasFunction::Sscal(
            static_cast<int32_t>(std::min(BLAS_CHUNK, length - offset)), factor, data + offset, 1);
    }
}

void
axpy_in_chunks(const float* x, float* y, uint64_t length, float factor) {
    for (uint64_t offset = 0; offset < length; offset += BLAS_CHUNK) {
        BlasFunction::Saxpy(static_cast<int32_t>(std::min(BLAS_CHUNK, length - offset)),
                            factor,
                            x + offset,
                            1,
                            y + offset,
                            1);
    }
}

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

EMeansCluster::EMeansCluster(int32_t dim, Allocator* allocator, SafeThreadPoolPtr thread_pool)
    : allocator_(allocator), thread_pool_(std::move(thread_pool)), dim_(dim) {
    if (thread_pool_ == nullptr) {
        thread_pool_ = SafeThreadPool::FactoryDefaultThreadPool();
    }
}

EMeansCluster::~EMeansCluster() {
    if (k_centroids_ != nullptr) {
        allocator_->Deallocate(k_centroids_);
        k_centroids_ = nullptr;
    }
}

uint64_t
EMeansCluster::DefaultBatchSize(uint64_t count, uint32_t k, int epochs) {
    double b = BATCH_C * std::pow(static_cast<double>(k), BATCH_K) *
               std::pow(static_cast<double>(count), BATCH_N) *
               std::pow(static_cast<double>(epochs), BATCH_T);
    if (count > LARGE_N) {
        b /= static_cast<double>(LARGE_N_BATCH_DIVISOR);
    }
    const double rounded = std::exp2(std::round(std::log2(std::max(b, 1.0))));
    return std::min(static_cast<uint64_t>(rounded), count);
}

double
EMeansCluster::DefaultPeakStep(uint64_t count, uint32_t k, int epochs, uint64_t batch_size) {
    const double a = STEP_C * std::pow(static_cast<double>(k), STEP_K) *
                     std::pow(static_cast<double>(batch_size), STEP_B) *
                     std::pow(static_cast<double>(count), STEP_N) *
                     std::pow(static_cast<double>(epochs), STEP_T);
    return std::min(a, 1.0);
}

namespace {

constexpr uint64_t MAX_MIXED_PRECISION_CHUNK_ROWS = 65536ULL;
constexpr uint64_t PARALLEL_DECODE_ELEM_THRESHOLD = 16384ULL;

bool
has_non_finite_fp16(const uint16_t* src, uint64_t count) {
    for (uint64_t i = 0; i < count; ++i) {
        if ((src[i] & 0x7C00U) == 0x7C00U) {
            return true;
        }
    }
    return false;
}

void
decode_fp16_row_checked(const uint16_t* src, float* dst, uint64_t dim) {
    if (has_non_finite_fp16(src, dim)) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "non-finite value (NaN or Inf) in FP16 e-means input");
    }
    pipnn_half::GetDispatch().decode_fp16(src, dst, dim);
}

class FutureJoinGuard {
public:
    explicit FutureJoinGuard(std::vector<std::future<void>>& futures) : futures_(futures) {
    }

    ~FutureJoinGuard() {
        if (not joined_) {
            for (auto& fut : futures_) {
                if (fut.valid()) {
                    fut.wait();
                }
            }
        }
    }

    void
    JoinAll() {
        joined_ = true;
        std::exception_ptr first_error;
        for (auto& fut : futures_) {
            if (fut.valid()) {
                try {
                    fut.get();
                } catch (...) {
                    if (first_error == nullptr) {
                        first_error = std::current_exception();
                    }
                }
            }
        }
        if (first_error != nullptr) {
            std::rethrow_exception(first_error);
        }
    }

private:
    std::vector<std::future<void>>& futures_;
    bool joined_{false};
};

void
decode_fp16_indexed_chunk(const uint16_t* datas,
                          const uint64_t* ids,
                          uint64_t sub_len,
                          uint64_t dim,
                          const SafeThreadPoolPtr& thread_pool,
                          float* dst) {
    const auto decode_fn = pipnn_half::GetDispatch().decode_fp16;
    if (thread_pool == nullptr || thread_pool->RequiresInlineExecution() ||
        sub_len * dim < PARALLEL_DECODE_ELEM_THRESHOLD || sub_len < 4) {
        for (uint64_t i = 0; i < sub_len; ++i) {
            const uint16_t* row = datas + ids[i] * dim;
            if (has_non_finite_fp16(row, dim)) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "non-finite value (NaN or Inf) in FP16 e-means input");
            }
            decode_fn(row, dst + i * dim, dim);
        }
        return;
    }
    constexpr uint64_t task_rows = 256ULL;
    std::atomic<bool> found_non_finite{false};
    std::vector<std::future<void>> futures;
    futures.reserve((sub_len + task_rows - 1) / task_rows);
    FutureJoinGuard guard(futures);
    for (uint64_t start = 0; start < sub_len; start += task_rows) {
        const uint64_t end = std::min(start + task_rows, sub_len);
        futures.emplace_back(thread_pool->GeneralEnqueue([&, start, end]() {
            for (uint64_t i = start; i < end; ++i) {
                if (found_non_finite.load(std::memory_order_relaxed)) {
                    return;
                }
                const uint16_t* row = datas + ids[i] * dim;
                if (has_non_finite_fp16(row, dim)) {
                    found_non_finite.store(true, std::memory_order_relaxed);
                    return;
                }
                decode_fn(row, dst + i * dim, dim);
            }
        }));
    }
    guard.JoinAll();
    if (found_non_finite.load(std::memory_order_relaxed)) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "non-finite value (NaN or Inf) in FP16 e-means input");
    }
}

void
decode_fp16_contiguous_chunk(const uint16_t* datas,
                             uint64_t first,
                             uint64_t sub_len,
                             uint64_t dim,
                             const SafeThreadPoolPtr& thread_pool,
                             float* dst) {
    const auto decode_fn = pipnn_half::GetDispatch().decode_fp16;
    if (thread_pool == nullptr || thread_pool->RequiresInlineExecution() ||
        sub_len * dim < PARALLEL_DECODE_ELEM_THRESHOLD || sub_len < 4) {
        const uint16_t* src = datas + first * dim;
        if (has_non_finite_fp16(src, sub_len * dim)) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "non-finite value (NaN or Inf) in FP16 e-means input");
        }
        decode_fn(src, dst, sub_len * dim);
        return;
    }
    constexpr uint64_t task_rows = 256ULL;
    std::atomic<bool> found_non_finite{false};
    std::vector<std::future<void>> futures;
    futures.reserve((sub_len + task_rows - 1) / task_rows);
    FutureJoinGuard guard(futures);
    for (uint64_t start = 0; start < sub_len; start += task_rows) {
        const uint64_t end = std::min(start + task_rows, sub_len);
        futures.emplace_back(thread_pool->GeneralEnqueue([&, start, end]() {
            if (found_non_finite.load(std::memory_order_relaxed)) {
                return;
            }
            const uint64_t n_elems = (end - start) * dim;
            const uint16_t* src = datas + (first + start) * dim;
            if (has_non_finite_fp16(src, n_elems)) {
                found_non_finite.store(true, std::memory_order_relaxed);
                return;
            }
            decode_fn(src, dst + start * dim, n_elems);
        }));
    }
    guard.JoinAll();
    if (found_non_finite.load(std::memory_order_relaxed)) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "non-finite value (NaN or Inf) in FP16 e-means input");
    }
}

template <typename ReadRowFn, typename ReadIndexedChunkFn, typename ReadContiguousChunkFn>
Vector<int>
run_bounded_mixed_precision(uint32_t k,
                            uint64_t count,
                            int32_t dim_i32,
                            int epochs,
                            double* err,
                            std::optional<uint32_t> random_seed,
                            uint64_t batch_size,
                            double peak_step,
                            uint64_t workspace_budget_bytes,
                            Allocator* allocator,
                            const SafeThreadPoolPtr& thread_pool,
                            float*& k_centroids_out,
                            ReadRowFn&& read_row,
                            ReadIndexedChunkFn&& read_indexed_chunk,
                            ReadContiguousChunkFn&& read_contiguous_chunk) {
    if (dim_i32 <= 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "dim must be positive");
    }
    if (k == 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "k must be positive");
    }
    if (count == 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "count must be positive");
    }
    if (k > count) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "k cannot be larger than count");
    }
    if (epochs <= 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "epochs must be positive");
    }
    if (std::isnan(peak_step) || peak_step > 1.0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "peak_step must be at most 1");
    }

    const auto dim = static_cast<uint64_t>(dim_i32);
    const uint64_t kk = k;
    if (batch_size == 0) {
        batch_size = EMeansCluster::DefaultBatchSize(count, k, epochs);
    }
    batch_size = std::min(batch_size, count);
    if (peak_step <= 0.0) {
        peak_step = EMeansCluster::DefaultPeakStep(count, k, epochs, batch_size);
    }
    const uint64_t batches_per_epoch = (count + batch_size - 1) / batch_size;
    const auto total_updates = static_cast<uint64_t>(epochs) * batches_per_epoch;

    const auto ws =
        EMeansCluster::PlanMixedPrecisionWorkspace(count, k, dim, workspace_budget_bytes);
    const uint64_t chunk_rows = ws.chunk_rows;

    std::random_device rd;
    std::mt19937 gen(random_seed.has_value() ? *random_seed : rd());

    // Keep training centroids in a local buffer and commit to k_centroids_out
    // only after completion so exceptions never leave a mutated model behind.
    Vector<float> working_centroids(kk * dim, 0.0F, allocator);
    Vector<float> y_sqr(kk, 0.0F, allocator);

    // Existing O(N) shuffle permutation and per-point last-epoch labels.
    Vector<uint64_t> order(count, 0, allocator);
    std::iota(order.begin(), order.end(), uint64_t{0});
    Vector<double> counts(k, INITIAL_COUNT, allocator);
    Vector<float> sums(kk * dim, 0.0F, allocator);

    // Bounded-memory reusable scratch buffers (conversion + distance matrix).
    Vector<float> chunk_buf(chunk_rows * dim, 0.0F, allocator);
    Vector<float> distances_buf(chunk_rows * kk, 0.0F, allocator);
    Vector<int32_t> chunk_labels(chunk_rows, -1, allocator);
    Vector<float> batch_sums(kk * dim, 0.0F, allocator);
    Vector<double> batch_counts(k, 0.0, allocator);
    Vector<int32_t> last_labels(count, -1, allocator);

    {
        // The first k entries of a shuffle are k distinct random points.
        std::shuffle(order.begin(), order.end(), gen);
        for (uint64_t j = 0; j < kk; ++j) {
            read_row(order[j], chunk_buf.data());
            for (uint64_t i = 0; i < dim; ++i) {
                working_centroids[j * dim + i] = chunk_buf[i];
                sums[j * dim + i] = static_cast<float>(INITIAL_COUNT) * chunk_buf[i];
            }
        }
    }

    auto read_centroids = [&]() {
        for (uint64_t j = 0; j < kk; ++j) {
            if (counts[j] <= 0.0) {
                continue;
            }
            const auto inv = static_cast<float>(1.0 / counts[j]);
            if (!std::isfinite(inv)) {
                continue;
            }
            for (uint64_t i = 0; i < dim; ++i) {
                const float val = sums[j * dim + i] * inv;
                if (std::isfinite(val)) {
                    working_centroids[j * dim + i] = val;
                }
            }
        }
    };

    uint64_t t = 0;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), gen);
        const bool last_epoch = epoch == epochs - 1;
        for (uint64_t b = 0; b < batches_per_epoch; ++b, ++t) {
            const uint64_t* ids = order.data() + b * batch_size;
            const uint64_t cur_size = std::min(batch_size, count - b * batch_size);

            const double cosine = 0.5 * (1.0 + std::cos(std::numbers::pi * static_cast<double>(t) /
                                                        static_cast<double>(total_updates)));
            const double alpha =
                std::min(peak_step * (STEP_FLOOR_RATIO + (1.0 - STEP_FLOOR_RATIO) * cosine),
                         1.0 - MIN_GAMMA);
            const double gamma = 1.0 - alpha;

            read_centroids();
            ComputeCentroidSquaredNorms(
                working_centroids.data(), kk, dim, thread_pool, y_sqr.data());

            std::fill(batch_sums.begin(), batch_sums.end(), 0.0F);
            std::fill(batch_counts.begin(), batch_counts.end(), 0.0);

            for (uint64_t sub_off = 0; sub_off < cur_size; sub_off += chunk_rows) {
                const uint64_t sub_len = std::min(chunk_rows, cur_size - sub_off);
                const uint64_t* sub_ids = ids + sub_off;
                read_indexed_chunk(sub_ids, sub_len, chunk_buf.data());
                std::fill(chunk_labels.begin(),
                          chunk_labels.begin() + static_cast<std::ptrdiff_t>(sub_len),
                          -1);
                NearestCentroidAssignChunk(working_centroids.data(),
                                           y_sqr.data(),
                                           kk,
                                           chunk_buf.data(),
                                           sub_len,
                                           dim,
                                           thread_pool,
                                           distances_buf.data(),
                                           chunk_labels.data(),
                                           cur_size);
                for (uint64_t i = 0; i < sub_len; ++i) {
                    const auto label = static_cast<uint64_t>(chunk_labels[i]);
                    batch_counts[label] += 1.0;
                    BlasFunction::Saxpy(dim_i32,
                                        1.0F,
                                        chunk_buf.data() + i * dim,
                                        1,
                                        batch_sums.data() + label * dim,
                                        1);
                    if (last_epoch) {
                        last_labels[sub_ids[i]] = chunk_labels[i];
                    }
                }
            }

            for (uint64_t j = 0; j < kk; ++j) {
                counts[j] = gamma * counts[j] + alpha * batch_counts[j];
            }
            scale_in_chunks(sums.data(), kk * dim, static_cast<float>(gamma));
            axpy_in_chunks(batch_sums.data(), sums.data(), kk * dim, static_cast<float>(alpha));
            // Prevent empty-cluster EMA counts from decaying below INITIAL_COUNT (e.g., under
            // peak_step=1.0 when no donor exceeds count 1 for revival), which would otherwise
            // underflow FP32 sums or make 1.0f / counts[j] overflow to +inf (0 * inf = NaN).
            for (uint64_t j = 0; j < kk; ++j) {
                if (counts[j] >= INITIAL_COUNT) {
                    continue;
                }
                if (batch_counts[j] == 0.0) {
                    counts[j] = INITIAL_COUNT;
                    const auto scale = static_cast<float>(INITIAL_COUNT);
                    for (uint64_t i = 0; i < dim; ++i) {
                        sums[j * dim + i] = working_centroids[j * dim + i] * scale;
                    }
                } else if (counts[j] > 0.0) {
                    const double rescale = INITIAL_COUNT / counts[j];
                    counts[j] = INITIAL_COUNT;
                    for (uint64_t i = 0; i < dim; ++i) {
                        sums[j * dim + i] =
                            static_cast<float>(static_cast<double>(sums[j * dim + i]) * rescale);
                    }
                }
            }
            if ((t + 1) % REVIVAL_PERIOD == 0) {
                revive_dead_clusters(counts, sums, k, dim, allocator, gen);
            }
        }
    }

    // Last-epoch-mean finalization: stream in bounded chunks reusing chunk_buf.
    read_centroids();
    Vector<double> final_counts(k, 0.0, allocator);
    Vector<float> final_sums(kk * dim, 0.0F, allocator);
    for (uint64_t off = 0; off < count; off += chunk_rows) {
        const uint64_t sub_len = std::min(chunk_rows, count - off);
        read_contiguous_chunk(off, sub_len, chunk_buf.data());
        for (uint64_t i = 0; i < sub_len; ++i) {
            const int32_t lbl = last_labels[off + i];
            if (lbl < 0) {
                continue;
            }
            const auto label = static_cast<uint64_t>(lbl);
            final_counts[label] += 1.0;
            BlasFunction::Saxpy(
                dim_i32, 1.0F, chunk_buf.data() + i * dim, 1, final_sums.data() + label * dim, 1);
        }
    }
    for (uint64_t j = 0; j < kk; ++j) {
        if (final_counts[j] <= 0.0) {
            continue;
        }
        const auto inv = static_cast<float>(1.0 / final_counts[j]);
        for (uint64_t i = 0; i < dim; ++i) {
            working_centroids[j * dim + i] = final_sums[j * dim + i] * inv;
        }
    }

    // Chunked final full reassignment reusing chunk_buf and distances_buf.
    ComputeCentroidSquaredNorms(working_centroids.data(), kk, dim, thread_pool, y_sqr.data());
    Vector<int> labels(count, 0, allocator);
    double total_err = 0.0;
    for (uint64_t off = 0; off < count; off += chunk_rows) {
        const uint64_t sub_len = std::min(chunk_rows, count - off);
        read_contiguous_chunk(off, sub_len, chunk_buf.data());
        std::fill(
            chunk_labels.begin(), chunk_labels.begin() + static_cast<std::ptrdiff_t>(sub_len), -1);
        total_err += NearestCentroidAssignChunk(working_centroids.data(),
                                                y_sqr.data(),
                                                kk,
                                                chunk_buf.data(),
                                                sub_len,
                                                dim,
                                                thread_pool,
                                                distances_buf.data(),
                                                chunk_labels.data(),
                                                count);
        for (uint64_t i = 0; i < sub_len; ++i) {
            labels[off + i] = chunk_labels[i];
        }
    }

    auto* new_centroids = static_cast<float*>(allocator->Allocate(kk * dim * sizeof(float)));
    if (new_centroids == nullptr) {
        throw std::bad_alloc();
    }
    std::copy(working_centroids.begin(), working_centroids.end(), new_centroids);
    if (k_centroids_out != nullptr) {
        allocator->Deallocate(k_centroids_out);
    }
    k_centroids_out = new_centroids;

    if (err != nullptr) {
        *err = total_err / static_cast<double>(count);
    }
    return labels;
}

}  // namespace

EMeansCluster::WorkspaceStats
EMeansCluster::PlanMixedPrecisionWorkspace(uint64_t count,
                                           uint32_t k,
                                           uint64_t dim,
                                           uint64_t workspace_budget_bytes) {
    if (count == 0 || k == 0 || dim == 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "count, k and dim must be positive for workspace planning");
    }
    const uint64_t budget =
        workspace_budget_bytes == 0 ? kDefaultWorkspaceBudgetBytes : workspace_budget_bytes;
    const uint64_t kk = k;
    if (dim > std::numeric_limits<uint64_t>::max() - kk) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "workspace row width overflow");
    }
    const uint64_t floats_per_row = dim + kk;
    if (floats_per_row > std::numeric_limits<uint64_t>::max() / sizeof(float)) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "workspace row byte size overflow");
    }
    const uint64_t per_row_bytes = floats_per_row * sizeof(float);
    uint64_t chunk_rows = std::max<uint64_t>(1ULL, budget / per_row_bytes);
    chunk_rows = std::min<uint64_t>(chunk_rows, MAX_MIXED_PRECISION_CHUNK_ROWS);
    chunk_rows = std::min<uint64_t>(chunk_rows, count);
    WorkspaceStats stats;
    stats.chunk_rows = chunk_rows;
    stats.conversion_bytes = chunk_rows * dim * sizeof(float);
    stats.distance_bytes = chunk_rows * kk * sizeof(float);
    stats.total_scratch_bytes = stats.conversion_bytes + stats.distance_bytes;
    return stats;
}

Vector<int>
EMeansCluster::RunFP16(uint32_t k,
                       const uint16_t* datas,
                       uint64_t count,
                       int epochs,
                       double* err,
                       std::optional<uint32_t> random_seed,
                       uint64_t batch_size,
                       double peak_step,
                       uint64_t workspace_budget_bytes) {
    if (datas == nullptr) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "datas cannot be null");
    }
    if (dim_ <= 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "dim must be positive");
    }
    const auto dim = static_cast<uint64_t>(dim_);
    if (count > static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(uint16_t) / dim) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "FP16 input span exceeds PTRDIFF_MAX");
    }
    return run_bounded_mixed_precision(
        k,
        count,
        dim_,
        epochs,
        err,
        random_seed,
        batch_size,
        peak_step,
        workspace_budget_bytes,
        allocator_,
        thread_pool_,
        k_centroids_,
        [&](uint64_t row, float* out) { decode_fp16_row_checked(datas + row * dim, out, dim); },
        [&](const uint64_t* ids, uint64_t sub_len, float* out) {
            decode_fp16_indexed_chunk(datas, ids, sub_len, dim, thread_pool_, out);
        },
        [&](uint64_t first, uint64_t sub_len, float* out) {
            decode_fp16_contiguous_chunk(datas, first, sub_len, dim, thread_pool_, out);
        });
}

Vector<int>
EMeansCluster::Run(uint32_t k,
                   const TrainingRows& rows,
                   int epochs,
                   double* err,
                   std::optional<uint32_t> random_seed,
                   uint64_t batch_size,
                   double peak_step,
                   uint64_t workspace_budget_bytes) {
    if (dim_ <= 0 || rows.Dim() != static_cast<uint64_t>(dim_) || rows.Count() == 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid e-means TrainingRows shape");
    }
    const auto dim = static_cast<uint64_t>(dim_);
    return run_bounded_mixed_precision(
        k,
        rows.Count(),
        dim_,
        epochs,
        err,
        random_seed,
        batch_size,
        peak_step,
        workspace_budget_bytes,
        allocator_,
        thread_pool_,
        k_centroids_,
        [&](uint64_t row, float* out) { rows.Read(row, out); },
        [&](const uint64_t* ids, uint64_t sub_len, float* out) {
            for (uint64_t i = 0; i < sub_len; ++i) {
                rows.Read(ids[i], out + i * dim);
            }
        },
        [&](uint64_t first, uint64_t sub_len, float* out) { rows.ReadRows(first, sub_len, out); });
}

Vector<int>
EMeansCluster::Run(uint32_t k,
                   const float* datas,
                   uint64_t count,
                   int epochs,
                   double* err,
                   std::optional<uint32_t> random_seed,
                   uint64_t batch_size,
                   double peak_step) {
    if (k == 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "k must be positive");
    }
    if (count == 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "count must be positive");
    }
    if (datas == nullptr) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "datas cannot be null");
    }
    if (k > count) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "k cannot be larger than count");
    }
    if (epochs <= 0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "epochs must be positive");
    }
    if (std::isnan(peak_step) || peak_step > 1.0) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "peak_step must be at most 1");
    }

    const auto dim = static_cast<uint64_t>(dim_);
    const uint64_t kk = k;
    if (batch_size == 0) {
        batch_size = DefaultBatchSize(count, k, epochs);
    }
    batch_size = std::min(batch_size, count);
    if (peak_step <= 0.0) {
        peak_step = DefaultPeakStep(count, k, epochs, batch_size);
    }
    const uint64_t batches_per_epoch = (count + batch_size - 1) / batch_size;
    const auto total_updates = static_cast<uint64_t>(epochs) * batches_per_epoch;

    std::random_device rd;
    std::mt19937 gen(random_seed.has_value() ? *random_seed : rd());

    if (k_centroids_ != nullptr) {
        allocator_->Deallocate(k_centroids_);
        k_centroids_ = nullptr;
    }
    k_centroids_ = static_cast<float*>(allocator_->Allocate(kk * dim * sizeof(float)));

    Vector<uint64_t> order(count, 0, allocator_);
    std::iota(order.begin(), order.end(), uint64_t{0});
    Vector<double> counts(k, INITIAL_COUNT, allocator_);
    Vector<float> sums(kk * dim, 0.0F, allocator_);
    {
        // The first k entries of a shuffle are k distinct random points.
        std::shuffle(order.begin(), order.end(), gen);
        for (uint64_t j = 0; j < kk; ++j) {
            for (uint64_t i = 0; i < dim; ++i) {
                sums[j * dim + i] = static_cast<float>(INITIAL_COUNT) * datas[order[j] * dim + i];
            }
        }
    }

    Vector<float> batch(batch_size * dim, 0.0F, allocator_);
    Vector<int32_t> batch_labels(batch_size, 0, allocator_);
    Vector<float> batch_sums(kk * dim, 0.0F, allocator_);
    Vector<double> batch_counts(k, 0.0, allocator_);
    Vector<int32_t> last_labels(count, -1, allocator_);

    auto read_centroids = [&]() {
        for (uint64_t j = 0; j < kk; ++j) {
            const auto inv = static_cast<float>(1.0 / counts[j]);
            for (uint64_t i = 0; i < dim; ++i) {
                k_centroids_[j * dim + i] = sums[j * dim + i] * inv;
            }
        }
    };

    uint64_t t = 0;
    for (int epoch = 0; epoch < epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), gen);
        for (uint64_t b = 0; b < batches_per_epoch; ++b, ++t) {
            const uint64_t* ids = order.data() + b * batch_size;
            const uint64_t cur_size = std::min(batch_size, count - b * batch_size);
            for (uint64_t i = 0; i < cur_size; ++i) {
                std::copy_n(datas + ids[i] * dim, dim, batch.data() + i * dim);
            }

            const double cosine = 0.5 * (1.0 + std::cos(std::numbers::pi * static_cast<double>(t) /
                                                        static_cast<double>(total_updates)));
            const double alpha =
                std::min(peak_step * (STEP_FLOOR_RATIO + (1.0 - STEP_FLOOR_RATIO) * cosine),
                         1.0 - MIN_GAMMA);
            const double gamma = 1.0 - alpha;

            read_centroids();
            NearestCentroidAssign(k_centroids_,
                                  kk,
                                  batch.data(),
                                  cur_size,
                                  dim,
                                  thread_pool_,
                                  allocator_,
                                  batch_labels.data());

            std::fill(batch_sums.begin(), batch_sums.end(), 0.0F);
            std::fill(batch_counts.begin(), batch_counts.end(), 0.0);
            const bool last_epoch = epoch == epochs - 1;
            for (uint64_t i = 0; i < cur_size; ++i) {
                const auto label = static_cast<uint64_t>(batch_labels[i]);
                batch_counts[label] += 1.0;
                BlasFunction::Saxpy(
                    dim_, 1.0F, batch.data() + i * dim, 1, batch_sums.data() + label * dim, 1);
                if (last_epoch) {
                    last_labels[ids[i]] = batch_labels[i];
                }
            }

            for (uint64_t j = 0; j < kk; ++j) {
                counts[j] = gamma * counts[j] + alpha * batch_counts[j];
            }
            scale_in_chunks(sums.data(), kk * dim, static_cast<float>(gamma));
            axpy_in_chunks(batch_sums.data(), sums.data(), kk * dim, static_cast<float>(alpha));
            if ((t + 1) % REVIVAL_PERIOD == 0) {
                revive_dead_clusters(counts, sums, k, dim, allocator_, gen);
            }
        }
    }

    // Last-epoch-mean finalization: the mean of the points assigned in the last
    // epoch; clusters it did not reach keep their EMA centroid.
    read_centroids();
    Vector<double> final_counts(k, 0.0, allocator_);
    Vector<float> final_sums(kk * dim, 0.0F, allocator_);
    for (uint64_t i = 0; i < count; ++i) {
        if (last_labels[i] < 0) {
            continue;
        }
        const auto label = static_cast<uint64_t>(last_labels[i]);
        final_counts[label] += 1.0;
        BlasFunction::Saxpy(dim_, 1.0F, datas + i * dim, 1, final_sums.data() + label * dim, 1);
    }
    for (uint64_t j = 0; j < kk; ++j) {
        if (final_counts[j] <= 0.0) {
            continue;
        }
        const auto inv = static_cast<float>(1.0 / final_counts[j]);
        for (uint64_t i = 0; i < dim; ++i) {
            k_centroids_[j * dim + i] = final_sums[j * dim + i] * inv;
        }
    }

    Vector<int> labels(count, 0, allocator_);
    Vector<int32_t> assigned(count, -1, allocator_);
    const double mean_err = NearestCentroidAssign(
        k_centroids_, kk, datas, count, dim, thread_pool_, allocator_, assigned.data());
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = assigned[i];
    }
    if (err != nullptr) {
        *err = mean_err;
    }
    return labels;
}

}  // namespace vsag
