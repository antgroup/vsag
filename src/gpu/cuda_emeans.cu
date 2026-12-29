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

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <new>
#include <numeric>
#include <random>
#include <vector>

#include "cuda_backend.h"
#include "cuda_raii.h"
#include "gpu_plan.h"

// End-to-end FP32 E-Means training on CUDA with persistent device buffers and
// GPU-resident centroids and EMA state across mini-batches.

namespace vsag::gpu {

namespace {

constexpr int kThreads = 256;
constexpr int32_t kAccumulateWarps = 8;
constexpr double kInitialCount = 1e-10;
constexpr double kMinGamma = 1e-6;
constexpr double kStepFloorRatio = 0.1;
constexpr uint64_t kRevivalPeriod = 5;
constexpr double kRevivalThreshold = 0.1;
constexpr float kSplitEps = 1.0F / 1024.0F;
constexpr double kPi = 3.14159265358979323846;

__global__ void
compute_centroids_and_norms(const float* __restrict__ ema_sums,
                            const double* __restrict__ ema_counts,
                            uint32_t k,
                            int dim,
                            float* __restrict__ centroids,
                            float* __restrict__ centroid_sqr) {
    const uint32_t j = blockIdx.x;
    if (j >= k) {
        return;
    }
    const float inv = static_cast<float>(1.0 / ema_counts[j]);
    const float* src = ema_sums + static_cast<uint64_t>(j) * dim;
    float* dst = centroids + static_cast<uint64_t>(j) * dim;
    double acc = 0.0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float c = src[d] * inv;
        dst[d] = c;
        const double cd = static_cast<double>(c);
        acc += cd * cd;
    }
    __shared__ double s[kThreads];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int t = blockDim.x / 2; t > 0; t >>= 1) {
        if (threadIdx.x < t) {
            s[threadIdx.x] += s[threadIdx.x + t];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        centroid_sqr[j] = static_cast<float>(s[0]);
    }
}

__global__ void
finalize_centroids_and_norms(const float* __restrict__ ema_sums,
                             const double* __restrict__ ema_counts,
                             const float* __restrict__ final_sums,
                             const int32_t* __restrict__ final_counts,
                             uint32_t k,
                             int dim,
                             float* __restrict__ centroids,
                             float* __restrict__ centroid_sqr) {
    const uint32_t j = blockIdx.x;
    if (j >= k) {
        return;
    }
    const int32_t fc = final_counts[j];
    const float* src = (fc > 0 ? final_sums : ema_sums) + static_cast<uint64_t>(j) * dim;
    const float inv = static_cast<float>(1.0 / (fc > 0 ? static_cast<double>(fc) : ema_counts[j]));
    float* dst = centroids + static_cast<uint64_t>(j) * dim;
    double acc = 0.0;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        const float c = src[d] * inv;
        dst[d] = c;
        const double cd = static_cast<double>(c);
        acc += cd * cd;
    }
    __shared__ double s[kThreads];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int t = blockDim.x / 2; t > 0; t >>= 1) {
        if (threadIdx.x < t) {
            s[threadIdx.x] += s[threadIdx.x + t];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        centroid_sqr[j] = static_cast<float>(s[0]);
    }
}

__global__ void
emeans_row_sqr_norms(const float* __restrict__ x, int dim, float* __restrict__ out) {
    const int r = blockIdx.x;
    const float* p = x + static_cast<uint64_t>(r) * dim;
    double acc = 0.0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const double v = static_cast<double>(p[i]);
        acc += v * v;
    }
    __shared__ double s[kThreads];
    s[threadIdx.x] = acc;
    __syncthreads();
    for (int t = blockDim.x / 2; t > 0; t >>= 1) {
        if (threadIdx.x < t) {
            s[threadIdx.x] += s[threadIdx.x + t];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[r] = static_cast<float>(s[0]);
    }
}

// dist is column-major (k rows x n cols) holding -2 * <c, x>.
// Adds ||c||^2 to find candidate argmin, refines cancellation-sensitive candidates using direct
// FP64 squared differences ||x - c||^2, and (when best_val != nullptr) writes the exact squared
// distance for the selected centroid.
__global__ void
emeans_fused_argmin(const float* __restrict__ dist,
                    int k,
                    int dim,
                    const float* __restrict__ rows,
                    const float* __restrict__ centroids,
                    const float* __restrict__ c_sqr,
                    const float* __restrict__ q_sqr,
                    int* __restrict__ best_idx,
                    float* __restrict__ best_val) {
    __shared__ float s_val[kThreads];
    __shared__ int s_idx[kThreads];
    __shared__ double s_exact_val[kThreads];
    __shared__ int s_exact_idx[kThreads];
    __shared__ int s_ambiguous;

    const int q = blockIdx.x;
    const float* col = dist + static_cast<uint64_t>(q) * k;
    const double x_sqr_d = static_cast<double>(q_sqr[q]);
    float lv = FLT_MAX;
    int li = 0;
    for (int c = threadIdx.x; c < k; c += blockDim.x) {
        const float v = col[c] + c_sqr[c];
        if (v < lv || (v == lv && c < li)) {
            lv = v;
            li = c;
        }
    }
    s_val[threadIdx.x] = lv;
    s_idx[threadIdx.x] = li;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = s_val[threadIdx.x + s];
            const int oi = s_idx[threadIdx.x + s];
            if (ov < s_val[threadIdx.x] || (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
                s_val[threadIdx.x] = ov;
                s_idx[threadIdx.x] = oi;
            }
        }
        __syncthreads();
    }

    const double best_approx_d = static_cast<double>(s_val[0]);
    int chosen_idx = s_idx[0];
    const double best_c_sqr_d = static_cast<double>(c_sqr[chosen_idx]);
    // Analytic FP32 SGEMM + norm rounding bound (no wide fixed floor that would
    // trigger FP64 refinement unnecessarily on well-separated uncentered data).
    const double rel_tol =
        4.0 * static_cast<double>(FLT_EPSILON) * static_cast<double>(dim > 4 ? dim : 4);

    if (threadIdx.x == 0) {
        s_ambiguous = 0;
    }
    __syncthreads();

    bool local_ambiguous =
        !isfinite(best_approx_d) || !isfinite(x_sqr_d) || !isfinite(best_c_sqr_d);
    if (!local_ambiguous) {
        for (int c = threadIdx.x; c < k; c += blockDim.x) {
            if (c == chosen_idx) {
                continue;
            }
            const double col_d = static_cast<double>(col[c]);
            const double cs_d = static_cast<double>(c_sqr[c]);
            const double v_d = col_d + cs_d;
            const double scale = x_sqr_d + best_c_sqr_d + cs_d;
            if (!isfinite(v_d) || !isfinite(scale) || v_d <= best_approx_d + rel_tol * scale) {
                local_ambiguous = true;
                break;
            }
        }
    }
    if (local_ambiguous) {
        atomicExch(&s_ambiguous, 1);
    }
    __syncthreads();

    const float* x_row = rows + static_cast<uint64_t>(q) * static_cast<uint64_t>(dim);
    if (s_ambiguous != 0) {
        double best_exact = DBL_MAX;
        int best_exact_c = chosen_idx;
        const bool non_finite_base =
            !isfinite(best_approx_d) || !isfinite(x_sqr_d) || !isfinite(best_c_sqr_d);
        for (int c = threadIdx.x; c < k; c += blockDim.x) {
            bool check_c = (c == chosen_idx) || non_finite_base;
            if (!check_c) {
                const double col_d = static_cast<double>(col[c]);
                const double cs_d = static_cast<double>(c_sqr[c]);
                const double v_d = col_d + cs_d;
                const double scale = x_sqr_d + best_c_sqr_d + cs_d;
                check_c =
                    (!isfinite(v_d) || !isfinite(scale) || v_d <= best_approx_d + rel_tol * scale);
            }
            if (check_c) {
                const float* c_row =
                    centroids + static_cast<uint64_t>(c) * static_cast<uint64_t>(dim);
                double exact = 0.0;
                for (int d = 0; d < dim; ++d) {
                    const double diff =
                        static_cast<double>(x_row[d]) - static_cast<double>(c_row[d]);
                    exact += diff * diff;
                }
                if (exact < best_exact || (exact == best_exact && c < best_exact_c)) {
                    best_exact = exact;
                    best_exact_c = c;
                }
            }
        }
        s_exact_val[threadIdx.x] = best_exact;
        s_exact_idx[threadIdx.x] = best_exact_c;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                const double ov = s_exact_val[threadIdx.x + s];
                const int oi = s_exact_idx[threadIdx.x + s];
                if (ov < s_exact_val[threadIdx.x] ||
                    (ov == s_exact_val[threadIdx.x] && oi < s_exact_idx[threadIdx.x])) {
                    s_exact_val[threadIdx.x] = ov;
                    s_exact_idx[threadIdx.x] = oi;
                }
            }
            __syncthreads();
        }
        chosen_idx = s_exact_idx[0];
        if (best_val != nullptr) {
            if (threadIdx.x == 0) {
                best_idx[q] = chosen_idx;
                best_val[q] = static_cast<float>(s_exact_val[0]);
            }
            return;
        }
    }

    if (best_val != nullptr) {
        const float* c_row =
            centroids + static_cast<uint64_t>(chosen_idx) * static_cast<uint64_t>(dim);
        double acc = 0.0;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            const double diff = static_cast<double>(x_row[d]) - static_cast<double>(c_row[d]);
            acc += diff * diff;
        }
        s_exact_val[threadIdx.x] = acc;
        __syncthreads();
        for (int s = blockDim.x / 2; s > 0; s >>= 1) {
            if (threadIdx.x < s) {
                s_exact_val[threadIdx.x] += s_exact_val[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            best_idx[q] = chosen_idx;
            best_val[q] = static_cast<float>(s_exact_val[0]);
        }
        return;
    }

    if (threadIdx.x == 0) {
        best_idx[q] = chosen_idx;
    }
}

// One warp per point; threads stride along dim for coalesced reads and atomicAdd.
// On the last epoch, accumulates into both batch and final buffers in one pass.
__global__ void
emeans_accumulate_batch(const float* __restrict__ data,
                        const int32_t* __restrict__ labels,
                        uint64_t rows,
                        int dim,
                        uint32_t k,
                        float* __restrict__ batch_sums,
                        int32_t* __restrict__ batch_counts,
                        float* __restrict__ final_sums,
                        int32_t* __restrict__ final_counts,
                        bool record_final) {
    const uint64_t row = static_cast<uint64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (row >= rows) {
        return;
    }
    const int32_t lab = labels[row];
    if (lab < 0 || static_cast<uint32_t>(lab) >= k) {
        return;
    }
    const float* p = data + row * static_cast<uint64_t>(dim);
    const uint64_t dst_off = static_cast<uint64_t>(lab) * static_cast<uint64_t>(dim);
    float* b_dst = batch_sums + dst_off;
    float* f_dst = record_final ? (final_sums + dst_off) : nullptr;
    for (int d = static_cast<int>(threadIdx.x); d < dim; d += static_cast<int>(blockDim.x)) {
        const float v = p[d];
        atomicAdd(b_dst + d, v);
        if (record_final) {
            atomicAdd(f_dst + d, v);
        }
    }
    if (threadIdx.x == 0) {
        atomicAdd(batch_counts + lab, 1);
        if (record_final) {
            atomicAdd(final_counts + lab, 1);
        }
    }
}

__global__ void
emeans_ema_update_counts(double* __restrict__ ema_counts,
                         const int32_t* __restrict__ batch_counts,
                         uint32_t k,
                         double gamma,
                         double alpha) {
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < k) {
        ema_counts[j] = gamma * ema_counts[j] + alpha * static_cast<double>(batch_counts[j]);
    }
}

__global__ void
emeans_ema_update_sums(float* __restrict__ ema_sums,
                       const float* __restrict__ batch_sums,
                       uint64_t total_elems,
                       float gamma,
                       float alpha) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total_elems) {
        ema_sums[idx] = gamma * ema_sums[idx] + alpha * batch_sums[idx];
    }
}

// Host revival matching CPU e_means_cluster.cpp exactly.
bool
revive_dead_clusters_host(std::vector<double>& counts,
                          std::vector<float>& sums,
                          uint32_t k,
                          uint64_t dim,
                          std::mt19937& gen) {
    const double mean = std::accumulate(counts.begin(), counts.end(), 0.0) / static_cast<double>(k);
    bool any_dead = false;
    for (uint32_t j = 0; j < k; ++j) {
        if (counts[j] < kRevivalThreshold * mean) {
            any_dead = true;
            break;
        }
    }
    if (!any_dead) {
        return false;
    }
    std::vector<double> weights(k, 0.0);
    bool modified = false;
    for (uint32_t j = 0; j < k; ++j) {
        if (counts[j] >= kRevivalThreshold * mean) {
            continue;
        }
        for (uint32_t p = 0; p < k; ++p) {
            weights[p] = std::max(counts[p] - 1.0, 0.0);
        }
        if (std::accumulate(weights.begin(), weights.end(), 0.0) <= 0.0) {
            break;
        }
        std::discrete_distribution<uint32_t> pick(weights.begin(), weights.end());
        const uint32_t donor = pick(gen);
        if (donor == j) {
            continue;
        }
        const double half = counts[donor] / 2.0;
        for (uint64_t i = 0; i < dim; ++i) {
            const auto c = static_cast<float>(sums[donor * dim + i] / counts[donor]);
            const float up = (i % 2 == 0) ? 1.0F + kSplitEps : 1.0F - kSplitEps;
            sums[j * dim + i] = static_cast<float>(half) * c * up;
            sums[donor * dim + i] = static_cast<float>(half) * c * (2.0F - up);
        }
        counts[j] = half;
        counts[donor] = half;
        modified = true;
    }
    return modified;
}

struct EMeansSession {
    Stream stream;
    BlasHandle blas;

    // Persistent across all epochs, mini-batches, and final reassignment.
    DeviceArray<float> d_centroids;
    DeviceArray<float> d_centroid_sqr;
    DeviceArray<float> d_ema_sums;
    DeviceArray<double> d_ema_counts;
    DeviceArray<float> d_batch_sums;
    DeviceArray<int32_t> d_batch_counts;
    DeviceArray<float> d_final_sums;
    DeviceArray<int32_t> d_final_counts;

    // Reusable per-chunk buffers (training sub-chunks and final reassignment).
    DeviceArray<float> d_rows;
    DeviceArray<float> d_distances;
    DeviceArray<float> d_best_val;
    DeviceArray<float> d_row_sqr;
    DeviceArray<int32_t> d_best_idx;

    PinnedArray<float> h_rows;
    PinnedArray<int32_t> h_labels;
    PinnedArray<float> h_values;

    // Host buffers targeted by asynchronous H2D/D2H transfers on `stream`.
    // Owned by EMeansSession so ~EMeansSession() synchronizes `stream` before
    // any member destructor frees them on normal, error, or exception exits.
    std::vector<double> host_counts;
    std::vector<float> host_sums;
    std::vector<float> staged_centroids;

    ~EMeansSession() {
        if (stream.Get() != nullptr) {
            cudaStreamSynchronize(stream.Get());
        }
    }

    bool
    Alloc(const EMeansPlan& plan, uint32_t k, int32_t dim) {
        const uint64_t kd = static_cast<uint64_t>(k) * static_cast<uint64_t>(dim);
        const uint64_t n = plan.n_chunk;
        try {
            host_counts.assign(k, kInitialCount);
            host_sums.assign(kd, 0.0F);
            staged_centroids.resize(kd);
        } catch (const std::bad_alloc&) {
            return false;
        }
        return stream.Create() && blas.Create(stream.Get()) && d_centroids.Alloc(kd) &&
               d_centroid_sqr.Alloc(k) && d_ema_sums.Alloc(kd) && d_ema_counts.Alloc(k) &&
               d_batch_sums.Alloc(kd) && d_batch_counts.Alloc(k) && d_final_sums.Alloc(kd) &&
               d_final_counts.Alloc(k) && d_rows.Alloc(n * static_cast<uint64_t>(dim)) &&
               d_distances.Alloc(n * static_cast<uint64_t>(k)) && d_best_val.Alloc(n) &&
               d_row_sqr.Alloc(n) && d_best_idx.Alloc(n) &&
               h_rows.Alloc(n * static_cast<uint64_t>(dim)) && h_labels.Alloc(n) &&
               h_values.Alloc(n);
    }
};

}  // namespace

bool
CudaRunEMeans(const CudaEMeansParams& params,
              float* centroids_out,
              int32_t* labels_out,
              double* error_out,
              CudaEMeansStats* stats_out) {
    if (params.datas == nullptr || centroids_out == nullptr || labels_out == nullptr ||
        params.count == 0 || params.k == 0 || params.dim <= 0 || params.epochs <= 0 ||
        static_cast<uint64_t>(params.k) > params.count || params.batch_size == 0 ||
        params.peak_step <= 0.0 || std::isnan(params.peak_step) || params.peak_step > 1.0) {
        return false;
    }

    const EMeansPlan plan = PlanEMeans(params.count,
                                       params.k,
                                       params.dim,
                                       params.batch_size,
                                       params.epochs,
                                       params.budget_bytes,
                                       params.min_work);
    if (!plan.offload || !CudaAvailable()) {
        return false;
    }
    ClearPendingError();

    EMeansSession session;
    if (!session.Alloc(plan, params.k, params.dim)) {
        return false;
    }

    const cudaStream_t s = session.stream.Get();
    const uint64_t count = params.count;
    const uint64_t kk = params.k;
    const uint64_t dim = static_cast<uint64_t>(params.dim);
    const uint64_t kd = kk * dim;
    const uint64_t batch_size = std::min<uint64_t>(params.batch_size, count);
    const uint64_t batches_per_epoch = (count + batch_size - 1) / batch_size;
    const uint64_t total_updates = static_cast<uint64_t>(params.epochs) * batches_per_epoch;
    const size_t kd_bytes = kd * sizeof(float);
    const size_t k_cnt_bytes = kk * sizeof(int32_t);
    const size_t k_dbl_bytes = kk * sizeof(double);

    std::mt19937 gen(params.random_seed);
    std::vector<uint64_t> order(count);
    std::iota(order.begin(), order.end(), uint64_t{0});

    // Seed initial k distinct points identically to CPU E-Means.
    std::vector<double>& host_counts = session.host_counts;
    std::vector<float>& host_sums = session.host_sums;
    {
        std::shuffle(order.begin(), order.end(), gen);
        for (uint64_t j = 0; j < kk; ++j) {
            const float* src = params.datas + order[j] * dim;
            for (uint64_t d = 0; d < dim; ++d) {
                host_sums[j * dim + d] = static_cast<float>(kInitialCount) * src[d];
            }
        }
    }

    if (cudaMemcpyAsync(
            session.d_ema_sums.Get(), host_sums.data(), kd_bytes, cudaMemcpyHostToDevice, s) !=
            cudaSuccess ||
        cudaMemcpyAsync(session.d_ema_counts.Get(),
                        host_counts.data(),
                        k_dbl_bytes,
                        cudaMemcpyHostToDevice,
                        s) != cudaSuccess ||
        cudaMemsetAsync(session.d_final_sums.Get(), 0, kd_bytes, s) != cudaSuccess ||
        cudaMemsetAsync(session.d_final_counts.Get(), 0, k_cnt_bytes, s) != cudaSuccess) {
        return false;
    }

    const float neg_two = -2.0F;
    const float zero = 0.0F;
    const dim3 acc_block(kWarpWidth, kAccumulateWarps);
    const uint64_t ema_sum_blocks = (kd + kThreads - 1) / kThreads;
    const uint32_t ema_cnt_blocks = static_cast<uint32_t>((kk + kThreads - 1) / kThreads);

    uint64_t revivals_executed = 0;
    uint64_t t = 0;
    for (int epoch = 0; epoch < params.epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), gen);
        const bool last_epoch = (epoch == params.epochs - 1);
        for (uint64_t b = 0; b < batches_per_epoch; ++b, ++t) {
            if (params.inject_fail_at_step >= 0 &&
                static_cast<int64_t>(t) == params.inject_fail_at_step) {
                return false;
            }

            const uint64_t* ids = order.data() + b * batch_size;
            const uint64_t cur_size = std::min<uint64_t>(batch_size, count - b * batch_size);

            const double cosine =
                0.5 *
                (1.0 + std::cos(kPi * static_cast<double>(t) / static_cast<double>(total_updates)));
            const double alpha =
                std::min(params.peak_step * (kStepFloorRatio + (1.0 - kStepFloorRatio) * cosine),
                         1.0 - kMinGamma);
            const double gamma = 1.0 - alpha;

            // Compute current centroids and ||c||^2 directly on GPU from EMA state.
            compute_centroids_and_norms<<<static_cast<uint32_t>(kk), kThreads, 0, s>>>(
                session.d_ema_sums.Get(),
                session.d_ema_counts.Get(),
                params.k,
                params.dim,
                session.d_centroids.Get(),
                session.d_centroid_sqr.Get());

            if (cudaMemsetAsync(session.d_batch_sums.Get(), 0, kd_bytes, s) != cudaSuccess ||
                cudaMemsetAsync(session.d_batch_counts.Get(), 0, k_cnt_bytes, s) != cudaSuccess) {
                return false;
            }

            // Stream mini-batch in chunks bounded by plan.n_chunk.
            for (uint64_t sub_off = 0; sub_off < cur_size; sub_off += plan.n_chunk) {
                const uint64_t sub_len = std::min<uint64_t>(plan.n_chunk, cur_size - sub_off);
                // Ensure previous chunk upload has left h_rows before overwriting it.
                if (sub_off > 0 && cudaStreamSynchronize(s) != cudaSuccess) {
                    return false;
                }
                float* dst_rows = session.h_rows.Get();
                for (uint64_t i = 0; i < sub_len; ++i) {
                    std::copy_n(params.datas + ids[sub_off + i] * dim, dim, dst_rows + i * dim);
                }
                if (cudaMemcpyAsync(session.d_rows.Get(),
                                    dst_rows,
                                    sub_len * dim * sizeof(float),
                                    cudaMemcpyHostToDevice,
                                    s) != cudaSuccess) {
                    return false;
                }
                emeans_row_sqr_norms<<<static_cast<int>(sub_len), kThreads, 0, s>>>(
                    session.d_rows.Get(), params.dim, session.d_row_sqr.Get());
                if (cublasSgemm(session.blas.Get(),
                                CUBLAS_OP_T,
                                CUBLAS_OP_N,
                                static_cast<int>(kk),
                                static_cast<int>(sub_len),
                                params.dim,
                                &neg_two,
                                session.d_centroids.Get(),
                                params.dim,
                                session.d_rows.Get(),
                                params.dim,
                                &zero,
                                session.d_distances.Get(),
                                static_cast<int>(kk)) != CUBLAS_STATUS_SUCCESS) {
                    return false;
                }
                emeans_fused_argmin<<<static_cast<int>(sub_len), kThreads, 0, s>>>(
                    session.d_distances.Get(),
                    static_cast<int>(kk),
                    params.dim,
                    session.d_rows.Get(),
                    session.d_centroids.Get(),
                    session.d_centroid_sqr.Get(),
                    session.d_row_sqr.Get(),
                    session.d_best_idx.Get(),
                    nullptr);

                const int acc_blocks =
                    static_cast<int>((sub_len + kAccumulateWarps - 1) / kAccumulateWarps);
                emeans_accumulate_batch<<<acc_blocks, acc_block, 0, s>>>(
                    session.d_rows.Get(),
                    session.d_best_idx.Get(),
                    sub_len,
                    params.dim,
                    params.k,
                    session.d_batch_sums.Get(),
                    session.d_batch_counts.Get(),
                    session.d_final_sums.Get(),
                    session.d_final_counts.Get(),
                    last_epoch);
            }

            // Update GPU-resident EMA counts (double) and sums (float) in place.
            emeans_ema_update_counts<<<ema_cnt_blocks, kThreads, 0, s>>>(
                session.d_ema_counts.Get(), session.d_batch_counts.Get(), params.k, gamma, alpha);
            emeans_ema_update_sums<<<static_cast<uint32_t>(ema_sum_blocks), kThreads, 0, s>>>(
                session.d_ema_sums.Get(),
                session.d_batch_sums.Get(),
                kd,
                static_cast<float>(gamma),
                static_cast<float>(alpha));

            // Drain stream before next batch overwrites pinned h_rows (and before revival check).
            if (cudaStreamSynchronize(s) != cudaSuccess) {
                return false;
            }

            if ((t + 1) % kRevivalPeriod == 0) {
                if (cudaMemcpy(host_counts.data(),
                               session.d_ema_counts.Get(),
                               k_dbl_bytes,
                               cudaMemcpyDeviceToHost) != cudaSuccess) {
                    return false;
                }
                const double mean = std::accumulate(host_counts.begin(), host_counts.end(), 0.0) /
                                    static_cast<double>(kk);
                bool has_dead = false;
                for (uint64_t j = 0; j < kk; ++j) {
                    if (host_counts[j] < kRevivalThreshold * mean) {
                        has_dead = true;
                        break;
                    }
                }
                if (has_dead) {
                    if (cudaMemcpy(host_sums.data(),
                                   session.d_ema_sums.Get(),
                                   kd_bytes,
                                   cudaMemcpyDeviceToHost) != cudaSuccess) {
                        return false;
                    }
                    if (revive_dead_clusters_host(host_counts, host_sums, params.k, dim, gen)) {
                        ++revivals_executed;
                        if (cudaMemcpyAsync(session.d_ema_counts.Get(),
                                            host_counts.data(),
                                            k_dbl_bytes,
                                            cudaMemcpyHostToDevice,
                                            s) != cudaSuccess ||
                            cudaMemcpyAsync(session.d_ema_sums.Get(),
                                            host_sums.data(),
                                            kd_bytes,
                                            cudaMemcpyHostToDevice,
                                            s) != cudaSuccess) {
                            return false;
                        }
                    }
                }
            }
        }
    }

    // Last-epoch-mean finalization directly on GPU.
    finalize_centroids_and_norms<<<static_cast<uint32_t>(kk), kThreads, 0, s>>>(
        session.d_ema_sums.Get(),
        session.d_ema_counts.Get(),
        session.d_final_sums.Get(),
        session.d_final_counts.Get(),
        params.k,
        params.dim,
        session.d_centroids.Get(),
        session.d_centroid_sqr.Get());

    std::vector<float>& staged_centroids = session.staged_centroids;
    if (cudaMemcpyAsync(staged_centroids.data(),
                        session.d_centroids.Get(),
                        kd_bytes,
                        cudaMemcpyDeviceToHost,
                        s) != cudaSuccess) {
        return false;
    }

    // Final full reassignment reusing the same bounded chunk buffers.
    std::vector<int32_t> staged_labels(count, 0);
    double error_sum = 0.0;
    for (uint64_t off = 0; off < count; off += plan.n_chunk) {
        const uint64_t cur = std::min<uint64_t>(plan.n_chunk, count - off);
        if (cudaStreamSynchronize(s) != cudaSuccess) {
            return false;
        }
        std::copy_n(params.datas + off * dim, cur * dim, session.h_rows.Get());
        if (cudaMemcpyAsync(session.d_rows.Get(),
                            session.h_rows.Get(),
                            cur * dim * sizeof(float),
                            cudaMemcpyHostToDevice,
                            s) != cudaSuccess) {
            return false;
        }
        emeans_row_sqr_norms<<<static_cast<int>(cur), kThreads, 0, s>>>(
            session.d_rows.Get(), params.dim, session.d_row_sqr.Get());
        if (cublasSgemm(session.blas.Get(),
                        CUBLAS_OP_T,
                        CUBLAS_OP_N,
                        static_cast<int>(kk),
                        static_cast<int>(cur),
                        params.dim,
                        &neg_two,
                        session.d_centroids.Get(),
                        params.dim,
                        session.d_rows.Get(),
                        params.dim,
                        &zero,
                        session.d_distances.Get(),
                        static_cast<int>(kk)) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        emeans_fused_argmin<<<static_cast<int>(cur), kThreads, 0, s>>>(session.d_distances.Get(),
                                                                       static_cast<int>(kk),
                                                                       params.dim,
                                                                       session.d_rows.Get(),
                                                                       session.d_centroids.Get(),
                                                                       session.d_centroid_sqr.Get(),
                                                                       session.d_row_sqr.Get(),
                                                                       session.d_best_idx.Get(),
                                                                       session.d_best_val.Get());
        if (cudaMemcpyAsync(session.h_labels.Get(),
                            session.d_best_idx.Get(),
                            cur * sizeof(int32_t),
                            cudaMemcpyDeviceToHost,
                            s) != cudaSuccess ||
            cudaMemcpyAsync(session.h_values.Get(),
                            session.d_best_val.Get(),
                            cur * sizeof(float),
                            cudaMemcpyDeviceToHost,
                            s) != cudaSuccess ||
            cudaStreamSynchronize(s) != cudaSuccess) {
            return false;
        }
        const int32_t* lbl = session.h_labels.Get();
        const float* val = session.h_values.Get();
        for (uint64_t i = 0; i < cur; ++i) {
            staged_labels[off + i] = lbl[i];
            error_sum += static_cast<double>(val[i]);
        }
    }

    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // Atomic hand-off only after the entire GPU pass succeeds.
    std::copy(staged_centroids.begin(), staged_centroids.end(), centroids_out);
    std::copy(staged_labels.begin(), staged_labels.end(), labels_out);
    if (error_out != nullptr) {
        *error_out = error_sum / static_cast<double>(count);
    }
    if (stats_out != nullptr) {
        stats_out->device_peak_bytes = plan.device_bytes;
        stats_out->chunk_rows = plan.n_chunk;
        stats_out->batches_executed = total_updates;
        stats_out->revivals_executed = revivals_executed;
    }
    return true;
}

}  // namespace vsag::gpu
