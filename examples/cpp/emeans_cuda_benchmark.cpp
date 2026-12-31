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

// Reproducible end-to-end benchmark for the optional FP32 CUDA E-Means backend (#3393).
// Measures FULL training time (seeding, shuffle/batch gather, H2D/D2H, EMA, revival,
// last-epoch finalization, and final full assignment), host allocator peak memory,
// device working-set peak, clustering MSE, and downstream IVF Recall@10.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/e_means_cluster.h"
#include "simd/fp32_simd.h"

namespace {

class TrackingAllocator : public vsag::Allocator {
public:
    explicit TrackingAllocator(vsag::Allocator* inner) : inner_(inner) {
    }

    std::string
    Name() override {
        return "TrackingAllocator";
    }

    void*
    Allocate(uint64_t size) override {
        void* ptr = inner_->Allocate(size);
        if (ptr != nullptr) {
            std::lock_guard<std::mutex> lock(mu_);
            sizes_[ptr] = size;
            current_ += size;
            peak_ = std::max(peak_, current_);
        }
        return ptr;
    }

    void
    Deallocate(void* p) override {
        if (p == nullptr) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            auto it = sizes_.find(p);
            if (it != sizes_.end()) {
                current_ -= it->second;
                sizes_.erase(it);
            }
        }
        inner_->Deallocate(p);
    }

    void*
    Reallocate(void* p, uint64_t size) override {
        void* next = inner_->Reallocate(p, size);
        if (next != nullptr) {
            std::lock_guard<std::mutex> lock(mu_);
            if (p != nullptr) {
                auto it = sizes_.find(p);
                if (it != sizes_.end()) {
                    current_ -= it->second;
                    sizes_.erase(it);
                }
            }
            sizes_[next] = size;
            current_ += size;
            peak_ = std::max(peak_, current_);
        }
        return next;
    }

    uint64_t
    PeakBytes() const {
        return peak_;
    }

private:
    vsag::Allocator* inner_;
    std::mutex mu_;
    std::unordered_map<void*, uint64_t> sizes_;
    uint64_t current_{0};
    uint64_t peak_{0};
};

std::vector<float>
make_clustered_data(
    uint64_t n, int32_t dim, uint32_t num_modes, uint32_t seed, float offset = 0.0F) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center_dist(-2.0F, 2.0F);
    std::vector<float> modes(static_cast<uint64_t>(num_modes) * static_cast<uint64_t>(dim));
    for (auto& v : modes) {
        v = center_dist(rng);
    }
    std::vector<float> data(n * static_cast<uint64_t>(dim));
#pragma omp parallel for schedule(static)
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t state = static_cast<uint64_t>(seed) * 6364136223846793005ULL + i + 1ULL;
        const uint64_t m = i % num_modes;
        const float* src = modes.data() + m * static_cast<uint64_t>(dim);
        float* dst = data.data() + i * static_cast<uint64_t>(dim);
        for (int32_t d = 0; d < dim; ++d) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const float u =
                static_cast<float>((state >> 40) & 0xFFFFFFU) / static_cast<float>(1U << 24);
            dst[d] = src[d] + offset + (u - 0.5F) * 1.2F;
        }
    }
    return data;
}

double
eval_ivf_recall10(const float* base,
                  uint64_t n,
                  int32_t dim,
                  const float* centroids,
                  const vsag::Vector<int>& assignments,
                  uint32_t k,
                  const float* queries,
                  uint64_t num_queries,
                  uint32_t nprobe,
                  uint32_t topk) {
    std::vector<std::vector<uint64_t>> inverted(k);
    for (uint64_t i = 0; i < n; ++i) {
        inverted[static_cast<uint64_t>(assignments[i])].push_back(i);
    }
    uint64_t total_hits = 0;
    for (uint64_t q = 0; q < num_queries; ++q) {
        const float* qv = queries + q * static_cast<uint64_t>(dim);
        std::priority_queue<std::pair<float, uint64_t>> gt_heap;
        for (uint64_t i = 0; i < n; ++i) {
            float d = vsag::FP32ComputeL2Sqr(qv, base + i * static_cast<uint64_t>(dim), dim);
            if (gt_heap.size() < topk) {
                gt_heap.emplace(d, i);
            } else if (d < gt_heap.top().first) {
                gt_heap.pop();
                gt_heap.emplace(d, i);
            }
        }
        std::vector<uint64_t> gt_ids;
        gt_ids.reserve(topk);
        while (!gt_heap.empty()) {
            gt_ids.push_back(gt_heap.top().second);
            gt_heap.pop();
        }
        std::sort(gt_ids.begin(), gt_ids.end());

        std::vector<std::pair<float, uint32_t>> c_dists(k);
        for (uint32_t c = 0; c < k; ++c) {
            c_dists[c] = {
                vsag::FP32ComputeL2Sqr(qv, centroids + static_cast<uint64_t>(c) * dim, dim), c};
        }
        std::partial_sort(c_dists.begin(), c_dists.begin() + nprobe, c_dists.end());
        std::priority_queue<std::pair<float, uint64_t>> ivf_heap;
        for (uint32_t p = 0; p < nprobe; ++p) {
            for (uint64_t idx : inverted[c_dists[p].second]) {
                float d = vsag::FP32ComputeL2Sqr(qv, base + idx * static_cast<uint64_t>(dim), dim);
                if (ivf_heap.size() < topk) {
                    ivf_heap.emplace(d, idx);
                } else if (d < ivf_heap.top().first) {
                    ivf_heap.pop();
                    ivf_heap.emplace(d, idx);
                }
            }
        }
        while (!ivf_heap.empty()) {
            if (std::binary_search(gt_ids.begin(), gt_ids.end(), ivf_heap.top().second)) {
                ++total_hits;
            }
            ivf_heap.pop();
        }
    }
    return static_cast<double>(total_hits) / static_cast<double>(num_queries * topk);
}

}  // namespace

int
main() {
    auto base_alloc = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto pool = std::make_shared<vsag::SafeThreadPool>(new vsag::DefaultThreadPool(16), true);
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "CUDA available: " << (vsag::gpu::CudaAvailable() ? "YES" : "NO") << std::endl;

    // Warm up CUDA context once on device 0 so steady-state runs are cleanly comparable.
    if (vsag::gpu::CudaAvailable()) {
        auto warm = make_clustered_data(4096, 64, 16, 1);
        vsag::KMeansGpuConfig cfg;
        cfg.enabled = true;
        cfg.device_id = 0;
        cfg.min_work_threshold = 1;
        vsag::EMeansCluster em(64, base_alloc.get(), pool, cfg);
        em.Run(16, warm.data(), 4096, 1, nullptr, 1U, 1024);
    }

    struct Config {
        uint64_t n;
        int32_t dim;
        uint32_t k;
        uint64_t batch_size;
        uint64_t gpu_budget;
        int epochs;
        int repeats;
        float offset{0.0F};
    };
    const std::vector<Config> configs = {
        {16384, 128, 64, 0, 0, 3, 2},               // small: stays on CPU (default threshold)
        {100000, 128, 512, 0, 0, 3, 3},             // medium 128D
        {250000, 128, 1024, 16384, 0, 3, 3, 0.0F},  // 250K 128D K=1024 B=16384 (centered)
        {250000,
         128,
         1024,
         16384,
         0,
         3,
         3,
         5.0F},  // 250K 128D K=1024 B=16384 (uncentered, ||c||^2~3.5e3)
        {250000, 128, 1024, 32768, 0, 3, 3},         // 250K 128D K=1024 B=32768
        {250000, 768, 512, 0, 0, 3, 3},              // 250K 768D K=512
        {1000000, 128, 1024, 0, 0, 3, 3},            // 1M 128D K=1024 default budget
        {1000000, 128, 1024, 0, 64ULL << 20, 3, 2},  // 1M 128D K=1024 tight 64 MiB budget
        {1000000, 128, 4096, 0, 0, 3, 2},            // 1M 128D K=4096
        {1000000, 768, 512, 0, 0, 3, 2},             // 1M 768D K=512
    };

    std::cout << "=== 1. End-to-End CPU (16T AMX/OpenBLAS) vs CUDA (H100) E-Means ===" << std::endl;
    for (const auto& cfg : configs) {
        auto data =
            make_clustered_data(cfg.n, cfg.dim, std::min<uint32_t>(cfg.k, 128), 42, cfg.offset);
        double cpu_sum = 0.0;
        double gpu_sum = 0.0;
        double cpu_err = 0.0;
        double gpu_err = 0.0;
        uint64_t cpu_host_peak = 0;
        uint64_t gpu_host_peak = 0;
        uint64_t gpu_dev_peak = 0;
        uint64_t gpu_chunk = 0;
        bool used_gpu = false;

        for (int r = 0; r < cfg.repeats; ++r) {
            const uint32_t seed = 100U + static_cast<uint32_t>(r);
            {
                TrackingAllocator tr(base_alloc.get());
                vsag::EMeansCluster em(cfg.dim, &tr, pool);
                auto t0 = std::chrono::steady_clock::now();
                auto lbl =
                    em.Run(cfg.k, data.data(), cfg.n, cfg.epochs, &cpu_err, seed, cfg.batch_size);
                auto t1 = std::chrono::steady_clock::now();
                cpu_sum += std::chrono::duration<double>(t1 - t0).count();
                cpu_host_peak = std::max(cpu_host_peak, tr.PeakBytes());
            }
            {
                TrackingAllocator tr(base_alloc.get());
                vsag::KMeansGpuConfig gcfg;
                gcfg.enabled = true;
                gcfg.device_id = 0;
                gcfg.memory_budget = cfg.gpu_budget;
                vsag::EMeansCluster em(cfg.dim, &tr, pool, gcfg);
                auto t0 = std::chrono::steady_clock::now();
                auto lbl =
                    em.Run(cfg.k, data.data(), cfg.n, cfg.epochs, &gpu_err, seed, cfg.batch_size);
                auto t1 = std::chrono::steady_clock::now();
                gpu_sum += std::chrono::duration<double>(t1 - t0).count();
                gpu_host_peak = std::max(gpu_host_peak, tr.PeakBytes());
                used_gpu = em.LastRunUsedGpu();
                gpu_dev_peak = em.LastGpuStats().device_peak_bytes;
                gpu_chunk = em.LastGpuStats().chunk_rows;
            }
        }
        const double t_cpu = cpu_sum / cfg.repeats;
        const double t_gpu = gpu_sum / cfg.repeats;
        const double speedup = t_cpu / std::max(t_gpu, 1e-9);
        const double rel_mse = std::abs(gpu_err - cpu_err) / std::max(1.0, std::abs(cpu_err));
        std::cout << "N=" << cfg.n << " D=" << cfg.dim << " K=" << cfg.k << " B=" << cfg.batch_size
                  << " offset=" << cfg.offset << " budget=" << (cfg.gpu_budget >> 20) << "MiB"
                  << " | used_gpu=" << (used_gpu ? "Y" : "N") << " | CPU=" << t_cpu
                  << "s (MSE=" << cpu_err
                  << ", host_peak=" << (static_cast<double>(cpu_host_peak) / (1024.0 * 1024.0))
                  << "MiB)"
                  << " | GPU=" << t_gpu << "s (MSE=" << gpu_err << ", rel_diff=" << rel_mse
                  << ", host_peak=" << (static_cast<double>(gpu_host_peak) / (1024.0 * 1024.0))
                  << "MiB, dev_peak=" << (static_cast<double>(gpu_dev_peak) / (1024.0 * 1024.0))
                  << "MiB, chunk=" << gpu_chunk << ")"
                  << " | speedup=" << speedup << "x" << std::endl;
    }

    std::cout << "\n=== 2. Downstream IVF Recall@10 (N=100000, D=128, K=512, nprobe=16, Q=200) ==="
              << std::endl;
    {
        constexpr uint64_t n = 100000;
        constexpr int32_t dim = 128;
        constexpr uint32_t k = 512;
        constexpr uint64_t nq = 200;
        auto data = make_clustered_data(n + nq, dim, 64, 77);
        const float* queries = data.data() + n * static_cast<uint64_t>(dim);

        vsag::EMeansCluster em_cpu(dim, base_alloc.get(), pool);
        double mse_cpu = 0.0;
        auto lbl_cpu = em_cpu.Run(k, data.data(), n, 3, &mse_cpu, 42U);
        double rec_cpu = eval_ivf_recall10(
            data.data(), n, dim, em_cpu.k_centroids_, lbl_cpu, k, queries, nq, 16, 10);

        vsag::KMeansGpuConfig gcfg;
        gcfg.enabled = true;
        gcfg.device_id = 0;
        vsag::EMeansCluster em_gpu(dim, base_alloc.get(), pool, gcfg);
        double mse_gpu = 0.0;
        auto lbl_gpu = em_gpu.Run(k, data.data(), n, 3, &mse_gpu, 42U);
        double rec_gpu = eval_ivf_recall10(
            data.data(), n, dim, em_gpu.k_centroids_, lbl_gpu, k, queries, nq, 16, 10);

        std::cout << "CPU E-Means: MSE=" << mse_cpu << ", IVF Recall@10=" << rec_cpu << std::endl;
        std::cout << "GPU E-Means (used_gpu=" << (em_gpu.LastRunUsedGpu() ? "Y" : "N")
                  << "): MSE=" << mse_gpu << ", IVF Recall@10=" << rec_gpu << std::endl;
    }
    return 0;
}
