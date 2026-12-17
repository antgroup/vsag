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

// Reproducible benchmark for bounded-memory FP16 mixed-precision E-Means (#3389).
// Measures:
//   1. FP32 vs Decoded-FP32 vs RunFP16 training time (mean +- std over repeats),
//      clustering MSE, max centroid diff, and allocator peak memory across two
//      dimensions (128, 768), two center counts (256, 1024), and million-scale N.
//   2. Fixed workspace budget (64 MiB) scaling across N = 100K..1M to verify
//      bounded conversion+distance scratch separately from O(N) order/labels.
//   3. Downstream IVF-style nearest-centroid partition Recall@10 under identical
//      nprobe/epochs/seed for FP32 vs FP16 E-Means centroids.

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
#include "impl/cluster/nearest_centroid_assign.h"
#include "simd/fp16_simd.h"
#include "simd/fp32_simd.h"
#include "utils/half_input.h"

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
            peak_ = std::max<uint64_t>(peak_, current_);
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
            peak_ = std::max<uint64_t>(peak_, current_);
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

struct Stat {
    double mean{0.0};
    double stddev{0.0};
};

Stat
summarize(const std::vector<double>& vals) {
    double m = std::accumulate(vals.begin(), vals.end(), 0.0) / static_cast<double>(vals.size());
    double var = 0.0;
    for (double v : vals) {
        var += (v - m) * (v - m);
    }
    var /= static_cast<double>(vals.size());
    return {m, std::sqrt(var)};
}

std::vector<float>
make_clustered_data(uint64_t n, int32_t dim, uint32_t num_modes, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> center_dist(-2.0F, 2.0F);
    std::normal_distribution<float> noise(0.0F, 0.35F);
    std::vector<float> modes(static_cast<uint64_t>(num_modes) * static_cast<uint64_t>(dim));
    for (auto& v : modes) {
        v = center_dist(rng);
    }
    std::vector<float> data(n * static_cast<uint64_t>(dim));
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t m = i % num_modes;
        const float* src = modes.data() + m * static_cast<uint64_t>(dim);
        float* dst = data.data() + i * static_cast<uint64_t>(dim);
        for (int32_t d = 0; d < dim; ++d) {
            dst[d] = src[d] + noise(rng);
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
        // Exact topk groundtruth.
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

        // Probe nearest nprobe centroids.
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
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    std::cout << std::fixed << std::setprecision(4);

    struct Config {
        uint64_t n;
        int32_t dim;
        uint32_t k;
        int epochs;
        int repeats;
    };
    const std::vector<Config> configs = {
        {100000, 128, 256, 3, 3},
        {100000, 768, 256, 3, 3},
        {100000, 128, 1024, 3, 3},
        {1000000, 128, 1024, 3, 3},
        {1000000, 768, 256, 3, 3},
    };

    std::cout << "=== 1. Multi-Scale FP32 vs Decoded-FP32 vs RunFP16 Benchmark ===\n";
    for (const auto& cfg : configs) {
        auto fp32 = make_clustered_data(cfg.n, cfg.dim, std::min<uint32_t>(cfg.k, 128), 42);
        std::vector<uint16_t> fp16(fp32.size());
        std::vector<float> decoded(fp32.size());
        for (uint64_t i = 0; i < fp32.size(); ++i) {
            fp16[i] = vsag::generic::FloatToFP16(fp32[i]);
            decoded[i] = vsag::half_input::FP16ToFloat(fp16[i]);
        }

        std::vector<double> t_fp32, t_dec, t_fp16;
        double err_fp32 = 0, err_dec = 0, err_fp16 = 0;
        uint64_t peak_fp32 = 0, peak_fp16 = 0;
        float max_c_diff = 0.0F;

        for (int r = 0; r < cfg.repeats; ++r) {
            const uint32_t seed = 100U + static_cast<uint32_t>(r);
            {
                TrackingAllocator tr(base_alloc.get());
                vsag::EMeansCluster em(cfg.dim, &tr, pool);
                auto t0 = std::chrono::steady_clock::now();
                auto lbl = em.Run(cfg.k, fp32.data(), cfg.n, cfg.epochs, &err_fp32, seed);
                auto t1 = std::chrono::steady_clock::now();
                t_fp32.push_back(std::chrono::duration<double>(t1 - t0).count());
                peak_fp32 = std::max(peak_fp32, tr.PeakBytes());
            }
            std::vector<float> dec_centroids(static_cast<uint64_t>(cfg.k) * cfg.dim);
            {
                TrackingAllocator tr(base_alloc.get());
                vsag::EMeansCluster em(cfg.dim, &tr, pool);
                auto t0 = std::chrono::steady_clock::now();
                auto lbl = em.Run(cfg.k, decoded.data(), cfg.n, cfg.epochs, &err_dec, seed);
                auto t1 = std::chrono::steady_clock::now();
                t_dec.push_back(std::chrono::duration<double>(t1 - t0).count());
                std::copy(
                    em.k_centroids_, em.k_centroids_ + dec_centroids.size(), dec_centroids.begin());
            }
            {
                TrackingAllocator tr(base_alloc.get());
                vsag::EMeansCluster em(cfg.dim, &tr, pool);
                auto t0 = std::chrono::steady_clock::now();
                auto lbl = em.RunFP16(cfg.k, fp16.data(), cfg.n, cfg.epochs, &err_fp16, seed);
                auto t1 = std::chrono::steady_clock::now();
                t_fp16.push_back(std::chrono::duration<double>(t1 - t0).count());
                peak_fp16 = std::max(peak_fp16, tr.PeakBytes());
                for (uint64_t i = 0; i < dec_centroids.size(); ++i) {
                    max_c_diff =
                        std::max(max_c_diff, std::abs(em.k_centroids_[i] - dec_centroids[i]));
                }
            }
        }
        auto s_fp32 = summarize(t_fp32);
        auto s_dec = summarize(t_dec);
        auto s_fp16 = summarize(t_fp16);
        const auto ws = vsag::EMeansCluster::PlanMixedPrecisionWorkspace(cfg.n, cfg.k, cfg.dim);
        const double input_fp32_mb =
            static_cast<double>(cfg.n * static_cast<uint64_t>(cfg.dim) * 4ULL) / (1024.0 * 1024.0);
        const double input_fp16_mb = input_fp32_mb / 2.0;
        const double on_mb = static_cast<double>(cfg.n * 16ULL) / (1024.0 * 1024.0);
        std::cout << "N=" << cfg.n << " D=" << cfg.dim << " K=" << cfg.k
                  << " | FP32: " << s_fp32.mean << "+-" << s_fp32.stddev << "s (MSE=" << err_fp32
                  << ", input=" << input_fp32_mb << "MiB, alloc_peak="
                  << (static_cast<double>(peak_fp32) / (1024.0 * 1024.0)) << "MiB)"
                  << " | DecFP32: " << s_dec.mean << "+-" << s_dec.stddev << "s (MSE=" << err_dec
                  << ")"
                  << " | RunFP16: " << s_fp16.mean << "+-" << s_fp16.stddev
                  << "s (MSE=" << err_fp16 << ", max_c_diff=" << max_c_diff
                  << ", input=" << input_fp16_mb << "MiB, scratch="
                  << (static_cast<double>(ws.total_scratch_bytes) / (1024.0 * 1024.0))
                  << "MiB, O(N)_meta=" << on_mb << "MiB, alloc_peak="
                  << (static_cast<double>(peak_fp16) / (1024.0 * 1024.0)) << "MiB)\n";
    }

    std::cout << "\n=== 2. Fixed Workspace Budget (64 MiB) Scaling With N (D=128, K=512) ===\n";
    constexpr uint64_t fixed_budget = 64ULL << 20;
    for (uint64_t n : {100000ULL, 250000ULL, 500000ULL, 1000000ULL}) {
        std::vector<uint16_t> fp16(n * 128ULL, vsag::generic::FloatToFP16(0.5F));
        TrackingAllocator tr(base_alloc.get());
        vsag::EMeansCluster em(128, &tr, pool);
        const auto ws = vsag::EMeansCluster::PlanMixedPrecisionWorkspace(n, 512, 128, fixed_budget);
        auto t0 = std::chrono::steady_clock::now();
        auto lbl = em.RunFP16(512, fp16.data(), n, 3, nullptr, 42U, 0, 0.0, fixed_budget);
        auto t1 = std::chrono::steady_clock::now();
        const double on_mb = static_cast<double>(n * 16ULL) / (1024.0 * 1024.0);
        const double peak_mb = static_cast<double>(tr.PeakBytes()) / (1024.0 * 1024.0);
        const double non_on_mb = peak_mb - on_mb;
        std::cout << "N=" << n << " | time=" << std::chrono::duration<double>(t1 - t0).count()
                  << "s | chunk_rows=" << ws.chunk_rows
                  << " | planned_scratch="
                  << (static_cast<double>(ws.total_scratch_bytes) / (1024.0 * 1024.0))
                  << "MiB | O(N)_order+labels=" << on_mb << "MiB | alloc_peak=" << peak_mb
                  << "MiB | non_O(N)_peak=" << non_on_mb << "MiB\n";
    }

    std::cout << "\n=== 3. Downstream IVF Recall@10 "
              << "(N=100000, D=128, K=256, nprobe=16, Q=200) ===\n";
    {
        constexpr uint64_t n = 100000;
        constexpr int32_t dim = 128;
        constexpr uint32_t k = 256;
        constexpr uint64_t nq = 200;
        auto fp32 = make_clustered_data(n + nq, dim, 64, 77);
        const float* queries = fp32.data() + n * static_cast<uint64_t>(dim);
        std::vector<uint16_t> fp16(n * static_cast<uint64_t>(dim));
        for (uint64_t i = 0; i < fp16.size(); ++i) {
            fp16[i] = vsag::generic::FloatToFP16(fp32[i]);
        }
        vsag::EMeansCluster em_fp32(dim, base_alloc.get(), pool);
        double mse_fp32 = 0.0;
        auto lbl_fp32 = em_fp32.Run(k, fp32.data(), n, 3, &mse_fp32, 42U);
        double rec_fp32 = eval_ivf_recall10(
            fp32.data(), n, dim, em_fp32.k_centroids_, lbl_fp32, k, queries, nq, 16, 10);

        vsag::EMeansCluster em_fp16(dim, base_alloc.get(), pool);
        double mse_fp16 = 0.0;
        auto lbl_fp16 = em_fp16.RunFP16(k, fp16.data(), n, 3, &mse_fp16, 42U);
        double rec_fp16 = eval_ivf_recall10(
            fp32.data(), n, dim, em_fp16.k_centroids_, lbl_fp16, k, queries, nq, 16, 10);

        std::cout << "FP32 E-Means: MSE=" << mse_fp32 << ", IVF Recall@10=" << rec_fp32 << "\n";
        std::cout << "FP16 E-Means: MSE=" << mse_fp16 << ", IVF Recall@10=" << rec_fp16 << "\n";
    }
    return 0;
}
