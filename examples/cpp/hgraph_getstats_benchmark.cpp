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

// Reproducible profiler and benchmark for HGraph::GetStats() (#3390).
// Measures:
//   1. Per-stage breakdown of HGraphAnalyzer metrics (base groundtruth,
//      connected components, degree distribution, duplicate ratio, neighbor
//      recall, quantization error, quantization inversion rate, base search).
//   2. End-to-end HGraph::GetStats() first-call and repeated-call P50/P95
//      latency, process CPU time, and peak temporary allocator memory across
//      small, deleted/duplicate, multi-quantizer, and 1M-scale indexes.
//   3. Normal Build and KnnSearch latency for hot-path non-regression checks.

#include <sys/resource.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "analyzer/hgraph_analyzer.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "vsag/vsag.h"

namespace {

class DeltaTrackingAllocator : public vsag::Allocator {
public:
    explicit DeltaTrackingAllocator(vsag::Allocator* inner) : inner_(inner) {
    }

    std::string
    Name() override {
        return "DeltaTrackingAllocator";
    }

    void
    ResetWindow() {
        std::lock_guard<std::mutex> lock(mu_);
        window_base_ = current_;
        window_peak_ = current_;
    }

    uint64_t
    WindowPeakDeltaBytes() {
        std::lock_guard<std::mutex> lock(mu_);
        return window_peak_ > window_base_ ? (window_peak_ - window_base_) : 0ULL;
    }

    void*
    Allocate(uint64_t size) override {
        void* ptr = inner_->Allocate(size);
        if (ptr != nullptr) {
            std::lock_guard<std::mutex> lock(mu_);
            sizes_[ptr] = size;
            current_ += size;
            if (current_ > window_peak_) {
                window_peak_ = current_;
            }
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
            if (current_ > window_peak_) {
                window_peak_ = current_;
            }
        }
        return next;
    }

private:
    vsag::Allocator* inner_;
    std::mutex mu_;
    std::unordered_map<void*, uint64_t> sizes_;
    uint64_t current_{0};
    uint64_t window_base_{0};
    uint64_t window_peak_{0};
};

double
now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

double
proc_cpu_ms() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    const double user_ms = ru.ru_utime.tv_sec * 1000.0 + ru.ru_utime.tv_usec / 1000.0;
    const double sys_ms = ru.ru_stime.tv_sec * 1000.0 + ru.ru_stime.tv_usec / 1000.0;
    return user_ms + sys_ms;
}

double
percentile(std::vector<double> vals, double p) {
    if (vals.empty()) {
        return 0.0;
    }
    std::sort(vals.begin(), vals.end());
    const double idx = p * static_cast<double>(vals.size() - 1);
    const auto lo = static_cast<size_t>(std::floor(idx));
    const auto hi = static_cast<size_t>(std::ceil(idx));
    const double frac = idx - static_cast<double>(lo);
    return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

std::vector<float>
make_vectors(uint64_t n, int32_t dim, uint32_t seed, uint64_t dup_count = 0) {
    std::vector<float> data(n * static_cast<uint64_t>(dim));
#pragma omp parallel for schedule(static)
    for (uint64_t i = 0; i < n; ++i) {
        const uint64_t src_i = (dup_count > 0 && i >= n - dup_count) ? (i % dup_count) : i;
        uint64_t state = static_cast<uint64_t>(seed) * 6364136223846793005ULL + src_i + 1ULL;
        float* dst = data.data() + i * static_cast<uint64_t>(dim);
        for (int32_t d = 0; d < dim; ++d) {
            state = state * 6364136223846793005ULL + 1442695040888963407ULL;
            const float u =
                static_cast<float>((state >> 40) & 0xFFFFFFU) / static_cast<float>(1U << 24);
            dst[d] = u - 0.5F;
        }
    }
    return data;
}

struct Scenario {
    std::string label;
    uint64_t n;
    int32_t dim;
    std::string quant;
    bool use_reorder;
    bool support_dup;
    uint64_t dup_count;
    uint64_t del_count;
    int repeats;
    int build_threads;
    bool profile_stages;
    std::string graph_type;
};

void
run_scenario(const Scenario& sc) {
    std::cout << "\n=== Scenario: " << sc.label << " (N=" << sc.n << ", D=" << sc.dim
              << ", quant=" << sc.quant << ", reorder=" << (sc.use_reorder ? "true" : "false")
              << ", support_dup=" << (sc.support_dup ? "true" : "false") << ", dup=" << sc.dup_count
              << ", del=" << sc.del_count << ") ===" << std::endl;

    auto vectors = make_vectors(sc.n, sc.dim, 42, sc.dup_count);
    std::vector<int64_t> ids(sc.n);
    std::iota(ids.begin(), ids.end(), 0);

    auto base_alloc = vsag::SafeAllocator::FactoryDefaultAllocator();
    DeltaTrackingAllocator tracker(base_alloc.get());

    nlohmann::json params = {
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", sc.dim},
        {"index_param",
         {
             {"max_degree", 32},
             {"ef_construction", 100},
             {"base_quantization_type", sc.quant},
             {"use_reorder", sc.use_reorder},
             {"support_duplicate", sc.support_dup},
             {"build_thread_count", sc.build_threads},
             {"graph_type", sc.graph_type},
         }},
    };
    if (sc.use_reorder) {
        params["index_param"]["precise_quantization_type"] = "fp32";
    }

    auto parsed = vsag::JsonType::Parse(params.dump());
    auto tracker_sp = std::shared_ptr<vsag::Allocator>(&tracker, [](vsag::Allocator*) {});
    auto pool =
        std::make_shared<vsag::SafeThreadPool>(new vsag::DefaultThreadPool(sc.build_threads), true);
    auto resource = std::make_shared<vsag::Resource>(tracker_sp, pool);
    auto common_param = vsag::IndexCommonParam::CheckAndCreate(parsed, resource);
    auto hgraph_param =
        vsag::HGraph::CheckAndMappingExternalParam(parsed["index_param"], common_param);
    auto hgraph = std::make_shared<vsag::HGraph>(hgraph_param, common_param);
    hgraph->InitFeatures();

    auto base = vsag::Dataset::Make()
                    ->NumElements(static_cast<int64_t>(sc.n))
                    ->Dim(sc.dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    const double tb0 = now_ms();
    hgraph->Build(base);
    const double tb1 = now_ms();
    if (sc.del_count > 0) {
        std::vector<int64_t> del_ids;
        del_ids.reserve(sc.del_count);
        for (uint64_t i = 0; i < sc.del_count; ++i) {
            del_ids.push_back(static_cast<int64_t>((i * 7) % sc.n));
        }
        hgraph->Remove(del_ids);
    }

    // Normal KnnSearch baseline (100 queries).
    const int nq = 100;
    const double ts0 = now_ms();
    for (int q = 0; q < nq; ++q) {
        auto qds = vsag::Dataset::Make()
                       ->NumElements(1)
                       ->Dim(sc.dim)
                       ->Float32Vectors(vectors.data() + static_cast<uint64_t>(q) * sc.dim)
                       ->Owner(false);
        auto res = hgraph->KnnSearch(qds, 10, R"({"hgraph": {"ef_search": 100}})", nullptr);
        if (res == nullptr) {
            std::cerr << "KnnSearch failed\n";
            return;
        }
    }
    const double ts1 = now_ms();
    std::cout << "Build: " << (tb1 - tb0) << " ms | Normal KnnSearch(100q): " << (ts1 - ts0)
              << " ms (" << ((ts1 - ts0) / nq) << " ms/q)" << std::endl;

    if (sc.profile_stages) {
        vsag::AnalyzerParam ap(&tracker);
        ap.topk = 100;
        ap.base_sample_size = std::min<uint64_t>(10, sc.n);
        ap.search_params = R"({"hgraph": {"ef_search": 100}})";
        vsag::HGraphAnalyzer analyzer(hgraph.get(), ap);
        double t0 = now_ms();
        auto avg_d = analyzer.GetBaseAvgDistance();
        double t1 = now_ms();
        auto comps = analyzer.GetComponentCount();
        double t2 = now_ms();
        auto deg = analyzer.GetDegreeDistribution();
        double t3 = now_ms();
        auto dup_r = analyzer.GetDuplicateRatio();
        double t4 = now_ms();
        auto nb_r = analyzer.GetNeighborRecall();
        double t5 = now_ms();
        auto q_err = analyzer.GetQuantizationError(ap.search_params);
        double t6 = now_ms();
        auto q_inv = analyzer.GetQuantizationInversionRatio(ap.search_params);
        double t7 = now_ms();
        auto rec = analyzer.GetBaseSearchRecall(ap.search_params);
        double t8 = now_ms();
        (void)avg_d;
        (void)comps;
        (void)deg;
        (void)dup_r;
        (void)nb_r;
        (void)q_err;
        (void)q_inv;
        (void)rec;
        std::cout << "Stage profile (ms): groundtruth+avg_dist=" << (t1 - t0)
                  << " | components=" << (t2 - t1) << " | degree_dist=" << (t3 - t2)
                  << " | duplicate_ratio=" << (t4 - t3) << " | neighbor_recall=" << (t5 - t4)
                  << " | quant_err(+search)=" << (t6 - t5) << " | quant_inv=" << (t7 - t6)
                  << " | search_recall=" << (t8 - t7) << " | total=" << (t8 - t0) << std::endl;
    }

    // End-to-end HGraph::GetStats() first-call and repeated-call timing + CPU + temp peak memory.
    std::vector<double> wall_ms;
    std::vector<double> cpu_ms;
    uint64_t max_temp_bytes = 0;
    std::string last_json;
    for (int r = 0; r < sc.repeats; ++r) {
        tracker.ResetWindow();
        const double c0 = proc_cpu_ms();
        const double t0 = now_ms();
        last_json = hgraph->GetStats();
        const double t1 = now_ms();
        const double c1 = proc_cpu_ms();
        wall_ms.push_back(t1 - t0);
        cpu_ms.push_back(c1 - c0);
        max_temp_bytes = std::max(max_temp_bytes, tracker.WindowPeakDeltaBytes());
    }
    std::vector<double> rep_wall(wall_ms.begin() + 1, wall_ms.end());
    std::cout << "GetStats first=" << wall_ms[0] << " ms (cpu=" << cpu_ms[0] << " ms)"
              << " | all P50=" << percentile(wall_ms, 0.50)
              << " ms, P95=" << percentile(wall_ms, 0.95) << " ms"
              << " | repeat P50=" << (rep_wall.empty() ? wall_ms[0] : percentile(rep_wall, 0.50))
              << " ms | avg_cpu="
              << (std::accumulate(cpu_ms.begin(), cpu_ms.end(), 0.0) / cpu_ms.size()) << " ms"
              << " | peak_temp_mem=" << (static_cast<double>(max_temp_bytes) / (1024.0 * 1024.0))
              << " MiB" << std::endl;

    auto j = nlohmann::json::parse(last_json);
    std::cout << "Stats summary: total=" << j.value("total_count", 0)
              << " deleted=" << j.value("deleted_count", 0)
              << " cc=" << j.value("connect_components", 0)
              << " max_cc=" << j.value("maximal_component_size", 0)
              << " avg_deg=" << j.value("average_degree", 0.0)
              << " dup_ratio=" << j.value("duplicate_ratio", 0.0)
              << " avg_dist=" << j.value("avg_distance_base", 0.0)
              << " nb_rec=" << j.value("proximity_recall_neighbor", 0.0)
              << " q_err=" << j.value("quantization_bias_ratio", 0.0)
              << " q_inv=" << j.value("quantization_inversion_count_rate", 0.0)
              << " rec_base=" << j.value("recall_base", 0.0) << std::endl;
}

}  // namespace

int
main(int argc, char** argv) {
    vsag::init();
    int threads = 16;
    bool run_1m = true;
    if (argc > 1) {
        threads = std::atoi(argv[1]);
    }
    if (argc > 2 && std::string(argv[2]) == "--no-1m") {
        run_1m = false;
    }
    vsag::Options::Instance().set_num_threads_building(threads);
    std::cout << std::fixed << std::setprecision(3);
    std::cout << "Configured num_threads_building=" << threads << std::endl;

    std::vector<Scenario> scenarios = {
        {"small_fp32", 20000, 128, "fp32", false, false, 0, 0, 5, threads, true, "nsw"},
        {"small_sq8_reorder", 20000, 128, "sq8", true, false, 0, 0, 5, threads, true, "pipnn"},
        {"del_dup_nosupport",
         50000,
         128,
         "sq8",
         true,
         false,
         2500,
         2500,
         5,
         threads,
         true,
         "pipnn"},
        {"del_dup_support", 50000, 128, "fp16", true, true, 2500, 2500, 5, threads, true, "nsw"},
    };
    const bool only_1m_sq8 = (argc > 2 && std::string(argv[2]) == "--only-1m-sq8");
    if (only_1m_sq8) {
        scenarios.clear();
        scenarios.push_back(
            {"1M_sq8_reorder", 1000000, 128, "sq8", true, false, 0, 0, 5, threads, true, "pipnn"});
    } else if (run_1m) {
        scenarios.push_back(
            {"1M_sq8_reorder", 1000000, 128, "sq8", true, false, 0, 0, 5, threads, true, "pipnn"});
        scenarios.push_back({"1M_fp32_del_dup",
                             1000000,
                             128,
                             "fp32",
                             false,
                             false,
                             10000,
                             10000,
                             5,
                             threads,
                             true,
                             "pipnn"});
    }
    for (const auto& sc : scenarios) {
        run_scenario(sc);
    }
    return 0;
}
