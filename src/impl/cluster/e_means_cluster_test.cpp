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
#include <catch2/catch_approx.hpp>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <random>
#include <unordered_map>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "kmeans_cluster.h"
#include "nearest_centroid_assign.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "unittest.h"
#include "utils/half_input.h"
#include "vsag_exception.h"

namespace {

// Gaussian blobs around well-separated centers.
std::vector<float>
generate_blobs(uint32_t k, uint32_t dim, uint64_t count, std::vector<int>& truth) {
    std::mt19937 gen(42);
    std::normal_distribution<float> noise(0.0F, 0.05F);
    std::uniform_real_distribution<float> center(-10.0F, 10.0F);
    std::vector<float> centers(static_cast<uint64_t>(k) * dim);
    for (auto& c : centers) {
        c = center(gen);
    }
    std::vector<float> data(count * dim);
    truth.assign(count, 0);
    for (uint64_t i = 0; i < count; ++i) {
        truth[i] = static_cast<int>(i % k);
        for (uint32_t d = 0; d < dim; ++d) {
            data[i * dim + d] = centers[static_cast<uint64_t>(truth[i]) * dim + d] + noise(gen);
        }
    }
    return data;
}

}  // namespace

// Over-clustering well-separated blobs: with random seeding a blob can still
// end up without a centroid, so require that some seed splits no label across
// two blobs and reaches a noise-level error.
TEST_CASE("EMeans Separates Distinct Blobs", "[ut][EMeansCluster]") {
    const uint32_t blobs = 8;
    const uint32_t k = 32;
    const uint32_t dim = 32;
    const uint64_t count = 8192;
    std::vector<int> truth;
    auto data = generate_blobs(blobs, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    bool pure = false;
    for (uint32_t seed = 1; seed <= 8 && not pure; ++seed) {
        vsag::EMeansCluster cluster(dim, allocator.get());
        double err = 0;
        auto labels = cluster.Run(k, data.data(), count, 5, &err, seed);
        REQUIRE(labels.size() == count);

        std::vector<int> owner(k, -1);
        bool ok = true;
        for (uint64_t i = 0; i < count && ok; ++i) {
            auto& o = owner[labels[i]];
            if (o < 0) {
                o = truth[i];
            }
            ok = o == truth[i];
        }
        if (ok) {
            REQUIRE(err < 2.0 * dim * 0.05 * 0.05 * 4.0);
            pure = true;
        }
    }
    REQUIRE(pure);
}

TEST_CASE("EMeans Is Deterministic For A Fixed Seed", "[ut][EMeansCluster]") {
    const uint32_t k = 8;
    const uint32_t dim = 16;
    const uint64_t count = 2048;
    std::vector<int> truth;
    auto data = generate_blobs(k, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    vsag::EMeansCluster a(dim, allocator.get());
    vsag::EMeansCluster b(dim, allocator.get());
    double err_a = 0;
    double err_b = 0;
    auto la = a.Run(k, data.data(), count, 3, &err_a, 11);
    auto lb = b.Run(k, data.data(), count, 3, &err_b, 11);
    REQUIRE(std::equal(la.begin(), la.end(), lb.begin()));
    REQUIRE(err_a == err_b);
}

// Dead-cluster revival must keep every cluster populated even though the random
// seeding can place several initial centroids inside one blob.
TEST_CASE("EMeans Leaves No Empty Cluster", "[ut][EMeansCluster]") {
    const uint32_t k = 32;
    const uint32_t dim = 8;
    const uint64_t count = 8192;
    std::vector<int> truth;
    auto data = generate_blobs(k, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    for (uint32_t seed = 1; seed <= 3; ++seed) {
        vsag::EMeansCluster cluster(dim, allocator.get());
        auto labels = cluster.Run(k, data.data(), count, 5, nullptr, seed, 512);
        std::vector<int> sizes(k, 0);
        for (auto l : labels) {
            sizes[l]++;
        }
        REQUIRE(*std::min_element(sizes.begin(), sizes.end()) > 0);
    }
}

// At 3 epochs e-means should be no worse than Lloyd k-means at 25 iterations
// (both from random seeding), on data with overlapping clusters.
TEST_CASE("EMeans Matches Lloyd At Fewer Epochs", "[ut][EMeansCluster]") {
    const uint32_t k = 64;
    const uint32_t dim = 32;
    const uint64_t count = 32768;
    std::mt19937 gen(5);
    std::normal_distribution<float> normal(0.0F, 1.0F);
    std::vector<float> data(count * dim);
    for (auto& v : data) {
        v = normal(gen);
    }
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    vsag::KMeansCluster lloyd(dim, allocator.get());
    double lloyd_err = 0;
    lloyd.Run(
        k, data.data(), count, 25, &lloyd_err, false, 0.0F, vsag::KMeansInitMethod::RANDOM, 3U);

    vsag::EMeansCluster e(dim, allocator.get());
    double e_err = 0;
    e.Run(k, data.data(), count, 3, &e_err, 3);

    REQUIRE(e_err <= lloyd_err * 1.01);
}

TEST_CASE("EMeans Default Hyper-parameters", "[ut][EMeansCluster]") {
    auto b = vsag::EMeansCluster::DefaultBatchSize(250000, 1024, 3);
    REQUIRE(b == 16384);
    REQUIRE((b & (b - 1)) == 0);
    REQUIRE(vsag::EMeansCluster::DefaultBatchSize(100, 8, 3) <= 100);
    // n > 2M divides the batch law by 8.
    REQUIRE(vsag::EMeansCluster::DefaultBatchSize(4'000'000, 1024, 3) <
            vsag::EMeansCluster::DefaultBatchSize(2'000'000, 1024, 3) * 8);

    auto alpha = vsag::EMeansCluster::DefaultPeakStep(250000, 1024, 3, b);
    REQUIRE(alpha > 0.0);
    REQUIRE(alpha <= 1.0);
    REQUIRE(vsag::EMeansCluster::DefaultPeakStep(1000, 2, 25, 1000) == 1.0);
}

TEST_CASE("EMeans Rejects Invalid Arguments", "[ut][EMeansCluster]") {
    const uint32_t dim = 4;
    std::vector<float> data(10ULL * dim, 1.0F);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());

    REQUIRE_THROWS(cluster.Run(0, data.data(), 10));
    REQUIRE_THROWS(cluster.Run(2, data.data(), 0));
    REQUIRE_THROWS(cluster.Run(2, nullptr, 10));
    REQUIRE_THROWS(cluster.Run(20, data.data(), 10));
    REQUIRE_THROWS(cluster.Run(2, data.data(), 10, 0));
    REQUIRE_THROWS(cluster.Run(2, data.data(), 10, 3, nullptr, 1, 0, 1.5));
    REQUIRE_THROWS(cluster.Run(
        2, data.data(), 10, 3, nullptr, 1, 0, std::numeric_limits<double>::quiet_NaN()));
}

// peak_step == 1 used to zero the count of unassigned clusters and yield NaN centroids.
TEST_CASE("EMeans Keeps Centroids Finite With Full Step", "[ut][EMeansCluster]") {
    const uint32_t dim = 4;
    const uint64_t count = 8;
    std::vector<float> data(count * dim, 0.0F);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());
    cluster.Run(2, data.data(), count, 3, nullptr, 1, count, 1.0);
    for (uint64_t i = 0; i < 2ULL * dim; ++i) {
        REQUIRE(std::isfinite(cluster.k_centroids_[i]));
    }
}

// count is not a multiple of the batch size: the tail must still be trained on.
TEST_CASE("EMeans Covers Tail Batch", "[ut][EMeansCluster]") {
    const uint32_t k = 32;
    const uint32_t dim = 8;
    const uint64_t count = 8193;
    std::vector<int> truth;
    auto data = generate_blobs(k, dim, count, truth);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());
    double err = 0.0;
    auto labels = cluster.Run(k, data.data(), count, 5, &err, 1, 512);
    REQUIRE(labels.size() == count);
    REQUIRE(std::isfinite(err));
    for (auto l : labels) {
        REQUIRE(l >= 0);
        REQUIRE(l < static_cast<int>(k));
    }
}

TEST_CASE("EMeans TrainingRows FP16 BF16 and dim-mismatch validation", "[ut][EMeansCluster]") {
    constexpr uint32_t k = 4;
    constexpr int32_t dim = 8;
    constexpr uint64_t count = 64;

    std::vector<int> truth;
    auto fp32 = generate_blobs(k, static_cast<uint32_t>(dim), count, truth);
    std::vector<uint16_t> fp16_data(fp32.size());
    std::vector<uint16_t> bf16_data(fp32.size());
    for (uint64_t i = 0; i < fp32.size(); ++i) {
        fp16_data[i] = vsag::generic::FloatToFP16(fp32[i]);
        bf16_data[i] = vsag::generic::FloatToBF16(fp32[i]);
    }
    const uint64_t row_bytes = static_cast<uint64_t>(dim) * sizeof(uint16_t);
    const vsag::TrainingRows fp16_rows(fp16_data.data(),
                                       count,
                                       dim,
                                       vsag::DataTypes::DATA_TYPE_FP16,
                                       row_bytes,
                                       fp16_data.size() * sizeof(uint16_t));
    const vsag::TrainingRows bf16_rows(bf16_data.data(),
                                       count,
                                       dim,
                                       vsag::DataTypes::DATA_TYPE_BF16,
                                       row_bytes,
                                       bf16_data.size() * sizeof(uint16_t));

    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::EMeansCluster cluster(dim, allocator.get());

    // FP16 TrainingRows run
    double fp16_err = -1.0;
    auto fp16_labels = cluster.Run(k, fp16_rows, 4, &fp16_err, 17U, 16);
    REQUIRE(fp16_labels.size() == count);
    REQUIRE(std::isfinite(fp16_err));
    for (auto l : fp16_labels) {
        REQUIRE(l >= 0);
        REQUIRE(l < static_cast<int>(k));
    }

    // BF16 TrainingRows run on the same cluster instance (reuses and deallocates k_centroids_)
    double bf16_err = -1.0;
    auto bf16_labels = cluster.Run(k, bf16_rows, 4, &bf16_err, 17U, 16);
    REQUIRE(bf16_labels.size() == count);
    REQUIRE(std::isfinite(bf16_err));
    for (auto l : bf16_labels) {
        REQUIRE(l >= 0);
        REQUIRE(l < static_cast<int>(k));
    }

    // Dim mismatch throw
    const vsag::TrainingRows wrong_dim_rows(fp16_data.data(),
                                            count,
                                            dim / 2,
                                            vsag::DataTypes::DATA_TYPE_FP16,
                                            static_cast<uint64_t>(dim / 2) * sizeof(uint16_t),
                                            fp16_data.size() * sizeof(uint16_t));
    REQUIRE_THROWS_AS(cluster.Run(k, wrong_dim_rows, 3, nullptr, 1U), vsag::VsagException);

    // Non-positive cluster dim throw
    vsag::EMeansCluster bad_dim_cluster(0, allocator.get());
    REQUIRE_THROWS_AS(bad_dim_cluster.Run(k, fp16_rows, 3, nullptr, 1U), vsag::VsagException);
}

namespace {

class PeakTrackingAllocator : public vsag::Allocator {
public:
    explicit PeakTrackingAllocator(vsag::Allocator* inner) : inner_(inner) {
    }

    std::string
    Name() override {
        return "PeakTrackingAllocator";
    }

    void*
    Allocate(uint64_t size) override {
        void* ptr = inner_->Allocate(size);
        if (ptr != nullptr) {
            std::lock_guard<std::mutex> lock(mu_);
            sizes_[ptr] = size;
            current_ += size;
            peak_ = std::max<uint64_t>(peak_, current_);
            max_single_alloc_ = std::max<uint64_t>(max_single_alloc_, size);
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
            max_single_alloc_ = std::max<uint64_t>(max_single_alloc_, size);
        }
        return next;
    }

    uint64_t
    PeakBytes() const {
        return peak_;
    }

    uint64_t
    MaxSingleAllocBytes() const {
        return max_single_alloc_;
    }

private:
    vsag::Allocator* inner_;
    std::mutex mu_;
    std::unordered_map<void*, uint64_t> sizes_;
    uint64_t current_{0};
    uint64_t peak_{0};
    uint64_t max_single_alloc_{0};
};

}  // namespace

TEST_CASE("EMeans RunFP16 matches decoded FP32 across budgets and non-aligned dims",
          "[ut][EMeansCluster]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    const int32_t dim = GENERATE(7, 33, 131);
    const uint64_t count = 517;  // non-multiple of batch_size (tail batch)
    const uint32_t k = 17;
    const uint64_t batch_size = 64;
    const uint32_t seed = 2026;

    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<uint16_t> fp16(count * static_cast<uint64_t>(dim));
    std::vector<float> decoded(fp16.size());
    for (uint64_t i = 0; i < fp16.size(); ++i) {
        fp16[i] = vsag::generic::FloatToFP16(dist(rng));
        decoded[i] = vsag::half_input::FP16ToFloat(fp16[i]);
    }

    vsag::EMeansCluster ref(dim, allocator.get());
    double ref_err = 0.0;
    auto ref_labels = ref.Run(k, decoded.data(), count, 3, &ref_err, seed, batch_size);

    // 1. Default workspace budget (chunk_rows >= batch_size): exact parity.
    vsag::EMeansCluster fp16_default(dim, allocator.get());
    double def_err = 0.0;
    auto def_labels = fp16_default.RunFP16(k, fp16.data(), count, 3, &def_err, seed, batch_size);
    REQUIRE(def_labels == ref_labels);
    REQUIRE(std::abs(def_err - ref_err) <= 1e-6 * std::max(1.0, std::abs(ref_err)));
    for (uint64_t i = 0; i < static_cast<uint64_t>(k) * static_cast<uint64_t>(dim); ++i) {
        REQUIRE(std::abs(fp16_default.k_centroids_[i] - ref.k_centroids_[i]) <= 1e-5F);
    }

    // 2. Tight workspace budget forcing sub-chunking within every mini-batch (chunk_rows < batch)
    // while keeping chunk_rows >= 16 so AMX/SGEMM backend matches batch_size=64.
    const uint64_t tight_budget = 16ULL * (static_cast<uint64_t>(dim) + k) * sizeof(float);
    const auto ws = vsag::EMeansCluster::PlanMixedPrecisionWorkspace(count, k, dim, tight_budget);
    REQUIRE(ws.chunk_rows == 16);
    REQUIRE(ws.total_scratch_bytes <= tight_budget);

    vsag::EMeansCluster fp16_tight(dim, allocator.get());
    double tight_err = 0.0;
    auto tight_labels = fp16_tight.RunFP16(
        k, fp16.data(), count, 3, &tight_err, seed, batch_size, 0.0, tight_budget);
    REQUIRE(tight_labels.size() == count);
    REQUIRE(std::abs(tight_err - ref_err) <= 1e-3 * std::max(1.0, std::abs(ref_err)));
    for (uint64_t i = 0; i < static_cast<uint64_t>(k) * static_cast<uint64_t>(dim); ++i) {
        REQUIRE(std::abs(fp16_tight.k_centroids_[i] - ref.k_centroids_[i]) <= 1e-2F);
    }
}

TEST_CASE("EMeans RunFP16 covers edge cases, invalid params, and non-finite inputs",
          "[ut][EMeansCluster]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    const int32_t dim = 19;

    // Duplicate vectors, zero vectors, k=1, and k=N.
    {
        std::vector<uint16_t> zeros(32ULL * dim, 0);
        vsag::EMeansCluster cluster(dim, allocator.get());
        double err = -1.0;
        auto labels = cluster.RunFP16(1, zeros.data(), 32, 3, &err, 7U, 10);
        REQUIRE(labels.size() == 32);
        REQUIRE(err == 0.0);
        for (int l : labels) {
            REQUIRE(l == 0);
        }

        // k = N on duplicate/distinct rows.
        std::vector<uint16_t> dup(12ULL * dim, vsag::generic::FloatToFP16(1.5F));
        auto labels_kn = cluster.RunFP16(12, dup.data(), 12, 2, &err, 7U, 5);
        REQUIRE(labels_kn.size() == 12);
        REQUIRE(std::isfinite(err));
        for (uint64_t i = 0; i < 12ULL * dim; ++i) {
            REQUIRE(std::isfinite(cluster.k_centroids_[i]));
        }
    }

    // Invalid parameters & non-finite inputs preserve previous k_centroids_.
    {
        std::vector<uint16_t> valid(16ULL * dim, vsag::generic::FloatToFP16(0.5F));
        vsag::EMeansCluster cluster(dim, allocator.get());
        cluster.RunFP16(4, valid.data(), 16, 2, nullptr, 11U, 8);
        std::vector<float> saved(cluster.k_centroids_, cluster.k_centroids_ + 4ULL * dim);

        REQUIRE_THROWS_AS(cluster.RunFP16(0, valid.data(), 16), vsag::VsagException);
        REQUIRE_THROWS_AS(cluster.RunFP16(4, nullptr, 16), vsag::VsagException);
        REQUIRE_THROWS_AS(cluster.RunFP16(4, valid.data(), 0), vsag::VsagException);
        REQUIRE_THROWS_AS(cluster.RunFP16(32, valid.data(), 16), vsag::VsagException);
        REQUIRE_THROWS_AS(cluster.RunFP16(4, valid.data(), 16, 0), vsag::VsagException);
        REQUIRE_THROWS_AS(cluster.RunFP16(4, valid.data(), 16, 2, nullptr, 1U, 0, 1.5),
                          vsag::VsagException);

        // NaN, +Inf, -Inf in tail row must all be rejected cleanly without mutating centroids.
        for (uint16_t bad_bits : {uint16_t{0x7E00}, uint16_t{0x7C00}, uint16_t{0xFC00}}) {
            auto bad = valid;
            bad.back() = bad_bits;
            REQUIRE_THROWS_AS(cluster.RunFP16(4, bad.data(), 16, 2, nullptr, 11U, 8),
                              vsag::VsagException);
            REQUIRE(std::equal(saved.begin(), saved.end(), cluster.k_centroids_));
        }
    }
}

TEST_CASE("EMeans RunFP16 scratch memory stays bounded as N grows", "[ut][EMeansCluster]") {
    auto base_alloc = vsag::SafeAllocator::FactoryDefaultAllocator();
    const int32_t dim = 128;
    const uint32_t k = 64;
    const uint64_t fixed_budget = 512ULL << 10;  // 512 KiB

    std::vector<uint64_t> non_on_overhead;
    for (uint64_t count : {uint64_t{4096}, uint64_t{16384}, uint64_t{65536}}) {
        std::vector<uint16_t> fp16(count * static_cast<uint64_t>(dim),
                                   vsag::generic::FloatToFP16(0.25F));
        PeakTrackingAllocator tracker(base_alloc.get());
        {
            vsag::EMeansCluster cluster(dim, &tracker);
            auto labels =
                cluster.RunFP16(k, fp16.data(), count, 2, nullptr, 42U, 2048, 0.0, fixed_budget);
            REQUIRE(labels.size() == count);
        }
        // Full FP32 expansion alone would be count * dim * 4 bytes (33.5 MiB at N=65536).
        const uint64_t full_fp32_bytes = count * static_cast<uint64_t>(dim) * sizeof(float);
        // Existing O(N) buffers are order (8*N) + last_labels (4*N) + labels (4*N) = 16*N.
        const uint64_t known_on_bytes = count * (sizeof(uint64_t) + 2 * sizeof(int32_t));
        REQUIRE(tracker.PeakBytes() < known_on_bytes + fixed_budget + (2ULL << 20));
        if (count >= 16384) {
            REQUIRE(tracker.PeakBytes() < full_fp32_bytes);
            REQUIRE(tracker.MaxSingleAllocBytes() <=
                    std::max(count * sizeof(uint64_t), fixed_budget));
        }
        non_on_overhead.push_back(
            tracker.PeakBytes() > known_on_bytes ? tracker.PeakBytes() - known_on_bytes : 0ULL);
    }
    // Scratch overhead (beyond O(N) order/labels) must not grow linearly with N (16x growth).
    REQUIRE(non_on_overhead[2] <= non_on_overhead[0] + (128ULL << 10));
}

TEST_CASE("EMeansCluster Contiguous FP32 TrainingRows Honors Budget And Retrains Safely",
          "[ut][EMeansCluster][TypedEMeans]") {
    constexpr int32_t dim = 32;
    constexpr uint32_t k1 = 64;
    constexpr uint32_t k2 = 16;
    constexpr uint64_t count = 2048;

    auto base_alloc = vsag::SafeAllocator::FactoryDefaultAllocator();
    PeakTrackingAllocator tracker(base_alloc.get());
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> data(count * dim);
    for (auto& v : data) {
        v = dist(rng);
    }

    vsag::EMeansCluster cluster(dim, &tracker, pool);
    const vsag::TrainingRows rows(data.data(),
                                  count,
                                  dim,
                                  vsag::DataTypes::DATA_TYPE_FLOAT,
                                  static_cast<uint64_t>(dim) * sizeof(float),
                                  count * static_cast<uint64_t>(dim) * sizeof(float));
    constexpr uint64_t budget = 64ULL * 1024ULL;
    auto labels = cluster.Run(k1, rows, 5, nullptr, 42U, 1024, 0.25, budget);
    REQUIRE(labels.size() == count);
    REQUIRE(cluster.k_centroids_ != nullptr);
    // Bounded engine must not allocate the legacy full batch*k distance matrix (1024*64*4 = 256 KiB).
    REQUIRE(tracker.MaxSingleAllocBytes() <= budget + 32ULL * 1024ULL);

    // Retraining over borrowed k_centroids_ must keep previous centroids alive until commit.
    const vsag::TrainingRows borrowed(cluster.k_centroids_,
                                      k1,
                                      dim,
                                      vsag::DataTypes::DATA_TYPE_FLOAT,
                                      static_cast<uint64_t>(dim) * sizeof(float),
                                      static_cast<uint64_t>(k1) * dim * sizeof(float));
    auto retrained = cluster.Run(k2, borrowed, 4, nullptr, 7U, k1, 0.25, budget);
    REQUIRE(retrained.size() == k1);
    for (uint64_t i = 0; i < static_cast<uint64_t>(k2) * dim; ++i) {
        REQUIRE(std::isfinite(cluster.k_centroids_[i]));
    }
}

TEST_CASE("NearestCentroidAssignChunk preserves logical precision across 16/17-row boundary",
          "[ut][EMeansCluster][TypedEMeans]") {
    constexpr uint64_t k = 16;
    constexpr uint64_t dim = 32;
    constexpr uint64_t total_q = 17;
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();

    // Centroids 0 and 1 differ by 2^-10 in coordinate 0 (which rounds identically in BF16 while
    // norms stay FP32), and remaining centroids are far away.
    std::vector<float> centroids(k * dim, 0.0F);
    centroids[0 * dim + 0] = 1.0F;
    centroids[1 * dim + 0] = 1.0F + std::ldexp(1.0F, -10);
    for (uint64_t c = 2; c < k; ++c) {
        centroids[c * dim + 0] = 100.0F + static_cast<float>(c);
    }
    std::vector<float> y_sqr(k, 0.0F);
    vsag::ComputeCentroidSquaredNorms(centroids.data(), k, dim, pool, y_sqr.data());

    // All 17 queries are identical copies of centroid 1.
    std::vector<float> queries(total_q * dim, 0.0F);
    for (uint64_t q = 0; q < total_q; ++q) {
        queries[q * dim + 0] = centroids[1 * dim + 0];
    }

    // Reference: single logical 17-row assignment.
    std::vector<float> ref_dists(total_q * k, 0.0F);
    std::vector<int32_t> ref_labels(total_q, -1);
    vsag::NearestCentroidAssignChunk(centroids.data(),
                                     y_sqr.data(),
                                     k,
                                     queries.data(),
                                     total_q,
                                     dim,
                                     pool,
                                     ref_dists.data(),
                                     ref_labels.data(),
                                     total_q);

    // Chunked: 16 rows + 1-row tail, passing logical_query_count = total_q.
    std::vector<float> chunk_dists(16 * k, 0.0F);
    std::vector<int32_t> chunk_labels(total_q, -1);
    vsag::NearestCentroidAssignChunk(centroids.data(),
                                     y_sqr.data(),
                                     k,
                                     queries.data(),
                                     16,
                                     dim,
                                     pool,
                                     chunk_dists.data(),
                                     chunk_labels.data(),
                                     total_q);
    vsag::NearestCentroidAssignChunk(centroids.data(),
                                     y_sqr.data(),
                                     k,
                                     queries.data() + 16 * dim,
                                     1,
                                     dim,
                                     pool,
                                     chunk_dists.data(),
                                     chunk_labels.data() + 16,
                                     total_q);

    // Every identical query (including the 1-row tail) must receive the same label as row 0
    // and match the unchunked logical assignment.
    for (uint64_t q = 0; q < total_q; ++q) {
        REQUIRE(chunk_labels[q] == ref_labels[q]);
        REQUIRE(chunk_labels[q] == chunk_labels[0]);
    }
}

TEST_CASE("EMeansCluster preserves previous centroids when final centroid allocation returns null",
          "[ut][EMeansCluster][TypedEMeans]") {
    class FailOnFinalCentroidAllocator : public vsag::Allocator {
    public:
        explicit FailOnFinalCentroidAllocator(vsag::Allocator* inner) : inner_(inner) {
        }

        std::string
        Name() override {
            return "FailOnFinalCentroidAllocator";
        }

        void*
        Allocate(uint64_t size) override {
            if (fail_size_ != 0 && size == fail_size_) {
                ++match_count_;
                if (skip_matches_ > 0) {
                    --skip_matches_;
                } else {
                    failed_ = true;
                    return nullptr;
                }
            }
            return inner_->Allocate(size);
        }

        void
        Deallocate(void* p) override {
            inner_->Deallocate(p);
        }

        void*
        Reallocate(void* p, uint64_t size) override {
            return inner_->Reallocate(p, size);
        }

        void
        ArmFailure(uint64_t size, uint64_t skip_matches) {
            fail_size_ = size;
            skip_matches_ = skip_matches;
            match_count_ = 0;
            failed_ = false;
        }

        [[nodiscard]] uint64_t
        MatchCount() const {
            return match_count_;
        }

        [[nodiscard]] bool
        Failed() const {
            return failed_;
        }

    private:
        vsag::Allocator* inner_;
        uint64_t fail_size_{0};
        uint64_t skip_matches_{0};
        uint64_t match_count_{0};
        bool failed_{false};
    };

    constexpr int32_t dim = 16;
    constexpr uint32_t k1 = 4;
    constexpr uint32_t k2 = 8;
    constexpr uint64_t count = 64;
    auto base_alloc = vsag::SafeAllocator::FactoryDefaultAllocator();
    FailOnFinalCentroidAllocator alloc(base_alloc.get());
    auto pool = vsag::SafeThreadPool::FactoryDefaultThreadPool();

    std::vector<float> data(count * dim);
    for (uint64_t i = 0; i < data.size(); ++i) {
        data[i] = static_cast<float>((i % 19) + 1) * 0.1F;
    }

    vsag::EMeansCluster cluster(dim, &alloc, pool);
    const vsag::TrainingRows rows(data.data(),
                                  count,
                                  dim,
                                  vsag::DataTypes::DATA_TYPE_FLOAT,
                                  static_cast<uint64_t>(dim) * sizeof(float),
                                  count * dim * sizeof(float));
    cluster.Run(k1, rows, 3, nullptr, 11U);
    REQUIRE(cluster.k_centroids_ != nullptr);
    const float* prev_ptr = cluster.k_centroids_;
    std::vector<float> prev_snapshot(prev_ptr, prev_ptr + static_cast<uint64_t>(k1) * dim);

    // Arm OOM on the exact final centroid allocation size (k2 * dim * sizeof(float)) after the
    // 5 same-size workspace vectors (working_centroids, order, sums, batch_sums, final_sums).
    const uint64_t centroid_bytes = static_cast<uint64_t>(k2) * dim * sizeof(float);
    alloc.ArmFailure(centroid_bytes, 5);
    REQUIRE_THROWS_AS(cluster.Run(k2, rows, 3, nullptr, 13U), std::bad_alloc);
    REQUIRE(alloc.Failed());
    REQUIRE(alloc.MatchCount() == 6);
    REQUIRE(cluster.k_centroids_ == prev_ptr);
    for (uint64_t i = 0; i < prev_snapshot.size(); ++i) {
        REQUIRE(cluster.k_centroids_[i] == prev_snapshot[i]);
    }
}

TEST_CASE("EMeans RunFP16 keeps empty-cluster centroids finite under extreme EMA decay",
          "[ut][EMeansCluster]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    constexpr int32_t dim = 16;
    constexpr uint64_t count = 1024;
    constexpr uint32_t k = 2;

    SECTION("all-zero vectors with batch_size=1 and peak_step=1.0") {
        std::vector<uint16_t> zeros(count * static_cast<uint64_t>(dim), 0);
        vsag::EMeansCluster cluster(dim, allocator.get());
        double err = -1.0;
        auto labels = cluster.RunFP16(k, zeros.data(), count, 1, &err, 42U, 1, 1.0);
        REQUIRE(labels.size() == count);
        REQUIRE(std::isfinite(err));
        REQUIRE(err == 0.0);
        for (int lbl : labels) {
            REQUIRE(lbl >= 0);
            REQUIRE(lbl < static_cast<int>(k));
        }
        REQUIRE(cluster.k_centroids_ != nullptr);
        for (uint64_t i = 0; i < static_cast<uint64_t>(k) * static_cast<uint64_t>(dim); ++i) {
            REQUIRE(std::isfinite(cluster.k_centroids_[i]));
            REQUIRE(cluster.k_centroids_[i] == 0.0F);
        }
    }

    SECTION("constant non-zero vectors preserve finite empty-cluster centroid") {
        const uint16_t val_fp16 = vsag::generic::FloatToFP16(1.5F);
        std::vector<uint16_t> ones(count * static_cast<uint64_t>(dim), val_fp16);
        vsag::EMeansCluster cluster(dim, allocator.get());
        double err = -1.0;
        auto labels = cluster.RunFP16(k, ones.data(), count, 1, &err, 42U, 1, 1.0);
        REQUIRE(labels.size() == count);
        REQUIRE(std::isfinite(err));
        REQUIRE(err == Catch::Approx(0.0).margin(1e-6));
        REQUIRE(cluster.k_centroids_ != nullptr);
        for (uint64_t i = 0; i < static_cast<uint64_t>(k) * static_cast<uint64_t>(dim); ++i) {
            REQUIRE(std::isfinite(cluster.k_centroids_[i]));
            REQUIRE(cluster.k_centroids_[i] == Catch::Approx(1.5F).margin(1e-4F));
        }
    }
}
