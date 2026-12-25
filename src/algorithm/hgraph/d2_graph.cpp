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

#include "d2_graph.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>

#include "datacell/hgraph_rabitq_fused_datacell.h"
#include "impl/blas/blas_function.h"
#include "simd/d2_simd.h"
#include "vsag_exception.h"
namespace vsag {

namespace {
using T = std::pair<float, int>;
inline float
checked(float value) {
    if (!std::isfinite(value)) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "non-finite D2 input or projection");
    }
    return value;
}

inline int
quantize(float value, float step, int limit = 127) {
    const float rounded = std::nearbyintf(value / step);
    // Ordered comparisons also reject NaN. Check before narrowing, including INT4 packing.
    const auto bound = static_cast<float>(limit);
    if (!std::isfinite(rounded) || rounded < -bound || rounded > bound) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "D2 quantization overflow");
    }
    return static_cast<int>(rounded);
}

float
scale(float* x, int d) {
    float m = 1e-15;
    for (int j = 0; j < d; j++) {
        m = std::max(m, std::abs(checked(x[j])));
    }
    return m / 127;
}
inline void
pf(const char* p, int n) {
    for (int i = 0; i < n; i += 64) {
        __builtin_prefetch(p + i);
    }
}
// Estimate candidate coverage on disjoint query/base rows of the PCA sample.
// Use the same full-norm bias as Search; only the dot product is truncated.
int
select_navigation_dim(const std::vector<float>& sample,
                      const std::vector<float>& axes,
                      int m,
                      int d) {
    constexpr int queries = 128;
    constexpr int top = 10;
    constexpr int candidates = 32;
    // Small samples do not provide enough independent neighbors for calibration.
    if (d == 64 || m < 1024) {
        return d;
    }
    const int n = std::min(8192, m - queries);
    std::vector<float> projected(static_cast<uint64_t>(n + queries) * d);
    BlasFunction::Sgemm(BlasFunction::RowMajor,
                        BlasFunction::NoTrans,
                        BlasFunction::NoTrans,
                        n + queries,
                        d,
                        d,
                        1,
                        sample.data(),
                        d,
                        axes.data(),
                        d,
                        0,
                        projected.data(),
                        d);
    std::vector<float> scores(static_cast<uint64_t>(queries) * n);
    std::vector<T> ranked(n);
    std::vector<int> truth(static_cast<uint64_t>(queries) * top);
    for (int i = 0; i < n; ++i) {
        const auto* x = sample.data() + static_cast<uint64_t>(i) * d;
        scores[i] = 0.5F * std::inner_product(x, x + d, x, 0.0F);
    }
    for (int q = 0; q < queries; ++q) {
        const auto* y = sample.data() + static_cast<uint64_t>(n + q) * d;
        for (int i = 0; i < n; ++i) {
            scores[q * n + i] = scores[i];
            ranked[i] = {
                scores[i] - std::inner_product(
                                y, y + d, sample.data() + static_cast<uint64_t>(i) * d, 0.0F),
                i};
        }
        std::nth_element(ranked.begin(), ranked.begin() + top, ranked.end());
        for (int j = 0; j < top; ++j) {
            truth[q * top + j] = ranked[j].second;
        }
    }
    // Ssyev returns eigenvectors in ascending order. Accumulate 64 columns at a time.
    for (int width = 64; width < d; width += 64) {
        int hits = 0;
        for (int q = 0; q < queries; ++q) {
            const auto* y = projected.data() + static_cast<uint64_t>(n + q) * d + d - width;
            auto* dist = scores.data() + static_cast<uint64_t>(q) * n;
            for (int i = 0; i < n; ++i) {
                dist[i] -= std::inner_product(
                    y, y + 64, projected.data() + static_cast<uint64_t>(i) * d + d - width, 0.0F);
                ranked[i] = {dist[i], i};
            }
            auto last = ranked.begin() + candidates - 1;
            std::nth_element(ranked.begin(), last, ranked.end());
            for (int j = 0; j < top; ++j) {
                int id = truth[q * top + j];
                hits += static_cast<int>(T{dist[id], id} <= *last);
            }
        }
        if (hits * 100 >= 99 * queries * top) {
            return width;
        }
    }
    return d;
}
}  // namespace
void
D2Graph::ValidateTrainingData(const float* data, uint64_t count, int dim) {
    const bool valid_data = data != nullptr && count > 0 && dim > 0;
    CHECK_ARGUMENT(valid_data, "invalid D2 training data");
    // Leave headroom for centering and the unnormalized PCA covariance sum.
    const double limit = std::numeric_limits<float>::max() /
                         (16.0 * static_cast<double>(std::min<uint64_t>(80000, count)));
    for (uint64_t i = 0; i < count; ++i) {
        double norm = 0;
        for (int j = 0; j < dim; ++j) {
            const double value = data[i * dim + j];
            CHECK_ARGUMENT(std::isfinite(value), "non-finite D2 training vector");
            norm += value * value;
        }
        CHECK_ARGUMENT(norm <= limit, "excessive D2 training norm");
    }
}

void
D2Graph::Train(const float* x, const std::vector<int>& rows, int dim, int nav) {
    ValidateTrainingData(x, rows.size(), dim);
    count = static_cast<int>(rows.size());
    d = dim;
    D = nav;
    std::vector<int> perm(count);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(97);
    std::shuffle(perm.begin(), perm.end(), rng);
    const int m = std::min(80000, count);
    std::vector<float> sample(static_cast<uint64_t>(m) * d);
    std::vector<float> cov(static_cast<uint64_t>(d) * d);
    std::vector<float> eig(d);
    mu.assign(d, 0);
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < d; j++) {
            mu[j] += x[uint64_t(perm[i]) * d + j];
        }
    }
    for (auto& t : mu) {
        t /= static_cast<float>(m);
    }
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < d; j++) {
            sample[i * d + j] = checked(x[uint64_t(perm[i]) * d + j] - mu[j]);
        }
    }
    BlasFunction::Ssyrk(BlasFunction::RowMajor,
                        BlasFunction::CblasUpper,
                        BlasFunction::Trans,
                        d,
                        m,
                        1,
                        sample.data(),
                        d,
                        0,
                        cov.data(),
                        d);
    if (BlasFunction::Ssyev(BlasFunction::RowMajor, 'V', 'U', d, cov.data(), d, eig.data()) != 0) {
        throw VsagException(ErrorType::INTERNAL_ERROR, "D2 PCA failed");
    }
    for (auto value : cov) {
        checked(value);
    }
    if (nav == 0) {
        D = select_navigation_dim(sample, cov, m, d);
    }
    float lo = 1e30;
    float hi = 0;
    for (int i = 0; i < std::min(m, 1024); ++i) {
        float norm = 0;
        for (int j = 0; j < d; j++) {
            float f = x[uint64_t(perm[i]) * d + j];
            norm += f * f;
        }
        lo = std::min(lo, norm);
        hi = std::max(hi, norm);
    }
    // Nearly constant input norms favor a wider, lower-bit prefix. Never
    // override a requested width or the small-sample full-width fallback.
    compact = nav == 0 && m >= 1024 && d >= 384 && hi < lo * 1.02F;
    narrow = compact && D <= 192;
    if (compact) {
        D = 384;
    }

    const int stride = compact ? D / 2 : D;
    std::vector<float> v(static_cast<uint64_t>(d) * D);
    // Each tile holds 64 columns interleaved in groups of four input rows.
    packed.resize(static_cast<uint64_t>(d) * D);
    auto* mat = packed.data();
    steps.resize(D);
    for (int k = 0; k < D; k++) {
        float m = 1e-12;
        for (int j = 0; j < d; j++) {
            v[j * D + k] = cov[j * d + d - 1 - k];
            m = std::max(m, std::abs(v[j * D + k]));
        }
        steps[k] = m / 127;
        for (int j = 0; j < d; j++) {
            mat[(k / 64) * 64 * d + (j / 4) * 256 + (k % 64) * 4 + j % 4] =
                128 + quantize(v[j * D + k], steps[k]);
        }
    }
    code.resize(uint64_t(count) * stride + 63);
    auto* nav_bytes = code.data() + ((64 - uintptr_t(code.data()) % 64) % 64);
    constexpr int batch = 4096;
    std::vector<float> b(static_cast<uint64_t>(batch) * d);
    std::vector<float> z(static_cast<uint64_t>(batch) * D);
    for (int i = 0; i < count; i += batch) {
        int n = std::min(batch, count - i);
        for (int r = 0; r < n; r++) {
            for (int j = 0; j < d; j++) {
                b[r * d + j] = checked(x[uint64_t(rows[i + r]) * d + j] - mu[j]);
            }
        }
        BlasFunction::Sgemm(BlasFunction::RowMajor,
                            BlasFunction::NoTrans,
                            BlasFunction::NoTrans,
                            n,
                            D,
                            d,
                            1,
                            b.data(),
                            d,
                            v.data(),
                            D,
                            0,
                            z.data(),
                            D);
        for (int r = 0; r < n; r++) {
            float norm = 0;
            for (int j = 0; j < d; j++) {
                norm += b[r * d + j] * b[r * d + j];
            }
            float step =
                scale(z.data() + static_cast<uint64_t>(r) * D, D) * (compact ? 127.F / 7 : 1.F);
            auto* u = nav_bytes + uint64_t(i + r) * stride;
            norm = checked(norm) * 0.5F;
            std::memcpy(u, &step, 4);
            std::memcpy(u + 4, &norm, 4);
            for (int j = 0; j < D - (compact ? 16 : 8); j++) {
                int t = quantize(z[r * D + j], step, compact ? 7 : 127);
                if (compact) {
                    if ((j & 1) != 0) {
                        u[8 + j / 2] |= (t + 8) << 4;
                    } else {
                        u[8 + j / 2] = t + 8;
                    }
                } else {
                    u[j + 8] = 128 + t;
                }
            }
        }
    }
}
Vector<InnerIdType>
D2Graph::Candidates(const float* y,
                    int ef,
                    int limit,
                    int top,
                    const GraphInterface& graph,
                    Allocator* allocator) const {
    Scratch scratch;
    {
        std::lock_guard<std::mutex> lock(scratch_mutex_);
        std::swap(scratch, idle_);
    }
    if (scratch.marks.size() < uint64_t(count)) {
        scratch.marks.resize(count);
    }
    if (++scratch.generation == 256) {
        std::fill(scratch.marks.begin(), scratch.marks.end(), 0);
        scratch.generation = 1;
    }
    const int stamp = scratch.generation;
    auto* seen = scratch.marks.data();
    std::vector<T> heap;
    std::vector<T> all;
    heap.swap(scratch.pending);
    all.swap(scratch.candidates);

    const int width_dim = narrow && ef <= 60 ? 256 : this->D;
    const int d = this->d;
    const auto* const nav_bytes = code.data() + ((64 - uintptr_t(code.data()) % 64) % 64);
    const int bits = compact ? 4 : 8;
    const int stride = compact ? this->D / 2 : this->D;
    const int read_bytes = compact ? width_dim / 2 : width_dim;
    const auto& kernels = d2::GetKernels();
    const auto* fused = dynamic_cast<const HGraphRaBitQFusedDataCell*>(&graph);
    // Reuse the centered-input buffer for the projection after the first quantization.
    alignas(64) float centered[2048];
    Vector<InnerIdType> neighbors(allocator);
    neighbors.reserve(64);
    heap.clear();
    all.clear();
    alignas(64) int8_t yq[2048];
    float ys = 1e-12;
    float qnorm = 0;
    for (int j = 0; j < d; j++) {
        centered[j] = checked(y[j] - mu[j]);
        ys = std::max(ys, std::abs(centered[j]));
        qnorm += centered[j] * centered[j] * 0.5F;
    }
    CHECK_ARGUMENT(qnorm <= std::numeric_limits<float>::max() / 16, "excessive D2 query norm");
    ys /= 127;
    int offset = 0;
    for (int j = 0; j < d; j++) {
        yq[j] = static_cast<int8_t>(quantize(centered[j], ys));
        offset += 128 * yq[j];
    }
    auto* z = centered;
    kernels.project(packed.data(), yq, steps.data(), ys, offset, z, d, width_dim);
    float scale = 1e-15;
    for (int k = 0; k < width_dim; k++) {
        scale = std::max(scale, std::abs(checked(z[k])));
    }
    scale /= 127;
    int off = 0;
    alignas(64) signed char q[2048] = {};
    // The first eight bytes contain scale and norm. Zero query lanes mask them.
    for (int k = 0; k < width_dim - (bits == 4 ? 16 : 8); k++) {
        int ix = bits == 4 ? ((k / 2 + 8) / 64 * 128 + (k % 2) * 64 + (k / 2 + 8) % 64) : k + 8;
        q[ix] = static_cast<int8_t>(quantize(z[k], scale));
        off += (bits == 4 ? 8 : 128) * q[ix];
    }
    auto score = [&](int id) {
        const auto* u = nav_bytes + uint64_t(id) * stride;
        const int dot = compact ? kernels.dot4(u, q, read_bytes) : kernels.dot(u, q, width_dim);
        float s;
        float b;
        std::memcpy(&s, u, 4);
        std::memcpy(&b, u + 4, 4);
        return b - s * scale * static_cast<float>(dot - off);
    };
    const int seeds = std::min(count, std::max(narrow && ef <= 60 ? 256 : 128, top));
    // Count expanded nodes as well. A point outside the best ef seen so far
    // cannot be expanded in ef steps; a point outside the best limit cannot
    // be reranked. Periodic truncation only delays pruning, never changes it.
    const int width = std::min(count, std::max(limit, ef));
    const int cap = width + std::max(48, width / 2);
    T cutoff = {std::numeric_limits<float>::infinity(), count};
    auto trim = [&]() {
        std::nth_element(all.begin(), all.begin() + width - 1, all.end());
        cutoff = all[width - 1];
        all.resize(width);
    };
    all.reserve(seeds);
    for (int id = 0; id < seeds; id++) {
        all.emplace_back(score(id), id);
        seen[id] = stamp;
    }
    if (int(all.size()) > width) {
        trim();
    }
    heap.assign(all.begin(), all.end());
    std::make_heap(heap.begin(), heap.end(), std::greater<>());
    float bounds[10];
    std::fill_n(bounds, 10, std::numeric_limits<float>::infinity());

    // Empirical early stop only for compact Top10. ef still caps expansions.
    const float margin = top == 10 && bits == 4 ? (ef <= 60 ? .048f : .127f) : 0;
    for (int expanded = 0; expanded < ef && !heap.empty(); ++expanded) {
        auto [dist, node] = heap.front();
        if (dist < bounds[9]) {
            int j = 9;
            while ((j != 0) && bounds[j - 1] > dist) {
                bounds[j] = bounds[j - 1];
                j--;
            }
            bounds[j] = dist;
        } else if (expanded >= 12 && margin > 0 &&
                   dist > bounds[9] + margin * (qnorm + bounds[9])) {
            break;
        }
        std::pop_heap(heap.begin(), heap.end(), std::greater<>());
        heap.pop_back();
        neighbors.clear();
        // Compressed rows decode into the reusable neighbor buffer below.
        if (fused != nullptr && !fused->UsesGingerCsr()) {
            auto view = fused->GetNodeView(node);
            if (view.neighbor_count > graph.MaximumDegree() || view.neighbor_count > 64) {
                throw VsagException(ErrorType::INTERNAL_ERROR, "bad degree");
            }
            neighbors.assign(view.neighbors, view.neighbors + view.neighbor_count);
        } else {
            graph.GetNeighbors(node, neighbors);
        }
        for (auto id : neighbors) {
            if (id >= uint32_t(count)) {
                throw VsagException(ErrorType::INTERNAL_ERROR, "invalid D2 neighbor");
            }
            __builtin_prefetch(seen + id, 1);
        }
        if ((fused != nullptr) && !heap.empty()) {
            fused->PrefetchNodeHeader(heap[0].second);
        }
        uint64_t fresh = 0;
        for (auto id : neighbors) {
            if (seen[id] != stamp) {
                seen[id] = stamp;
                neighbors[fresh++] = id;

                pf((const char*)nav_bytes + uint64_t(id) * stride, read_bytes);
            }
        }
        for (uint64_t j = 0; j < fresh; ++j) {
            int id = static_cast<int>(neighbors[j]);
            T v{score(id), id};
            if (v.first > cutoff.first || (v.first == cutoff.first && v.second > cutoff.second)) {
                continue;
            }
            all.push_back(v);
            heap.push_back(v);
            std::push_heap(heap.begin(), heap.end(), std::greater<>());
            if (int(all.size()) >= cap) {
                trim();
            }
        }
    }
    const auto take = std::min<uint64_t>(limit, all.size());
    if (take < all.size()) {
        std::nth_element(all.begin(), all.begin() + static_cast<std::ptrdiff_t>(take), all.end());
    }
    Vector<InnerIdType> best(allocator);
    best.reserve(take);
    for (uint64_t i = 0; i < take; ++i) {
        best.push_back(all[i].second);
    }
    // Do not pin a large one-off shortlist. Concurrent searches hold private buffers;
    // only the first one returned stays cached. Exceptions free local storage.
    constexpr uint64_t max_cached_entries = 8192;
    if (heap.capacity() <= max_cached_entries) {
        heap.swap(scratch.pending);
    }
    if (all.capacity() <= max_cached_entries) {
        all.swap(scratch.candidates);
    }
    {
        std::lock_guard<std::mutex> lock(scratch_mutex_);
        if (idle_.marks.empty()) {
            std::swap(scratch, idle_);
        }
    }
    return best;
}
}  // namespace vsag
