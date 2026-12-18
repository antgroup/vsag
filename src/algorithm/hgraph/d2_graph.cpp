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
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>

#include "impl/blas/blas_function.h"
#include "lite/fp16_codec.h"
#include "simd/d2_simd.h"
namespace vsag {
using namespace std;
namespace {
using T = pair<float, int>;
float
scale(float* x, int d) {
    float m = 1e-15;
    for (int j = 0; j < d; j++) m = max(m, abs(x[j]));
    return m / 127;
}
inline void
pf(const char* p, int n) {
    for (int i = 0; i < n; i += 64) __builtin_prefetch(p + i);
}
}  // namespace
void
D2Graph::Train(const float* x, const vector<int>& rows, int dim, int nav) {
    count = rows.size();
    d = dim;
    D = nav;
    vector<int> perm(count);
    iota(perm.begin(), perm.end(), 0);
    mt19937 rng(97);
    shuffle(perm.begin(), perm.end(), rng);
    const int m = min(80000, count);
    vector<float> sample(m * d), cov(d * d), eig(d), v(d * D);
    mu.assign(d, 0);
    for (int i = 0; i < m; i++)
        for (int j = 0; j < d; j++) mu[j] += x[uint64_t(perm[i]) * d + j];
    for (auto& t : mu) t /= m;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < d; j++) sample[i * d + j] = x[uint64_t(perm[i]) * d + j] - mu[j];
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
    if (BlasFunction::Ssyev(BlasFunction::RowMajor, 'V', 'U', d, cov.data(), d, eig.data()))
        throw runtime_error("D2 PCA failed");
    packed.resize(d * D);
    for (int j = 0; j < d; j++)
        for (int k = 0; k < D; k++)
            packed[(k / 64) * 64 * d + j * 64 + k % 64] =
                lite::detail::encode_fp16(v[j * D + k] = cov[j * d + d - 1 - k]);
    code.resize(uint64_t(count) * D + 63);
    auto nav_bytes = code.data() + ((64 - uintptr_t(code.data()) % 64) % 64);
    meta.resize(count);
    residual.resize(uint64_t(count) * d + 63);
    auto residual_bytes = residual.data() + ((64 - uintptr_t(residual.data()) % 64) % 64);
    scales.resize(residual.size() / 64);
    constexpr int batch = 4096;
    vector<float> b(batch * d), z(batch * D);
    for (int i = 0; i < count; i += batch) {
        int n = min(batch, count - i);
        for (int r = 0; r < n; r++)
            for (int j = 0; j < d; j++) b[r * d + j] = x[uint64_t(rows[i + r]) * d + j] - mu[j];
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
            for (int j = 0; j < d; j++) norm += b[r * d + j] * b[r * d + j];
            float step = scale(z.data() + r * D, D);
            meta[i + r] = {step, 0.5F * norm};
            for (int j = 0; j < D; j++) {
                int t = nearbyintf(z[r * D + j] / step);
                nav_bytes[uint64_t(i + r) * D + j] = 128 + t;
                z[r * D + j] = step * t;
            }
        }
        BlasFunction::Sgemm(BlasFunction::RowMajor,
                            BlasFunction::NoTrans,
                            BlasFunction::Trans,
                            n,
                            d,
                            D,
                            -1,
                            z.data(),
                            D,
                            v.data(),
                            D,
                            1,
                            b.data(),
                            d);
        for (int j = 0; j < n * d; j += 64) {
            float step = scale(b.data() + j, 64);
            auto t = uint64_t(i) * d + j;
            scales[t / 64] = lite::detail::encode_fp16(step);
            for (int k = 0; k < 64; k++) residual_bytes[t + k] = nearbyintf(b[j + k] / step);
        }
    }
}
vector<pair<float, int>>
D2Graph::Search(const float* y, int ef, int R, int top) const {
    struct Scratch {
        vector<unsigned short> marks;
        int generation = 0;
        vector<T> pending, candidates;
    };
    thread_local Scratch scratch;
    if (scratch.marks.size() < uint64_t(count))
        scratch.marks.resize(count);
    if (++scratch.generation == 65536) {
        fill(scratch.marks.begin(), scratch.marks.end(), 0);
        scratch.generation = 1;
    }
    const int stamp = scratch.generation;
    auto seen = scratch.marks.data();
    vector<T> heap, all;
    heap.swap(scratch.pending);
    all.swap(scratch.candidates);
    const int D = this->D;
    const int d = this->d;
    const auto nav_bytes = code.data() + ((64 - uintptr_t(code.data()) % 64) % 64);
    alignas(64) signed char qc[2048];
    alignas(64) float z[2048];
    alignas(64) float centered[2048];
    for (int j = 0; j < d; j++) centered[j] = y[j] - mu[j];
    int ids[1024];
    constexpr int B = 1;
    auto pos = offset.data();
    const auto half = residual.data() + ((64 - uintptr_t(residual.data()) % 64) % 64);
    const auto& kernels = d2::GetKernels();
    kernels.project(packed.data(), centered, z, d, D);
    float qs = scale(z, D);
    int off = 0;
    for (int j = 0; j < D; j++) {
        qc[j] = nearbyintf(z[j] / qs);
        off += 128 * qc[j];
    }
    heap.clear();
    all.clear();
    auto score = [&](int id) {
        auto p = nav_bytes + uint64_t(id) * D;
        return meta[id].bias - qs * meta[id].scale * (kernels.dot(p, qc, D) - off);
    };
    // A contiguous sample trades random routing hops for a streaming scan.
    const int seeds = min(count, 512);
    for (int id = 0; id < seeds; id++) {
        all.emplace_back(score(id), id);
        seen[id] = stamp;
    }
    // Keep every seed reachable even when its neighbors were marked above.
    heap.assign(all.begin(), all.end());
    make_heap(heap.begin(), heap.end(), greater<T>());
    int exp = 0;
    while (exp < ef && !heap.empty()) {
        int l = min({B, ef - exp, int(heap.size())}), cnt = 0;
        const int* adj[16];
        int deg[16];
        for (int b = 0; b < l; b++) {
            int w = heap.front().second;
            adj[b] = edges.data() + pos[w];
            deg[b] = pos[w + 1] - pos[w];
            pf((const char*)adj[b], deg[b] * 4);
            pop_heap(heap.begin(), heap.end(), greater<T>());
            heap.pop_back();
        }
        exp += l;
        for (int b = 0; b < l; b++)
            for (int j = 0; j < deg[b]; j++) {
                int id = adj[b][j];
                ids[cnt++] = id;
                __builtin_prefetch(&seen[id]);
            }
        int u = 0;
        for (int j = 0; j < cnt; j++) {
            int id = ids[j];
            if (seen[id] != stamp) {
                seen[id] = stamp;
                ids[u++] = id;
                __builtin_prefetch(&meta[id]);
                pf((const char*)nav_bytes + uint64_t(id) * D, D);
            }
        }
        for (int j = 0; j < u; j++) {
            int id = ids[j];
            float dis = score(id);
            heap.emplace_back(dis, id);
            push_heap(heap.begin(), heap.end(), greater<T>());
            all.emplace_back(dis, id);
        }
    }
    float yn = 0;
    for (int j = 0; j < d; j++) yn += centered[j] * centered[j];

    int r = min(R, int(all.size()));
    if (r < int(all.size()))
        nth_element(all.begin(), all.begin() + r, all.end());
    vector<T> best;
    best.reserve(r);
    for (int j = -5; j < r; j++) {
        if (j + 5 < r) {
            auto base = uint64_t(all[j + 5].second) * d;
            pf((const char*)(half + base), d);
            pf((const char*)(scales.data() + base / 64), d / 32);
        }
        if (j < 0)
            continue;
        int id = all[j].second;
        uint64_t base = uint64_t(id) * d;
        auto p = half + base;
        auto cp = nav_bytes + uint64_t(id) * D;
        float dist =
            meta[id].bias -
            kernels.rerank(p, scales.data() + base / 64, centered, cp, z, meta[id].scale, d, D);
        best.emplace_back(max(0.f, yn + 2 * dist), id);
    }
    int take = min(top, r);
    partial_sort(best.begin(), best.begin() + take, best.end());
    best.resize(take);
    heap.swap(scratch.pending);
    all.swap(scratch.candidates);
    return best;
}
}  // namespace vsag
