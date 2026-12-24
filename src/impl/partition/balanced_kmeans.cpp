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

#include "balanced_kmeans.h"

#include <algorithm>
#include <numeric>
#include <utility>

namespace vsag {
namespace {

// Row ID breaks projection ties, including the case where all rows are identical.
using RankedRow = std::pair<double, uint64_t>;

class Bisector {
public:
    Bisector(const float* data, uint64_t dim, uint32_t iterations, std::vector<uint32_t>& labels)
        : data_(data),
          dim_(dim),
          iterations_(iterations),
          labels_(labels),
          left_(dim),
          right_(dim) {
    }

    void
    Split(RankedRow* rows, uint64_t count, uint32_t leaves, uint32_t first_label) {
        if (leaves == 1 or leaves == count) {
            for (uint64_t i = 0; i < count; ++i) {
                labels_[rows[i].second] =
                    first_label + (leaves == 1 ? 0 : static_cast<uint32_t>(i));
            }
            return;
        }

        // Reserve exactly the sum of the left leaves' capacities, also for odd leaf counts.
        const uint32_t left_leaves = leaves / 2;
        const uint64_t left_count =
            (count / leaves) * left_leaves + std::min<uint64_t>(count % leaves, left_leaves);
        bisect(rows, count, left_count);
        Split(rows, left_count, left_leaves, first_label);
        Split(
            rows + left_count, count - left_count, leaves - left_leaves, first_label + left_leaves);
    }

private:
    const float*
    farthest(const RankedRow* rows, uint64_t count, const float* seed) const {
        const float* best = seed;
        double max_dist = 0;
        for (uint64_t i = 0; i < count; ++i) {
            const float* point = data_ + rows[i].second * dim_;
            double dist = 0;
            for (uint64_t d = 0; d < dim_; ++d) {
                const double delta = static_cast<double>(point[d]) - seed[d];
                dist += delta * delta;
            }
            if (dist > max_dist) {
                best = point;
                max_dist = dist;
            }
        }
        return best;
    }

    void
    bisect(RankedRow* rows, uint64_t count, uint64_t left_count) {
        const float* a = farthest(rows, count, data_ + rows[0].second * dim_);
        const float* b = farthest(rows, count, a);
        std::copy_n(a, dim_, left_.begin());
        std::copy_n(b, dim_, right_.begin());
        auto* middle = rows + left_count;
        auto* end = rows + count;
        for (uint32_t step = 0; step < iterations_; ++step) {
            // The difference of the squared distances to the two means is
            // 2 * x.(right - left) plus a constant. Selecting the smallest left_count
            // projections exactly minimizes the assignment cost for these capacities.
            for (uint64_t d = 0; d < dim_; ++d) {
                right_[d] -= left_[d];
            }
            for (auto* row = rows; row != end; ++row) {
                const float* point = data_ + row->second * dim_;
                double score = 0;
                for (uint64_t d = 0; d < dim_; ++d) {
                    score += (point[d] - left_[d]) * right_[d];
                }
                row->first = score;
            }
            if (step > 0 and *std::max_element(rows, middle) < *std::min_element(middle, end)) {
                break;  // The previous assignment is still optimal.
            }
            std::nth_element(rows, middle, end);
            if (step + 1 == iterations_) {
                break;
            }
            std::fill(left_.begin(), left_.end(), 0.0);
            std::fill(right_.begin(), right_.end(), 0.0);
            for (auto* row = rows; row != end; ++row) {
                const float* point = data_ + row->second * dim_;
                auto& sum = row < middle ? left_ : right_;
                for (uint64_t d = 0; d < dim_; ++d) {
                    sum[d] += point[d];
                }
            }
            for (uint64_t d = 0; d < dim_; ++d) {
                left_[d] /= static_cast<double>(left_count);
                right_[d] /= static_cast<double>(count - left_count);
            }
        }
    }

    const float* data_;
    uint64_t dim_;
    uint32_t iterations_;
    std::vector<uint32_t>& labels_;
    std::vector<double> left_;
    std::vector<double> right_;
};

}  // namespace

std::vector<uint32_t>
balanced_kmeans(
    const float* data, uint64_t count, uint64_t dim, uint32_t partitions, uint32_t iterations) {
    std::vector<uint32_t> labels(count);
    if (partitions == 1) {
        return labels;
    }
    if (partitions == count) {
        std::iota(labels.begin(), labels.end(), 0U);
        return labels;
    }
    std::vector<RankedRow> rows(count);
    for (uint64_t i = 0; i < count; ++i) {
        rows[i].second = i;
    }
    Bisector(data, dim, iterations, labels).Split(rows.data(), count, partitions, 0);
    return labels;
}

}  // namespace vsag
