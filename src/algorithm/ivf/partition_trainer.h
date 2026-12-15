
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

#pragma once

#include <algorithm>
#include <limits>

#include "container_types.h"
#include "impl/logger/logger.h"
#include "vsag/dataset.h"

namespace vsag {

// The callback retains the native dense or bounded-row training implementation.
// Compare the second codebook error and retain both codebooks from the same round.
template <typename TrainAndGetResidual>
static inline __attribute__((always_inline)) void
TrainAdditiveCentroids(const DatasetPtr& centroids_s,
                       const DatasetPtr& centroids_t,
                       Vector<float>& data_centroids_s_tmp,
                       Vector<float>& data_centroids_t_tmp,
                       Vector<float>& data_centroids_s,
                       Vector<float>& data_centroids_t,
                       TrainAndGetResidual&& train_and_get_residual) {
    // train loop
    double min_err = std::numeric_limits<double>::max();
    for (uint64_t i = 0; i < 2; ++i) {
        double err_to_s = 0.0;
        double err_to_t = 0.0;
        train_and_get_residual(centroids_s, data_centroids_s_tmp.data(), &err_to_s);
        logger::info("gnoimi train iter: {}, err of centroids_s: {}", i, err_to_s);

        train_and_get_residual(centroids_t, data_centroids_t_tmp.data(), &err_to_t);
        logger::info("gnoimi train iter: {}, err of centroids_t: {}", i, err_to_t);

        if (err_to_t < min_err) {
            min_err = err_to_t;
            std::copy(
                data_centroids_s_tmp.begin(), data_centroids_s_tmp.end(), data_centroids_s.begin());
            std::copy(
                data_centroids_t_tmp.begin(), data_centroids_t_tmp.end(), data_centroids_t.begin());
        }
    }
}

}  // namespace vsag
