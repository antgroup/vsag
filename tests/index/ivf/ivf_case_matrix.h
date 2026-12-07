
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

#include "ivf_test_fixture.h"

namespace fixtures {

template <typename Fn>
void
RunWithGeneratedBlockSizeLimit(Fn&& fn) {
    const fixtures::BlockSizeLimitGuard guard(2 * 1024 * 1024);
    fn();
}

inline float
AdjustIVFRecall(float recall,
                const std::string& train_type,
                const std::string& base_quantization_str,
                int64_t dim) {
    if (train_type == "kmeans") {
        recall *= 0.8F;
    }
    if (base_quantization_str == "fp16") {
        recall *= (dim < 8192 ? (1.0F - static_cast<float>(dim) / 8192.0F) : 0.0F);
    }
    return recall;
}

template <typename Cases, typename RecallFn, typename Fn>
void
ForEachIVFCase(const fixtures::IVFResourcePtr& resource,
               const Cases& test_cases,
               RecallFn&& recall_fn,
               Fn&& fn) {
    for (const auto& metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (const auto& train_type : resource->train_types) {
                for (const auto& [base_quantization_str, base_recall] : test_cases) {
                    const auto recall =
                        recall_fn(base_recall, train_type, base_quantization_str, dim);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    fn(IVFDenseBuildInput{metric_type,
                                          dim,
                                          train_type,
                                          base_quantization_str,
                                          resource->base_count},
                       recall);
                }
            }
        }
    }
}

template <typename Cases, typename Fn>
void
ForEachIVFCase(const fixtures::IVFResourcePtr& resource, const Cases& test_cases, Fn&& fn) {
    ForEachIVFCase(resource, test_cases, AdjustIVFRecall, std::forward<Fn>(fn));
}

}  // namespace fixtures
