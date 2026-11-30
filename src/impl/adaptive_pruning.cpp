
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

#include "adaptive_pruning.h"

#include <algorithm>
#include <cmath>
#include <utility>

#include "hash_types.h"

namespace vsag {

namespace {
constexpr const char* kEnabledKey = "adaptive_pruning";
constexpr const char* kStepKey = "adaptive_pruning_adjust_step";
constexpr const char* kReverseKey = "adaptive_pruning_apply_to_reverse";
constexpr const char* kUpperKey = "adaptive_pruning_apply_to_upper";
constexpr const char* kRemovedFillKey = "fill_rejected";
constexpr const char* kRemovedPrefixedFillKey = "adaptive_pruning_fill_rejected";
}  // namespace

bool
AdaptivePruningParameter::IsConfigKey(std::string_view key) {
    return key == kEnabledKey || key == kStepKey || key == kReverseKey || key == kUpperKey ||
           key == kRemovedFillKey || key == kRemovedPrefixedFillKey;
}

void
AdaptivePruningParameter::FromJson(const JsonType& json) {
    CHECK_ARGUMENT(json.IsObject(),
                   "adaptive_pruning must be an object; use the flat bool field "
                   "adaptive_pruning under index_param");
    const bool has_removed_fill =
        json.Contains(kRemovedFillKey) || json.Contains(kRemovedPrefixedFillKey);
    CHECK_ARGUMENT(not has_removed_fill,
                   "fill_rejected has been removed; rejected neighbors are never filled");
    // Parse a complete configuration: omitted fields reset to defaults on every call.
    *this = AdaptivePruningParameter{};
    if (json.Contains(kEnabledKey)) {
        CHECK_ARGUMENT(json[kEnabledKey].IsBool(),
                       "adaptive_pruning must be a boolean; the experimental nested object "
                       "schema is no longer supported, rebuild the index with flat keys");
        enabled = json[kEnabledKey].GetBool();
    }
    if (json.Contains(kStepKey)) {
        adjust_step = json[kStepKey].GetFloat();
    }
    if (json.Contains(kReverseKey)) {
        apply_to_reverse = json[kReverseKey].GetBool();
    }
    if (json.Contains(kUpperKey)) {
        apply_to_upper = json[kUpperKey].GetBool();
    }
}

JsonType
AdaptivePruningParameter::ToJson() const {
    JsonType json;
    json[kEnabledKey].SetBool(enabled);
    json[kStepKey].SetFloat(adjust_step);
    json[kReverseKey].SetBool(apply_to_reverse);
    json[kUpperKey].SetBool(apply_to_upper);
    return json;
}

void
AdaptivePruningParameter::Validate(float alpha) const {
    if (not enabled) {
        return;
    }
    const bool valid_thresholds = std::isfinite(alpha) && std::isfinite(adjust_step) &&
                                  adjust_step >= 0 && alpha - 2 * adjust_step > 0 &&
                                  std::isfinite(alpha + 3 * adjust_step);
    CHECK_ARGUMENT(valid_thresholds,
                   "adaptive_pruning requires finite alpha/step, step >= 0 and "
                   "alpha - 2*step > 0 (alpha=" +
                       std::to_string(alpha) + ", adjust_step=" + std::to_string(adjust_step) +
                       ")");
    CHECK_ARGUMENT(not apply_to_upper,
                   "adaptive_pruning_apply_to_upper is reserved for future use and is not "
                   "supported yet; set it to false to use bottom-layer selection");
}

Vector<PruningCandidate>
select_edges_adaptive(Vector<PruningCandidate>& candidates,
                      InnerIdType center,
                      uint64_t target_degree,
                      float alpha,
                      const AdaptivePruningParameter& parameter,
                      const std::function<float(InnerIdType, InnerIdType)>& distance,
                      Allocator* allocator,
                      AdaptivePruningStats* stats) {
    CHECK_ARGUMENT(parameter.enabled, "select_edges_adaptive requires enabled adaptive_pruning");
    parameter.Validate(alpha);
    AdaptivePruningStats result;
    result.second_alpha = alpha;
    Vector<PruningCandidate> accepted(allocator);
    if (target_degree == 0 || candidates.empty()) {
        if (stats != nullptr) {
            *stats = result;
        }
        return accepted;
    }
    for (const auto& candidate : candidates) {
        const bool valid_distance = std::isfinite(candidate.first) && candidate.first >= 0;
        CHECK_ARGUMENT(valid_distance,
                       "adaptive_pruning requires finite non-negative L2 distances");
    }
    std::sort(candidates.begin(), candidates.end());
    UnorderedSet<InnerIdType> seen(allocator);
    candidates.erase(
        std::remove_if(
            candidates.begin(),
            candidates.end(),
            [&](const auto& c) { return c.second == center || not seen.insert(c.second).second; }),
        candidates.end());
    accepted.reserve(std::min<uint64_t>(target_degree, candidates.size()));
    Vector<PruningCandidate> rejected(allocator);
    auto scan = [&](const Vector<PruningCandidate>& input,
                    float threshold,
                    Vector<PruningCandidate>& failures) {
        for (const auto& candidate : input) {
            if (accepted.size() == target_degree) {
                break;
            }
            bool good = true;
            for (const auto& selected : accepted) {
                float pair_distance = distance(selected.second, candidate.second);
                ++result.distance_calls;
                // Finite inputs can still overflow squared L2; keep this check in release builds.
                const bool valid_distance = std::isfinite(pair_distance) && pair_distance >= 0;
                CHECK_ARGUMENT(
                    valid_distance,
                    "adaptive_pruning requires finite non-negative pairwise L2 distances");
                if (threshold * pair_distance < candidate.first) {
                    good = false;
                    break;
                }
            }
            if (good) {
                accepted.push_back(candidate);
            } else {
                failures.push_back(candidate);
            }
        }
    };
    scan(candidates, alpha, rejected);
    result.initial_accepted = accepted.size();
    result.initial_rejected = rejected.size();
    if (parameter.adjust_step == 0) {
        // A zero step keeps the single-pass result, including any unused capacity.
    } else if (not accepted.empty() && accepted.size() < target_degree) {
        result.branch = AdaptivePruningBranch::RELAX;
        const double ratio =
            static_cast<double>(target_degree) / static_cast<double>(accepted.size());
        int steps = 1;
        if (ratio > 3) {
            steps = 3;
        } else if (ratio > 1.5) {
            steps = 2;
        }
        result.second_alpha = alpha + static_cast<float>(steps) * parameter.adjust_step;
        Vector<PruningCandidate> remaining(allocator);
        scan(rejected, result.second_alpha, remaining);
    } else if (accepted.size() == target_degree) {
        result.branch = AdaptivePruningBranch::TIGHTEN;
        const double ratio =
            static_cast<double>(rejected.size()) / static_cast<double>(target_degree);
        int steps = 2;
        if (ratio >= 5) {
            steps = 0;
        } else if (ratio >= 2.5) {
            steps = 1;
        }
        result.second_alpha = alpha - static_cast<float>(steps) * parameter.adjust_step;
        // With zero tightening steps the first pass already has the same result.
        if (steps != 0) {
            accepted.clear();
            // Reuse the first-pass reject allocation, kept separate so the fallback below
            // can tell tightened-pass failures apart from the original rejects.
            auto tightened_rejects = std::move(rejected);
            tightened_rejects.clear();
            // The normalized original list is exactly sorted(A+B) followed by unscanned tail T.
            scan(candidates, result.second_alpha, tightened_rejects);
            if (accepted.size() < target_degree) {
                Vector<PruningCandidate> remaining(allocator);
                scan(tightened_rejects, alpha, remaining);
            }
        }
    }
    std::sort(accepted.begin(), accepted.end());
    if (stats != nullptr) {
        *stats = result;
    }
    return accepted;
}

}  // namespace vsag
