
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

#include "sindi_maxscore.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "vsag/filter.h"
#include "vsag_exception.h"

namespace vsag {

SindiMaxScore::SindiMaxScore(uint32_t window_size,
                             SparseValueQuantizationType type,
                             Allocator* allocator)
    : type_(type),
      code_size_(sindi_datacell_utils::GetValueCodeSize(type)),
      terms_(allocator),
      scores_(window_size, 0.0, allocator),
      candidates_(allocator) {
}

float
SindiMaxScore::Value(const SindiTermPostingView& posting, uint32_t i) const {
    if (type_ == SparseValueQuantizationType::FP32) {
        float value;
        std::memcpy(
            &value, posting.values + static_cast<uint64_t>(i) * sizeof(float), sizeof(value));
        return value;
    }
    // Match SparseTermComputer's SQ8 inner product on stored codes.
    if (type_ == SparseValueQuantizationType::SQ8) {
        return posting.values[i];
    }
    return sindi_datacell_utils::DecodeValue(
        posting.values + static_cast<uint64_t>(i) * code_size_, type_, nullptr);
}

bool
SindiMaxScore::SearchWindow(uint32_t window,
                            const MutableSindiTermDataCell* mutable_data,
                            const ImmutableSindiTermDataCell* immutable_data,
                            const SparseVector& query,
                            const InnerSearchParam& param,
                            MaxHeap& heap,
                            const uint64_t* filter_callback_remaining) {
    terms_.clear();
    const auto& filter = param.is_inner_id_allowed;
    float threshold = heap.size() == param.ef ? -heap.top().first : 0.0F;
    for (uint32_t i = 0; i < query.len_; ++i) {
        const double weight = query.vals_[i];
        if (weight == 0) {
            continue;
        }
        const auto posting = immutable_data != nullptr
                                 ? immutable_data->GetTermPostingView(query.ids_[i], window)
                                 : mutable_data->GetTermPostingView(query.ids_[i], window);
        if (posting.count == 0) {
            continue;
        }
        // Build, Add and legacy snapshot loading all sort by descending value.
        const auto maximum = Value(posting, 0);
        const auto minimum = Value(posting, posting.count - 1);
        const bool valid = std::isfinite(maximum) and minimum >= 0 and maximum >= minimum;
        CHECK_ARGUMENT(valid, "SINDI MaxScore needs finite nonnegative posting values");
        if (maximum == 0) {
            continue;
        }
        terms_.push_back({posting, weight, weight * maximum, 0});
        // With one posting per (document, term), the kth value alone guarantees
        // k scores at least this high. A filter could invalidate that guarantee.
        if (filter == nullptr and posting.count >= param.ef) {
            const auto lower = weight * Value(posting, static_cast<uint32_t>(param.ef - 1));
            threshold = std::max(threshold, static_cast<float>(lower));
        }
    }

    std::sort(terms_.begin(), terms_.end(), [](const Term& a, const Term& b) {
        return a.bound > b.bound;
    });
    // The heap stores FP32 scores. Allow one ULP for rounding when comparing
    // double-precision sums to its cutoff and retain ties for ID ordering.
    const double cutoff = std::nextafter(threshold, 0.0F);
    double remaining = 0;
    std::for_each(terms_.rbegin(), terms_.rend(), [&remaining](Term& term) {
        term.remaining = remaining;
        remaining += term.bound;
    });
    if (remaining < cutoff) {
        return false;
    }

    Accumulate(cutoff);
    const auto offset = static_cast<InnerIdType>(window * scores_.size());
    for (const auto id : candidates_) {
        const auto score = static_cast<float>(scores_[id]);
        scores_[id] = 0;
        CHECK_ARGUMENT(std::isfinite(score), "SINDI MaxScore score is not finite");
        const auto inner_id = offset + id;
        const std::pair<float, InnerIdType> hit{-score, inner_id};
        if (score <= 0 or (heap.size() == param.ef and hit >= heap.top())) {
            continue;
        }
        if (param.distance_threshold and not param.enable_reorder and
            1.0F - score > *param.distance_threshold) {
            continue;
        }
        if (filter == nullptr or filter->CheckValid(inner_id)) {
            heap.push(hit);
            if (heap.size() > param.ef) {
                heap.pop();
            }
        }
        if (filter_callback_remaining != nullptr and *filter_callback_remaining == 0) {
            return true;
        }
    }
    return false;
}

void
SindiMaxScore::Accumulate(double cutoff) {
    // MaxScore pivot: the low-bound suffix cannot reach the cutoff alone.
    // Walk essential lists in decreasing bound order. For a previously unseen
    // ID the current contribution plus the remaining bounds must suffice.
    candidates_.clear();
    for (const auto& term : terms_) {
        const bool essential = term.bound + term.remaining >= cutoff;
        if (not essential) {
            // Only refine candidates still able to compete. The posting order
            // precludes doc-ID seeks, so probe the window accumulator by ID.
            std::erase_if(candidates_, [&](uint16_t id) {
                if (scores_[id] + term.bound + term.remaining < cutoff) {
                    scores_[id] = 0;
                    return true;
                }
                return false;
            });
            if (candidates_.empty()) {
                break;
            }
        }
        // Once all earlier candidates have received this term, a low
        // contribution also rules out the rest of the value-ordered list.
        auto pending = candidates_.size();
        for (uint32_t i = 0; i < term.posting.count; ++i) {
            const auto id = term.posting.ids[i];
            auto& score = scores_[id];
            if (score == 0 and not essential) {
                continue;
            }
            const double contribution = term.weight * Value(term.posting, i);
            if (score == 0) {
                if (contribution == 0 or contribution + term.remaining < cutoff) {
                    if (pending == 0) {
                        break;
                    }
                    continue;
                }
                candidates_.push_back(id);
            } else {
                --pending;
            }
            score += contribution;
            if (not essential and pending == 0) {
                break;
            }
        }
    }
}

}  // namespace vsag
