// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include "datacell/flatten_interface.h"
#include "impl/pipnn/pipnn_graph_builder.h"
#include "quantization/scalar_quantization/scalar_quantization_trainer.h"
#include "utils/training_rows.h"

namespace vsag {

// For ordered, complete FP32 L2 root builds only. Capture the legacy global SQ8
// training sample (including its original order and repeated sample indices) and
// the selected routing rows while the input is already being read by PiPNN.
class SQ8RoutePreparation {
public:
    // Charge the added live payload conservatively against only the byte/dimension
    // portion of the RaBitQ scalar build store eliminated by deferral. Metadata and
    // code sums saved by deferral are not credited. The training and encode phases
    // are charged together even though their scratch does not actually overlap.
    // This is a payload bound, not an estimate of the entire process RSS.
    static bool
    FitsBuildBudget(uint64_t count, uint64_t dim, uint64_t selected) {
        if (count < 16 || count > std::numeric_limits<InnerIdType>::max() || dim == 0 ||
            dim > std::numeric_limits<int32_t>::max() || selected > count) {
            return false;
        }
        uint64_t remaining = count * dim;
        auto charge = [&remaining](uint64_t rows, uint64_t bytes) {
            if (rows > remaining / bytes) {
                return false;
            }
            remaining -= rows * bytes;
            return true;
        };
        const auto samples = ScalarQuantizationTrainer::GetSampleSchedule(count).count;
        const auto width = std::min(dim, ScalarQuantizationTrainer::ROW_TRAINING_WIDTH);
        const auto window = PiPNNGraphBuilder::ObservationWindowRows(count, dim);
        const auto row_bytes = dim * sizeof(float);
        return charge(window, row_bytes) && charge(count, sizeof(int)) &&
               charge(samples, row_bytes) && charge(samples, sizeof(SampleSlot)) &&
               charge(samples, width * sizeof(float)) &&
               // The trainer's two truncation heaps, conservatively charged at full sample size.
               charge(samples, 4 * sizeof(float)) && charge(1, width * sizeof(float)) &&
               // Centroid sum and the SQ8 lower/difference arrays.
               charge(3, row_bytes) && charge(selected, sizeof(InnerIdType)) &&
               charge(selected, row_bytes) && charge(selected, dim) &&
               charge(std::min(selected, ENCODE_BATCH), dim);
    }

    SQ8RoutePreparation(uint64_t count,
                        int32_t dim,
                        std::span<const int> route_levels,
                        FlattenInterfacePtr codes)
        : count_(count), dim_(dim), codes_(std::move(codes)) {
        CHECK_ARGUMENT(count != 0 && dim > 0 && route_levels.size() == count && codes_ &&
                           codes_->SupportsTrainingRows(),
                       "invalid SQ8 route preparation");
        CHECK_ARGUMENT(count <= std::numeric_limits<InnerIdType>::max(),
                       "SQ8 route input exceeds inner ID range");
        selected_.reserve(std::count_if(
            route_levels.begin(), route_levels.end(), [](int level) { return level >= 0; }));
        for (uint64_t id = 0; id < count; ++id) {
            if (route_levels[id] >= 0) {
                selected_.push_back(static_cast<InnerIdType>(id));
            }
        }
        if (selected_.empty()) {
            return;
        }
        // Match ScalarQuantizationTrainer::sample_train_data, not a sample of
        // routing rows. The sorted schedule is for physical reads only.
        const auto [samples, step] = ScalarQuantizationTrainer::GetSampleSchedule(count);
        schedule_.reserve(samples);
        for (uint64_t slot = 0; slot < samples; ++slot) {
            schedule_.emplace_back((slot * step) % count, slot);
        }
        std::sort(schedule_.begin(), schedule_.end());
        CHECK_ARGUMENT(samples <= sample_.max_size() / static_cast<uint64_t>(dim) &&
                           selected_.size() <= route_.max_size() / static_cast<uint64_t>(dim),
                       "SQ8 route capture extent overflow");
        sample_.resize(samples * dim);
        route_.resize(selected_.size() * dim);
    }

    // Called synchronously, in physical ID order, from the root preparation scan.
    void
    ObserveRow(uint64_t id, const float* row) {
        CHECK_ARGUMENT(id == observed_ && id < count_ && row != nullptr,
                       "SQ8 route rows are not in physical order");
        ++observed_;
        while (next_sample_ < schedule_.size() && schedule_[next_sample_].first == id) {
            const auto slot = schedule_[next_sample_++].second;
            std::memcpy(sample_.data() + slot * dim_, row, RowBytes());
        }
        if (next_route_ < selected_.size() && selected_[next_route_] == id) {
            std::memcpy(route_.data() + next_route_ * dim_, row, RowBytes());
            ++next_route_;
        }
        if (observed_ == count_ && !selected_.empty()) {
            Finish();
        }
    }

    [[nodiscard]] bool
    Ready() const {
        return observed_ == count_;
    }

    [[nodiscard]] InnerIdType
    CompactId(InnerIdType id) const {
        const auto position = std::lower_bound(selected_.begin(), selected_.end(), id);
        CHECK_ARGUMENT(position != selected_.end() && *position == id,
                       "SQ8 route ID was not captured");
        return static_cast<InnerIdType>(position - selected_.begin());
    }

    [[nodiscard]] const std::vector<InnerIdType>&
    OriginalIds() const {
        return selected_;
    }

    [[nodiscard]] const FlattenInterfacePtr&
    Codes() const {
        return codes_;
    }

private:
    using SampleSlot = std::pair<uint64_t, uint64_t>;
    static constexpr uint64_t ENCODE_BATCH = 1024;

    [[nodiscard]] uint64_t
    RowBytes() const {
        return static_cast<uint64_t>(dim_) * sizeof(float);
    }

    void
    Finish() {
        CHECK_ARGUMENT(next_sample_ == schedule_.size() && next_route_ == selected_.size(),
                       "incomplete SQ8 route capture");
        // Deliberately use a row provider, not a contiguous FP32 view: the
        // existing trainer processes 32 columns at a time and avoids copying
        // the entire training sample again. For L2 it sees the same per-column
        // values and sample order as the legacy contiguous trainer.
        const TrainingRows rows(
            schedule_.size(),
            dim_,
            [](const void* context, uint64_t id, float* out) {
                const auto& self = *static_cast<const SQ8RoutePreparation*>(context);
                std::memcpy(out, self.sample_.data() + id * self.dim_, self.RowBytes());
            },
            this,
            [](const void* context, uint64_t id, uint64_t begin, uint64_t width, float* out) {
                const auto& self = *static_cast<const SQ8RoutePreparation*>(context);
                std::memcpy(
                    out, self.sample_.data() + id * self.dim_ + begin, width * sizeof(float));
            });
        codes_->TrainRows(rows);
        decltype(sample_)().swap(sample_);
        decltype(schedule_)().swap(schedule_);
        const auto count = static_cast<InnerIdType>(selected_.size());
        codes_->Resize(count);
        // Bounded encoder scratch and compact, monotonic code IDs.
        for (InnerIdType begin = 0; begin < count;) {
            const auto rows_in_batch =
                std::min(static_cast<InnerIdType>(ENCODE_BATCH), count - begin);
            codes_->BatchInsertVector(route_.data() + static_cast<uint64_t>(begin) * dim_,
                                      rows_in_batch);
            begin += rows_in_batch;
        }
        decltype(route_)().swap(route_);
    }

    uint64_t count_;
    int32_t dim_;
    FlattenInterfacePtr codes_;
    std::vector<InnerIdType> selected_;
    std::vector<SampleSlot> schedule_;
    std::vector<float> sample_;
    std::vector<float> route_;
    uint64_t observed_{0};
    uint64_t next_sample_{0};
    uint64_t next_route_{0};
};

}  // namespace vsag
