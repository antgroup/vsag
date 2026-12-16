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

#include "algorithm/lazy_index/lazy_transition_controller.h"
#include "index_common_param.h"

namespace vsag {

class LazyIndex : public InnerIndexInterface {
public:
    using Phase = LazyTransitionController::Phase;
    using TargetFactory = InnerIndexPtr (*)(const ParamPtr&, const IndexCommonParam&);

    std::vector<int64_t>
    Add(const DatasetPtr& data) override;

    std::vector<int64_t>
    Build(const DatasetPtr& data) override;

    float
    CalcDistanceById(const DatasetPtr& query,
                     int64_t id,
                     bool calculate_precise_distance = true) const override;

    float
    CalcDistanceById(const float* query,
                     int64_t id,
                     bool calculate_precise_distance = true) const override;

    DatasetPtr
    CalcDistancesById(const float* query,
                      const int64_t* ids,
                      int64_t count,
                      bool calculate_precise_distance = true,
                      int64_t topk = -1) const override;

    DatasetPtr
    CalcDistancesById(const DatasetPtr& query,
                      const int64_t* ids,
                      int64_t count,
                      bool calculate_precise_distance = true,
                      int64_t topk = -1) const override;

    uint64_t
    EstimateMemory(uint64_t num_elements) const override;

    DatasetPtr
    ExportIDs() const override;

    [[nodiscard]] bool
    CheckIdExist(int64_t id) const override;

    [[nodiscard]] int64_t
    GetNumElements() const override;

    [[nodiscard]] int64_t
    GetNumberRemoved() const override;

    [[nodiscard]] DatasetPtr
    GetDataByIds(const int64_t* ids, int64_t count) const override;

    [[nodiscard]] DatasetPtr
    GetDataByIdsWithFlag(const int64_t* ids,
                         int64_t count,
                         uint64_t selected_data_flag) const override;

    void
    GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const override;

    [[nodiscard]] uint64_t
    GetMemoryUsage() const override;

    [[nodiscard]] std::string
    GetStats() const override;

    std::string
    AnalyzeIndexBySearch(const SearchRequest& request) override;

    void
    GetVectorByInnerId(InnerIdType inner_id, float* data) const override;

    DatasetPtr
    GetVectorByIds(const int64_t* ids,
                   int64_t count,
                   Allocator* specified_allocator) const override;

    [[nodiscard]] DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override;

    [[nodiscard]] DatasetPtr
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size = -1) const override;

    // Flat phase deletes are always physical removals so future graph transitions skip tombstones.
    uint32_t
    Remove(const std::vector<int64_t>& ids, RemoveMode mode = RemoveMode::MARK_REMOVE) override;

    bool
    UpdateExtraInfo(const DatasetPtr& new_base) override;

    bool
    UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update = false) override;

    /**
     * @brief Return the current operational phase.
     *
     * Thread-safe (acquire load on the atomic phase_).
     */
    [[nodiscard]] Phase
    GetPhase() const {
        return controller_.GetPhase();
    }

    BinarySet
    Serialize() const final;
    void
    Serialize(StreamWriter& writer) const final;
    InnerIndexPtr
    Clone(const IndexCommonParam& common) final;

protected:
    void
    ValidateQueryVectors(const DatasetPtr& query, bool require_vectors = true) const;

    virtual void
    WriteSnapshot(StreamWriter& writer, const InnerIndexInterface& index) const = 0;
    virtual std::string
    SnapshotKey() const {
        return GetName();
    }

    LazyIndex(const InnerIndexParameterPtr& param,
              const IndexCommonParam& common_param,
              uint64_t threshold,
              BruteForceParameterPtr flat_param,
              ParamPtr target_param,
              TargetFactory target_factory);

    virtual const char*
    MaterializedPhaseName() const {
        return "materialized";
    }
    BruteForceParameterPtr flat_param_;
    ParamPtr target_param_;
    IndexCommonParam common_param_;
    TargetFactory target_factory_;
    LazyTransitionController controller_;
};

}  // namespace vsag
