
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

#include <optional>

#include "algorithm/inner_index_interface.h"
#include "datacell/flatten_interface.h"
#include "index_common_param.h"
#include "uhg_exact_rng.h"
#include "uhg_legal_alpha.h"
#include "utils/visited_list.h"

namespace vsag {

namespace uhg_detail {
inline constexpr uint32_t kExactRngMagic = 0x55484703;
inline constexpr uint32_t kGridRngMagic = 0x55484704;
inline constexpr uint32_t kGridCng8Magic = 0x55484705;

// Separate arrays keep masks contiguous for SIMD and avoid padding each edge to 8 bytes.
struct GridCng8Row {
    std::vector<uint32_t> nodes;
    std::vector<uint8_t> masks;
};

GridCng8Row
PackGridCng8Row(const GridRngRow& row);
void
WriteGridCng8Row(StreamWriter& writer, const GridCng8Row& row);
GridCng8Row
ReadGridCng8Row(StreamReader& reader,
                uint32_t center,
                uint32_t count,
                uint64_t max_candidates = UINT32_MAX);

void
WriteGridRngRow(StreamWriter& writer, const GridRngRow& row);
GridRngRow
ReadGridRngRow(StreamReader& reader,
               uint32_t center,
               uint32_t count,
               uint64_t max_candidates = UINT32_MAX);

void
WriteExactRngRow(StreamWriter& writer, const RngRow& row);
RngRow
ReadExactRngRow(StreamReader& reader,
                uint32_t center,
                uint32_t count,
                uint64_t max_candidates = UINT32_MAX);
}  // namespace uhg_detail

class UHGParameter : public InnerIndexParameter {
public:
    void
    FromJson(const JsonType& json) override;
    JsonType
    ToJson() const override;
    uint64_t max_degree{64};
    uint64_t neighbors_per_alpha{32};
    uint64_t construction_candidates{200};
    uint64_t alpha_intervals{10};
    uhg_detail::AlphaSampling alpha_sampling{uhg_detail::AlphaSampling::UNIFORM};
    bool pareto_candidate_search{false};
    bool reverse_candidate_search{false};
    uint32_t grid_rng_candidates_per_alpha{0};
    std::optional<uhg_detail::GridCngOptions> grid_cng;

    bool
    UsesGridCng8() const {
        return grid_cng && grid_cng->alpha_slots == uhg_detail::kGridCng8Slots;
    }

    JsonType hgraph;
    JsonType sindi;
};

// A hybrid graph with either static edges or query-alpha-specific edge membership.
// HGraph/SINDI provide guides; UHG also owns forward vectors for batched graph distances.
class UHG : public InnerIndexInterface {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external, const IndexCommonParam& common);
    UHG(const ParamPtr& param, const IndexCommonParam& common);
    void
    InitFeatures() override;
    bool
    UpdateId(int64_t old_id, int64_t new_id) override;
    std::string
    GetName() const override {
        return "uhg";
    }
    IndexType
    GetIndexType() const override {
        return IndexType::UHG;
    }
    int64_t
    GetNumElements() const override;
    bool
    CheckIdExist(int64_t id) const override;
    uint64_t
    GetMemoryUsage() const override;
    std::vector<int64_t>
    Add(const DatasetPtr& base) override;
    std::vector<int64_t>
    Build(const DatasetPtr& base) override;
    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override;
    DatasetPtr
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size = -1) const override;
    void
    Serialize(StreamWriter& writer) const override;
    void
    Deserialize(StreamReader& reader) override;

private:
    void
    validate(const DatasetPtr& data, bool base) const;
    std::pair<InnerIndexPtr, InnerIndexPtr>
    make_guides() const;
    std::pair<FlattenInterfacePtr, FlattenInterfacePtr>
    make_distance_cells() const;
    const FlattenInterface* reusable_dense_guide_{nullptr};
    const FlattenInterface*
    match_dense_guide(const InnerIndexPtr& guide,
                      const FlattenInterfacePtr& forward,
                      const std::vector<int64_t>& ids) const;
    std::shared_ptr<UHGParameter> param_;
    IndexCommonParam common_;
    InnerIndexPtr dense_;
    InnerIndexPtr sparse_;
    FlattenInterfacePtr dense_codes_;
    FlattenInterfacePtr sparse_codes_;
    std::shared_ptr<VisitedListPool> visited_pool_;
    std::vector<int64_t> ids_;
    std::vector<double> norms_;
    std::vector<std::vector<uint32_t>> graph_;
    std::vector<uhg_detail::RngRow> rng_graph_;
    std::vector<uhg_detail::GridRngRow> grid_graph_;
    std::vector<uhg_detail::GridCng8Row> grid8_graph_;
    std::unordered_map<int64_t, uint32_t> positions_;
    mutable std::shared_mutex mutex_;
};

}  // namespace vsag
