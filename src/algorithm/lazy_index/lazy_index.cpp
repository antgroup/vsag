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

#include "lazy_index.h"

#include <cstring>
#include <sstream>

#include "analyzer/analyzer.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"

namespace vsag {

namespace {
class SnapshotWriter final : public StreamWriter {
public:
    SnapshotWriter(int8_t* data, uint64_t capacity) : data_(data), capacity_(capacity) {
    }
    void
    Write(const char* data, uint64_t size) override {
        if (size > capacity_ - bytes_written_) {
            throw VsagException(ErrorType::INTERNAL_ERROR, "lazy snapshot grew between passes");
        }
        if (size != 0) {
            std::memcpy(data_ + bytes_written_, data, size);
            bytes_written_ += size;
        }
    }

private:
    int8_t* data_;
    uint64_t capacity_;
};

IndexCommonParam
make_wrapper_common_param(IndexCommonParam common_param) {
    common_param.extra_info_size_ = 0;
    return common_param;
}
}  // namespace

LazyIndex::LazyIndex(const InnerIndexParameterPtr& param,
                     const IndexCommonParam& common_param,
                     uint64_t threshold,
                     BruteForceParameterPtr flat_param,
                     ParamPtr target_param,
                     TargetFactory target_factory)
    : InnerIndexInterface(param, make_wrapper_common_param(common_param)),
      flat_param_(std::move(flat_param)),
      target_param_(std::move(target_param)),
      common_param_(common_param),
      target_factory_(target_factory),
      controller_(threshold, std::make_shared<BruteForce>(flat_param_, common_param), [this] {
          return target_factory_(target_param_, common_param_);
      }) {
    if ((common_param.data_type_ == DataTypes::DATA_TYPE_FP16 or
         common_param.data_type_ == DataTypes::DATA_TYPE_BF16) and
        common_param.metric_ == MetricType::METRIC_TYPE_COSINE) {
        auto flat = flat_param_;
        CHECK_ARGUMENT(flat != nullptr and flat->base_codes_param != nullptr,
                       "half cosine lazy_hgraph requires fp32 flat raw storage");
        auto quantizer = std::dynamic_pointer_cast<FP32QuantizerParameter>(
            flat->base_codes_param->quantizer_parameter);
        CHECK_ARGUMENT(quantizer != nullptr and quantizer->hold_molds,
                       "half cosine lazy_hgraph requires fp32 flat raw storage");
    }
    controller_.Read()->InitFeatures();
    this->has_raw_vector_ = true;
}

void
LazyIndex::Serialize(StreamWriter& writer) const {
    auto index = controller_.Snapshot();
    WriteSnapshot(writer, *index);
}

BinarySet
LazyIndex::Serialize() const {
    // Hold one snapshot across both passes and allocate only the final payload.
    auto index = controller_.Snapshot();
    CountingStreamWriter counter;
    WriteSnapshot(counter, *index);
    const auto size = counter.GetCursor();
    auto data = std::shared_ptr<int8_t[]>(new int8_t[size]);
    SnapshotWriter writer(data.get(), size);
    WriteSnapshot(writer, *index);
    if (writer.GetCursor() != size) {
        throw VsagException(ErrorType::INTERNAL_ERROR, "lazy snapshot shrank between passes");
    }
    BinarySet result;
    result.Set(SnapshotKey(), Binary{data, size});
    return result;
}

InnerIndexPtr
LazyIndex::Clone(const IndexCommonParam& common) {
    std::stringstream stream;
    IOStreamWriter writer(stream);
    Serialize(writer);
    stream.seekg(0);
    IOStreamReader reader(stream);
    auto index = Fork(common);
    index->Deserialize(reader);
    return index;
}

std::vector<int64_t>
LazyIndex::Build(const DatasetPtr& data) {
    return controller_.Build(data);
}

std::vector<int64_t>
LazyIndex::Add(const DatasetPtr& data) {
    return controller_.Add(data);
}

DatasetPtr
LazyIndex::KnnSearch(const DatasetPtr& query,
                     int64_t k,
                     const std::string& parameters,
                     const FilterPtr& filter) const {
    auto index = controller_.Read();
    return index->KnnSearch(query, k, parameters, filter);
}

DatasetPtr
LazyIndex::RangeSearch(const DatasetPtr& query,
                       float radius,
                       const std::string& parameters,
                       const FilterPtr& filter,
                       int64_t limited_size) const {
    auto index = controller_.Read();
    return index->RangeSearch(query, radius, parameters, filter, limited_size);
}

float
LazyIndex::CalcDistanceById(const DatasetPtr& query,
                            int64_t id,
                            bool calculate_precise_distance) const {
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(query->GetNumElements() == 1, "single-ID distance requires one query");
    ValidateQueryVectors(query);
    auto index = controller_.Read();
    return index->CalcDistanceById(query, id, calculate_precise_distance);
}

float
LazyIndex::CalcDistanceById(const float* query, int64_t id, bool calculate_precise_distance) const {
    CHECK_ARGUMENT(data_type_ == DataTypes::DATA_TYPE_FLOAT,
                   "non-float32 distance requires a native Dataset query");
    auto index = controller_.Read();
    return index->CalcDistanceById(query, id, calculate_precise_distance);
}

DatasetPtr
LazyIndex::CalcDistancesById(const float* query,
                             const int64_t* ids,
                             int64_t count,
                             bool calculate_precise_distance,
                             int64_t topk) const {
    CHECK_ARGUMENT(data_type_ == DataTypes::DATA_TYPE_FLOAT,
                   "non-float32 distance requires a native Dataset query");
    auto index = controller_.Read();
    return index->CalcDistancesById(query, ids, count, calculate_precise_distance, topk);
}

DatasetPtr
LazyIndex::CalcDistancesById(const DatasetPtr& query,
                             const int64_t* ids,
                             int64_t count,
                             bool calculate_precise_distance,
                             int64_t topk) const {
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    ValidateQueryVectors(query);
    auto index = controller_.Read();
    return index->CalcDistancesById(query, ids, count, calculate_precise_distance, topk);
}

bool
LazyIndex::CheckIdExist(int64_t id) const {
    auto index = controller_.Read();
    return index->CheckIdExist(id);
}

uint32_t
LazyIndex::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    return controller_.Remove(ids, mode);
}

int64_t
LazyIndex::GetNumElements() const {
    auto index = controller_.Read();
    return index->GetNumElements();
}

int64_t
LazyIndex::GetNumberRemoved() const {
    auto index = controller_.Read();
    return index->GetNumberRemoved();
}

void
LazyIndex::GetVectorByInnerId(InnerIdType inner_id, float* data) const {
    auto index = controller_.Read();
    index->GetVectorByInnerId(inner_id, data);
}

uint64_t
LazyIndex::EstimateMemory(uint64_t num_elements) const {
    if (num_elements < controller_.Threshold()) {
        auto index = controller_.Read();
        if (GetPhase() == Phase::FLAT) {
            return index->EstimateMemory(num_elements);
        }
        auto flat_index = std::make_shared<BruteForce>(flat_param_, this->common_param_);
        return flat_index->EstimateMemory(num_elements);
    }
    auto graph_index = target_factory_(target_param_, common_param_);
    return graph_index->EstimateMemory(num_elements);
}

DatasetPtr
LazyIndex::ExportIDs() const {
    auto index = controller_.Read();
    return index->ExportIDs();
}

DatasetPtr
LazyIndex::GetDataByIds(const int64_t* ids, int64_t count) const {
    auto index = controller_.Read();
    return index->GetDataByIds(ids, count);
}

DatasetPtr
LazyIndex::GetDataByIdsWithFlag(const int64_t* ids,
                                int64_t count,
                                uint64_t selected_data_flag) const {
    auto index = controller_.Read();
    return index->GetDataByIdsWithFlag(ids, count, selected_data_flag);
}

void
LazyIndex::GetExtraInfoByIds(const int64_t* ids, int64_t count, char* extra_infos) const {
    auto index = controller_.Read();
    index->GetExtraInfoByIds(ids, count, extra_infos);
}

uint64_t
LazyIndex::GetMemoryUsage() const {
    auto index = controller_.Read();
    return index->GetMemoryUsage();
}

std::string
LazyIndex::GetStats() const {
    auto index = controller_.Read();
    auto stats = JsonType::Parse(index->GetStats());
    const auto status = stats["_analysis"]["status"].GetString();
    AddAnalysisMetadata(stats, GetName(), "stats", status);
    stats["_analysis"]["phase"].SetString(GetPhase() == Phase::FLAT ? "flat"
                                                                    : MaterializedPhaseName());
    stats["_analysis"]["transition_threshold"].SetUint64(controller_.Threshold());
    return stats.Dump(4);
}

void
LazyIndex::ValidateQueryVectors(const DatasetPtr& query, bool require_vectors) const {
    // Flat search prepares a distance computer before its own dimension check.
    CHECK_ARGUMENT(query->GetDim() == dim_, "lazy query dimension mismatch");
    if (require_vectors) {
        CHECK_ARGUMENT(get_data(query) != nullptr,
                       "missing lazy query vectors for configured dtype");
    }
}

std::string
LazyIndex::AnalyzeIndexBySearch(const SearchRequest& request) {
    CHECK_ARGUMENT(request.query_ != nullptr, "analysis query cannot be null");
    CHECK_ARGUMENT(request.query_->GetNumElements() > 0, "analysis query must not be empty");
    ValidateQueryVectors(request.query_, !request.distance_batch_func_);
    auto index = controller_.Read();
    auto stats = JsonType::Parse(index->AnalyzeIndexBySearch(request));
    const auto status = stats["_analysis"]["status"].GetString();
    AddAnalysisMetadata(
        stats, GetName(), "search", status, request.query_->GetNumElements(), request.topk_);
    stats["_analysis"]["phase"].SetString(GetPhase() == Phase::FLAT ? "flat"
                                                                    : MaterializedPhaseName());
    stats["_analysis"]["transition_threshold"].SetUint64(controller_.Threshold());
    return stats.Dump(4);
}

DatasetPtr
LazyIndex::GetVectorByIds(const int64_t* ids, int64_t count, Allocator* specified_allocator) const {
    auto index = controller_.Read();
    return index->GetVectorByIds(ids, count, specified_allocator);
}

bool
LazyIndex::UpdateExtraInfo(const DatasetPtr& new_base) {
    auto index = controller_.Read();
    return index->UpdateExtraInfo(new_base);
}

bool
LazyIndex::UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update) {
    auto index = controller_.Read();
    return index->UpdateVector(id, new_base, force_update);
}

}  // namespace vsag
