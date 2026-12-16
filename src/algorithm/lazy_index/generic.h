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

#include "algorithm/lazy_index/lazy_index.h"
#include "algorithm/lazy_index/lazy_parameter.h"

namespace vsag {

inline constexpr uint64_t GENERIC_LAZY_MAGIC = 0x4C415A59494E4458ULL;

class GenericLazyParameter : public LazyParameter {
public:
    std::string target_name;
    ParamPtr target_param;

    void
    FromJson(const JsonType& json) override;
    [[nodiscard]] JsonType
    ToJson() const override;
    [[nodiscard]] bool
    CheckCompatibility(const ParamPtr& other) const override;
};

class GenericLazyIndex : public LazyIndex {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external, const IndexCommonParam& common);
    static InnerIndexPtr
    Make(const ParamPtr& param, const IndexCommonParam& common);
    InnerIndexPtr
    Fork(const IndexCommonParam& common) override;
    std::vector<int64_t>
    Build(const DatasetPtr& data) override;
    std::vector<int64_t>
    Add(const DatasetPtr& data) override;
    IndexType
    GetIndexType() const override;
    std::string
    GetName() const override;
    void
    Deserialize(StreamReader& reader) override;
    void
    InitFeatures() override;
    void
    Deserialize(const BinarySet& binary) override;
    void
    Deserialize(const ReaderSet& readers) override;
    void
    Deserialize(std::istream& input) override;
    DatasetPtr
    KnnSearch(const DatasetPtr& query,
              int64_t k,
              const std::string& parameters,
              const FilterPtr& filter) const override;
    DatasetPtr
    KnnSearchWithParsedParameters(const DatasetPtr& query,
                                  int64_t k,
                                  const std::string& parameters,
                                  const JsonType& json,
                                  std::optional<float> threshold,
                                  const FilterPtr& filter) const;
    DatasetPtr
    KnnSearchWithParsedParameters(const DatasetPtr& query,
                                  int64_t k,
                                  const std::string& parameters,
                                  const JsonType& json,
                                  std::optional<float> threshold,
                                  const BitsetPtr& invalid) const;
    DatasetPtr
    KnnSearchWithParsedParameters(const DatasetPtr& query,
                                  int64_t k,
                                  const std::string& parameters,
                                  const JsonType& json,
                                  std::optional<float> threshold,
                                  const std::function<bool(int64_t)>& invalid) const;
    DatasetPtr
    RangeSearch(const DatasetPtr& query,
                float radius,
                const std::string& parameters,
                const FilterPtr& filter,
                int64_t limited_size) const override;
    bool
    UpdateId(int64_t old_id, int64_t new_id) override;
    std::vector<IndexDetailInfo>
    GetIndexDetailInfos() const override;
    DetailDataPtr
    GetDetailDataByName(const std::string& name, IndexDetailInfo& info) const override;
    void
    SerializeStreaming(std::ostream& out_stream) const override;
    void
    DeserializeStreaming(std::istream& in_stream) override;
    uint32_t
    Remove(const std::vector<int64_t>& ids, RemoveMode mode) override;
    bool
    UpdateVector(int64_t id, const DatasetPtr& data, bool force) override;

protected:
    void
    WriteSnapshot(StreamWriter& writer, const InnerIndexInterface& index) const override;
    std::string
    SnapshotKey() const override {
        return "lazy_index";
    }

    GenericLazyIndex(const std::shared_ptr<GenericLazyParameter>& param,
                     const IndexCommonParam& common);

private:
    void
    validate_lazy_search(const DatasetPtr& query) const;
    DatasetPtr
    knn_search(const DatasetPtr& query,
               int64_t k,
               const std::string& parameters,
               const FilterPtr& filter,
               const JsonType* parsed,
               std::optional<float> threshold) const;
    std::string target_name_;
};

}  // namespace vsag
