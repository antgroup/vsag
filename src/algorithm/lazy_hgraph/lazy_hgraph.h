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

#include "algorithm/hgraph/hgraph.h"
#include "algorithm/lazy_index/lazy_index.h"
#include "lazy_hgraph_parameter.h"

namespace vsag {

class LazyHGraph : public LazyIndex {
public:
    static ParamPtr
    CheckAndMappingExternalParam(const JsonType& external_param,
                                 const IndexCommonParam& common_param);
    LazyHGraph(const LazyHGraphParameterPtr& param, const IndexCommonParam& common_param);
    LazyHGraph(const ParamPtr& param, const IndexCommonParam& common_param);
    InnerIndexPtr
    Fork(const IndexCommonParam& param) override {
        return std::make_shared<LazyHGraph>(this->create_param_ptr_, param);
    }
    IndexType
    GetIndexType() const override {
        return IndexType::LAZY_HGRAPH;
    }
    std::string
    GetName() const override {
        return INDEX_LAZY_HGRAPH;
    }
    void
    Deserialize(StreamReader& reader) override;
    void
    InitFeatures() override;

protected:
    void
    WriteSnapshot(StreamWriter& writer, const InnerIndexInterface& index) const override;

    const char*
    MaterializedPhaseName() const override {
        return "graph";
    }
};

}  // namespace vsag
