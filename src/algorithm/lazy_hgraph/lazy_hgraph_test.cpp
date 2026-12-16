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

#include "lazy_hgraph.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <future>
#include <memory>
#include <sstream>
#include <thread>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "algorithm/lazy_index/generic.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "unittest.h"
#include "vsag/factory.h"
#include "vsag/index_features.h"

namespace {

constexpr int64_t DIM = 8;

vsag::IndexCommonParam
MakeCommonParam(uint64_t extra_info_size = 0) {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common_param.extra_info_size_ = extra_info_size;
    return common_param;
}

vsag::JsonType
MakeLazyParam(uint64_t threshold,
              const std::string& base_quantization_type = "fp32",
              bool support_force_remove = false) {
    auto param = vsag::JsonType::Parse(R"({
        "transition_threshold": 4,
        "hgraph": {
            "base_quantization_type": "fp32",
            "max_degree": 4,
            "ef_construction": 8,
            "build_thread_count": 1
        }
    })");
    param["transition_threshold"].SetUint64(threshold);
    param["hgraph"]["base_quantization_type"].SetString(base_quantization_type);
    param["hgraph"]["support_force_remove"].SetBool(support_force_remove);
    return param;
}

vsag::DatasetPtr
MakeDataset(int64_t count,
            int64_t first_id,
            std::vector<float>& vectors,
            std::vector<int64_t>& ids) {
    vectors.resize(count * DIM);
    ids.resize(count);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = first_id + i;
        for (int64_t j = 0; j < DIM; ++j) {
            vectors[i * DIM + j] = static_cast<float>((first_id + i) * 0.1 + j);
        }
    }
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(DIM)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
}

void
AttachExtraInfos(const vsag::DatasetPtr& dataset,
                 const std::vector<char>& tags,
                 std::vector<char>& extra_infos,
                 uint64_t extra_info_size) {
    extra_infos.assign(static_cast<uint64_t>(dataset->GetNumElements()) * extra_info_size, '\0');
    for (int64_t i = 0; i < dataset->GetNumElements(); ++i) {
        extra_infos[static_cast<uint64_t>(i) * extra_info_size] = tags[static_cast<uint64_t>(i)];
    }
    dataset->ExtraInfos(extra_infos.data())->ExtraInfoSize(static_cast<int64_t>(extra_info_size));
}

vsag::DatasetPtr
MakeQuery(const std::vector<float>& vectors, int64_t row) {
    return vsag::Dataset::Make()
        ->NumElements(1)
        ->Dim(DIM)
        ->Float32Vectors(vectors.data() + row * DIM)
        ->Owner(false);
}

std::shared_ptr<vsag::LazyHGraph>
MakeLazyIndex(uint64_t threshold,
              const std::string& base_quantization_type = "fp32",
              bool support_force_remove = false,
              uint64_t extra_info_size = 0) {
    auto common_param = MakeCommonParam(extra_info_size);
    auto param = vsag::LazyHGraph::CheckAndMappingExternalParam(
        MakeLazyParam(threshold, base_quantization_type, support_force_remove), common_param);
    auto index = std::make_shared<vsag::LazyHGraph>(param, common_param);
    index->InitFeatures();
    return index;
}

class TagExtraInfoFilter : public vsag::Filter {
public:
    explicit TagExtraInfoFilter(char tag) : tag_(tag) {
    }

    bool
    CheckValid(int64_t) const override {
        return false;
    }

    bool
    CheckValid(const char* data) const override {
        return data != nullptr and data[0] == tag_;
    }

private:
    char tag_;
};

std::string
MakeFactoryParam(uint64_t threshold) {
    auto root = vsag::JsonType::Parse(R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 8,
        "lazy_hgraph": {
            "transition_threshold": 4,
            "hgraph": {
                "base_quantization_type": "fp32",
                "max_degree": 4,
                "ef_construction": 8,
                "build_thread_count": 1
            }
        }
    })");
    root["lazy_hgraph"]["transition_threshold"].SetUint64(threshold);
    return root.Dump();
}

float
L2(const float* lhs, const float* rhs) {
    float distance = 0.0F;
    for (int64_t i = 0; i < DIM; ++i) {
        auto diff = lhs[i] - rhs[i];
        distance += diff * diff;
    }
    return distance;
}

vsag::DatasetPtr
MakeSingleVector(std::vector<float>& vector, float first_value) {
    vector.resize(DIM);
    for (int64_t i = 0; i < DIM; ++i) {
        vector[i] = first_value + static_cast<float>(i);
    }
    return vsag::Dataset::Make()
        ->NumElements(1)
        ->Dim(DIM)
        ->Float32Vectors(vector.data())
        ->Owner(false);
}

void
RequireStoredVector(const std::shared_ptr<vsag::LazyHGraph>& index,
                    int64_t id,
                    const std::vector<float>& expected) {
    auto fetched = index->GetVectorByIds(&id, 1, nullptr);
    REQUIRE(fetched->GetNumElements() == 1);
    const auto* fetched_vectors = fetched->GetFloat32Vectors();
    for (int64_t i = 0; i < DIM; ++i) {
        REQUIRE(fetched_vectors[i] == expected[static_cast<uint64_t>(i)]);
    }
}

}  // namespace

TEST_CASE("LazyHGraph stays flat before threshold and searches exactly", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 100, vectors, ids);

    auto failed_ids = index->Add(data);
    REQUIRE(failed_ids.empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    auto result =
        index->KnnSearch(MakeQuery(vectors, 1), 1, R"({"hgraph":{"ef_search":40}})", nullptr);
    REQUIRE(result->GetIds()[0] == 101);
    REQUIRE(result->GetDistances()[0] == 0.0F);

    auto range = index->RangeSearch(MakeQuery(vectors, 2), 0.0F, "{}", nullptr);
    REQUIRE(range->GetNumElements() == 1);
    REQUIRE(range->GetIds()[0] == 102);
}

TEST_CASE("LazyHGraph supports extra info filter in flat phase", "[ut][lazy_hgraph]") {
    constexpr uint64_t extra_info_size = 4;
    auto index = MakeLazyIndex(10, "fp32", false, extra_info_size);
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID));

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 100, vectors, ids);
    std::vector<char> extra_infos;
    AttachExtraInfos(data, {'A', 'A', 'B'}, extra_infos, extra_info_size);

    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    auto filter = std::make_shared<TagExtraInfoFilter>('B');
    auto result = index->KnnSearch(MakeQuery(vectors, 1),
                                   1,
                                   R"({"hgraph":{"ef_search":40,"use_extra_info_filter":true}})",
                                   filter);
    REQUIRE(result->GetDim() == 1);
    REQUIRE(result->GetIds()[0] == 102);
    REQUIRE(result->GetExtraInfoSize() == static_cast<int64_t>(extra_info_size));
    REQUIRE(result->GetExtraInfos()[0] == 'B');
}

TEST_CASE("LazyHGraph migrates extra info filter data to graph phase", "[ut][lazy_hgraph]") {
    constexpr uint64_t extra_info_size = 4;
    auto index = MakeLazyIndex(4, "fp32", false, extra_info_size);

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 200, vectors, ids);
    std::vector<char> extra_infos;
    AttachExtraInfos(data, {'A', 'B', 'A'}, extra_infos, extra_info_size);
    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(1, 300, more_vectors, more_ids);
    std::vector<char> more_extra_infos;
    AttachExtraInfos(more, {'A'}, more_extra_infos, extra_info_size);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);

    auto filter = std::make_shared<TagExtraInfoFilter>('B');
    auto result = index->KnnSearch(MakeQuery(vectors, 0),
                                   1,
                                   R"({"hgraph":{"ef_search":40,"use_extra_info_filter":true}})",
                                   filter);
    REQUIRE(result->GetDim() == 1);
    REQUIRE(result->GetIds()[0] == 201);

    std::vector<char> fetched(extra_info_size);
    index->GetExtraInfoByIds(&ids[1], 1, fetched.data());
    REQUIRE(fetched[0] == 'B');
}

TEST_CASE("LazyHGraph keeps flat extra info filter after serialization", "[ut][lazy_hgraph]") {
    constexpr uint64_t extra_info_size = 4;
    auto index = MakeLazyIndex(10, "fp32", false, extra_info_size);

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 350, vectors, ids);
    std::vector<char> extra_infos;
    AttachExtraInfos(data, {'A', 'B', 'A'}, extra_infos, extra_info_size);
    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    auto binary = static_cast<vsag::InnerIndexInterface*>(index.get())->Serialize();
    auto restored = MakeLazyIndex(10, "fp32", false, extra_info_size);
    static_cast<vsag::InnerIndexInterface*>(restored.get())->Deserialize(binary);
    REQUIRE(restored->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    auto filter = std::make_shared<TagExtraInfoFilter>('B');
    auto result = restored->KnnSearch(MakeQuery(vectors, 0),
                                      1,
                                      R"({"hgraph":{"ef_search":40,"use_extra_info_filter":true}})",
                                      filter);
    REQUIRE(result->GetDim() == 1);
    REQUIRE(result->GetIds()[0] == 351);
}

TEST_CASE("LazyHGraph transitions to graph and accepts more data", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(4, 200, vectors, ids);

    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(index->GetNumElements() == 4);

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(1, 300, more_vectors, more_ids);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetNumElements() == 5);

    auto result =
        index->KnnSearch(MakeQuery(more_vectors, 0), 1, R"({"hgraph":{"ef_search":40}})", nullptr);
    REQUIRE(result->GetIds()[0] == 300);
}

TEST_CASE("LazyHGraph updates vectors in flat phase", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(10);
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT));

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 320, vectors, ids);
    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    std::vector<float> updated_vector;
    auto update = MakeSingleVector(updated_vector, 100.0F);
    REQUIRE(index->UpdateVector(321, update));

    RequireStoredVector(index, 321, updated_vector);
    REQUIRE(index->CalcDistanceById(updated_vector.data(), 321) == 0.0F);
    auto result = index->KnnSearch(update, 1, "{}", nullptr);
    REQUIRE(result->GetIds()[0] == 321);
}

TEST_CASE("LazyHGraph migrates flat vector updates to graph phase", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 330, vectors, ids);
    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    std::vector<float> updated_vector;
    auto update = MakeSingleVector(updated_vector, 200.0F);
    REQUIRE(index->UpdateVector(331, update));

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(1, 340, more_vectors, more_ids);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);

    RequireStoredVector(index, 331, updated_vector);
    REQUIRE(index->CalcDistanceById(updated_vector.data(), 331) == 0.0F);
}

TEST_CASE("LazyHGraph updates vectors in graph phase", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(4, 360, vectors, ids);
    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);

    std::vector<float> updated_vector;
    auto update = MakeSingleVector(updated_vector, 300.0F);
    REQUIRE(index->UpdateVector(362, update, true));

    RequireStoredVector(index, 362, updated_vector);
    REQUIRE(index->CalcDistanceById(updated_vector.data(), 362) == 0.0F);
}

TEST_CASE("LazyHGraph filters removed flat ids during transition", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(3);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(2, 400, vectors, ids);
    REQUIRE(index->Add(data).empty());
    REQUIRE(index->Remove({401}) == 1);

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(2, 500, more_vectors, more_ids);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(index->GetNumElements() == 3);
    REQUIRE_FALSE(index->CheckIdExist(401));
}

TEST_CASE("LazyHGraph flat remove always force removes", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(10);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 450, vectors, ids);

    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    REQUIRE(index->Remove({451}, vsag::RemoveMode::MARK_REMOVE) == 1);
    REQUIRE_FALSE(index->CheckIdExist(451));
    REQUIRE(index->GetNumElements() == 2);
    REQUIRE(index->GetNumberRemoved() == 0);
}

TEST_CASE("LazyHGraph threshold one transitions immediately", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(1);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(1, 600, vectors, ids);

    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
}

TEST_CASE("LazyHGraph analysis identifies the active phase", "[ut][lazy_hgraph][analysis]") {
    auto index = MakeLazyIndex(1);
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["_analysis"]["index_type"].GetString() == "lazy_hgraph");
    REQUIRE(stats["_analysis"]["phase"].GetString() == "flat");
    REQUIRE(stats["_analysis"]["status"].GetString() == "complete");

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    REQUIRE(index->Add(MakeDataset(1, 650, vectors, ids)).empty());
    stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["_analysis"]["index_type"].GetString() == "lazy_hgraph");
    REQUIRE(stats["_analysis"]["phase"].GetString() == "graph");
    REQUIRE(stats["_analysis"]["status"].GetString() == "partial");
}

TEST_CASE("LazyHGraph factory and flat serialization round trip", "[ut][lazy_hgraph]") {
    auto index = vsag::Factory::CreateIndex("lazy_hgraph", MakeFactoryParam(10));
    REQUIRE(index.has_value());
    REQUIRE(index.value()->GetIndexType() == vsag::IndexType::LAZY_HGRAPH);

    auto invalid_param = vsag::JsonType::Parse(MakeFactoryParam(10));
    invalid_param["lazy_hgraph"]["transition_threshold"].SetJson(vsag::JsonType::Parse("-1"));
    REQUIRE_FALSE(vsag::Factory::CreateIndex("lazy_hgraph", invalid_param.Dump()).has_value());

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 700, vectors, ids);
    REQUIRE(index.value()->Add(data).has_value());

    auto binary = index.value()->Serialize();
    REQUIRE(binary.has_value());

    auto restored = vsag::Factory::CreateIndex("lazy_hgraph", MakeFactoryParam(10));
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(binary.value()).has_value());

    auto result = restored.value()->KnnSearch(
        MakeQuery(vectors, 0), 1, R"({"hgraph":{"ef_search":40}})", vsag::FilterPtr{});
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == 700);
}

TEST_CASE("LazyHGraph rejects flat quantization parameters", "[ut][lazy_hgraph]") {
    auto common_param = MakeCommonParam();
    auto param = MakeLazyParam(4);
    param["flat_quantization_type"].SetString("sq8");

    REQUIRE_THROWS(vsag::LazyHGraph::CheckAndMappingExternalParam(param, common_param));

    auto flat_param = MakeLazyParam(4);
    flat_param["flat"].SetJson(vsag::JsonType::Parse(R"({"base_quantization_type":"sq8"})"));
    REQUIRE_THROWS(vsag::LazyHGraph::CheckAndMappingExternalParam(flat_param, common_param));
}

TEST_CASE("LazyHGraph rejects invalid parameter types", "[ut][lazy_hgraph]") {
    auto common_param = MakeCommonParam();

    auto negative_threshold = MakeLazyParam(4);
    negative_threshold["transition_threshold"].SetJson(vsag::JsonType::Parse("-1"));
    REQUIRE_THROWS(
        vsag::LazyHGraph::CheckAndMappingExternalParam(negative_threshold, common_param));

    auto graph_param =
        vsag::HGraph::CheckAndMappingExternalParam(MakeLazyParam(4)["hgraph"], common_param);
    REQUIRE_THROWS(vsag::LazyHGraph(graph_param, common_param));

    auto large_threshold = MakeLazyParam(1ULL << 40U);
    auto lazy_param = vsag::LazyHGraph::CheckAndMappingExternalParam(large_threshold, common_param);
    REQUIRE(lazy_param->ToJson()["transition_threshold"].GetUint64() == (1ULL << 40U));
}

TEST_CASE("LazyHGraph build chooses flat or graph by threshold", "[ut][lazy_hgraph]") {
    auto small_index = MakeLazyIndex(4);
    std::vector<float> small_vectors;
    std::vector<int64_t> small_ids;
    auto small = MakeDataset(3, 800, small_vectors, small_ids);

    REQUIRE(small_index->Build(small).empty());
    REQUIRE(small_index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);
    REQUIRE(small_index->KnnSearch(MakeQuery(small_vectors, 0), 1, "{}", nullptr)->GetIds()[0] ==
            800);

    auto large_index = MakeLazyIndex(4);
    std::vector<float> large_vectors;
    std::vector<int64_t> large_ids;
    auto large = MakeDataset(4, 900, large_vectors, large_ids);

    REQUIRE(large_index->Build(large).empty());
    REQUIRE(large_index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(
        large_index
            ->KnnSearch(MakeQuery(large_vectors, 0), 1, R"({"hgraph":{"ef_search":40}})", nullptr)
            ->GetIds()[0] == 900);
}

TEST_CASE("LazyHGraph serializes empty flat and graph phases", "[ut][lazy_hgraph]") {
    auto empty = MakeLazyIndex(4);
    auto empty_binary = static_cast<vsag::InnerIndexInterface*>(empty.get())->Serialize();

    auto restored_empty = MakeLazyIndex(4);
    static_cast<vsag::InnerIndexInterface*>(restored_empty.get())->Deserialize(empty_binary);
    REQUIRE(restored_empty->GetPhase() == vsag::LazyHGraph::Phase::FLAT);
    REQUIRE(restored_empty->GetNumElements() == 0);

    auto flat = MakeLazyIndex(4);
    std::vector<float> flat_vectors;
    std::vector<int64_t> flat_ids;
    auto flat_data = MakeDataset(3, 950, flat_vectors, flat_ids);
    REQUIRE(flat->Add(flat_data).empty());
    REQUIRE(flat->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    auto flat_binary = static_cast<vsag::InnerIndexInterface*>(flat.get())->Serialize();
    auto restored_flat = MakeLazyIndex(4);
    static_cast<vsag::InnerIndexInterface*>(restored_flat.get())->Deserialize(flat_binary);
    REQUIRE(restored_flat->GetPhase() == vsag::LazyHGraph::Phase::FLAT);
    REQUIRE(
        restored_flat
            ->KnnSearch(MakeQuery(flat_vectors, 2), 1, R"({"hgraph":{"ef_search":40}})", nullptr)
            ->GetIds()[0] == 952);

    auto graph = MakeLazyIndex(2);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(2, 1000, vectors, ids);
    REQUIRE(graph->Add(data).empty());
    REQUIRE(graph->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);

    auto graph_binary = static_cast<vsag::InnerIndexInterface*>(graph.get())->Serialize();
    auto restored_graph = MakeLazyIndex(2);
    static_cast<vsag::InnerIndexInterface*>(restored_graph.get())->Deserialize(graph_binary);
    REQUIRE(restored_graph->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(restored_graph
                ->KnnSearch(MakeQuery(vectors, 1), 1, R"({"hgraph":{"ef_search":40}})", nullptr)
                ->GetIds()[0] == 1001);
}

TEST_CASE("LazyHGraph rejects invalid serialized phase", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);
    auto binary = static_cast<vsag::InnerIndexInterface*>(index.get())->Serialize();
    auto payload = binary.Get(vsag::INDEX_LAZY_HGRAPH);
    REQUIRE(payload.size > 16);
    payload.data.get()[16] = 2;

    auto restored = MakeLazyIndex(4);
    REQUIRE_THROWS(static_cast<vsag::InnerIndexInterface*>(restored.get())->Deserialize(binary));
}

TEST_CASE("LazyHGraph removes ids in both phases", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 1100, vectors, ids);

    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);
    REQUIRE(index->Remove({1101}) == 1);
    REQUIRE_FALSE(index->CheckIdExist(1101));
    REQUIRE(index->GetNumberRemoved() == 0);

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(2, 1200, more_vectors, more_ids);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(index->Remove({1200}) == 1);
    REQUIRE_FALSE(index->CheckIdExist(1200));
    REQUIRE(index->GetNumberRemoved() == 1);
}

TEST_CASE("LazyHGraph preserves fp32 vectors during transition", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(4, 1300, vectors, ids);

    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);

    auto fetched = index->GetVectorByIds(ids.data(), ids.size(), nullptr);
    REQUIRE(fetched->GetNumElements() == ids.size());
    const auto* fetched_vectors = fetched->GetFloat32Vectors();
    for (int64_t i = 0; i < data->GetNumElements() * DIM; ++i) {
        REQUIRE(fetched_vectors[i] == vectors[i]);
    }
}

TEST_CASE("LazyHGraph graph search matches direct HGraph baseline", "[ut][lazy_hgraph]") {
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(4, 1400, vectors, ids);
    auto query = MakeQuery(vectors, 2);
    auto search_param = R"({"hgraph":{"ef_search":40}})";

    auto lazy = MakeLazyIndex(4);
    REQUIRE(lazy->Add(data).empty());
    auto lazy_result = lazy->KnnSearch(query, 2, search_param, nullptr);

    auto common_param = MakeCommonParam();
    auto graph_param =
        vsag::HGraph::CheckAndMappingExternalParam(MakeLazyParam(4)["hgraph"], common_param);
    auto hgraph = std::make_shared<vsag::HGraph>(graph_param, common_param);
    hgraph->InitFeatures();
    REQUIRE(hgraph->Build(data).empty());
    auto hgraph_result = hgraph->KnnSearch(query, 2, search_param, nullptr);

    REQUIRE(lazy_result->GetDim() == hgraph_result->GetDim());
    for (int64_t i = 0; i < lazy_result->GetDim(); ++i) {
        REQUIRE(lazy_result->GetIds()[i] == hgraph_result->GetIds()[i]);
        REQUIRE(lazy_result->GetDistances()[i] == hgraph_result->GetDistances()[i]);
    }
}

TEST_CASE("LazyHGraph keeps flat fp32 while graph quantization is configurable",
          "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4, "sq8");
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 1500, vectors, ids);

    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);
    REQUIRE(index->CalcDistanceById(vectors.data(), 1500) == 0.0F);

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(1, 1600, more_vectors, more_ids);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(index->CheckIdExist(1600));
}

TEST_CASE("LazyHGraph calculates distance by id in flat and graph phases", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(4);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 1700, vectors, ids);

    REQUIRE(index->Add(data).empty());
    auto expected = L2(vectors.data(), vectors.data() + DIM);
    REQUIRE(index->CalcDistanceById(vectors.data(), 1701) == expected);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(DIM)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    vsag::InnerIndexPtr interface = index;
    REQUIRE(interface->CalcDistanceById(query, 1701) == expected);
    int64_t candidates[] = {1701, -999, 1700};
    auto flat_top = interface->CalcDistancesById(query, candidates, 3, true, 1);
    REQUIRE(flat_top->GetIds()[0] == 1700);
    REQUIRE(flat_top->GetDistances()[0] == 0.0F);

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(1, 1800, more_vectors, more_ids);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(index->CalcDistanceById(more_vectors.data(), 1800) == 0.0F);
    REQUIRE(interface->CalcDistanceById(query, 1701) == expected);
    auto graph_top = interface->CalcDistancesById(query, candidates, 3, true, 1);
    REQUIRE(graph_top->GetIds()[0] == flat_top->GetIds()[0]);
    REQUIRE(graph_top->GetDistances()[0] == flat_top->GetDistances()[0]);
}

TEST_CASE("LazyHGraph supports concurrent search during transition", "[ut][lazy_hgraph]") {
    auto index = MakeLazyIndex(8);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(4, 1900, vectors, ids);
    REQUIRE(index->Add(data).empty());

    std::atomic<bool> stop{false};
    std::atomic<bool> failed{false};
    std::thread search_thread([&]() {
        while (not stop.load(std::memory_order_acquire)) {
            try {
                auto result = index->KnnSearch(
                    MakeQuery(vectors, 0), 1, R"({"hgraph":{"ef_search":40}})", nullptr);
                if (result == nullptr or result->GetIds()[0] != 1900) {
                    failed.store(true, std::memory_order_release);
                    return;
                }
            } catch (...) {
                failed.store(true, std::memory_order_release);
                return;
            }
            std::this_thread::yield();
        }
    });

    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(4, 2000, more_vectors, more_ids);
    REQUIRE(index->Add(more).empty());
    stop.store(true, std::memory_order_release);
    search_thread.join();

    REQUIRE_FALSE(failed.load(std::memory_order_acquire));
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);
    REQUIRE(index->CheckIdExist(2000));
}

TEST_CASE("LazyHGraph parameter validation covers signed threshold and user_defined_io",
          "[ut][lazy_hgraph][coverage]") {
    auto common_param = MakeCommonParam();

    SECTION("signed integer transition_threshold is accepted") {
        auto param = MakeLazyParam(4);
        param["transition_threshold"].SetInt(6);
        auto mapped = vsag::LazyHGraph::CheckAndMappingExternalParam(param, common_param);
        REQUIRE(mapped != nullptr);
        REQUIRE(mapped->ToJson()["transition_threshold"].GetUint64() == 6);
    }

    SECTION("rejects user_defined_io at top-level precise_io_type") {
        auto param = MakeLazyParam(4);
        param["precise_io_type"].SetString("user_defined_io");
        REQUIRE_THROWS_AS(vsag::LazyHGraph::CheckAndMappingExternalParam(param, common_param),
                          vsag::VsagException);
    }

    SECTION("rejects user_defined_io inside nested hgraph precise_io_type") {
        auto param = MakeLazyParam(4);
        param["hgraph"]["precise_io_type"].SetString("user_defined_io");
        REQUIRE_THROWS_AS(vsag::LazyHGraph::CheckAndMappingExternalParam(param, common_param),
                          vsag::VsagException);
    }
}

TEST_CASE("LazyHGraph exposes inspection, memory, extra info update, and analysis in both phases",
          "[ut][lazy_hgraph][coverage]") {
    constexpr uint64_t extra_info_size = 4;
    auto index = MakeLazyIndex(4, "fp32", false, extra_info_size);

    // EstimateMemory routes to BruteForce below threshold and HGraph at/above threshold.
    REQUIRE(index->EstimateMemory(2) > 0);
    REQUIRE(index->EstimateMemory(10) > 0);

    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 2100, vectors, ids);
    std::vector<char> extra_infos;
    AttachExtraInfos(data, {'A', 'B', 'C'}, extra_infos, extra_info_size);
    REQUIRE(index->Add(data).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::FLAT);

    auto check_phase_apis = [&](const char* expected_phase, char new_tag) {
        REQUIRE(index->GetMemoryUsage() > 0);

        auto exported = index->ExportIDs();
        REQUIRE(exported != nullptr);
        REQUIRE(exported->GetNumElements() >= 3);

        std::vector<float> vec_buf(DIM, 0.0F);
        index->GetVectorByInnerId(0, vec_buf.data());
        REQUIRE(std::isfinite(vec_buf[0]));

        auto flagged = index->GetDataByIdsWithFlag(ids.data(), 2, DATA_FLAG_ID);
        REQUIRE(flagged != nullptr);
        REQUIRE(flagged->GetNumElements() == 2);

        auto batch_dists = index->CalcDistancesById(vectors.data(), ids.data(), 3, true, 2);
        REQUIRE(batch_dists != nullptr);
        REQUIRE(batch_dists->GetDim() == 2);
        REQUIRE(batch_dists->GetIds()[0] == 2100);
        REQUIRE(batch_dists->GetDistances()[0] == 0.0F);

        std::vector<int64_t> update_ids{2101};
        std::vector<char> updated_extra(extra_info_size, '\0');
        updated_extra[0] = new_tag;
        auto extra_update = vsag::Dataset::Make()
                                ->NumElements(1)
                                ->Ids(update_ids.data())
                                ->ExtraInfos(updated_extra.data())
                                ->ExtraInfoSize(static_cast<int64_t>(extra_info_size))
                                ->Owner(false);
        REQUIRE(index->UpdateExtraInfo(extra_update));
        std::vector<char> fetched_extra(extra_info_size, '\0');
        index->GetExtraInfoByIds(update_ids.data(), 1, fetched_extra.data());
        REQUIRE(fetched_extra[0] == new_tag);

        vsag::SearchRequest request;
        request.query_ = MakeQuery(vectors, 0);
        request.topk_ = 2;
        request.params_str_ = R"({"hgraph":{"ef_search":16}})";
        auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
        REQUIRE(analysis["_analysis"]["index_type"].GetString() == "lazy_hgraph");
        REQUIRE(analysis["_analysis"]["phase"].GetString() == expected_phase);
        REQUIRE(analysis["_analysis"]["transition_threshold"].GetUint64() == 4);
    };

    check_phase_apis("flat", 'X');

    // Cross transition_threshold to enter GRAPH phase and verify all forwarding APIs again.
    std::vector<float> more_vectors;
    std::vector<int64_t> more_ids;
    auto more = MakeDataset(2, 2200, more_vectors, more_ids);
    std::vector<char> more_extra;
    AttachExtraInfos(more, {'D', 'E'}, more_extra, extra_info_size);
    REQUIRE(index->Add(more).empty());
    REQUIRE(index->GetPhase() == vsag::LazyHGraph::Phase::GRAPH);

    check_phase_apis("graph", 'Y');
}

TEST_CASE("Lazy controller retains committed flat data after failed promotion",
          "[ut][lazy_hgraph]") {
    auto common = MakeCommonParam();
    auto flat_param = vsag::BruteForce::CheckAndMappingExternalParam(vsag::JsonType{}, common);
    auto flat = std::make_shared<vsag::BruteForce>(flat_param, common);
    flat->InitFeatures();
    auto graph_param =
        vsag::HGraph::CheckAndMappingExternalParam(MakeLazyParam(2)["hgraph"], common);
    int attempts = 0;
    vsag::LazyTransitionController controller(2, flat, [&]() -> vsag::InnerIndexPtr {
        if (++attempts == 1) {
            throw std::runtime_error("injected promotion failure");
        }
        return std::make_shared<vsag::HGraph>(graph_param, common);
    });
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(2, 1, vectors, ids);
    REQUIRE_THROWS(controller.Add(data));
    REQUIRE(controller.GetPhase() == vsag::LazyTransitionController::Phase::FLAT);
    REQUIRE(controller.Read()->GetNumElements() == 2);
    REQUIRE(controller.Read()->CheckIdExist(1));
    REQUIRE(controller.Read()->CheckIdExist(2));
    auto more = MakeDataset(1, 3, vectors, ids);
    REQUIRE(controller.Add(more).empty());
    REQUIRE(controller.GetPhase() == vsag::LazyTransitionController::Phase::MATERIALIZED);
    REQUIRE(controller.Read()->GetNumElements() == 3);
    REQUIRE(attempts == 2);
}

TEST_CASE("generic lazy factory lifecycle", "[generic_lazy]") {
    const auto name = GENERATE(std::string("hgraph"), std::string("ivf"));
    auto params = vsag::JsonType::Parse(
        R"({"dtype":"float32","metric_type":"l2","dim":8,"lazy":{"enabled":true,"transition_threshold":4}})");
    params["index_param"].SetJson(vsag::JsonType::Parse(
        name == "hgraph" ? R"({"base_quantization_type":"fp32","max_degree":4,"ef_construction":8})"
                         : R"({"base_quantization_type":"fp32","buckets_count":2})"));
    auto create = [&] { return vsag::Factory::CreateIndex(name, params.Dump()); };
    auto result = create();
    REQUIRE(result.has_value());
    auto index = result.value();
    REQUIRE(index->GetIndexType() ==
            (name == "hgraph" ? vsag::IndexType::HGRAPH : vsag::IndexType::IVF));
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_ADD_FROM_EMPTY));
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CONTINUE_SEARCH_SESSION));
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));
    std::vector<float> v1, v2, v3;
    std::vector<int64_t> i1, i2, i3;
    auto a = MakeDataset(3, 0, v1, i1);
    auto b = MakeDataset(1, 3, v2, i2);
    auto c = MakeDataset(1, 4, v3, i3);
    auto search =
        name == "hgraph" ? R"({"hgraph":{"ef_search":40}})" : R"({"ivf":{"scan_buckets_count":2}})";
    auto verify = [&](int count) {
        auto bin = index->Serialize();
        REQUIRE(bin.has_value());
        auto restored = create();
        REQUIRE(restored.has_value());
        REQUIRE(restored.value()->Deserialize(bin.value()).has_value());
        REQUIRE(restored.value()->GetNumElements() == count);
        auto knn = restored.value()->KnnSearch(MakeQuery(v1, 0), 1, search);
        REQUIRE(knn.has_value());
        REQUIRE(knn.value()->GetIds()[0] == 0);
        auto incompatible = params;
        incompatible["lazy"]["transition_threshold"].SetUint64(5);
        auto other = vsag::Factory::CreateIndex(name, incompatible.Dump());
        REQUIRE(other.has_value());
        REQUIRE_FALSE(other.value()->Deserialize(bin.value()).has_value());
        // Disabled path retains the ordinary implementation.
        auto disabled = params;
        disabled["lazy"]["enabled"].SetBool(false);
        auto native = vsag::Factory::CreateIndex(name, disabled.Dump());
        REQUIRE(native.has_value());
        REQUIRE(native.value()->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));
        REQUIRE_FALSE(native.value()->Deserialize(bin.value()).has_value());
        vsag::ReaderSet readers;
        for (const auto& key : bin.value().GetKeys()) {
            auto payload = bin.value().Get(key);
            readers.Set(key,
                        vsag::Factory::CreateReadFuncReader(
                            [payload](uint64_t offset, uint64_t len, void* dest) {
                                std::memcpy(dest, payload.data.get() + offset, len);
                            },
                            payload.size));
        }
        auto rejected = native.value()->Deserialize(readers);
        REQUIRE_FALSE(rejected.has_value());
        REQUIRE(rejected.error().type == vsag::ErrorType::INVALID_BINARY);
        auto from_readers = create().value();
        REQUIRE(from_readers->Deserialize(readers).has_value());
        REQUIRE(from_readers->GetNumElements() == count);
        std::stringstream stream;
        REQUIRE(index->Serialize(stream).has_value());
        stream.seekg(0);
        REQUIRE_FALSE(native.value()->Deserialize(stream).has_value());
        stream.clear();
        stream.seekg(0);
        auto stream_restored = create();
        REQUIRE(stream_restored.has_value());
        REQUIRE(stream_restored.value()->Deserialize(stream).has_value());
        REQUIRE(stream_restored.value()->GetNumElements() == count);
        auto cloned = index->Clone();
        REQUIRE(cloned.has_value());
        REQUIRE(cloned.value()->GetNumElements() == count);
        vsag::SearchRequest request;
        request.query_ = MakeQuery(v1, 0);
        request.topk_ = 1;
        request.params_str_ = search;
        request.enable_iterator_search_ = true;
        REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
    };
    REQUIRE(index->Add(a).has_value());
    verify(3);
    REQUIRE(index->Add(b).has_value());
    REQUIRE(index->Add(c).has_value());
    verify(5);
}

TEST_CASE("generic lazy factory rejects bad configuration", "[generic_lazy]") {
    auto root = vsag::JsonType::Parse(R"({"dtype":"float32","metric_type":"l2","dim":8})");
    for (auto invalid : {R"(true)",
                         R"({})",
                         R"({"enabled":1})",
                         R"({"enabled":true,"transition_threshold":0})",
                         R"({"enabled":true,"transition_threshold":1.1})",
                         R"({"enabled":true,"unknown":0})"}) {
        root["lazy"].SetJson(vsag::JsonType::Parse(invalid));
        REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
    }
    root["lazy"].SetJson(vsag::JsonType::Parse(R"({"enabled":true})"));
    REQUIRE_FALSE(vsag::Factory::CreateIndex("brute_force", root.Dump()).has_value());
    REQUIRE_FALSE(vsag::Factory::CreateIndex("lazy_hgraph", root.Dump()).has_value());
    root["lazy"]["transition_threshold"].SetUint64(1);
    REQUIRE_FALSE(vsag::Factory::CreateIndex("ivf", root.Dump()).has_value());
}

TEST_CASE("generic lazy HGraph rejects lossy build options", "[generic_lazy]") {
    auto root = vsag::JsonType::Parse(R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true},"index_param":{"max_degree":4,"ef_construction":8}})");
    auto target = root["index_param"];
    target["graph_type"].SetString("odescent");
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
    target["graph_type"].SetString("nsw");
    target["build_by_base"].SetBool(true);
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
    target["build_by_base"].SetBool(false);
    REQUIRE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
}

TEST_CASE("generic lazy HGraph requires current payloads for raw storage", "[generic_lazy]") {
    auto root = vsag::JsonType::Parse(R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true},"use_old_serial_format":true,"index_param":{
        "base_quantization_type":"sq8","store_raw_vector":true,"use_reorder":false}})");
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
    root["use_old_serial_format"].SetBool(false);
    REQUIRE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
}

TEST_CASE("generic lazy RaBitQ requires persistent Add support", "[generic_lazy]") {
    auto root = vsag::JsonType::Parse(R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},"index_param":{"max_degree":4,
        "ef_construction":8,"base_quantization_type":"rabitq","use_reorder":false,
        "store_raw_vector":false}})");
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
    root["index_param"]["use_reorder"].SetBool(true);
    root["index_param"]["ignore_reorder"].SetBool(true);
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", root.Dump()).has_value());
    root["index_param"]["ignore_reorder"].SetBool(false);
    const bool raw = GENERATE(true, false);
    root["index_param"]["store_raw_vector"].SetBool(raw);
    root["index_param"]["use_reorder"].SetBool(!raw);
    auto created = vsag::Factory::CreateIndex("hgraph", root.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    REQUIRE(index->Add(MakeDataset(3, 0, vectors, ids)).has_value());
    REQUIRE(index->Add(MakeDataset(1, 3, vectors, ids)).has_value());
    auto clone = index->Clone();
    REQUIRE(clone.has_value());
    REQUIRE(clone.value()->Add(MakeDataset(1, 4, vectors, ids)).has_value());
    REQUIRE(clone.value()->CheckIdExist(4));
    REQUIRE(index->Add(MakeDataset(1, 4, vectors, ids)).has_value());
    REQUIRE(index->GetNumElements() == 5);
    REQUIRE(index->CheckIdExist(4));
}

TEST_CASE("generic lazy typed mapping matches legacy canonical parameters", "[generic_lazy]") {
    auto common = MakeCommonParam();
    common.data_type_ = GENERATE(vsag::DataTypes::DATA_TYPE_FLOAT,
                                 vsag::DataTypes::DATA_TYPE_FP16,
                                 vsag::DataTypes::DATA_TYPE_BF16);
    common.metric_ =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_COSINE);
    auto legacy = MakeLazyParam(17);
    legacy["hgraph"].Erase("support_force_remove");
    legacy["hgraph"]["use_reorder"].SetBool(GENERATE(false, true));
    auto generic = vsag::JsonType::Parse(R"({"target_name":"hgraph","transition_threshold":17})");
    generic["target"].SetJson(legacy["hgraph"]);
    auto legacy_mapped = std::dynamic_pointer_cast<vsag::LazyHGraphParameter>(
        vsag::LazyHGraph::CheckAndMappingExternalParam(legacy, common));
    auto generic_mapped = std::dynamic_pointer_cast<vsag::GenericLazyParameter>(
        vsag::GenericLazyIndex::CheckAndMappingExternalParam(generic, common));
    REQUIRE(generic_mapped->transition_threshold == legacy_mapped->transition_threshold);
    const bool raw_cosine = common.data_type_ == vsag::DataTypes::DATA_TYPE_FLOAT &&
                            common.metric_ == vsag::MetricType::METRIC_TYPE_COSINE;
    if (raw_cosine) {
        auto quantizer = std::dynamic_pointer_cast<vsag::FP32QuantizerParameter>(
            legacy_mapped->flat_param->base_codes_param->quantizer_parameter);
        REQUIRE(quantizer != nullptr);
        REQUIRE_FALSE(quantizer->hold_molds);
        // The generic flat mapper may differ only by retaining the original norm.
        quantizer->hold_molds = true;
    }
    REQUIRE(generic_mapped->flat_param->ToJson().Dump() ==
            legacy_mapped->flat_param->ToJson().Dump());
    REQUIRE(generic_mapped->target_param->ToJson().Dump() ==
            legacy_mapped->graph_param->ToJson().Dump());
    REQUIRE(generic_mapped->flat_param->CheckCompatibility(legacy_mapped->flat_param));
    REQUIRE(generic_mapped->target_param->CheckCompatibility(legacy_mapped->graph_param));
}

TEST_CASE("generic lazy IVF rejects duplicate IDs across promotion", "[generic_lazy]") {
    auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,
      "lazy":{"enabled":true,"transition_threshold":4},
      "index_param":{"base_quantization_type":"fp32","buckets_count":2}})";
    auto result = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(result.has_value());
    auto index = result.value();
    std::vector<float> vec;
    std::vector<int64_t> ids;
    auto data = MakeDataset(4, 10, vec, ids);
    ids[3] = ids[0];
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value() == std::vector<int64_t>{10});
    REQUIRE(index->GetNumElements() == 3);
    REQUIRE(index->GetStats().find("flat") != std::string::npos);
    std::vector<float> more;
    std::vector<int64_t> more_ids;
    auto batch = MakeDataset(3, 13, more, more_ids);
    more_ids[0] = 10;
    more_ids[2] = 14;
    auto added = index->Add(batch);
    REQUIRE(added.has_value());
    REQUIRE(added.value() == std::vector<int64_t>{10, 14});
    REQUIRE(index->GetNumElements() == 4);
    REQUIRE(index->GetStats().find("materialized") != std::string::npos);
    more_ids[0] = 10;
    more_ids[1] = 15;
    more_ids[2] = 15;
    added = index->Add(batch);
    REQUIRE(added.has_value());
    REQUIRE(added.value() == std::vector<int64_t>{10, 15});
    REQUIRE(index->GetNumElements() == 5);
    added = index->Add(batch);
    REQUIRE(added.has_value());
    REQUIRE(added.value() == std::vector<int64_t>{10, 15, 15});
    REQUIRE(index->GetNumElements() == 5);
    auto restored = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(restored.has_value());
    auto bin = index->Serialize();
    REQUIRE(bin.has_value());
    REQUIRE(restored.value()->Deserialize(bin.value()).has_value());
    added = restored.value()->Add(batch);
    REQUIRE(added.has_value());
    REQUIRE(added.value() == std::vector<int64_t>{10, 15, 15});
    REQUIRE(restored.value()->GetNumElements() == 5);
    // Clone uses Fork and must preserve the IVF-specific deduplication strategy.
    auto cloned = index->Clone();
    REQUIRE(cloned.has_value());
    added = cloned.value()->Add(batch);
    REQUIRE(added.has_value());
    REQUIRE(added.value() == std::vector<int64_t>{10, 15, 15});
    REQUIRE(cloned.value()->GetNumElements() == 5);
    // Direct materialized Build also compacts IDs before deciding the phase.
    auto direct = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(direct.has_value());
    std::vector<float> direct_vec;
    std::vector<int64_t> direct_ids;
    auto direct_data = MakeDataset(5, 20, direct_vec, direct_ids);
    direct_ids[4] = 20;
    auto direct_built = direct.value()->Build(direct_data);
    REQUIRE(direct_built.has_value());
    REQUIRE(direct_built.value() == std::vector<int64_t>{20});
    REQUIRE(direct.value()->GetNumElements() == 4);
    REQUIRE(direct.value()->GetStats().find("materialized") != std::string::npos);
}

TEST_CASE("generic lazy direct build boundaries and ID filtering", "[generic_lazy]") {
    const auto name = GENERATE(std::string("hgraph"), std::string("ivf"));
    const int count = GENERATE(3, 4, 5);
    auto params = vsag::JsonType::Parse(
        R"({"dtype":"float32","metric_type":"l2","dim":8,"lazy":{"enabled":true,"transition_threshold":4}})");
    params["index_param"].SetJson(vsag::JsonType::Parse(
        name == "hgraph" ? R"({"base_quantization_type":"fp32","max_degree":4,"ef_construction":8})"
                         : R"({"base_quantization_type":"fp32","buckets_count":2})"));
    auto created = vsag::Factory::CreateIndex(name, params.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(count, 0, vectors, ids);
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    REQUIRE(index->GetNumElements() == count);
    REQUIRE(index->GetStats().find(count < 4 ? "flat" : "materialized") != std::string::npos);
    auto search =
        name == "hgraph" ? R"({"hgraph":{"ef_search":40}})" : R"({"ivf":{"scan_buckets_count":2}})";
    auto filtered = index->KnnSearch(
        MakeQuery(vectors, 0), 1, search, std::function<bool(int64_t)>([](int64_t id) {
            return id != 1;
        }));
    REQUIRE(filtered.has_value());
    REQUIRE(filtered.value()->GetDim() == 1);
    REQUIRE(filtered.value()->GetIds()[0] == 1);
}

TEST_CASE("LazyHGraph clone preserves a single flat or graph snapshot", "[lazy_hgraph]") {
    const auto threshold = GENERATE(1, 10);
    auto index = MakeLazyIndex(threshold);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    REQUIRE(index->Add(MakeDataset(2, 0, vectors, ids)).empty());
    auto clone = index->Clone(MakeCommonParam());
    REQUIRE(index->Add(MakeDataset(1, 2, vectors, ids)).empty());
    REQUIRE(clone->GetNumElements() == 2);
    REQUIRE(clone->CheckIdExist(1));
    REQUIRE_FALSE(clone->CheckIdExist(2));
}

TEST_CASE("lazy serialization excludes concurrent Add", "[generic_lazy]") {
    const bool legacy = GENERATE(false, true);
    const auto name = legacy ? "lazy_hgraph" : "hgraph";
    const auto params = legacy ? R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy_hgraph":{"transition_threshold":10,"hgraph":{"base_quantization_type":"fp32"}}})"
                               : R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":10},
        "index_param":{"base_quantization_type":"fp32"}})";
    auto index = vsag::Factory::CreateIndex(name, params).value();
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    REQUIRE(index->Add(MakeDataset(1, 0, vectors, ids)).has_value());
    const auto next = MakeDataset(1, 1, vectors, ids);
    std::future<bool> add;
    std::promise<void> started;
    bool blocked = false;
    auto result = index->Serialize([&](uint64_t, uint64_t, const void*) {
        if (!add.valid()) {
            add = std::async(std::launch::async, [&] {
                started.set_value();
                return index->Add(next).has_value();
            });
            started.get_future().wait();
            blocked = add.wait_for(std::chrono::milliseconds(100)) == std::future_status::timeout;
        }
    });
    REQUIRE(result.has_value());
    REQUIRE(add.valid());
    REQUIRE(add.get());
    REQUIRE(blocked);
    REQUIRE(index->GetNumElements() == 2);
    REQUIRE(index->CheckIdExist(1));
    auto restored = vsag::Factory::CreateIndex(name, params).value();
    REQUIRE(restored->Deserialize(index->Serialize().value()).has_value());
    REQUIRE(restored->GetNumElements() == 2);
}

TEST_CASE("generic lazy rejects invalid serialization envelope", "[generic_lazy]") {
    const auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":1},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})";
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    REQUIRE(created.value()->Add(MakeDataset(1, 0, vectors, ids)).has_value());
    REQUIRE(created.value()->GetStats().find("materialized") != std::string::npos);
    auto binary = created.value()->Serialize();
    REQUIRE(binary.has_value());
    auto original = binary.value().Get("lazy_index");
    const size_t offset = GENERATE(0, 8, 16, 17);
    auto bytes = std::shared_ptr<int8_t[]>(new int8_t[original.size]);
    std::copy_n(original.data.get(), original.size, bytes.get());
    bytes[offset] = -1;
    vsag::BinarySet corrupt;
    corrupt.Set("lazy_index", vsag::Binary{bytes, original.size});
    auto restored = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(restored.has_value());
    REQUIRE_FALSE(restored.value()->Deserialize(corrupt).has_value());
    REQUIRE(restored.value()->GetNumElements() == 0);
    REQUIRE(restored.value()->Deserialize(binary.value()).has_value());
    REQUIRE(restored.value()->GetNumElements() == 1);
}

TEST_CASE("generic lazy rejects invalid query storage before dispatch", "[generic_lazy]") {
    const bool ivf = GENERATE(false, true);
    const auto params = ivf ? R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","buckets_count":2}})"
                            : R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})";
    const auto search =
        ivf ? R"({"ivf":{"scan_buckets_count":2}})" : R"({"hgraph":{"ef_search":40}})";
    auto index = vsag::Factory::CreateIndex(ivf ? "ivf" : "hgraph", params).value();
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    float single = 0;
    auto short_query =
        vsag::Dataset::Make()->Owner(false)->NumElements(1)->Dim(1)->Float32Vectors(&single);
    auto missing = vsag::Dataset::Make()->Owner(false)->NumElements(1)->Dim(DIM);
    for (int64_t start : {0, 2}) {
        REQUIRE(index->Add(MakeDataset(2, start, vectors, ids)).has_value());
        for (const auto& query : {short_query, missing}) {
            auto knn = index->KnnSearch(query, 1, search);
            REQUIRE_FALSE(knn.has_value());
            REQUIRE(knn.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            auto range = index->RangeSearch(query, 100.0F, search);
            REQUIRE_FALSE(range.has_value());
            REQUIRE(range.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            vsag::SearchRequest request;
            request.query_ = query;
            request.topk_ = 1;
            request.params_str_ = search;
            if (query == short_query) {
                request.distance_batch_func_ = [](const int64_t*, uint64_t n, float* out) {
                    std::fill_n(out, n, 0.0F);
                };
                REQUIRE_THROWS_AS(index->AnalyzeIndexBySearch(request), vsag::VsagException);
                request.distance_batch_func_ = nullptr;
            }
            try {
                index->AnalyzeIndexBySearch(request);
                FAIL("analysis accepted invalid query storage");
            } catch (const vsag::VsagException& error) {
                REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            }
        }
    }
}

TEST_CASE("generic lazy HGraph rejects lossy snapshots after mark removal", "[generic_lazy]") {
    auto index =
        vsag::Factory::CreateIndex("hgraph", R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":2},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})")
            .value();
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    REQUIRE(index->Build(MakeDataset(2, 10, vectors, ids)).has_value());
    REQUIRE(index->Remove(10).value() == 1);
    auto snapshot = index->Serialize();
    REQUIRE_FALSE(snapshot.has_value());
    REQUIRE(snapshot.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    std::stringstream stream;
    REQUIRE_FALSE(index->Serialize(stream).has_value());
    REQUIRE(stream.str().empty());
    REQUIRE_FALSE(index->Clone().has_value());
    REQUIRE(index->GetNumElements() == 1);
}

TEST_CASE("generic lazy native half distance by ID", "[generic_lazy]") {
    const bool bf16 = GENERATE(false, true);
    auto params = vsag::JsonType::Parse(R"({"metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":2},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})");
    params["dtype"].SetString(bf16 ? "bfloat16" : "float16");
    auto index = vsag::Factory::CreateIndex("hgraph", params.Dump()).value();
    std::vector<uint16_t> row(DIM, bf16 ? 0x3f80 : 0x3c00);
    std::vector<float> floats(DIM, 1.0F);
    auto query =
        vsag::Dataset::Make()->Owner(false)->NumElements(1)->Dim(DIM)->Float16Vectors(row.data());
    auto wrong = MakeQuery(floats, 0);
    const int64_t first = 10;
    for (int64_t id : {10, 11}) {
        REQUIRE(index->Add(query->Ids(&id)).has_value());
        REQUIRE(index->CalcDistanceById(query, first).value() == 0.0F);
        REQUIRE(index->CalcDistancesById(query, &first, 1).value()->GetDistances()[0] == 0.0F);
        REQUIRE_FALSE(index->CalcDistanceById(floats.data(), first).has_value());
        REQUIRE_FALSE(index->CalcDistanceById(wrong, first).has_value());
        REQUIRE_FALSE(index->CalcDistancesById(floats.data(), &first, 1).has_value());
        REQUIRE_FALSE(index->CalcDistancesById(wrong, &first, 1).has_value());
    }
}

TEST_CASE("generic lazy cosine retains original fp32 replay rows", "[generic_lazy]") {
    const bool ivf = GENERATE(false, true);
    const auto params = ivf ? R"({"dtype":"float32","metric_type":"cosine","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","buckets_count":2}})"
                            : R"({"dtype":"float32","metric_type":"cosine","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","store_raw_vector":true,
                       "max_degree":4,"ef_construction":8}})";
    const auto name = ivf ? "ivf" : "hgraph";
    auto index = vsag::Factory::CreateIndex(name, params).value();
    std::vector<float> vectors, more;
    std::vector<int64_t> ids, more_ids;
    auto data = MakeDataset(3, 0, vectors, ids);
    std::fill_n(vectors.begin(), DIM, 0.0F);
    vectors[0] = 3.0F;
    vectors[1] = 4.0F;
    REQUIRE(index->Add(data).has_value());
    auto restored = vsag::Factory::CreateIndex(name, params).value();
    REQUIRE(restored->Deserialize(index->Serialize().value()).has_value());
    auto check_rows = [&] {
        auto rows = restored->GetDataByIds(ids.data(), 3);
        REQUIRE(rows.has_value());
        REQUIRE(std::equal(vectors.begin(), vectors.end(), rows.value()->GetFloat32Vectors()));
    };
    check_rows();
    REQUIRE(restored->Add(MakeDataset(1, 3, more, more_ids)).has_value());
    REQUIRE(restored->GetNumElements() == 4);
    if (!ivf) {
        check_rows();
    }
}

TEST_CASE("generic lazy HGraph validates extra info before Build and Add", "[generic_lazy]") {
    const auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,"extra_info_size":4,
        "lazy":{"enabled":true,"transition_threshold":2},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    std::vector<float> vectors, valid_vectors;
    std::vector<int64_t> ids, valid_ids;
    std::vector<char> extra, valid_extra;
    auto invalid = MakeDataset(2, 10, vectors, ids);
    const auto width = GENERATE(0, 1, 5);
    if (width != 0) {
        AttachExtraInfos(invalid, {'A', 'B'}, extra, width);
    }
    REQUIRE_FALSE(index->Build(invalid).has_value());
    for (int64_t count : {0, 1, 2}) {
        if (count > 0) {
            auto valid = MakeDataset(1, count, valid_vectors, valid_ids);
            AttachExtraInfos(valid, {'C'}, valid_extra, 4);
            REQUIRE(index->Add(valid).has_value());
        }
        auto add = index->Add(invalid);
        REQUIRE_FALSE(add.has_value());
        REQUIRE(add.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index->GetNumElements() == count);
        REQUIRE_FALSE(index->CheckIdExist(10));
    }
}

TEST_CASE("generic lazy IVF rejects extra info before deduplication", "[generic_lazy]") {
    const auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","buckets_count":2}})";
    auto index = vsag::Factory::CreateIndex("ivf", params).value();
    std::vector<float> vectors, extra_vectors;
    std::vector<int64_t> ids, extra_ids;
    std::vector<char> extra;
    auto data = MakeDataset(4, 10, extra_vectors, extra_ids);
    AttachExtraInfos(data, {'A', 'B', 'C', 'D'}, extra, 1);
    auto build = index->Build(data);
    REQUIRE_FALSE(build.has_value());
    REQUIRE(build.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(index->GetNumElements() == 0);
    for (int64_t start : {0, 2}) {
        REQUIRE(index->Add(MakeDataset(2, start, vectors, ids)).has_value());
        for (int64_t last : {13, 10}) {
            extra_ids.back() = last;
            auto add = index->Add(data);
            REQUIRE_FALSE(add.has_value());
            REQUIRE(add.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(index->GetNumElements() == start + 2);
            REQUIRE_FALSE(index->CheckIdExist(10));
        }
    }
}

TEST_CASE("generic lazy IVF validates search parameters in both phases", "[generic_lazy]") {
    const auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","buckets_count":2}})";
    auto created = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors, more_vectors;
    std::vector<int64_t> ids, more_ids;
    REQUIRE(index->Add(MakeDataset(3, 0, vectors, ids)).has_value());
    auto query = MakeQuery(vectors, 0);
    auto verify = [&] {
        for (auto invalid : {"",
                             "{}",
                             R"({"ivf":{}})",
                             R"({"ivf":{"scan_buckets_count":"2"}})",
                             R"({"ivf":{"scan_buckets_count":2,"disable_bucket_scan":true}})",
                             R"({"ivf":{"scan_buckets_count":2,"parallelism":"bad"}})"}) {
            REQUIRE_FALSE(index->KnnSearch(query, 1, invalid).has_value());
            REQUIRE_FALSE(index->RangeSearch(query, 100.0F, invalid).has_value());
        }
        for (int64_t k : {-1, 0}) {
            auto result =
                index->KnnSearch(query, k, R"({"ivf":{"scan_buckets_count":2,"parallelism":2}})");
            REQUIRE_FALSE(result.has_value());
            REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }
        // Root-only options irrelevant to native IVF must not be interpreted in the flat phase.
        const auto valid =
            R"({"ivf":{"scan_buckets_count":2,"parallelism":1},"use_extra_info_filter":"ignored","parallelism":"ignored","threshold":0})";
        auto knn = index->KnnSearch(query, 2, valid);
        REQUIRE(knn.has_value());
        REQUIRE(knn.value()->GetDim() == 1);
        REQUIRE(knn.value()->GetIds()[0] == 0);
        auto range = index->RangeSearch(
            query, 100.0F, valid, std::function<bool(int64_t)>([](int64_t id) { return id != 1; }));
        REQUIRE(range.has_value());
        REQUIRE(range.value()->GetDim() == 1);
        REQUIRE(range.value()->GetIds()[0] == 1);
    };
    verify();
    REQUIRE(index->Add(MakeDataset(1, 3, more_vectors, more_ids)).has_value());
    verify();
}

TEST_CASE("generic lazy HGraph validates search parameters in both phases", "[generic_lazy]") {
    const auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})";
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors, more_vectors;
    std::vector<int64_t> ids, more_ids;
    REQUIRE(index->Add(MakeDataset(3, 0, vectors, ids)).has_value());
    auto query = MakeQuery(vectors, 0);
    auto verify = [&] {
        for (auto invalid : {"",
                             "{}",
                             R"({"hgraph":{}})",
                             R"({"hgraph":{"ef_search":0}})",
                             R"({"hgraph":{"ef_search":1.5}})",
                             R"({"hgraph":{"ef_search":true}})",
                             R"({"hgraph":{"ef_search":9223372036854775808}})",
                             R"({"hgraph":{"ef_search":40,"use_mci":1}})",
                             R"({"hgraph":{"ef_search":40,"early_stop":{"type":"bad"}}})"}) {
            REQUIRE_FALSE(index->KnnSearch(query, 1, invalid).has_value());
            REQUIRE_FALSE(index->RangeSearch(query, 100.0F, invalid).has_value());
        }
        auto early_stop = R"({"hgraph":{"ef_search":40,"early_stop":{"type":"distance"}}})";
        REQUIRE(index->KnnSearch(query, 1, early_stop).has_value());
        REQUIRE_FALSE(index->RangeSearch(query, 100.0F, early_stop).has_value());
        auto valid = R"({"hgraph":{"ef_search":40}})";
        REQUIRE(index->RangeSearch(query, 100.0F, valid).has_value());
    };
    verify();
    REQUIRE(index->Add(MakeDataset(1, 3, more_vectors, more_ids)).has_value());
    verify();
}

TEST_CASE("generic lazy flat HGraph preserves typed search options", "[generic_lazy]") {
    const auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,"extra_info_size":4,
        "lazy":{"enabled":true,"transition_threshold":10},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})";
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto data = MakeDataset(3, 100, vectors, ids);
    std::vector<char> extra_infos;
    AttachExtraInfos(data, {'A', 'B', 'B'}, extra_infos, 4);
    REQUIRE(index->Add(data).has_value());
    auto query = MakeQuery(vectors, 0);
    auto filter = std::make_shared<TagExtraInfoFilter>('B');

    // The flat phase ignores timeout, even when it is zero, and takes parallelism and
    // extra-info filtering from the HGraph section, not conflicting root/BF fields.
    const auto search = R"({"hgraph":{"ef_search":40,"parallelism":2,"timeout_ms":0,
        "use_extra_info_filter":true},"brute_force":{"use_extra_info_filter":false},
        "use_extra_info_filter":false,"parallelism":"ignored","threshold":0.1})";
    auto knn = index->KnnSearch(query, 3, search, filter);
    REQUIRE(knn.has_value());
    REQUIRE(knn.value()->GetDim() == 1);
    REQUIRE(knn.value()->GetIds()[0] == 101);
    REQUIRE(knn.value()->GetExtraInfos()[0] == 'B');
    auto range = index->RangeSearch(query, 1.0F, search, filter);
    REQUIRE(range.has_value());
    REQUIRE(range.value()->GetDim() == 2);  // KNN threshold must not constrain range.

    for (auto invalid : {R"({"hgraph":{"ef_search":40,"timeout_ms":"bad"}})",
                         R"({"hgraph":{"ef_search":40,"parallelism":"bad"}})",
                         R"({"hgraph":{"ef_search":40,"use_extra_info_filter":1}})"}) {
        REQUIRE_FALSE(index->KnnSearch(query, 3, invalid, filter).has_value());
        REQUIRE_FALSE(index->RangeSearch(query, 1.0F, invalid, filter).has_value());
    }
    REQUIRE_FALSE(
        index->KnnSearch(query, 3, R"({"hgraph":{"ef_search":40},"threshold":"bad"})").has_value());
}

TEST_CASE("generic lazy public KNN preserves threshold and filter overloads", "[generic_lazy]") {
    const auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"fp32","max_degree":4,"ef_construction":8}})";
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors, more_vectors;
    std::vector<int64_t> ids, more_ids;
    auto base = MakeDataset(3, 100, vectors, ids);
    auto query = MakeQuery(vectors, 0);
    const auto search = R"({"hgraph":{"ef_search":40},"threshold":0.1})";
    const auto invalid_threshold = R"({"hgraph":{"ef_search":0},"threshold":"bad"})";
    auto assert_invalid_threshold = [&](const vsag::DatasetPtr& q) {
        auto result = index->KnnSearch(q, 3, invalid_threshold);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(result.error().message.find("search threshold must be a number") !=
                std::string::npos);
    };
    // Threshold validation must precede empty-index/query shortcuts.
    assert_invalid_threshold(query);
    REQUIRE(index->KnnSearch(query, 3, "").has_value());
    REQUIRE(index->Add(base).has_value());
    auto invalid = vsag::Bitset::Make();
    invalid->Set(100);
    const std::function<bool(int64_t)> reject = [](int64_t id) { return id == 100; };
    auto verify = [&] {
        assert_invalid_threshold(query);
        auto empty_query = vsag::Dataset::Make()->NumElements(0)->Dim(DIM);
        assert_invalid_threshold(empty_query);
        REQUIRE(index->KnnSearch(empty_query, 3, "").has_value());
        REQUIRE_FALSE(index->KnnSearch(query, 3, "").has_value());
        for (const auto& result : {index->KnnSearch(query, 3, search, invalid),
                                   index->KnnSearch(query, 3, search, reject)}) {
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == 1);
            REQUIRE(result.value()->GetIds()[0] == 101);
        }
    };
    verify();
    REQUIRE(index->Add(MakeDataset(1, 103, more_vectors, more_ids)).has_value());
    verify();
}

TEST_CASE("generic lazy HGraph rejects range for trained quantizer in both phases",
          "[generic_lazy]") {
    auto params = R"({"dtype":"float32","metric_type":"l2","dim":8,
        "lazy":{"enabled":true,"transition_threshold":4},
        "index_param":{"base_quantization_type":"sq8","max_degree":4,"ef_construction":8}})";
    auto created = vsag::Factory::CreateIndex("hgraph", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors, more_vectors;
    std::vector<int64_t> ids, more_ids;
    REQUIRE(index->Add(MakeDataset(3, 0, vectors, ids)).has_value());
    auto query = MakeQuery(vectors, 0);
    auto verify = [&] {
        REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_RANGE_SEARCH));
        auto range = index->RangeSearch(query, 100.0F, R"({"hgraph":{"ef_search":40}})");
        REQUIRE_FALSE(range.has_value());
        REQUIRE(range.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    };
    verify();
    REQUIRE(index->Add(MakeDataset(1, 3, more_vectors, more_ids)).has_value());
    verify();
}
