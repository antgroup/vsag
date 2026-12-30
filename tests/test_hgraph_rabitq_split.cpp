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

#include <fmt/format.h>

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <limits>
#include <sstream>
#include <vector>

#include "functest.h"
#include "test_index.h"

namespace fixtures {

class HGraphRaBitQSplitTestIndex : public TestIndex {
public:
    static const std::string name;
    static fixtures::TempDir dir;
    static TestDatasetPool pool;

    // Build a hgraph parameter JSON exercising the RaBitQ split datacell.
    // - base_io_type: IO backend for the one-bit storage (and homogeneous
    //                 supplement when supplement_io_type is empty).
    // - supplement_io_type: IO backend for the supplement (y-bit) storage.
    //                       When empty, the supplement falls back to
    //                       base_io_type.
    static std::string
    GenerateBuildParam(const std::string& metric_type,
                       int64_t dim,
                       const std::string& base_io_type,
                       const std::string& supplement_io_type,
                       uint32_t rabitq_filter_bits = 3,
                       uint32_t rabitq_supplement_bits = 5);
};

const std::string HGraphRaBitQSplitTestIndex::name = "hgraph";
fixtures::TempDir HGraphRaBitQSplitTestIndex::dir{"hgraph_rabitq_split"};
TestDatasetPool HGraphRaBitQSplitTestIndex::pool{};

std::string
HGraphRaBitQSplitTestIndex::GenerateBuildParam(const std::string& metric_type,
                                               int64_t dim,
                                               const std::string& base_io_type,
                                               const std::string& supplement_io_type,
                                               uint32_t rabitq_filter_bits,
                                               uint32_t rabitq_supplement_bits) {
    constexpr auto temp_with_supplement = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "{}",
            "base_supplement_io_type": "{}",
            "base_file_path": "{}",
            "use_reorder": true,
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_precise": {},
            "rabitq_error_rate": 1.9,
            "max_degree": 32,
            "ef_construction": 200,
            "graph_storage_type": "compressed"
        }}
    }})";
    constexpr auto temp_without_supplement = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "{}",
            "base_file_path": "{}",
            "use_reorder": true,
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_precise": {},
            "rabitq_error_rate": 1.9,
            "max_degree": 32,
            "ef_construction": 200,
            "graph_storage_type": "compressed"
        }}
    }})";
    if (supplement_io_type.empty()) {
        return fmt::format(temp_without_supplement,
                           metric_type,
                           dim,
                           base_io_type,
                           dir.GenerateRandomFile(),
                           rabitq_filter_bits,
                           rabitq_supplement_bits);
    }
    return fmt::format(temp_with_supplement,
                       metric_type,
                       dim,
                       base_io_type,
                       supplement_io_type,
                       dir.GenerateRandomFile(),
                       rabitq_filter_bits,
                       rabitq_supplement_bits);
}

}  // namespace fixtures

namespace {

constexpr const char* kSplitSearchParam = R"(
{
    "hgraph": {
        "ef_search": 200,
        "rabitq_one_bit_search": true
    }
})";

}  // namespace

TEST_CASE("HGraph RaBitQ Split Homogeneous IO", "[ft][rabitq_split][hgraph]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 600;

    auto metric = GENERATE("l2", "ip");
    auto base_io = GENERATE("block_memory_io", "memory_io");

    const bool fast_encode = GENERATE(false, true);
    CAPTURE(metric, base_io, fast_encode);
    auto param = vsag::JsonType::Parse(
        HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, base_io, ""));
    param["index_param"]["fast_encode_rabitq"].SetBool(fast_encode);
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param.Dump(), true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);
    REQUIRE_NOTHROW(index->GetStats());
    // Recall is intentionally low: the split datacell at moderate dim is not
    // expected to recover ground-truth accuracy. The check primarily proves
    // that build / search complete without error on this code path.
    TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, /*expected_recall=*/0.0F, true);
}

TEST_CASE("HGraph RaBitQ Split Hybrid IO (memory + async supplement)",
          "[ft][rabitq_split][hybrid][hgraph]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 600;
    const std::string metric = "l2";

    // Write exact codes and reload with the default fast encoder. The split layout is unchanged.
    auto build_param = vsag::JsonType::Parse(
        HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, "block_memory_io", "async_io"));
    build_param["index_param"]["fast_encode_rabitq"].SetBool(false);
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, build_param.Dump(), true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);
    REQUIRE_NOTHROW(index->GetStats());
    TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, 0.0F, true);

    // Round-trip serialize / deserialize so the supplement_io_params branch
    // in FlattenDataCellParameter::ToJson and FlattenInterface::MakeInstance
    // is exercised end-to-end.
    auto reload_param =
        HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, "block_memory_io", "async_io");
    auto reloaded = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, reload_param, true);
    TestIndex::TestSerializeFile(index, reloaded, dataset, kSplitSearchParam, true);
    REQUIRE(reloaded->GetNumElements() == base_count);
}

TEST_CASE("HGraph multi-center Split hybrid IO and model compatibility",
          "[ft][rabitq_split][hgraph][multicenter]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    auto params = [](const std::string& metric, int centers) {
        auto json = vsag::JsonType::Parse(HGraphRaBitQSplitTestIndex::GenerateBuildParam(
            metric, dim, "block_memory_io", "async_io"));
        json["index_param"]["rabitq_split_cluster_count"].SetInt(centers);
        json["index_param"]["rabitq_use_fht"].SetBool(true);
        // HGraph uses temporary SQ8 build data for incremental additions.
        json["index_param"]["store_raw_vector"].SetBool(true);
        json["index_param"]["reorder_source"].SetString("base");
        return json.Dump();
    };
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", params("ip", 16)).has_value());
    REQUIRE_FALSE(vsag::Factory::CreateIndex("hgraph", params("l2", 2)).has_value());
    auto index = TestIndex::TestFactory("hgraph", params("l2", 16), true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, 600, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);
    TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, 0.8F, true);
    auto restored = TestIndex::TestFactory("hgraph", params("l2", 16), true);
    TestIndex::TestSerializeFile(index, restored, dataset, kSplitSearchParam, true);
    auto legacy = TestIndex::TestFactory("hgraph", params("l2", 1), true);
    REQUIRE_FALSE(index->Merge({vsag::MergeUnit{legacy}}).has_value());
    REQUIRE(index->GetNumElements() == 600);
    auto clone = index->Clone();
    REQUIRE(clone.has_value());
    REQUIRE_FALSE(index->Merge({vsag::MergeUnit{clone.value()}}).has_value());
    REQUIRE(index->GetNumElements() == 600);
    auto tune = index->Tune(params("l2", 1));
    REQUIRE(tune.has_value());
    REQUIRE_FALSE(tune.value());
    auto snapshot = index->Serialize();
    REQUIRE(snapshot.has_value());
    REQUIRE_FALSE(legacy->Deserialize(snapshot.value()).has_value());

    // An incremental insert must reuse the model loaded with the snapshot.
    const auto* vector = dataset->query_->GetFloat32Vectors();
    int64_t label = 1000001;
    auto extra =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Ids(&label)->Float32Vectors(vector)->Owner(
            false);
    auto added = restored->Add(extra);
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    REQUIRE(restored->GetNumElements() == 601);
    auto result = restored->KnnSearch(extra, 1, kSplitSearchParam);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == label);
}

TEST_CASE("HGraph multi-center Split mutation and persistence",
          "[ft][rabitq_split][hgraph][multicenter]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr int64_t count = 128;
    const bool raw = GENERATE(true, false);
    const bool force = GENERATE(true, false);
    auto factory = [&]() {
        auto params = vsag::JsonType::Parse(HGraphRaBitQSplitTestIndex::GenerateBuildParam(
            "l2", dim, "block_memory_io", "async_io"));
        auto&& config = params["index_param"];
        config["graph_type"].SetString("pipnn");
        config["graph_storage_type"].SetString("flat");
        config["store_raw_vector"].SetBool(raw);
        config["support_force_remove"].SetBool(force);
        config["rabitq_split_cluster_count"].SetInt(16);
        config["rabitq_use_fht"].SetBool(true);
        config["reorder_source"].SetString("base");
        config["build_thread_count"].SetInt(4);
        return TestIndex::TestFactory("hgraph", params.Dump(), true);
    };
    auto index = factory();
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    const auto* labels = dataset->base_->GetIds();
    const auto* vectors = dataset->base_->GetFloat32Vectors();
    std::vector<float> rows(vectors, vectors + 2 * dim);
    int64_t extra[] = {1000001, 1000002};
    auto batch =
        vsag::Dataset::Make()->Owner(false)->Dim(dim)->NumElements(2)->Ids(extra)->Float32Vectors(
            rows.data());
    rows[dim] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_FALSE(index->Build(batch).has_value());
    REQUIRE(index->GetNumElements() == 0);
    REQUIRE(index->Build(dataset->base_).has_value());
    if (raw) {
        REQUIRE_FALSE(index->Add(batch).has_value());
        REQUIRE_FALSE(index->CheckIdExist(extra[0]));
        REQUIRE(index->GetNumElements() == count);
    }

    auto check = [&](const vsag::IndexPtr& target, int64_t label, const float* expected) {
        auto distance = target->CalcDistanceById(expected, label, false);
        REQUIRE(distance.has_value());
        REQUIRE(std::abs(distance.value()) < 0.01F);
        if (raw) {
            auto data = target->GetRawVectorByIds(&label, 1);
            REQUIRE(data.has_value());
            REQUIRE(std::equal(expected, expected + dim, data.value()->GetFloat32Vectors()));
        }
    };
    auto copy = index->Clone();
    REQUIRE(copy.has_value());
    auto replacement = batch->NumElements(1);
    REQUIRE(copy.value()->UpdateVector(labels[3], replacement, true).value());
    check(copy.value(), labels[3], rows.data());
    check(index, labels[3], vectors + 3 * dim);
    rows[0] += 0.005F;
    REQUIRE(index->UpdateVector(labels[0], replacement, false).value());
    check(index, labels[0], rows.data());

    auto removed =
        force ? index->Remove(labels[5], vsag::RemoveMode::FORCE_REMOVE) : index->Remove(labels[5]);
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    auto restored = factory();
    REQUIRE(restored->Deserialize(stream).has_value());
    REQUIRE(restored->GetNumElements() == count - 1);
    REQUIRE_FALSE(restored->CheckIdExist(labels[5]));
    check(restored, labels[0], rows.data());
    check(restored, labels[count - 1], vectors + (count - 1) * dim);
    if (raw) {
        replacement->Ids(labels + 5);
        REQUIRE(restored->Add(replacement).value().empty());
        check(restored, labels[5], rows.data());
    }
}

TEST_CASE("HGraph RaBitQ Split Reject Unsupported Hybrid", "[ft][rabitq_split][hgraph]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    const std::string metric = "l2";

    // Only (block_memory_io one-bit + async_io supplement) is supported as a
    // hybrid combination today; any other heterogeneous pair must fail at
    // index creation time with a clear error from
    // FlattenInterface::MakeInstance.
    auto bad_param =
        HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, "memory_io", "async_io");
    auto result = vsag::Factory::CreateIndex(HGraphRaBitQSplitTestIndex::name, bad_param);
    REQUIRE_FALSE(result.has_value());
}

TEST_CASE("HGraph PiPNN batch build over the RaBitQ split datacell",
          "[ft][rabitq_split][hgraph][pipnn]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 64;

    auto param = HGraphRaBitQSplitTestIndex::GenerateBuildParam("l2", dim, "memory_io", "");
    auto param_json = vsag::JsonType::Parse(param);
    param_json["index_param"]["rabitq_split_cluster_count"].SetInt(GENERATE(1, 16));
    param_json["index_param"]["graph_io_type"].SetString("memory_io");
    param_json["index_param"]["graph_storage_type"].SetString("flat");
    param_json["index_param"]["graph_type"].SetString("pipnn");
    param_json["index_param"]["reorder_source"].SetString("base");
    param_json["index_param"]["store_raw_vector"].SetBool(false);
    param_json["index_param"]["build_thread_count"].SetInt(4);

    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param_json.Dump(), true);
    REQUIRE(index->Build(dataset->base_).has_value());

    const auto* vectors = dataset->base_->GetFloat32Vectors();
    const auto* labels = dataset->base_->GetIds();
    const auto self_distance = index->CalcDistanceById(vectors, labels[0]);
    const auto other_distance = index->CalcDistanceById(vectors, labels[1]);
    REQUIRE(self_distance.has_value());
    REQUIRE(other_distance.has_value());
    REQUIRE(self_distance.value() < other_distance.value());

    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(vectors)->Owner(false);
    const auto result = index->KnnSearch(
        query,
        1,
        R"({"hgraph":{"ef_search":32,"rabitq_one_bit_search":true,"enable_reorder":false}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == labels[0]);
}
