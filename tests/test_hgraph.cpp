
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

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <limits>
#include <random>
#include <sstream>
#include <thread>
#include <utility>

#include "functest.h"
#include "impl/allocator/default_allocator.h"
#include "inner_string_params.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "typing.h"
#include "utils/float_utils.h"
#include "vsag/filter.h"
#include "vsag/options.h"
#include "vsag/search_request.h"

namespace fixtures {

class HGraphTestResource {
public:
    std::vector<int> dims;
    std::vector<std::pair<std::string, float>> test_cases;
    std::vector<std::string> metric_types;
    uint64_t base_count;
    std::string graph_type{"nsw"};
};

using HGraphResourcePtr = std::shared_ptr<HGraphTestResource>;
class HGraphTestIndex : public fixtures::TestIndex {
public:
    struct HGraphBuildParam {
        std::string metric_type;
        int64_t dim;
        std::string quantization_str = "sq8";
        uint32_t rabitq_num_bit_base = 1;
        uint32_t rabitq_num_bit_query = 32;
        int thread_count = 5;
        int extra_info_size = 0;
        std::string data_type = "float32";
        std::string graph_type = "nsw";
        std::string graph_storage = "flat";
        bool support_remove = false;
        bool use_attr_filter = false;
        bool store_raw_vector = false;
        bool support_duplicate = false;
        std::string graph_io_type = "block_memory_io";
        std::string graph_file_path = "./graph_storage";
        HGraphBuildParam(const std::string& metric_type,
                         int64_t dim,
                         const std::string& quantization_str)
            : metric_type(metric_type), dim(dim), quantization_str(quantization_str) {
        }
    };

    static std::string
    GenerateHGraphBuildParametersString(const HGraphBuildParam& param);

    static HGraphResourcePtr
    GetResource(bool sample = true);

    static HGraphResourcePtr
    GetPiPNNResource();

    static bool
    IsRaBitQ(const std::string& quantization_str);

    static void
    TestGeneral(const IndexPtr& index,
                const TestDatasetPtr& dataset,
                const std::string& search_param,
                float recall,
                bool expect_success = true);

    static void
    TestMemoryUsageDetail(const IndexPtr& index);

    static TestDatasetPool pool;

    static fixtures::TempDir dir;

    static uint64_t base_count;

    static const std::string name;

    static const std::vector<std::pair<std::string, float>> all_test_cases;
};
using HGraphTestIndexPtr = std::shared_ptr<HGraphTestIndex>;

class RejectAllFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t) const override {
        return false;
    }

    bool
    CheckValid(const char*) const override {
        return false;
    }

    float
    ValidRatio() const override {
        return 0.0F;
    }
};

TestDatasetPool HGraphTestIndex::pool{};
fixtures::TempDir HGraphTestIndex::dir{"hgraph_test"};
uint64_t HGraphTestIndex::base_count = 600;
const std::string HGraphTestIndex::name = "hgraph";
const std::vector<std::pair<std::string, float>> HGraphTestIndex::all_test_cases = {
    {"fp32", 0.99},
    {"bf16", 0.98},
    {"fp16", 0.98},
    {"sq8", 0.95},
    {"sq8_uniform", 0.95},
    {"rabitq,fp32,block_memory_io,4,1", 0.3},
    {"rabitq,fp32,block_memory_io,32,1", 0.3},
    {"rabitq,fp32,block_memory_io,32,2", 0.3},
    {"rabitq,fp32,block_memory_io,32,4", 0.3},
    {"rabitq,fp32,block_memory_io,32,8", 0.3},
    {"pq,fp32", 0.95},
    {"sq4_uniform,fp32", 0.95},
    {"sq8_uniform,fp32", 0.98},
    {"sq8_uniform,fp16", 0.98},
    {"sq8_uniform,bf16", 0.98},
};

constexpr static const char* search_param_tmp = R"(
        {{
            "hgraph": {{
                "ef_search": {},
                "use_extra_info_filter": {}
            }}
        }})";

HGraphResourcePtr
HGraphTestIndex::GetResource(bool sample) {
    auto resource = std::make_shared<HGraphTestResource>();
    if (sample) {
        resource->dims = fixtures::get_common_used_dims(1, RandomValue(0, 999), 257);
        resource->test_cases = fixtures::RandomSelect(HGraphTestIndex::all_test_cases, 2);
        resource->metric_types = fixtures::RandomSelect<std::string>({"ip", "l2", "cosine"}, 1);
        resource->base_count = HGraphTestIndex::base_count;
    } else {
        resource->dims = fixtures::get_index_test_dims(3, RandomValue(0, 999));
        resource->test_cases = HGraphTestIndex::all_test_cases;
        resource->metric_types = fixtures::RandomSelect<std::string>({"ip", "l2", "cosine"}, 2);
        resource->base_count = HGraphTestIndex::base_count * 3;
    }
    return resource;
}

HGraphResourcePtr
HGraphTestIndex::GetPiPNNResource() {
    auto resource = std::make_shared<HGraphTestResource>();
    resource->dims = {128};
    resource->test_cases = {{"fp32", 0.99F}};
    resource->metric_types = {"l2"};
    resource->base_count = HGraphTestIndex::base_count;
    resource->graph_type = "pipnn";
    return resource;
}

std::string
HGraphTestIndex::GenerateHGraphBuildParametersString(const HGraphBuildParam& param) {
    std::string build_parameters_str;

    constexpr auto parameter_temp_reorder = R"(
    {{
        "dtype": "{}",
        "metric_type": "{}",
        "dim": {},
        "extra_info_size": {},
        "index_param": {{
            "use_reorder": {},
            "base_quantization_type": "{}",
            "max_degree": 96,
            "ef_construction": 500,
            "build_thread_count": {},
            "base_pq_dim": {},
            "precise_quantization_type": "{}",
            "precise_io_type": "{}",
            "precise_file_path": "{}",
            "graph_type": "{}",
            "graph_storage_type": "{}",
            "graph_iter_turn": 10,
            "neighbor_sample_rate": 0.3,
            "alpha": 1.2,
            "support_remove": {},
            "use_attribute_filter": {},
            "store_raw_vector": {},
            "support_duplicate": {},
            "graph_io_type": "{}",
            "graph_file_path": "{}",
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_query": {}
        }}
    }}
    )";

    constexpr auto parameter_temp_origin = R"(
    {{
        "dtype": "{}",
        "metric_type": "{}",
        "dim": {},
        "extra_info_size": {},
        "index_param": {{
            "base_quantization_type": "{}",
            "max_degree": 96,
            "base_pq_dim": {},
            "ef_construction": 500,
            "build_thread_count": {},
            "graph_type": "{}",
            "graph_storage_type": "{}",
            "graph_iter_turn": 10,
            "neighbor_sample_rate": 0.3,
            "alpha": 1.2,
            "support_remove": {},
            "use_attribute_filter": {},
            "store_raw_vector": {},
            "support_duplicate": {},
            "graph_io_type": "{}",
            "graph_file_path": "{}",
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_query": {}
        }}
    }}
    )";

    int pq_dim = param.dim;
    if (pq_dim % 2 == 0) {
        pq_dim /= 2;
    }

    auto strs = fixtures::SplitString(param.quantization_str, ',');
    std::string high_quantizer_str, precise_io_type = "block_memory_io";
    auto& base_quantizer_str = strs[0];
    uint32_t rabitq_num_bit_query = 32, rabitq_num_bit_base = 1;
    if (strs.size() > 1) {
        high_quantizer_str = strs[1];
        if (strs.size() > 2) {
            precise_io_type = strs[2];
        }
        if (strs.size() > 4 and base_quantizer_str == vsag::QUANTIZATION_TYPE_VALUE_RABITQ) {
            rabitq_num_bit_query = std::stoi(strs[3]);
            rabitq_num_bit_base = std::stoi(strs[4]);
        }
        build_parameters_str = fmt::format(parameter_temp_reorder,
                                           param.data_type,
                                           param.metric_type,
                                           param.dim,
                                           param.extra_info_size,
                                           true, /* reorder */
                                           base_quantizer_str,
                                           param.thread_count,
                                           pq_dim,
                                           high_quantizer_str,
                                           precise_io_type,
                                           dir.GenerateRandomFile(),
                                           param.graph_type,
                                           param.graph_storage,
                                           param.support_remove,
                                           param.use_attr_filter,
                                           param.store_raw_vector,
                                           param.support_duplicate,
                                           param.graph_io_type,
                                           param.graph_file_path,
                                           rabitq_num_bit_base,
                                           rabitq_num_bit_query);
    } else {
        build_parameters_str = fmt::format(parameter_temp_origin,
                                           param.data_type,
                                           param.metric_type,
                                           param.dim,
                                           param.extra_info_size,
                                           base_quantizer_str,
                                           pq_dim,
                                           param.thread_count,
                                           param.graph_type,
                                           param.graph_storage,
                                           param.support_remove,
                                           param.use_attr_filter,
                                           param.store_raw_vector,
                                           param.support_duplicate,
                                           param.graph_io_type,
                                           param.graph_file_path,
                                           param.rabitq_num_bit_base,
                                           param.rabitq_num_bit_query);
    }
    return build_parameters_str;
}

bool
HGraphTestIndex::IsRaBitQ(const std::string& quantization_str) {
    return (quantization_str.find(vsag::QUANTIZATION_TYPE_VALUE_RABITQ) != std::string::npos);
}

void
HGraphTestIndex::TestGeneral(const TestIndex::IndexPtr& index,
                             const TestDatasetPtr& dataset,
                             const std::string& search_param,
                             float recall,
                             bool expect_success) {
    REQUIRE(index->GetIndexType() == vsag::IndexType::HGRAPH);
    TestGetMinAndMaxId(index, dataset);
    TestKnnSearch(index, dataset, search_param, recall, true);
    TestKnnSearchIter(index, dataset, search_param, recall, true);
    TestConcurrentKnnSearch(index, dataset, search_param, recall, true);
    TestRangeSearch(index, dataset, search_param, recall, 10, true);
    TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, true);
    TestFilterSearch(index, dataset, search_param, recall, true, true);
    TestCheckIdExist(index, dataset);
    TestCalcDistanceById(index, dataset, 1e-5, expect_success);
    TestGetRawVectorByIds(index, dataset, expect_success);
    TestBatchCalcDistanceById(index, dataset, 1e-5, expect_success);
    TestSearchAllocator(index, dataset, search_param, recall, true);
    TestUpdateVector(index, dataset, search_param, false);
    TestUpdateId(index, dataset, search_param, true);
    TestMemoryUsageDetail(index);
    TestIndexStatus(index);
}

void
HGraphTestIndex::TestMemoryUsageDetail(const IndexPtr& index) {
    auto memory_detail = index->GetMemoryUsageDetail();
    REQUIRE(memory_detail.count("basic_flatten_codes") > 0);
    REQUIRE(memory_detail.count("bottom_graph") > 0);
    REQUIRE(memory_detail.count("route_graph") > 0);
}
}  // namespace fixtures

namespace {

static void
RequireRangeSearchDisableReorderChangesResult(const fixtures::TestIndex::IndexPtr& index,
                                              const fixtures::TestDatasetPtr& dataset,
                                              const std::string& search_param_with_reorder,
                                              const std::string& search_param_without_reorder,
                                              int64_t limited_size = 10) {
    const auto queries = dataset->query_;
    const auto query_count = queries->GetNumElements();
    const auto dim = queries->GetDim();
    bool found_difference = false;
    for (int64_t i = 0; i < query_count; ++i) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(queries->GetFloat32Vectors() + i * dim)
            ->Owner(false);
        auto with_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_with_reorder, limited_size);
        auto without_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_without_reorder, limited_size);
        REQUIRE(with_reorder.has_value());
        REQUIRE(without_reorder.has_value());
        if (with_reorder.value()->GetDim() != without_reorder.value()->GetDim()) {
            found_difference = true;
            break;
        }
        const auto result_dim = with_reorder.value()->GetDim();
        for (int64_t j = 0; j < result_dim; ++j) {
            if (with_reorder.value()->GetIds()[j] != without_reorder.value()->GetIds()[j] ||
                std::abs(with_reorder.value()->GetDistances()[j] -
                         without_reorder.value()->GetDistances()[j]) > 1e-6F) {
                found_difference = true;
                break;
            }
        }
        if (found_difference) {
            break;
        }
    }
    REQUIRE(found_difference);
}

template <typename Fn>
void
RunWithGeneratedBlockSizeLimit(Fn&& fn) {
    const auto origin_size = vsag::Options::Instance().block_size_limit();
    const auto size = GENERATE(1024 * 1024 * 2);
    vsag::Options::Instance().set_block_size_limit(size);
    fn();
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

template <typename Cases, typename Fn>
void
ForEachHGraphCase(const fixtures::HGraphResourcePtr& resource, const Cases& test_cases, Fn&& fn) {
    for (const auto& metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (const auto& [base_quantization_str, recall] : test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (fixtures::HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                fn(metric_type, dim, base_quantization_str, recall);
            }
        }
    }
}

using vsag::test::EraseStreamingBlock;
using vsag::test::InsertUnknownStreamingBlock;
using vsag::test::SetStreamingBlockVersion;
using vsag::test::SetStreamingMajorVersion;
using vsag::test::SetStreamingMinorVersion;

std::string
WithHGraphGraphType(const std::string& parameters, const std::string& graph_type) {
    auto parsed = vsag::JsonType::Parse(parameters);
    parsed[vsag::INDEX_PARAM]["graph_type"].SetString(graph_type);
    return parsed.Dump();
}

struct HGraphStreamingFixture {
    std::string param;
    fixtures::TestDatasetPtr dataset;
    fixtures::TestIndex::IndexPtr index;
    std::string bytes;
};

HGraphStreamingFixture
MakeHGraphStreamingFixture(const std::string& quantization = "fp32",
                           bool deduplicate_storage = false) {
    using namespace fixtures;
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, quantization);
    build_param.support_duplicate = deduplicate_storage;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    if (deduplicate_storage) {
        auto param_json = vsag::JsonType::Parse(param);
        param_json[vsag::INDEX_PARAM]["deduplicate_storage"].SetBool(true);
        param = param_json.Dump();
    }
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 100, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);
    auto blocks = vsag::test::ParseStreamingBlocks(bytes);
    auto has_code_slot_map = std::any_of(blocks.begin(), blocks.end(), [](const auto& block) {
        return block.tag == static_cast<uint32_t>(vsag::StreamSerializationTag::CODE_SLOT_MAP);
    });
    REQUIRE(has_code_slot_map == deduplicate_storage);
    return HGraphStreamingFixture{param, dataset, index, bytes};
}

TEST_CASE("HGraph deduplicated storage streaming serialization",
          "[ft][serialize][hgraph][streaming][duplicate]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.support_duplicate = true;
    build_param.thread_count = 1;
    auto param_json =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param_json[vsag::INDEX_PARAM]["deduplicate_storage"].SetBool(true);
    auto param = param_json.Dump();

    std::vector<float> base_vectors(static_cast<uint64_t>(dim * 3), 0.0F);
    std::fill(base_vectors.begin() + dim, base_vectors.begin() + dim * 2, 1.0F);
    std::copy(
        base_vectors.begin() + dim, base_vectors.begin() + dim * 2, base_vectors.begin() + dim * 2);
    std::vector<int64_t> base_ids = {10, 20, 30};
    auto base = vsag::Dataset::Make();
    base->NumElements(3)
        ->Dim(dim)
        ->Ids(base_ids.data())
        ->Float32Vectors(base_vectors.data())
        ->Owner(false);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == 3);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto bytes = stream.str();
    auto code_slot_map =
        vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
    REQUIRE(code_slot_map.payload_size > 0);

    auto verify_restored_index = [dim](const TestIndex::IndexPtr& restored) {
        REQUIRE(restored->GetNumElements() == 3);
        REQUIRE(restored->CheckIdExist(20));
        REQUIRE(restored->CheckIdExist(30));

        std::vector<float> unique_vector(static_cast<uint64_t>(dim), 2.0F);
        std::vector<int64_t> unique_id = {40};
        auto unique = vsag::Dataset::Make();
        unique->NumElements(1)
            ->Dim(dim)
            ->Ids(unique_id.data())
            ->Float32Vectors(unique_vector.data())
            ->Owner(false);
        REQUIRE(restored->Add(unique).has_value());

        std::vector<int64_t> duplicate_id = {50};
        auto duplicate = vsag::Dataset::Make();
        duplicate->NumElements(1)
            ->Dim(dim)
            ->Ids(duplicate_id.data())
            ->Float32Vectors(unique_vector.data())
            ->Owner(false);
        REQUIRE(restored->Add(duplicate).has_value());
        REQUIRE(restored->GetNumElements() == 5);

        auto distance = restored->CalcDistanceById(unique_vector.data(), duplicate_id[0]);
        REQUIRE(distance.has_value());
        REQUIRE(distance.value() == 0.0F);

        auto search_param = fmt::format(fixtures::search_param_tmp, 32, false);
        auto result = restored->KnnSearch(unique, 5, search_param);
        REQUIRE(result.has_value());
        auto* result_ids = result.value()->GetIds();
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), unique_id[0]) !=
                result_ids + result.value()->GetDim());
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), duplicate_id[0]) !=
                result_ids + result.value()->GetDim());
    };

    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    std::stringstream deserialize_stream(bytes);
    REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
    verify_restored_index(restored);

    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, "{}");
    REQUIRE(loaded.has_value());
    verify_restored_index(loaded.value());
}

fixtures::TestIndex::IndexPtr
DeserializeHGraphStreamingBytes(const std::string& param, const std::string& bytes) {
    auto index = fixtures::TestIndex::TestFactory(fixtures::HGraphTestIndex::name, param, true);
    std::stringstream stream(bytes);
    auto result = index->DeserializeStreaming(stream);
    REQUIRE(result.has_value());
    return index;
}

void
RequireHGraphStreamingDeserializeFails(const std::string& param, const std::string& bytes) {
    auto index = fixtures::TestIndex::TestFactory(fixtures::HGraphTestIndex::name, param, true);
    std::stringstream stream(bytes);
    REQUIRE_FALSE(index->DeserializeStreaming(stream).has_value());
}

void
RequireHGraphStreamingSearchMatches(const fixtures::TestIndex::IndexPtr& expected,
                                    const fixtures::TestIndex::IndexPtr& actual,
                                    const fixtures::TestDatasetPtr& dataset) {
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    auto expected_result = expected->KnnSearch(query, 10, search_param);
    auto actual_result = actual->KnnSearch(query, 10, search_param);
    REQUIRE(expected_result.has_value());
    REQUIRE(actual_result.has_value());
    REQUIRE(expected_result.value()->GetDim() == actual_result.value()->GetDim());
    for (int64_t i = 0; i < expected_result.value()->GetDim(); ++i) {
        REQUIRE(expected_result.value()->GetIds()[i] == actual_result.value()->GetIds()[i]);
        REQUIRE(expected_result.value()->GetDistances()[i] ==
                actual_result.value()->GetDistances()[i]);
    }
}

#define HGRAPH_PR_DAILY_CASE(title, tags, helper)                        \
    TEST_CASE("(PR) " title, tags "[pr]") {                              \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>(); \
        auto resource = test_index->GetResource(true);                   \
        helper(test_index, resource);                                    \
    }                                                                    \
    TEST_CASE("(Daily) " title, tags "[daily]") {                        \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>(); \
        auto resource = test_index->GetResource(false);                  \
        helper(test_index, resource);                                    \
    }

#define HGRAPH_PR_DAILY_CASE_WITH_PIPNN(title, tags, helper)             \
    HGRAPH_PR_DAILY_CASE(title, tags, helper)                            \
    TEST_CASE("(PR) " title " PiPNN", tags "[pipnn][pr]") {              \
        auto test_index = std::make_shared<fixtures::HGraphTestIndex>(); \
        auto resource = test_index->GetPiPNNResource();                  \
        helper(test_index, resource);                                    \
    }

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Factory Test With Exceptions",
                             "[ft][hgraph]") {
    SECTION("Empty parameters") {
        auto param = "{}";
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("No dim param") {
        auto param = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid param") {
        auto metric = GENERATE("", "l4", "inner_product", "cosin", "hamming");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, metric);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid datatype param") {
        auto datatype = GENERATE("fp32", "uint8_t", "binary", "", "float", "int8");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "{}",
            "metric_type": "l2",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, datatype);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid dim param") {
        int dim = GENERATE(-12, -1, 0);
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, dim);
        REQUIRE_THROWS(TestFactory(name, param, false));
        auto float_param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 3.51,
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        REQUIRE_THROWS(TestFactory(name, float_param, false));
    }

    SECTION("Miss hgraph param") {
        auto param = GENERATE(
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                }}
            }})",
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35
            }})");
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION(
        "Invalid hgraph param "
        "base_quantization_type") {
        auto base_quantization_types = GENERATE("fsa");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "base_quantization_type": "{}"
                }}
            }})";
        auto param = fmt::format(param_temp, base_quantization_types);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid hgraph param key") {
        auto param_keys = GENERATE("base_quantization_types", "base_quantization");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "{}": "sq8"
                }}
            }})";
        auto param = fmt::format(param_temp, param_keys);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION(
        "Invalid hgraph param "
        "graph_storage_type") {
        auto graph_storage_type = "fsa";
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "graph_storage_type": "{}"
                }}
            }})";
        auto param = fmt::format(param_temp, graph_storage_type);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Factory Test With Correct Parameters",
                             "[ft][hgraph]") {
    // bug issue #883
    SECTION("Empty index_param") {
        auto param = R"(
        {
            "dtype": "float32",
            "dim": 128,
            "metric_type": "l2",
            "index_param": {
            }
        })";
        REQUIRE(TestFactory(name, param, true));
    }
    SECTION("pq index_param") {
        auto param = R"(
        {
            "dtype": "float32",
            "dim": 128,
            "metric_type": "l2",
            "index_param": {
                "base_quantization_type": "pq"
            }
        })";
        REQUIRE(TestFactory(name, param, true));
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex, "HGraph GetStatus", "[ft][hgraph]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_duplicate = true;
                build_param.support_remove = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                INFO(index->GetStats());
                vsag::SearchRequest request;
                request.topk_ = 100;
                request.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
                request.query_ = dataset->query_;
                auto raw_num = dataset->query_->GetNumElements();
                dataset->query_->NumElements(10);
                INFO(index->AnalyzeIndexBySearch(request));
                dataset->query_->NumElements(raw_num);
            }
        }
    }
}

static void
TestHGraphBuildAndContinueAdd(const fixtures::HGraphTestIndexPtr& test_index,
                              const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestContinueAdd(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                TestIndex::TestIndexDetailData(index);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build & ContinueAdd Test",
                                "[ft][build][hgraph]",
                                TestHGraphBuildAndContinueAdd)

static void
TestHGraphFactor(const fixtures::HGraphTestIndexPtr& test_index,
                 const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);

    constexpr static const char* search_param_template = R"(
        {{
            "hgraph": {{
                "ef_search": 200,
                "factor": {}
            }}
        }})";
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                float factors[4]{4, 0.5, -2.0F, 100};
                for (int i = 0; i < 4; i++) {
                    auto search_param = fmt::format(search_param_template, factors[i], false);
                    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
                }
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

TEST_CASE("HGraph Factor Test", "[ft][factory][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true);
    TestHGraphFactor(test_index, resource);
}

TEST_CASE("HGraph Factor Test PiPNN", "[ft][factory][hgraph][pipnn][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetPiPNNResource();
    TestHGraphFactor(test_index, resource);
}

void
TestHGraphTrainAndAddTest(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestTrainAndAdd(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Train & Add Test", "[ft][build][hgraph]", TestHGraphTrainAndAddTest)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search Empty Index",
                             "[ft][hgraph]") {
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto metric_type = GENERATE("l2", "ip", "cosine");
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    auto ex_search_param = fmt::format(fixtures::search_param_tmp, 200, true);
    auto dim = fixtures::get_common_used_dims(1, fixtures::RandomValue(0, 999))[0];
    auto& [base_quantization_str, recall] = all_test_cases[0];
    vsag::Options::Instance().set_block_size_limit(size);
    HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, base_quantization_str);
    auto param = GenerateHGraphBuildParametersString(build_param);
    auto index = TestFactory(name, param, true);
    auto dataset = pool.GetDatasetAndCreate(dim, base_count, metric_type);
    TestGetMinAndMaxId(index, dataset, false);
    TestKnnSearch(index, dataset, search_param, recall, false);
    TestKnnSearchIter(index, dataset, search_param, recall, false);
    TestConcurrentKnnSearch(index, dataset, search_param, recall, false);
    TestRangeSearch(index, dataset, search_param, recall, 10, false);
    TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, false);
    TestFilterSearch(index, dataset, search_param, recall, false, true);
    TestCheckIdExist(index, dataset, false);
    TestCalcDistanceById(index, dataset, 2e-6, false);
    TestBatchCalcDistanceById(index, dataset, 2e-6, false);
    TestKnnSearchExFilter(index, dataset, ex_search_param, recall, false);
    TestKnnSearchIter(index, dataset, ex_search_param, recall, false, true);
    // with ex info empty index
    build_param.extra_info_size = 256;
    auto ex_param = GenerateHGraphBuildParametersString(build_param);
    auto ex_index = TestFactory(name, param, true);
    auto ex_dataset = pool.GetDatasetAndCreate(
        dim, base_count, metric_type, false, 0.8, build_param.extra_info_size);
    TestKnnSearchExFilter(ex_index, ex_dataset, ex_search_param, recall, false);
    TestKnnSearchIter(ex_index, ex_dataset, ex_search_param, recall, false, true);
    auto index2 = TestIndex::TestFactory(name, param, true);
    TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
    index2 = TestIndex::TestFactory(name, param, true);
    TestIndex::TestSerializeBinarySet(index, index2, dataset, search_param, true);
    index2 = TestIndex::TestFactory(name, param, true);
    TestIndex::TestSerializeReaderSet(index, index2, dataset, search_param, name, true);
    index2 = TestIndex::TestFactory(name, param, true);
    TestIndex::TestSerializeWriteFunc(index, index2, dataset, search_param, true);
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

static void
TestHGraphBuild(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);

                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestExportIDs(index, dataset);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build Test", "[ft][build][hgraph]", TestHGraphBuild)

TEST_CASE("HGraph PiPNN reuses core HGraph build checks", "[ft][build][hgraph][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 600;
    const auto quantization = GENERATE(
        std::string("fp32"), std::string("sq8"), std::string("rabitq,sq8,block_memory_io,32,1"));
    const auto graph_storage = GENERATE(std::string("flat"), std::string("compressed"));
    const auto metric_type = GENERATE(std::string("l2"), std::string("ip"), std::string("cosine"));
    CAPTURE(quantization, graph_storage, metric_type);

    HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, quantization);
    build_param.graph_type = "pipnn";
    build_param.graph_storage = graph_storage;
    build_param.thread_count = 4;
    build_param.store_raw_vector = true;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, metric_type);
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildIndex(index, dataset, true);
    TestIndex::TestExportIDs(index, dataset);
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);

    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

TEST_CASE("HGraph PiPNN supports remove after build", "[ft][hgraph][remove][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 200;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.graph_type = "pipnn";
    build_param.support_remove = true;
    build_param.thread_count = 4;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    REQUIRE(index->Build(dataset->base_).has_value());
    const auto removed_label = dataset->base_->GetIds()[0];
    auto remove_result = index->Remove(removed_label, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == 1);
    REQUIRE_FALSE(index->CheckIdExist(removed_label));
}

TEST_CASE("HGraph PiPNN preserves duplicate-vector search quality",
          "[ft][build][hgraph][duplicate][pipnn][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 1000;
    const auto graph_storage = GENERATE(std::string("flat"), std::string("compressed"));
    const auto quantization = GENERATE(
        std::string("fp32"), std::string("sq8"), std::string("rabitq,sq8,block_memory_io,32,1"));
    CAPTURE(graph_storage, quantization);

    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, quantization);
    build_param.graph_type = "pipnn";
    build_param.graph_storage = graph_storage;
    build_param.support_duplicate = true;
    build_param.thread_count = 4;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(dim, count, "l2");
    const auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    TestIndex::TestBuildDuplicateIndex(index, dataset, "prefix", true);
    auto duplicate_query = vsag::Dataset::Make();
    duplicate_query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    for (const int64_t search_thread_count : {1, 2}) {
        const auto duplicate_search_param =
            fmt::format(R"({{"hgraph":{{"ef_search":200,"parallel_search_thread_count":{}}}}})",
                        search_thread_count);
        auto duplicate_result = index->KnnSearch(duplicate_query, 10, duplicate_search_param);
        REQUIRE(duplicate_result.has_value());
        REQUIRE(duplicate_result.value()->GetDim() == 10);
        const auto duplicate_distance = duplicate_result.value()->GetDistances()[0];
        for (int64_t i = 0; i < duplicate_result.value()->GetDim(); ++i) {
            REQUIRE(std::abs(duplicate_result.value()->GetDistances()[i] - duplicate_distance) <=
                    2e-6F);
        }
    }
    const float recall = quantization == "fp32" ? 0.99F : quantization == "sq8" ? 0.95F : 0.3F;
    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

static void
TestHGraphWithAttr(const fixtures::HGraphTestIndexPtr& test_index,
                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.75},
    };
    ForEachHGraphCase(
        resource,
        tmp_test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                build_param.use_attr_filter = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                if (not index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    return;
                }
                auto build_result = index->Build(dataset->base_);
                REQUIRE(build_result.has_value());
                TestIndex::TestWithAttr(index, dataset, search_param, false);
                auto index2 = TestIndex::TestFactory(HGraphTestIndex::name, param, true);

                REQUIRE_NOTHROW(test_serializion_file(*index, *index2, "serialize_hgraph"));
                TestIndex::TestWithAttr(index2, dataset, search_param, true);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph With Attr",
                                "[ft][filter_search][hgraph]",
                                TestHGraphWithAttr)

TEST_CASE("(PR) HGraph SearchWithRequest Reasoning", "[ft][hgraph][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 32, false);
    req.query_ = query;
    req.expected_labels_ = {dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);

    req.enable_filter_ = true;
    req.filter_ = std::make_shared<RejectAllFilter>();

    auto empty_result = index->SearchWithRequest(req);
    REQUIRE(empty_result.has_value());
    REQUIRE(empty_result.value()->GetDim() == 0);
    REQUIRE_FALSE(empty_result.value()->GetReasoning().empty());
    REQUIRE(empty_result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(empty_result.value()->GetReasoning().find("diagnosis") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Found Verification", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 10;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req.query_ = query;

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];

    req.expected_labels_ = {found_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("1/1") != std::string::npos);
    REQUIRE(reasoning.find("0 missed") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Multiple Labels Mixed", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req.query_ = query;

    auto baseline = index->SearchWithRequest(req);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() > 0);

    auto* ids = baseline.value()->GetIds();
    int64_t found_label = ids[0];
    int64_t unlikely_label = dataset->base_->GetNumElements() + 99999;

    req.expected_labels_ = {found_label, unlikely_label};
    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());

    auto reasoning = result.value()->GetReasoning();
    REQUIRE(reasoning.find("expected_analysis") != std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Does Not Affect Results", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req_without;
    req_without.topk_ = 10;
    req_without.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req_without.query_ = query;

    auto result_without = index->SearchWithRequest(req_without);
    REQUIRE(result_without.has_value());
    REQUIRE(result_without.value()->GetDim() > 0);

    vsag::SearchRequest req_with;
    req_with.topk_ = 10;
    req_with.params_str_ = fmt::format(fixtures::search_param_tmp, 200, false);
    req_with.query_ = query;
    req_with.expected_labels_ = {result_without.value()->GetIds()[0]};

    auto result_with = index->SearchWithRequest(req_with);
    REQUIRE(result_with.has_value());
    REQUIRE(result_with.value()->GetDim() == result_without.value()->GetDim());

    auto dim_without = result_without.value()->GetDim();
    for (int64_t i = 0; i < dim_without; ++i) {
        REQUIRE(result_with.value()->GetIds()[i] == result_without.value()->GetIds()[i]);
        REQUIRE(result_with.value()->GetDistances()[i] ==
                result_without.value()->GetDistances()[i]);
    }
}

TEST_CASE("(PR) HGraph Reasoning Empty Expected Labels", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 256, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 32, false);
    req.query_ = query;
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE("(PR) HGraph Reasoning Zero Overhead When Disabled", "[ft][hgraph][reasoning][pr]") {
    using namespace fixtures;

    HGraphTestIndex::HGraphBuildParam build_param("l2", 64, "fp32");
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(64, 1000, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    constexpr uint64_t warmup_rounds = 20;
    constexpr uint64_t measure_rounds = 100;
    constexpr uint64_t measure_samples = 7;
    // CI runs this test beside six other functional-test processes. Alternating the order and
    // taking the median reduces sensitivity to interruptions and order effects.

    std::string search_params = fmt::format(fixtures::search_param_tmp, 100, false);

    vsag::SearchRequest req_no_reasoning;
    req_no_reasoning.topk_ = 10;
    req_no_reasoning.params_str_ = search_params;
    req_no_reasoning.query_ = query;
    req_no_reasoning.expected_labels_ = {};

    for (uint64_t i = 0; i < warmup_rounds; ++i) {
        index->KnnSearch(query, 10, search_params, vsag::BitsetPtr(nullptr));
        index->SearchWithRequest(req_no_reasoning);
    }

    auto measure = [&](const auto& search) {
        auto start = std::chrono::steady_clock::now();
        for (uint64_t i = 0; i < measure_rounds; ++i) {
            auto result = search();
            REQUIRE(result.has_value());
        }
        return std::chrono::steady_clock::now() - start;
    };
    auto baseline_search = [&] {
        return index->KnnSearch(query, 10, search_params, vsag::BitsetPtr(nullptr));
    };
    auto no_reasoning_search = [&] { return index->SearchWithRequest(req_no_reasoning); };

    std::vector<double> ratios;
    ratios.reserve(measure_samples);
    std::vector<int64_t> baseline_ticks;
    std::vector<int64_t> no_reasoning_ticks;
    baseline_ticks.reserve(measure_samples);
    no_reasoning_ticks.reserve(measure_samples);
    for (uint64_t sample = 0; sample < measure_samples; ++sample) {
        std::chrono::steady_clock::duration baseline_duration;
        std::chrono::steady_clock::duration no_reasoning_duration;
        if (sample % 2 == 0) {
            baseline_duration = measure(baseline_search);
            no_reasoning_duration = measure(no_reasoning_search);
        } else {
            no_reasoning_duration = measure(no_reasoning_search);
            baseline_duration = measure(baseline_search);
        }
        baseline_ticks.push_back(baseline_duration.count());
        no_reasoning_ticks.push_back(no_reasoning_duration.count());
        ratios.push_back(static_cast<double>(no_reasoning_duration.count()) /
                         static_cast<double>(std::max(baseline_duration.count(),
                                                      decltype(baseline_duration.count()){1})));
    }

    CAPTURE(baseline_ticks, no_reasoning_ticks, ratios);
    std::sort(ratios.begin(), ratios.end());
    REQUIRE(ratios[measure_samples / 2] < 1.5);
}

static void
TestHGraphGetRawVector(const fixtures::HGraphTestIndexPtr& test_index,
                       const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    const std::vector<std::pair<std::string, float>> test_cases = {
        {"fp32", 0.99}, {"sq8", 0.99}, {"sq4_uniform,fp32", 0.95}};
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                build_param.store_raw_vector = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Support Get Raw Vector",
                                "[ft][update][hgraph]",
                                TestHGraphGetRawVector)

static void
TestHGraphTune(const fixtures::HGraphTestIndexPtr& test_index,
               const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    const std::vector<std::pair<std::string, std::string>> test_cases = {
        /* [case 1] tune basic */
        {"sq8", "sq8"},
        {"fp32", "bf16"},
        {"sq8", "fp32"},
        /* [case 2] tune precise */
        {"sq4,sq8", "sq4,sq8"},
        {"sq4,bf16", "sq4,fp16"},
        {"sq4,bf16", "sq4,fp32"},
        /* [case 3] add precise */
        {"sq4", "sq4,fp16"},
        {"sq4", "sq4,fp32"},
        /* [case 4] drop precise */
        {"sq4,fp32", "sq4"},
        {"sq4,bf16", "sq4"},
    };

    bool is_tested_disable_future_tuning = false;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str1, base_quantization_str2] : test_cases) {
                INFO(
                    fmt::format("metric_type: {}, dim: {}, base_quantization_str1: {}, "
                                "base_quantization_str2: {}",
                                metric_type,
                                dim,
                                base_quantization_str1,
                                base_quantization_str2));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str1) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    continue;  // Skip invalid RaBitQ configurations
                }

                // Set block size limit for current test iteration
                vsag::Options::Instance().set_block_size_limit(size);

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param1(
                    metric_type, dim, base_quantization_str1);
                build_param1.graph_type = resource->graph_type;
                build_param1.store_raw_vector = true;
                auto param1 = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param1);

                // Generate alter index param
                HGraphTestIndex::HGraphBuildParam build_param2(
                    metric_type, dim, base_quantization_str2);
                build_param2.graph_type = resource->graph_type;
                build_param2.store_raw_vector = true;
                auto param2 = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param2);

                // Create index and dataset
                auto index1 = TestIndex::TestFactory(
                    test_index->name, param1, true);  // non-empty, used for test tune
                auto index2 = TestIndex::TestFactory(
                    test_index->name, param2, true);  // empty, used for test serialize and general

                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index1, dataset, true);

                if (not is_tested_disable_future_tuning) {
                    auto index3 = TestIndex::TestFactory(test_index->name, param1, true);
                    TestIndex::TestBuildIndex(index3, dataset, true);
                    // set disable_future_tuning
                    auto set_result = index3->Tune(param2, true);
                    REQUIRE(set_result.has_value());
                    REQUIRE(set_result.value());

                    set_result = index3->Tune(param2, false);
                    REQUIRE(set_result.has_value());
                    REQUIRE_FALSE(set_result.value());
                    is_tested_disable_future_tuning = true;
                }

                // set index param
                auto set_result = index1->Tune(param2);
                REQUIRE(set_result.has_value());
                REQUIRE(set_result.value());

                // serialize test
                TestIndex::TestSerializeFile(index1, index2, dataset, search_param, true);

                // basic test
                HGraphTestIndex::TestGeneral(index1, dataset, search_param, 0.7);
                HGraphTestIndex::TestGeneral(index2, dataset, search_param, 0.7);

                // Restore original block size limit
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Tune", "[ft][search][hgraph]", TestHGraphTune)

TEST_CASE("HGraph Tune uses available codes", "[ft][search][hgraph][tune_codes]") {
    using namespace fixtures;

    constexpr int64_t dim = 32;
    constexpr int64_t base_count = 256;
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, "cosine");

    auto make_parameters = [&](const std::string& quantization, bool store_raw = false) {
        HGraphTestIndex::HGraphBuildParam build_param("cosine", dim, quantization);
        build_param.thread_count = 1;
        build_param.store_raw_vector = store_raw;
        return HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    };
    auto make_index = [&](const std::string& quantization, bool store_raw = false) {
        auto index =
            TestIndex::TestFactory("hgraph", make_parameters(quantization, store_raw), true);
        TestIndex::TestBuildIndex(index, dataset, true);
        return index;
    };
    auto require_fp32_accuracy = [&](const TestIndex::IndexPtr& index) {
        constexpr float tolerance = 2e-6F;
        const auto* queries = dataset->query_->GetFloat32Vectors();
        const auto* gt_ids = dataset->ground_truth_->GetIds();
        const auto* gt_distances = dataset->ground_truth_->GetDistances();
        for (int64_t i = 0; i < dataset->query_->GetNumElements(); ++i) {
            for (int64_t j = 0; j < dataset->top_k; ++j) {
                auto pos = i * dataset->top_k + j;
                auto result = index->CalcDistanceById(queries + i * dim, gt_ids[pos]);
                REQUIRE(result.has_value());
                REQUIRE(std::abs(result.value() - gt_distances[pos]) < tolerance);
            }
        }
    };

    SECTION("separate raw codes") {
        auto index = make_index("sq8,bf16", true);
        auto result = index->Tune(make_parameters("fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("precise fp32 codes") {
        auto index = make_index("bf16,fp32");
        auto result = index->Tune(make_parameters("fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("base fp32 codes") {
        auto index = make_index("fp32,bf16");
        auto result = index->Tune(make_parameters("fp32,fp32"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
        require_fp32_accuracy(index);
    }

    SECTION("unloaded precise codes") {
        auto parsed = vsag::JsonType::Parse(make_parameters("fp32,fp32"));
        parsed[vsag::INDEX_PARAM]["ignore_reorder"].SetBool(true);
        auto parameters = parsed.Dump();

        auto index = TestIndex::TestFactory("hgraph", parameters, true);
        TestIndex::TestBuildIndex(index, dataset, true);
        auto binary_set = index->Serialize();
        REQUIRE(binary_set.has_value());

        auto reloaded = TestIndex::TestFactory("hgraph", parameters, true);
        auto deserialize_result = reloaded->Deserialize(binary_set.value());
        REQUIRE(deserialize_result.has_value());

        auto tune_result = reloaded->Tune(make_parameters("fp32,fp32"), true);
        REQUIRE(tune_result.has_value());
        REQUIRE(tune_result.value());
        require_fp32_accuracy(reloaded);
    }

    SECTION("force-removed codes still cover active ids") {
        auto parsed = vsag::JsonType::Parse(make_parameters("fp32"));
        parsed[vsag::INDEX_PARAM]["support_force_remove"].SetBool(true);
        auto parameters = parsed.Dump();

        auto index = TestIndex::TestFactory("hgraph", parameters, true);
        TestIndex::TestBuildIndex(index, dataset, true);

        auto remove_result =
            index->Remove(dataset->base_->GetIds()[0], vsag::RemoveMode::FORCE_REMOVE);
        REQUIRE(remove_result.has_value());
        REQUIRE(remove_result.value() == 1);

        auto tune_result = index->Tune(make_parameters("bf16"), true);
        REQUIRE(tune_result.has_value());
        REQUIRE(tune_result.value());
    }

    SECTION("no usable codes") {
        auto index = make_index("sq8,bf16");
        auto result = index->Tune(make_parameters("bf16,bf16"));
        REQUIRE(result.has_value());
        REQUIRE_FALSE(result.value());
    }

    SECTION("no rebuild") {
        auto index = make_index("sq8,bf16");
        auto result = index->Tune(make_parameters("sq8"), true);
        REQUIRE(result.has_value());
        REQUIRE(result.value());
    }
}

TEST_CASE("(PR) HGraph Tune with ignore_reorder", "[ft][search][hgraph][pr]") {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = 1024 * 1024 * 2;
    vsag::Options::Instance().set_block_size_limit(size);

    int64_t dim = 128;
    auto metric_type = "l2";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));

    std::string param1 = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0,
            "store_raw_vector": true
        }}
    }})",
                                     metric_type,
                                     dim);

    param1 = WithHGraphGraphType(param1, graph_type);
    auto index = TestIndex::TestFactory("hgraph", param1, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, 200, metric_type);
    TestIndex::TestBuildIndex(index, dataset, true);

    std::string param2 = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "ignore_reorder": true,
            "base_quantization_type": "fp32",
            "precise_quantization_type": "fp32",
            "precise_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0
        }}
    }})",
                                     metric_type,
                                     dim);

    auto tune_result = index->Tune(param2, true);
    REQUIRE(tune_result.has_value());
    REQUIRE(tune_result.value());

    auto base_range = index->GetMinAndMaxId();
    REQUIRE(base_range.has_value());

    int64_t query_id = dataset->base_->GetIds()[0];
    auto query_dataset = vsag::Dataset::Make();
    query_dataset->Dim(dim)
        ->NumElements(1)
        ->Ids(&query_id)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    std::string search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    vsag::SearchParam search_param_obj(false, search_param, nullptr, nullptr);
    auto search_result = index->KnnSearch(query_dataset, 5, search_param_obj);
    REQUIRE(search_result.has_value());
    REQUIRE(search_result.value()->GetDim() > 0);

    vsag::Options::Instance().set_block_size_limit(origin_size);
}

static void
TestHGraphODescentBuild(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                // Set block size limit for current test iteration
                vsag::Options::Instance().set_block_size_limit(size);

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = "odescent";
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                // Create index and dataset
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                // Execute build test
                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);

                // Restore original block size limit
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph ODescent Build", "[ft][build][hgraph]", TestHGraphODescentBuild)

static void
TestHGraphMarkRemove(const fixtures::HGraphTestIndexPtr& test_index,
                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_remove = true;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestMarkRemoveIndex(index, dataset, search_param, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE("HGraph Mark Remove", "[ft][remove][hgraph]", TestHGraphMarkRemove)

static void
TestHGraphCompressedBuild(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    ForEachHGraphCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type, int64_t dim, const auto& base_quantization_str, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                build_param.graph_storage = "compressed";
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Compressed Graph Build",
                                "[ft][build][hgraph]",
                                TestHGraphCompressedBuild)

static void
TestHGraphMerge(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto model = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                auto ret = model->Train(dataset->base_);
                REQUIRE(ret.has_value() == true);
                auto merge_index = TestIndex::TestMergeIndexWithSameModel(model, dataset, 5, true);
                HGraphTestIndex::TestGeneral(merge_index, dataset, search_param, recall);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Merge", "[ft][merge][hgraph]", TestHGraphMerge)

static void
TestHGraphAdd(const fixtures::HGraphTestIndexPtr& test_index,
              const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestAddIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Add", "[ft][build][hgraph]", TestHGraphAdd)

static void
TestHGraphNonstandardID(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, 10000, metric_type, false, 0.8, 0, 48);
                TestIndex::TestAddIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

TEST_CASE("HGraph Test NonstandardID", "[ft][build][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true);
    TestHGraphNonstandardID(test_index, resource);
}

static void
RunHGraphDuplicateChecks(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource,
                         const std::string& graph_storage,
                         bool run_full_search_checks,
                         bool run_serialize_check) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto duplicate_pos = GENERATE("prefix", "suffix", "middle");
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                if (base_quantization_str == "sq8_uniform" or
                    base_quantization_str == "sq4_uniform") {
                    // The codes for sq8_uniform and sq4_uniform store the norm values. Even when
                    // vectors are identical, there may be precision errors in the norms, so it's
                    // not possible to determine duplicates based solely on the codes. Since the
                    // uniform version of quantization isn't used for building indexes, this step
                    // can be omitted here.
                    continue;
                }
                INFO(
                    fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}, "
                                "duplicate_pos: {}",
                                metric_type,
                                dim,
                                base_quantization_str,
                                recall,
                                duplicate_pos));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                build_param.support_duplicate = true;
                build_param.graph_storage = graph_storage;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDuplicateDataset(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildDuplicateIndex(index, dataset, duplicate_pos, true);
                if (run_full_search_checks) {
                    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
                    // TODO(inabao): Fix knn search iter test
                    // TestIndex::TestKnnSearchIter(index, dataset, search_param, recall, true);
                    TestIndex::TestConcurrentKnnSearch(index, dataset, search_param, recall, true);
                    TestIndex::TestRangeSearch(index, dataset, search_param, recall, 10, true);
                    TestIndex::TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, true);
                    TestIndex::TestFilterSearch(index, dataset, search_param, recall, true, true);
                    TestIndex::TestCheckIdExist(index, dataset);
                    TestIndex::TestCalcDistanceById(index, dataset);
                    TestIndex::TestGetRawVectorByIds(index, dataset);
                    TestIndex::TestBatchCalcDistanceById(index, dataset);
                    TestIndex::TestSearchAllocator(index, dataset, search_param, recall, true);
                }
                if (run_serialize_check) {
                    auto index2 = TestIndex::TestFactory(test_index->name, param, true);
                    TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                }
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

static void
TestHGraphDuplicate(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    RunHGraphDuplicateChecks(test_index, resource, "flat", true, true);
}

static void
TestHGraphDuplicateSerializeCompressed(const fixtures::HGraphTestIndexPtr& test_index,
                                       const fixtures::HGraphResourcePtr& resource) {
    RunHGraphDuplicateChecks(test_index, resource, "compressed", false, true);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Duplicate",
                                "[ft][build][hgraph][duplicate]",
                                TestHGraphDuplicate)

TEST_CASE("HGraph keeps distinct candidates for precise reranking of duplicate groups",
          "[ft][hgraph][duplicate][duplicate_reorder_regression][pr]") {
    const std::string config = R"({
        "dtype":"float32", "metric_type":"cosine", "dim":4,
        "index_param":{"support_duplicate":true, "base_quantization_type":"sq4_uniform",
                       "use_reorder":true, "precise_quantization_type":"fp32",
                       "graph_type":"nsw", "build_thread_count":2}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", config).value();
    // SQ4 ranks the nine equal rows ahead of the exact match. Filling all four
    // candidate slots with that group leaves FP32 no chance to recover row 9.
    int64_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    std::vector<float> vectors;
    for (int i = 0; i < 9; ++i) {
        vectors.insert(vectors.end(), {9, 4, 1, 6});
    }
    vectors.insert(vectors.end(), {5, 5, 5, 9});
    auto base =
        vsag::Dataset::Make()->Owner(false)->Dim(4)->NumElements(10)->Ids(ids)->Float32Vectors(
            vectors.data());
    REQUIRE(index->Train(base).has_value());
    // Insert row 0 first so it is always the group's representative.
    REQUIRE(index->Add(base->NumElements(1)).value().empty());
    REQUIRE(index->Add(base->NumElements(9)->Ids(ids + 1)->Float32Vectors(vectors.data() + 4))
                .value()
                .empty());
    auto query = vsag::Dataset::Make()->Owner(false)->Dim(4)->NumElements(1)->Float32Vectors(
        vectors.data() + 36);
    const int parallelism = GENERATE(1, 2);
    CAPTURE(parallelism);
    auto params = fmt::format(R"({{"hgraph":{{"ef_search":4,"parallelism":{}}}}})", parallelism);
    auto knn = index->KnnSearch(query, 1, params).value();
    REQUIRE(knn->GetDim() == 1);
    CHECK(knn->GetIds()[0] == 9);
    auto range = index->RangeSearch(query, 0.5F, params, 1).value();
    REQUIRE(range->GetDim() == 1);
    CHECK(range->GetIds()[0] == 9);

    // The group's representative is masked. Three eligible siblings must still
    // fill k, and an explicit smaller expansion limit must still take precedence.
    auto masked = [](int64_t label) { return label < 6 or label == 9; };
    auto siblings = index->KnnSearch(query, 3, params, masked).value();
    REQUIRE(siblings->GetDim() == 3);
    for (int i = 0; i < 3; ++i) {
        CHECK_FALSE(masked(siblings->GetIds()[i]));
    }
    auto limited = fmt::format(
        R"({{"hgraph":{{"ef_search":4,"parallelism":{},"max_duplicates_per_group":1}}}})",
        parallelism);
    CHECK(index->KnnSearch(query, 3, limited, masked).value()->GetDim() == 1);

    // A group member can acquire a distinct precise code after a vector update.
    // A hard cap before reranking would discard it despite ample search budget.
    float changed[] = {0, 0, 1, 0};
    query->Float32Vectors(changed);
    REQUIRE(index->UpdateVector(4, query, true).value());
    auto wider = fmt::format(R"({{"hgraph":{{"ef_search":32,"parallelism":{}}}}})", parallelism);
    auto updated = index->KnnSearch(query, 1, wider).value();
    REQUIRE(updated->GetDim() == 1);
    CHECK(updated->GetIds()[0] == 4);
}

TEST_CASE("(PR) HGraph Duplicate Serialize Compressed",
          "[ft][build][duplicate][serialize][hgraph][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetResource(true);
    TestHGraphDuplicateSerializeCompressed(test_index, resource);
}

TEST_CASE("(PR) HGraph Duplicate Serialize Compressed PiPNN",
          "[ft][build][duplicate][serialize][hgraph][pipnn][pr]") {
    auto test_index = std::make_shared<fixtures::HGraphTestIndex>();
    auto resource = test_index->GetPiPNNResource();
    TestHGraphDuplicateSerializeCompressed(test_index, resource);
}

static void
TestHGraphSearchWithDirtyVector(const fixtures::HGraphTestIndexPtr& test_index,
                                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        auto dataset = HGraphTestIndex::pool.GetNanDataset(metric_type);
        auto dim = dataset->dim_;

        for (auto& [base_quantization_str, recall] : resource->test_cases) {
            INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                             metric_type,
                             dim,
                             base_quantization_str,
                             recall));
            if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                continue;  // Skip invalid RaBitQ configurations
            }
            vsag::Options::Instance().set_block_size_limit(size);
            HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, base_quantization_str);
            build_param.graph_type = resource->graph_type;
            auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            TestIndex::TestBuildIndex(index, dataset, true);
            TestIndex::TestSearchWithDirtyVector(index, dataset, search_param, true);
            vsag::Options::Instance().set_block_size_limit(origin_size);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search with Dirty Vector",
                                "[ft][search][hgraph]",
                                TestHGraphSearchWithDirtyVector)

TEST_CASE("HGraph build tolerates empty non-finite graph probes",
          "[ft][hgraph][build][nonfinite]") {
    const auto params = R"({
        "dtype":"float32", "metric_type":"l2", "dim":64,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":32,"use_reorder":false}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", params).value();
    constexpr int64_t count = 128;
    std::vector<float> vectors(count * 64, std::numeric_limits<float>::quiet_NaN());
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(64)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    std::iota(ids.begin(), ids.end(), count);
    REQUIRE(index->Add(base).has_value());

    std::vector<float> query_vector(64, 0.0F);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(64)->Float32Vectors(query_vector.data())->Owner(false);
    for (uint64_t i = 0; i < 4; ++i) {
        auto result = index->KnnSearch(query, 1, R"({"hgraph":{"ef_search":8}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 0);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph Search with Sparse Vector",
                             "[ft][concurrent][hgraph]") {
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto metric_type = "ip";
    INFO(fmt::format("metric_type: {}", metric_type));
    auto dim = 128;
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, dim, 0.8);
    auto search_param = fmt::format(fixtures::search_param_tmp, 100, false);
    vsag::Options::Instance().set_block_size_limit(size);

    HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, "sparse");
    build_param.data_type = "sparse";
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestFactory(name, param, true);
    TestConcurrentAdd(index, dataset, true);
    TestGeneral(index, dataset, search_param, true);
    auto index2 = TestIndex::TestFactory(name, param, true);
    TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

static void
TestHGraphConcurrentAdd(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                // Set block size limit for current test iteration
                vsag::Options::Instance().set_block_size_limit(size);

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                // Execute build test
                TestIndex::TestConcurrentAdd(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
                // Restore original block size limit
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Concurrent Add",
                     "[ft][build][concurrent][hgraph]",
                     TestHGraphConcurrentAdd)

static void
TestHGraphConcurrentAddSearchRemove(const fixtures::HGraphTestIndexPtr& test_index,
                                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    // Only reduce for PR variant (GetResource(true) gives 2 test cases)
    if (resource->test_cases.size() <= 2) {
        resource->test_cases = fixtures::RandomSelect(resource->test_cases, 1);
    }
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    vsag::Options::Instance().set_block_size_limit(size);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                // Generate index parameters with attribute support enabled
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_remove = true;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                // Execute build test
                TestIndex::TestConcurrentAddSearchRemove(index, dataset, search_param, true);
            }
        }
    }
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Concurrent Add Search Remove",
                                "[ft][build][concurrent][hgraph]",
                                TestHGraphConcurrentAddSearchRemove)

static void
TestHGraphSerialize(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                auto index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeBinarySet(index, index2, dataset, search_param, true);
                index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeReaderSet(
                    index, index2, dataset, search_param, test_index->name, true);
                index2 = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeWriteFunc(index, index2, dataset, search_param, true);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Serialize File",
                                "[ft][serialize][hgraph][serialization]",
                                TestHGraphSerialize)

TEST_CASE("HGraph Serialize Streaming", "[ft][serialize][hgraph][streaming]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    HGraphTestIndex::HGraphBuildParam build_param("l2", 16, "fp32");
    build_param.graph_type = graph_type;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(16, 100, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);

    auto index2 = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    std::stringstream deserialize_stream(bytes);
    auto deserialize_result = index2->DeserializeStreaming(deserialize_stream);
    REQUIRE(deserialize_result.has_value());
    REQUIRE(index2->GetNumElements() == index->GetNumElements());

    std::stringstream load_stream(bytes);
    auto load_result = vsag::Index::Load(load_stream, "{}");
    REQUIRE(load_result.has_value());
    auto index3 = load_result.value();
    REQUIRE(index3->GetNumElements() == index->GetNumElements());

    auto query = get_one_query(dataset->query_, 0);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    auto result = index->KnnSearch(query, 10, search_param);
    auto result2 = index2->KnnSearch(query, 10, search_param);
    auto result3 = index3->KnnSearch(query, 10, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result2.has_value());
    REQUIRE(result3.has_value());
    REQUIRE(result.value()->GetDim() == result2.value()->GetDim());
    REQUIRE(result.value()->GetDim() == result3.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == result2.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result2.value()->GetDistances()[i]);
        REQUIRE(result.value()->GetIds()[i] == result3.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result3.value()->GetDistances()[i]);
    }
}

TEST_CASE("HGraph streaming Load applies IO parameters",
          "[ft][serialize][hgraph][streaming][pipnn]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    HGraphTestIndex::HGraphBuildParam build_param("l2", 128, "rabitq,sq8,block_memory_io,32,3");
    build_param.graph_type = graph_type;
    build_param.graph_storage = "compressed";
    build_param.thread_count = 1;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(128, 200, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto bytes = stream.str();

    auto precise_path = HGraphTestIndex::dir.GenerateRandomFile(false);
    auto load_param =
        fmt::format(R"({{"precise_io_type":"buffer_io","precise_file_path":"{}"}})", precise_path);
    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, load_param);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->GetNumElements() == index->GetNumElements());

    std::stringstream invalid_load_stream(bytes);
    REQUIRE_FALSE(
        vsag::Index::Load(invalid_load_stream, R"({"precise_io_type":"invalid_io"})").has_value());
}

TEST_CASE("HGraph streaming serialization compatibility",
          "[ft][serialize][hgraph][streaming][compatibility]") {
    SECTION("accepts newer minor version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = SetStreamingMinorVersion(fixture.bytes, 7);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphStreamingSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("rejects unsupported major version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = SetStreamingMajorVersion(fixture.bytes, 2);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("skips unknown non-critical block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, false);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphStreamingSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("skips unknown non-critical block with unsupported version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, false, 99);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphStreamingSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("rejects unknown critical block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, true);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects unsupported critical block version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes =
            SetStreamingBlockVersion(fixture.bytes, vsag::StreamSerializationTag::BASE_CODES, 99);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing required block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::BOTTOM_GRAPH);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing conditional high precision block") {
        auto fixture = MakeHGraphStreamingFixture("sq8,fp32");
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::HIGH_PRECISION_CODES);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing deduplicated code slot map") {
        auto fixture = MakeHGraphStreamingFixture("fp32", true);
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects a code slot map in a non-deduplicated stream") {
        auto deduplicated = MakeHGraphStreamingFixture("fp32", true);
        const auto map_block = vsag::test::FindStreamingBlock(
            deduplicated.bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
        const auto map_bytes = deduplicated.bytes.substr(
            static_cast<uint64_t>(map_block.header_offset),
            static_cast<uint64_t>(vsag::test::STREAM_BLOCK_HEADER_SIZE + map_block.payload_size));

        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = fixture.bytes;
        const auto section_end =
            vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::SECTION_END);
        bytes.insert(static_cast<uint64_t>(section_end.header_offset), map_bytes);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }
}

static void
TestHGraphReaderIO(const fixtures::HGraphTestIndexPtr& test_index,
                   const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    (metric_type != "l2" || dim < fixtures::RABITQ_MIN_RACALL_DIM)) {
                    continue;  // Skip invalid RaBitQ configurations
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);

                TestIndex::TestBuildIndex(index, dataset, true);
                if (base_quantization_str.find(',') != std::string::npos) {
                    build_param.quantization_str += ",reader_io";
                }
                auto reader_param =
                    HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index2 = TestIndex::TestFactory(test_index->name, reader_param, true);
                TestIndex::TestSerializeReaderSet(
                    index, index2, dataset, search_param, test_index->name, true);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Reader IO", "[ft][serialize][hgraph]", TestHGraphReaderIO)

static void
TestHGraphClone(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 32;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestClone(index, dataset, search_param);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Clone", "[ft][clone][hgraph]", TestHGraphClone)

static void
TestHGraphExportModel(const fixtures::HGraphTestIndexPtr& test_index,
                      const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto index2 = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestExportModel(index, index2, dataset, search_param);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Export Model",
                                "[ft][export][hgraph]",
                                TestHGraphExportModel)

static void
TestHGraphRandomAllocator(const fixtures::HGraphTestIndexPtr& test_index,
                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto allocator = std::make_shared<fixtures::RandomAllocator>();

    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.thread_count = 1;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = vsag::Factory::CreateIndex(test_index->name, param, allocator.get());
                if (not index.has_value()) {
                    continue;
                }
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestContinueAddIgnoreRequire(index.value(), dataset);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Build & ContinueAdd Test With Random Allocator",
                                "[ft][build][hgraph]",
                                TestHGraphRandomAllocator)

static void
TestHGraphDuplicateBuild(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto graph_storage = GENERATE("flat", "compressed");
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);

                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.support_duplicate = true;
                build_param.graph_storage = graph_storage;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestDuplicateAdd(index, dataset);
                HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Duplicate Build",
                                "[ft][build][duplicate][hgraph]",
                                TestHGraphDuplicateBuild)

static void
TestHGraphEstimateMemoryAndGetMemoryUsage(const fixtures::HGraphTestIndexPtr& test_index,
                                          const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 64;
    uint64_t estimate_count = 1000;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         estimate_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestEstimateMemory(test_index->name, param, dataset);
                TestIndex::TestGetMemoryUsage(test_index->name, param, dataset);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Estimate Memory And Get Memory Usage",
                                "[ft][memory][hgraph]",
                                TestHGraphEstimateMemoryAndGetMemoryUsage)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::HGraphTestIndex,
                             "HGraph ELP Optimizer",
                             "[ft][build][hgraph]") {
    fixtures::logger::LoggerReplacer _;
    vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);

    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto metric_type = fixtures::RandomSelect<std::string>({"l2", "ip", "cosine"})[0];
    INFO(fmt::format("metric_type: {}", metric_type));

    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "use_elp_optimizer": {},
            "base_quantization_type": "sq4_uniform",
            "max_degree": 64,
            "ef_construction": 200,
            "precise_quantization_type": "fp32",
            "ignore_reorder": true
        }}
    }}
    )";

    auto dim = 128;
    vsag::Options::Instance().set_block_size_limit(size);
    auto base = pool.GetDatasetAndCreate(dim, 100, metric_type);
    std::string param_weak = fmt::format(parameter_temp, metric_type, dim, false);
    std::string param_strong = fmt::format(parameter_temp, metric_type, dim, true);
    auto index_weak = TestFactory(name, param_weak, true);
    TestBuildIndex(index_weak, base);
    auto index_strong = TestFactory(name, param_strong, true);
    TestBuildIndex(index_strong, base);
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

static void
TestHGraphIgnoreReorder(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr auto parameter_temp_reorder = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "use_reorder": true,
            "base_quantization_type": "sq8",
            "max_degree": 96,
            "ef_construction": 400,
            "precise_quantization_type": "fp32",
            "graph_type": "{}",
            "ignore_reorder": true
        }}
    }}
    )";
    float recall = 0.95;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            INFO(fmt::format("metric_type: {}, dim: {}, recall: {}", metric_type, dim, recall));
            vsag::Options::Instance().set_block_size_limit(size);
            auto dataset =
                HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
            std::string param =
                fmt::format(parameter_temp_reorder, metric_type, dim, resource->graph_type);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            TestIndex::TestBuildIndex(index, dataset);
            HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
            vsag::Options::Instance().set_block_size_limit(origin_size);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Ignore Reorder",
                                "[ft][search][hgraph]",
                                TestHGraphIgnoreReorder)

static void
TestHGraphSearchDisableReorder(const fixtures::HGraphTestIndexPtr& test_index,
                               const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    constexpr const char* search_param_tmp_disable_reorder = R"({{
            "hgraph": {{
                "ef_search": 200,
                "enable_reorder": {}
            }}
        }})";

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            auto base_quantization_str = "sq4_uniform,fp32";
            float recall_with_reorder = 0.95F;
            float recall_without_reorder = 0.75F;
            INFO(
                fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                            "recall_with_reorder: {}, recall_without_reorder: {}",
                            metric_type,
                            dim,
                            base_quantization_str,
                            recall_with_reorder,
                            recall_without_reorder));
            vsag::Options::Instance().set_block_size_limit(size);
            HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, base_quantization_str);
            build_param.graph_type = resource->graph_type;
            auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
            auto index = TestIndex::TestFactory(test_index->name, param, true);
            auto dataset =
                HGraphTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
            TestIndex::TestBuildIndex(index, dataset, true);
            auto recall_result_with_reorder =
                TestIndex::TestKnnSearch(index,
                                         dataset,
                                         fmt::format(search_param_tmp_disable_reorder, true),
                                         recall_with_reorder,
                                         true);
            auto recall_result_without_reorder =
                TestIndex::TestKnnSearch(index,
                                         dataset,
                                         fmt::format(search_param_tmp_disable_reorder, false),
                                         recall_without_reorder,
                                         true);
            auto iter_recall_result_with_reorder =
                TestIndex::TestKnnSearchIter(index,
                                             dataset,
                                             fmt::format(search_param_tmp_disable_reorder, true),
                                             recall_with_reorder,
                                             true);
            auto iter_recall_result_without_reorder =
                TestIndex::TestKnnSearchIter(index,
                                             dataset,
                                             fmt::format(search_param_tmp_disable_reorder, false),
                                             recall_without_reorder,
                                             true);
            auto search_param_with_reorder = fmt::format(search_param_tmp_disable_reorder, true);
            auto search_param_without_reorder =
                fmt::format(search_param_tmp_disable_reorder, false);
            REQUIRE(recall_result_with_reorder > recall_result_without_reorder);
            REQUIRE(iter_recall_result_with_reorder > iter_recall_result_without_reorder);
            RequireRangeSearchDisableReorderChangesResult(
                index, dataset, search_param_with_reorder, search_param_without_reorder);
            vsag::Options::Instance().set_block_size_limit(origin_size);
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search Disable Reorder",
                                "[ft][search][hgraph]",
                                TestHGraphSearchDisableReorder)

static void
TestHGraphWithExtraInfo(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    uint64_t extra_info_size = 256;
    auto search_ex_filter_param = fmt::format(fixtures::search_param_tmp, 500, true);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.extra_info_size = extra_info_size;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim,
                                                                         resource->base_count,
                                                                         metric_type,
                                                                         false /*with_path*/,
                                                                         0.8 /*valid_ratio*/,
                                                                         extra_info_size);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
                TestIndex::TestKnnSearchIter(index, dataset, search_param, recall, true);
                TestIndex::TestRangeSearch(index, dataset, search_param, recall, 10, true);
                TestIndex::TestGetExtraInfoById(index, dataset, extra_info_size);
                TestIndex::TestKnnSearchExFilter(
                    index, dataset, search_ex_filter_param, recall, true);
                TestIndex::TestUpdateExtraInfo(index, dataset, extra_info_size);
                TestIndex::TestKnnSearchExFilter(
                    index, dataset, search_ex_filter_param, recall, true);
                TestIndex::TestKnnSearchIter(
                    index, dataset, search_ex_filter_param, recall, true, true);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph With Extra Info",
                                "[ft][search][hgraph]",
                                TestHGraphWithExtraInfo)

static void
TestHGraphSearchOverTime(const fixtures::HGraphTestIndexPtr& test_index,
                         const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    constexpr const char* search_param = R"({
            "hgraph": {
                "ef_search": 200,
                "timeout_ms": 5.0
            }
        })";
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestSearchOvertime(index, dataset, search_param);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Search Over Time",
                                "[ft][search][hgraph]",
                                TestHGraphSearchOverTime)

static void
TestHGraphDiskIOType(const fixtures::HGraphTestIndexPtr& test_index,
                     const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    float recall = 0.98;
    const std::vector<std::pair<std::string, std::string>> io_cases = {
        {"sq8_uniform,bf16", "sq8_uniform,bf16,buffer_io"},
        {"rabitq,fp16", "rabitq,fp16,async_io"},
        {"rabitq,fp16", "rabitq,fp16,mmap_io"},
    };
    const std::vector<std::string> graph_io_types = {"block_memory_io", "mmap_io", "async_io"};
    auto select_idx = 0;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [memory_io_str, disk_io_str] : io_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, memory_io_str: {}, disk_io_str: {}",
                                 metric_type,
                                 dim,
                                 memory_io_str,
                                 disk_io_str));
                if (HGraphTestIndex::IsRaBitQ(memory_io_str) &&
                    (dim < fixtures::RABITQ_MIN_RACALL_DIM)) {
                    continue;  // Skip invalid RaBitQ configurations
                }
                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(metric_type, dim, memory_io_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                build_param.quantization_str = disk_io_str;

                auto graph_io_type = graph_io_types[select_idx];
                build_param.graph_io_type = graph_io_type;
                param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto disk_index = TestIndex::TestFactory(test_index->name, param, true);
                TestIndex::TestSerializeFile(index, disk_index, dataset, search_param, true);
                HGraphTestIndex::TestGeneral(disk_index, dataset, search_param, recall);
                ++select_idx;
                select_idx %= graph_io_types.size();
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Disk IO Type Index",
                                "[ft][serialize][hgraph]",
                                TestHGraphDiskIOType)

TEST_CASE("HGraph Concurrent Read Write", "[ft][concurrent][hgraph]") {
    uint32_t op_num = 10000;
    uint32_t dim = 128;
    uint32_t top_k = 5;
    float read_ratio = 0.8;
    float thread_num = 5;

    std::vector<std::vector<float>> dataset;
    dataset.reserve(op_num);
    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-10.0, 10.0);
    for (uint32_t i = 0; i < op_num; ++i) {
        std::vector<float> vector_data;
        vector_data.reserve(dim);
        for (uint32_t j = 0; j < dim; ++j) {
            vector_data.emplace_back(dist(rng));
        }
        dataset.emplace_back(std::move(vector_data));
    }

    std::string search_params = R"({
        "hgraph": {
          "ef_search": 100
        }
    })";

    std::string hgraph_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 128,
        "index_param": {
            "base_quantization_type": "fp32",
            "base_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 100,
            "alpha":1.2,
            "use_reorder": false
        }
    })";
    auto build_res = vsag::Factory::CreateIndex("hgraph", hgraph_params);
    auto vsag_index = std::move(build_res.value());

    std::atomic<uint32_t> actual_read_num{0};
    std::atomic<uint32_t> actual_write_num{0};
    uint32_t expect_read_num = op_num * read_ratio;
    uint32_t expect_write_num = op_num - expect_read_num;

    auto test_func = [&]() {
        // Decide whether each operation is a write or a read.
        std::random_device rd;
        std::mt19937 gen(rd());
        std::uniform_real_distribution<float> dist(0.0, 1.0);

        uint32_t local_read_num{0};
        uint32_t local_write_num{0};

        auto write_func = [&]() {
            uint32_t old_value = actual_write_num.fetch_add(1);
            if (old_value >= expect_write_num) {
                return;
            }

            int64_t vec_id = static_cast<int64_t>(old_value);
            auto base = vsag::Dataset::Make();
            base->NumElements(1)
                ->Dim(dim)
                ->Ids(&vec_id)
                ->Float32Vectors(dataset[old_value].data())
                ->Owner(false);

            // Do hnsw add.
            auto res = vsag_index->Add(base);
            if (!res.has_value()) {
                std::cout << "put error: " << res.error().message << std::endl;
            }

            ++local_write_num;
        };

        auto read_func = [&]() {
            uint32_t old_value = actual_read_num.fetch_add(1);
            if (old_value >= expect_read_num) {
                return;
            }

            auto query = vsag::Dataset::Make();
            query->NumElements(1)
                ->Dim(dim)
                ->Float32Vectors(dataset[old_value].data())
                ->Owner(false);

            // Do knn search.
            auto res = vsag_index->KnnSearch(query, top_k, search_params);
            if (!res.has_value()) {
                std::cout << "query error: " << res.error().message << std::endl;
            }

            ++local_read_num;
        };

        while (true) {
            if (actual_read_num >= expect_read_num && actual_write_num >= expect_write_num) {
                break;
            }

            if (actual_read_num >= expect_read_num) {
                write_func();
            } else if (actual_write_num >= expect_write_num) {
                read_func();
            } else if (dist(gen) > read_ratio) {
                write_func();
            } else {
                read_func();
            }
        }
    };

    auto threads = std::make_unique<std::vector<std::thread>>();
    threads->reserve(thread_num);
    for (uint32_t i = 0; i < thread_num; ++i) {
        threads->emplace_back(test_func);
    }

    // Wait write completed.
    for (auto& thread : *threads) {
        thread.join();
    }
}

// Tests for hops_limit search parameter
static void
TestHGraphHopsLimit(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    auto size = GENERATE(1024 * 1024 * 2);

    // Test with valid hops_limit (> ef_search)
    constexpr static const char* search_param_with_hops_limit = R"({
        "hgraph": {
            "ef_search": 30,
            "hops_limit": 100
        }
    })";

    // Test with invalid hops_limit (<= ef_search) - should warn and ignore
    constexpr static const char* search_param_invalid_hops_limit = R"({
        "hgraph": {
            "ef_search": 100,
            "hops_limit": 50
        }
    })";

    // Test without hops_limit (default behavior)
    constexpr static const char* search_param_without_hops_limit = R"({
        "hgraph": {
            "ef_search": 30
        }
    })";

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                vsag::Options::Instance().set_block_size_limit(size);
                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                    dim, resource->base_count, metric_type);

                TestIndex::TestBuildIndex(index, dataset, true);

                // Test with valid hops_limit - should work normally
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_with_hops_limit, recall * 0.9, true);

                // Test without hops_limit - should work normally
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_without_hops_limit, recall, true);

                // Test with invalid hops_limit - should warn but still work
                TestIndex::TestKnnSearch(
                    index, dataset, search_param_invalid_hops_limit, recall, true);

                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Hops Limit", "[ft][search][hgraph]", TestHGraphHopsLimit)

static void
TestHGraphReverseEdges(const fixtures::HGraphTestIndexPtr& test_index,
                       const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(search_param_tmp, 100, false);

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str));

                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                HGraphTestIndex::HGraphBuildParam build_param(
                    metric_type, dim, base_quantization_str);
                build_param.thread_count = 1;
                build_param.graph_type = resource->graph_type;
                auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);

                SECTION("Build with use_reverse_edges enabled") {
                    auto param_with_reverse = param;
                    uint64_t pos =
                        static_cast<uint64_t>(param_with_reverse.find("\"index_param\": {{"));
                    if (pos != static_cast<uint64_t>(std::string::npos)) {
                        param_with_reverse.insert(static_cast<size_t>(pos) + 17,
                                                  "\"use_reverse_edges\": true, ");
                    }

                    auto index = TestIndex::TestFactory(test_index->name, param_with_reverse, true);
                    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);

                    TestIndex::TestBuildIndex(index, dataset, true);
                    TestIndex::TestKnnSearch(index, dataset, search_param, recall, true);
                }

                SECTION("Serialize and Deserialize with reverse edges") {
                    auto param_with_reverse = param;
                    uint64_t pos =
                        static_cast<uint64_t>(param_with_reverse.find("\"index_param\": {{"));
                    if (pos != static_cast<uint64_t>(std::string::npos)) {
                        param_with_reverse.insert(static_cast<size_t>(pos) + 17,
                                                  "\"use_reverse_edges\": true, ");
                    }

                    auto index = TestIndex::TestFactory(test_index->name, param_with_reverse, true);
                    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);

                    TestIndex::TestBuildIndex(index, dataset, true);

                    fixtures::TempDir dir("hgraph_reverse_edge");
                    std::string path = dir.GenerateRandomFile();

                    std::ofstream out_file(path, std::ios::binary);
                    index->Serialize(out_file);
                    out_file.close();

                    std::ifstream in_file(path, std::ios::binary);
                    auto deserialized_index =
                        TestIndex::TestFactory(test_index->name, param_with_reverse, true);
                    deserialized_index->Deserialize(in_file);
                    in_file.close();

                    TestIndex::TestKnnSearch(
                        deserialized_index, dataset, search_param, recall, true);
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Reverse Edges",
                                "[ft][build][hgraph]",
                                TestHGraphReverseEdges)

namespace {

class ModuloFilter : public vsag::Filter {
public:
    ModuloFilter(int64_t modulus, int64_t residue, float valid_ratio)
        : modulus_(modulus), residue_(residue), valid_ratio_(valid_ratio) {
    }

    bool
    CheckValid(int64_t id) const override {
        return (id % modulus_) == residue_;
    }

    float
    ValidRatio() const override {
        return valid_ratio_;
    }

private:
    int64_t modulus_;
    int64_t residue_;
    float valid_ratio_;
};

}  // namespace

TEST_CASE("(PR) HGraph brute_force_threshold", "[ft][hgraph][pipnn][pr][brute_force_threshold]") {
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 1000;
    constexpr int64_t modulus = 50;
    constexpr int64_t residue = 7;
    constexpr int64_t topk = 5;

    std::string hgraph_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 16,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 100,
            "use_reorder": false
        }
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto factory_res =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(hgraph_params, graph_type));
    REQUIRE(factory_res.has_value());
    auto index = std::move(factory_res.value());

    std::mt19937 rng(20260528);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> base_vectors(base_count * dim);
    std::vector<int64_t> ids(base_count);
    for (int64_t i = 0; i < base_count; ++i) {
        ids[i] = i;
        for (int64_t j = 0; j < dim; ++j) {
            base_vectors[i * dim + j] = dist(rng);
        }
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(base_vectors.data())
        ->Owner(false);
    auto build_res = index->Build(base);
    REQUIRE(build_res.has_value());

    std::vector<float> query_vec(dim);
    for (int64_t j = 0; j < dim; ++j) {
        query_vec[j] = dist(rng);
    }
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vec.data())->Owner(false);

    auto filter =
        std::make_shared<ModuloFilter>(modulus, residue, 1.0F / static_cast<float>(modulus));

    auto search_param_graph = R"({"hgraph": {"ef_search": 200}})";
    auto search_param_brute = R"({"hgraph": {"ef_search": 200, "brute_force_threshold": 0.5}})";

    auto res_graph = index->KnnSearch(query, topk, search_param_graph, filter);
    auto res_brute = index->KnnSearch(query, topk, search_param_brute, filter);

    REQUIRE(res_graph.has_value());
    REQUIRE(res_brute.has_value());
    REQUIRE(res_brute.value()->GetDim() == topk);

    // Independent reference: scan all base ids that pass the filter, compute L2.
    std::vector<std::pair<float, int64_t>> reference;
    for (int64_t i = 0; i < base_count; ++i) {
        if ((i % modulus) != residue) {
            continue;
        }
        float d = 0.0F;
        for (int64_t j = 0; j < dim; ++j) {
            float diff = base_vectors[i * dim + j] - query_vec[j];
            d += diff * diff;
        }
        reference.emplace_back(d, ids[i]);
    }
    std::sort(reference.begin(), reference.end());
    REQUIRE(static_cast<int64_t>(reference.size()) >= topk);

    const auto* brute_ids = res_brute.value()->GetIds();
    const auto* brute_dists = res_brute.value()->GetDistances();
    for (int64_t k = 0; k < topk; ++k) {
        REQUIRE(brute_ids[k] == reference[k].second);
        REQUIRE(std::abs(brute_dists[k] - reference[k].first) < 1e-5F);
    }
}

TEST_CASE("(PR) HGraph brute_force_threshold default is no-op",
          "[ft][hgraph][pipnn][pr][brute_force_threshold]") {
    constexpr int64_t dim = 8;
    constexpr int64_t base_count = 200;
    constexpr int64_t topk = 3;

    std::string hgraph_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 8,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 64,
            "use_reorder": false
        }
    })";
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    auto index =
        vsag::Factory::CreateIndex("hgraph", WithHGraphGraphType(hgraph_params, graph_type))
            .value();

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> base_vectors(base_count * dim);
    std::vector<int64_t> ids(base_count);
    for (int64_t i = 0; i < base_count; ++i) {
        ids[i] = i;
        for (int64_t j = 0; j < dim; ++j) {
            base_vectors[i * dim + j] = dist(rng);
        }
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(base_count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(base_vectors.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());

    std::vector<float> query_vec(dim);
    for (int64_t j = 0; j < dim; ++j) {
        query_vec[j] = dist(rng);
    }
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vec.data())->Owner(false);

    auto baseline = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": 64}})");
    auto with_zero = index->KnnSearch(
        query, topk, R"({"hgraph": {"ef_search": 64, "brute_force_threshold": 0.0}})");
    REQUIRE(baseline.has_value());
    REQUIRE(with_zero.has_value());
    REQUIRE(baseline.value()->GetDim() == with_zero.value()->GetDim());
    for (int64_t k = 0; k < baseline.value()->GetDim(); ++k) {
        REQUIRE(baseline.value()->GetIds()[k] == with_zero.value()->GetIds()[k]);
        REQUIRE(std::abs(baseline.value()->GetDistances()[k] -
                         with_zero.value()->GetDistances()[k]) < 1e-6F);
    }

    auto large_ef = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": 1001}})");
    REQUIRE(large_ef.has_value());
    REQUIRE(large_ef.value()->GetDim() == topk);

    auto zero_ef = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": 0}})");
    auto negative_ef = index->KnnSearch(query, topk, R"({"hgraph": {"ef_search": -1}})");
    REQUIRE_FALSE(zero_ef.has_value());
    REQUIRE_FALSE(negative_ef.has_value());
}

TEST_CASE("HGraph ExportCache + ImportCache + Build acceleration smoke test",
          "[ft][hgraph][cache][pr]") {
    // End-to-end smoke test for the cache-accelerated Build path:
    //   (1) Build a baseline HGraph with N points carrying source_id.
    //   (2) ExportCache to an in-memory stream.
    //   (3) Create a fresh HGraph, ImportCache, then Build the same dataset.
    //       Build() should automatically take the warm-start + two-phase
    //       refine path because cache_ has been populated.
    //   (4) Verify the warmed index returns reasonable knn results on a few
    //       random queries (we don't compare absolute recall against the
    //       baseline, only that the index is non-empty, searchable, and
    //       returns the inserted ids).
    constexpr int64_t TEST_DIM = 32;
    constexpr int64_t TEST_COUNT = 200;
    constexpr int64_t TOPK = 10;

    const auto* param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 50
        }
    }
    )";

    // Prepare deterministic data and source_ids.
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(TEST_DIM * TEST_COUNT);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        ids[i] = i + 1;
    }
    std::vector<std::string> source_ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        source_ids[i] = fmt::format("sid_{}", i);
    }

    auto make_dataset = [&]() {
        auto base = vsag::Dataset::Make();
        base->NumElements(TEST_COUNT)
            ->Dim(TEST_DIM)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(source_ids.data())
            ->Owner(false);
        return base;
    };

    // ---- (1) baseline build ----
    auto baseline = vsag::Factory::CreateIndex("hgraph", param).value();
    auto baseline_build = baseline->Build(make_dataset());
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == TEST_COUNT);

    // ---- (2) export cache ----
    std::stringstream cache_buf;
    auto export_result = baseline->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (3) fresh index, import cache, build again ----
    auto warmed = vsag::Factory::CreateIndex("hgraph", param).value();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    auto* logger_ptr = vsag::Options::Instance().logger();
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kINFO);
    }
    auto warmed_build = warmed->Build(make_dataset());
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kWARN);
    }
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == TEST_COUNT);

    // ---- (4) sanity-check knn search on the warmed index ----
    std::vector<float> query_vec(TEST_DIM);
    std::copy(vectors.begin(), vectors.begin() + TEST_DIM, query_vec.begin());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(TEST_DIM)->Float32Vectors(query_vec.data())->Owner(false);

    const auto* search_param = R"({"hgraph": {"ef_search": 50}})";
    auto search_result = warmed->KnnSearch(query, TOPK, search_param);
    REQUIRE(search_result.has_value());
    auto knn = search_result.value();
    REQUIRE(knn->GetNumElements() == 1);
    REQUIRE(knn->GetDim() > 0);
    REQUIRE(knn->GetDim() <= TOPK);
    // The first inserted vector (id=1) is identical to the query: it must be
    // returned and its distance must be (approximately) zero.
    bool found_self = false;
    for (int64_t i = 0; i < knn->GetDim(); ++i) {
        if (knn->GetIds()[i] == ids[0]) {
            found_self = true;
            REQUIRE(knn->GetDistances()[i] < 1e-4F);
            break;
        }
    }
    REQUIRE(found_self);
}

TEST_CASE("HGraph ExportCache + ImportCache + Build miss-only path", "[ft][hgraph][cache][pr]") {
    // Force every node to take the *missed* branch of build_with_cache:
    //   (1) Build baseline with source_id="sid_A" and ExportCache.
    //   (2) Fresh index, ImportCache (so cache_->neighbors_ has key "sid_A"),
    //       then Build with a DIFFERENT source_id "sid_B". Every inserted
    //       node will fail the warm_start lookup and go through the
    //       missed-refine loop. Verifies the missed path does not crash and
    //       still produces a searchable index.
    constexpr int64_t TEST_DIM = 32;
    constexpr int64_t TEST_COUNT = 200;
    constexpr int64_t TOPK = 10;

    const auto* param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 50
        }
    }
    )";

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(TEST_DIM * TEST_COUNT);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        ids[i] = i + 1;
    }
    const std::string source_id_a = "sid_A";
    const std::string source_id_b = "sid_B";
    // Each vector must carry a unique source_id (semantics of source_id are
    // per-vector identifiers, not group tags). Use disjoint prefixes so the
    // second Build cannot match any source_id in the imported cache.
    std::vector<std::string> source_ids_a(TEST_COUNT);
    std::vector<std::string> source_ids_b(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        source_ids_a[i] = fmt::format("A_{}", i);
        source_ids_b[i] = fmt::format("B_{}", i);
    }

    auto make_dataset = [&](const std::vector<std::string>& sids) {
        auto base = vsag::Dataset::Make();
        base->NumElements(TEST_COUNT)
            ->Dim(TEST_DIM)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(sids.data())
            ->Owner(false);
        return base;
    };

    // ---- (1) baseline build with source_id "sid_A" ----
    auto baseline = vsag::Factory::CreateIndex("hgraph", param).value();
    auto baseline_build = baseline->Build(make_dataset(source_ids_a));
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline->GetNumElements() == TEST_COUNT);

    // ---- (2) export cache (contains only "sid_A") ----
    std::stringstream cache_buf;
    auto export_result = baseline->ExportCache(cache_buf);
    REQUIRE(export_result.has_value());
    REQUIRE(cache_buf.tellp() > 0);

    // ---- (3) fresh index, import cache, build with DIFFERENT source_id ----
    auto warmed = vsag::Factory::CreateIndex("hgraph", param).value();
    auto import_result = warmed->ImportCache(cache_buf);
    REQUIRE(import_result.has_value());
    auto* logger_ptr = vsag::Options::Instance().logger();
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kINFO);
    }
    // sid_B is not present in cache_->neighbors_ => 100% missed nodes.
    auto warmed_build = warmed->Build(make_dataset(source_ids_b));
    if (logger_ptr != nullptr) {
        logger_ptr->SetLevel(vsag::Logger::Level::kWARN);
    }
    REQUIRE(warmed_build.has_value());
    REQUIRE(warmed->GetNumElements() == TEST_COUNT);

    // ---- (4) sanity-check knn search on the warmed index ----
    std::vector<float> query_vec(TEST_DIM);
    std::copy(vectors.begin(), vectors.begin() + TEST_DIM, query_vec.begin());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(TEST_DIM)->Float32Vectors(query_vec.data())->Owner(false);

    const auto* search_param = R"({"hgraph": {"ef_search": 50}})";
    auto search_result = warmed->KnnSearch(query, TOPK, search_param);
    REQUIRE(search_result.has_value());
    auto knn = search_result.value();
    REQUIRE(knn->GetNumElements() == 1);
    REQUIRE(knn->GetDim() > 0);
    REQUIRE(knn->GetDim() <= TOPK);
    // The first inserted vector (id=1) is identical to the query: it must be
    // returned and its distance must be (approximately) zero. This exercises
    // the all-missed code path end-to-end.
    bool found_self = false;
    for (int64_t i = 0; i < knn->GetDim(); ++i) {
        if (knn->GetIds()[i] == ids[0]) {
            found_self = true;
            REQUIRE(knn->GetDistances()[i] < 1e-4F);
            break;
        }
    }
    REQUIRE(found_self);
}

TEST_CASE("HGraph GetStats reports build cache hit-rate", "[ft][hgraph][cache][pr]") {
    // Verify that the build-time warm-start hit-rate computed during
    // build_with_cache() is surfaced through GetStats():
    //   (1) A normal Build() (no imported cache) reports a skipped_reason.
    //   (2) A Build() after ImportCache() reports a numeric hit-rate plus the
    //       hit / missed node counts, and the counts sum to the index size.
    constexpr int64_t TEST_DIM = 32;
    constexpr int64_t TEST_COUNT = 200;

    const auto* param = R"(
    {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 32,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 16,
            "ef_construction": 50
        }
    }
    )";

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    std::vector<float> vectors(TEST_DIM * TEST_COUNT);
    for (auto& v : vectors) {
        v = dist(rng);
    }
    std::vector<int64_t> ids(TEST_COUNT);
    std::vector<std::string> source_ids(TEST_COUNT);
    for (int64_t i = 0; i < TEST_COUNT; ++i) {
        ids[i] = i + 1;
        source_ids[i] = fmt::format("sid_{}", i);
    }

    auto make_dataset = [&]() {
        auto base = vsag::Dataset::Make();
        base->NumElements(TEST_COUNT)
            ->Dim(TEST_DIM)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->SourceID(source_ids.data())
            ->Owner(false);
        return base;
    };

    // ---- (1) normal build: hit-rate is skipped ----
    auto baseline = vsag::Factory::CreateIndex("hgraph", param).value();
    REQUIRE(baseline->Build(make_dataset()).has_value());
    auto baseline_stats = baseline->GetStats();
    INFO(baseline_stats);
    auto baseline_parsed = vsag::JsonType::Parse(baseline_stats);
    REQUIRE(baseline_parsed.Contains("build_cache_hit_rate"));
    // Without an imported cache the rate is not a number but a skipped_reason
    // object nested under the build_cache_hit_rate key.
    REQUIRE(baseline_parsed["build_cache_hit_rate"].Contains("skipped_reason"));
    REQUIRE(baseline_parsed["build_cache_hit_rate"]["skipped_reason"].GetString() ==
            std::string("index was not built from an imported cache"));
    REQUIRE_FALSE(baseline_parsed.Contains("build_cache_hit_nodes"));
    REQUIRE_FALSE(baseline_parsed.Contains("build_cache_missed_nodes"));

    // ---- (2) cache-accelerated build: hit-rate is reported ----
    std::stringstream cache_buf;
    REQUIRE(baseline->ExportCache(cache_buf).has_value());

    auto warmed = vsag::Factory::CreateIndex("hgraph", param).value();
    REQUIRE(warmed->ImportCache(cache_buf).has_value());
    REQUIRE(warmed->Build(make_dataset()).has_value());
    REQUIRE(warmed->GetNumElements() == TEST_COUNT);

    auto warmed_stats = warmed->GetStats();
    INFO(warmed_stats);
    auto parsed = vsag::JsonType::Parse(warmed_stats);
    REQUIRE(parsed.Contains("build_cache_hit_rate"));
    REQUIRE(parsed.Contains("build_cache_hit_nodes"));
    REQUIRE(parsed.Contains("build_cache_missed_nodes"));
    const float hit_rate = parsed["build_cache_hit_rate"].GetFloat();
    REQUIRE(hit_rate >= 0.0F);
    REQUIRE(hit_rate <= 1.0F);
    const auto hit_nodes = parsed["build_cache_hit_nodes"].GetInt();
    const auto missed_nodes = parsed["build_cache_missed_nodes"].GetInt();
    REQUIRE(hit_nodes + missed_nodes == TEST_COUNT);
}
TEST_CASE("HGraph Concurrent Tune and CalDistanceById", "[ft][concurrent][hgraph]") {
    constexpr uint32_t dim = 64;
    constexpr uint32_t num_vectors = 1000;

    std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    std::string tune_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0
        }
    })";

    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> vectors(num_vectors * dim);
    std::vector<int64_t> ids(num_vectors);
    for (uint32_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<int64_t>(i);
        for (uint32_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = dist(rng);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    build_params = WithHGraphGraphType(build_params, graph_type);
    auto index = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(base).has_value());

    std::vector<float> query(vectors.begin(), vectors.begin() + dim);
    std::vector<int64_t> batch_ids = {0, 1, 2};

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cal_count{0};

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                index.value()->CalDistanceById(query.data(), batch_ids.data(), 3);
                cal_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto tune_result = index.value()->Tune(tune_params, true);
    CHECK(tune_result.has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : readers) {
        t.join();
    }

    REQUIRE(cal_count.load() > 0);
}

TEST_CASE("HGraph Concurrent Tune and CalcDistanceById (single id)",
          "[ft][concurrent][hgraph][pipnn]") {
    constexpr uint32_t dim = 64;
    constexpr uint32_t num_vectors = 1000;

    std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    std::string tune_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0
        }
    })";

    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> vectors(num_vectors * dim);
    std::vector<int64_t> ids(num_vectors);
    for (uint32_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<int64_t>(i);
        for (uint32_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = dist(rng);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    build_params = WithHGraphGraphType(build_params, graph_type);
    auto index = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(base).has_value());

    std::vector<float> query(vectors.begin(), vectors.begin() + dim);

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cal_count{0};

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                index.value()->CalcDistanceById(query.data(), 0);
                cal_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto tune_result = index.value()->Tune(tune_params, true);
    CHECK(tune_result.has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : readers) {
        t.join();
    }

    REQUIRE(cal_count.load() > 0);
}

TEST_CASE("HGraph Concurrent Tune(disable_future_tuning=false) and CalDistanceById",
          "[ft][concurrent][hgraph]") {
    constexpr uint32_t dim = 64;
    constexpr uint32_t num_vectors = 1000;

    std::string build_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "fp32",
            "max_degree": 32,
            "ef_construction": 200,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    std::string tune_params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "sq8",
            "max_degree": 32,
            "ef_construction": 100,
            "build_thread_count": 0,
            "store_raw_vector": true
        }
    })";

    auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> vectors(num_vectors * dim);
    std::vector<int64_t> ids(num_vectors);
    for (uint32_t i = 0; i < num_vectors; ++i) {
        ids[i] = static_cast<int64_t>(i);
        for (uint32_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = dist(rng);
        }
    }

    auto base = vsag::Dataset::Make();
    base->NumElements(num_vectors)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);

    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    build_params = WithHGraphGraphType(build_params, graph_type);
    auto index = vsag::Factory::CreateIndex("hgraph", build_params);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(base).has_value());

    std::vector<float> query(vectors.begin(), vectors.begin() + dim);
    std::vector<int64_t> batch_ids = {0, 1, 2};

    std::atomic<bool> stop{false};
    std::atomic<uint64_t> cal_count{0};

    std::vector<std::thread> readers;
    for (int i = 0; i < 4; ++i) {
        readers.emplace_back([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                index.value()->CalDistanceById(query.data(), batch_ids.data(), 3);
                cal_count.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }

    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    auto tune_result = index.value()->Tune(tune_params, false);
    CHECK(tune_result.has_value());
    std::this_thread::sleep_for(std::chrono::milliseconds(100));

    stop.store(true, std::memory_order_relaxed);
    for (auto& t : readers) {
        t.join();
    }

    REQUIRE(cal_count.load() > 0);
}

TEST_CASE("HGraph Bitset scans read complete vectors during forced updates",
          "[ft][concurrent][hgraph][mci][bitset_update_regression][pr]") {
    const std::string config = R"({
        "dtype":"float32","metric_type":"l2","dim":16384,
        "index_param":{"base_quantization_type":"fp32","use_mci":true,
                       "graph_type":"nsw","build_thread_count":1}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", config).value();
    constexpr int64_t dim = 16384;
    int64_t ids[] = {0, 1};
    std::vector<float> initial(2 * dim, 1.0F);
    std::fill(initial.begin() + dim, initial.end(), 3.0F);
    std::vector<float> replacement(dim, 2.0F);
    std::vector<float> zeros(dim, 0.0F);
    auto data = [&](const float* row, int64_t count) {
        return vsag::Dataset::Make()
            ->Dim(dim)
            ->NumElements(count)
            ->Ids(ids)
            ->Float32Vectors(row)
            ->Owner(false);
    };
    REQUIRE(index->Build(data(initial.data(), 2)).value().empty());
    auto one = data(initial.data(), 1);
    auto two = data(replacement.data(), 1);
    auto query = data(zeros.data(), 1);

    // One eligible row for k=2 always forces a retry after MCI.
    auto mask = vsag::Bitset::Make();
    mask->Set(1);
    const bool direct = GENERATE(false, true);
    const std::string params =
        direct ? R"({"hgraph":{"ef_search":16,"brute_force_threshold":1.0}})"
               : R"({"hgraph":{"ef_search":16,"hgraph_valid_ratio_threshold":1.0}})";
    auto search = [&] { return index->KnnSearch(query, 2, params, mask).value(); };
    const auto stats = search()->GetStatistics({"mci_hybrid_route", "bitset_knn_fallback"});
    REQUIRE(stats[0] == (direct ? R"("brute_force")" : R"("mci")"));
    REQUIRE(stats[1] == (direct ? "false" : "true"));

    std::promise<void> start;
    auto ready = start.get_future();
    auto writer = std::async(std::launch::async, [&] {
        ready.wait();
        for (int i = 0; i < 2048; ++i) {
            auto updated = index->UpdateVector(0, i % 2 == 0 ? two : one, true);
            if (not updated.has_value() or not updated.value()) {
                return false;
            }
        }
        return true;
    });
    start.set_value();
    for (int i = 0; i < 256; ++i) {
        auto result = search();
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == 0);
        // Against zero, a complete row of ones or twos has an exact squared L2 distance.
        const auto distance = result->GetDistances()[0];
        REQUIRE((distance == dim or distance == 4 * dim));
    }
    REQUIRE(writer.get());
}

TEST_CASE("HGraph Bitset recovery never returns a label masked by a concurrent rename",
          "[ft][concurrent][hgraph][mci][bitset_update_id_regression][pr]") {
    class RenameBitset : public vsag::Bitset {
    public:
        void
        Set(int64_t pos, bool value) override {
            bits_->Set(pos, value);
        }
        bool
        Test(int64_t pos) const override {
            const bool masked = bits_->Test(pos);
            if (pos == 2 and on_match) {
                std::exchange(on_match, nullptr)();
            }
            return masked;
        }
        uint64_t
        Count() override {
            return bits_->Count();
        }
        std::string
        Dump() override {
            return bits_->Dump();
        }
        mutable std::function<void()> on_match;

    private:
        vsag::BitsetPtr bits_{vsag::Bitset::Make()};
    };
    const std::string config = R"({
        "dtype":"float32","metric_type":"l2","dim":4,
        "index_param":{"base_quantization_type":"fp32","use_mci":true,
                       "graph_type":"nsw","build_thread_count":1}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", config).value();
    int64_t ids[] = {0, 1, 2};
    float vectors[] = {0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0};
    auto rows =
        vsag::Dataset::Make()->Owner(false)->Dim(4)->NumElements(3)->Ids(ids)->Float32Vectors(
            vectors);
    REQUIRE(index->Build(rows).value().empty());
    auto query =
        vsag::Dataset::Make()->Owner(false)->Dim(4)->NumElements(1)->Float32Vectors(vectors);
    auto mask = std::make_shared<RenameBitset>();
    mask->Set(1, true);
    mask->Set(9, true);
    // Only seed 0 is visited by MCI. The retry first checks label 2 before scoring it.
    const std::string params = R"({"hgraph":{"ef_search":16,"mci_seed_ratio":0.1,
                         "mci_hops_limit":1,"hgraph_valid_ratio_threshold":1.0}})";
    std::future<bool> renamed;
    mask->on_match = [&] {
        renamed = std::async(std::launch::async, [&] { return index->UpdateId(2, 9).value(); });
        // A reader may keep the old label pinned until it has packed the result.
        renamed.wait_for(std::chrono::milliseconds(50));
    };
    auto result = index->KnnSearch(query, 3, params, mask).value();
    REQUIRE(renamed.valid());
    REQUIRE(renamed.get());
    REQUIRE(result->GetStatistics({"bitset_knn_fallback"})[0] == "true");
    // Either a snapshot of the original labels or a revalidated subset is valid.
    REQUIRE((result->GetDim() == 1 or result->GetDim() == 2));
    CHECK(result->GetIds()[0] == 0);
    if (result->GetDim() == 2) {
        CHECK(result->GetIds()[1] == 2);
    }
    auto after = index->KnnSearch(query, 3, params, mask).value();
    REQUIRE(after->GetDim() == 1);
    CHECK(after->GetIds()[0] == 0);
}

TEST_CASE("HGraph SQ8 reads complete raw vectors during forced updates",
          "[ft][concurrent][hgraph][update][raw_read_update_regression][pr]") {
    const std::string config = R"({
        "dtype":"float32","metric_type":"l2","dim":16384,
        "index_param":{"base_quantization_type":"sq8","store_raw_vector":true,
                       "use_reorder":false,"graph_type":"nsw","build_thread_count":1}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", config).value();
    constexpr int64_t dim = 16384;
    int64_t ids[] = {0, 1};
    std::vector<float> initial(2 * dim, 1.0F);
    std::fill(initial.begin() + dim, initial.end(), 1.5F);
    std::vector<float> replacement(dim, 2.0F);
    std::vector<float> mixed(dim, 1.0F);
    std::fill(mixed.begin() + dim / 2, mixed.end(), 2.0F);
    std::vector<float> zeros(dim, 0.0F);
    auto data = [&](const float* row, int64_t count) {
        return vsag::Dataset::Make()
            ->Dim(dim)
            ->NumElements(count)
            ->Ids(ids)
            ->Float32Vectors(row)
            ->Owner(false);
    };
    REQUIRE(index->Build(data(initial.data(), 2)).value().empty());
    auto one = data(initial.data(), 1);
    auto two = data(replacement.data(), 1);
    auto proposal = data(mixed.data(), 1);

    std::promise<void> start;
    auto ready = start.get_future();
    auto writer = std::async(std::launch::async, [&] {
        ready.wait();
        for (int i = 0; i < 2048; ++i) {
            auto updated = index->UpdateVector(0, i % 2 == 0 ? two : one, true);
            if (not updated.has_value() or not updated.value()) {
                return false;
            }
        }
        return true;
    });
    start.set_value();
    for (int i = 0; i < 256; ++i) {
        // Calls may see different versions, but each must read a complete row.
        const auto single = index->CalcDistanceById(zeros.data(), 0, true).value();
        REQUIRE((single == dim or single == 4 * dim));
        auto batch = index->CalDistanceById(zeros.data(), ids, 2, true).value();
        const auto distance = batch->GetDistances()[0];
        REQUIRE((distance == dim or distance == 4 * dim));
        auto raw = index->GetRawVectorByIds(ids, 1).value();
        const auto* row = raw->GetFloat32Vectors();
        REQUIRE((std::equal(row, row + dim, initial.data()) or
                 std::equal(row, row + dim, replacement.data())));

        // The proposal is closer to neighbor 1 (dim/4) than to either version of 0 (dim/2).
        REQUIRE_FALSE(index->UpdateVector(0, proposal, false).value());
    }
    REQUIRE(writer.get());
}

TEST_CASE("HGraph SQ8 updates independent raw vectors and filtered results across reload",
          "[ft][hgraph][update][mci][raw_update_regression][pr]") {
    const std::string config = R"({
        "dtype":"float32","metric_type":"cosine","dim":4,
        "index_param":{"base_quantization_type":"sq8","store_raw_vector":true,
                       "use_mci":true,"build_thread_count":1}
    })";
    auto create = [&]() {
        auto made = vsag::Factory::CreateIndex("hgraph", config);
        REQUIRE(made.has_value());
        return made.value();
    };
    auto index = create();
    int64_t ids[] = {0, 1, 2, 3};
    float initial[] = {1, 0, 0, 0, 0.6F, 0.8F, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0};
    auto dataset = [&](const float* vectors, int64_t count) {
        return vsag::Dataset::Make()
            ->Dim(4)
            ->NumElements(count)
            ->Ids(ids)
            ->Float32Vectors(vectors)
            ->Owner(false);
    };
    auto built = index->Build(dataset(initial, 4));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());

    // The previous exact match is excluded. ID 0 should overtake ID 1 after the update.
    auto invalid = vsag::Bitset::Make();
    invalid->Set(2);
    float replacement[] = {0, 1, 0, 0};
    auto query = dataset(replacement, 1);
    auto check_top = [&](int64_t expected_id) {
        const std::string params = R"({"hgraph":{"ef_search":16,"mci_seed_ratio":10,
                                                  "hgraph_valid_ratio_threshold":1.0}})";
        auto result = index->KnnSearch(query, 1, params, invalid);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        CHECK(result.value()->GetIds()[0] == expected_id);
        CHECK(result.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("mci")");
    };
    check_top(1);

    // A small angular change must still reach the independent raw store.
    float nearby[] = {1, 0.01F, 0, 0};
    auto small_update = index->UpdateVector(ids[0], dataset(nearby, 1), false);
    REQUIRE(small_update.has_value());
    REQUIRE(small_update.value());
    {
        auto near_raw = index->GetRawVectorByIds(ids, 1);
        REQUIRE(near_raw.has_value());
        CHECK(std::abs(near_raw.value()->GetFloat32Vectors()[1] - 0.01F) < 1e-5F);
    }

    auto updated = index->UpdateVector(ids[0], query, true);
    REQUIRE(updated.has_value());
    REQUIRE(updated.value());
    auto check_updated = [&]() {
        auto raw = index->GetRawVectorByIds(ids, 1);
        REQUIRE(raw.has_value());
        const auto* values = raw.value()->GetFloat32Vectors();
        REQUIRE(values != nullptr);
        for (int64_t i = 0; i < 4; ++i) {
            CHECK(std::abs(values[i] - replacement[i]) < 1e-6F);
        }
        auto distance = index->CalcDistanceById(replacement, ids[0], true);
        REQUIRE(distance.has_value());
        CHECK(std::abs(distance.value()) < 1e-6F);
        check_top(0);
    };
    check_updated();
    auto snapshot = index->Serialize();
    REQUIRE(snapshot.has_value());
    index = create();
    REQUIRE(index->Deserialize(snapshot.value()).has_value());
    check_updated();
}

TEST_CASE("HGraph UpdateVector skips removed neighbors", "[ft][hgraph][update][remove][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 32;
    constexpr int64_t count = 64;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.support_remove = true;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    const auto* base_ids = dataset->base_->GetIds();
    const auto* base_vectors = dataset->base_->GetFloat32Vectors();
    const int64_t kept_id = base_ids[0];
    // Keep a single live node: all of its graph neighbors are then removed labels, so the
    // changed-neighborhood check in UpdateVector must skip them instead of failing.
    std::vector<int64_t> removed_ids(base_ids + 1, base_ids + count);
    auto remove_result = index->Remove(removed_ids, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == static_cast<uint32_t>(count - 1));

    std::vector<float> updated_vector(base_vectors, base_vectors + dim);
    for (int64_t i = 0; i < dim; ++i) {
        updated_vector[i] += 0.5F;
    }
    auto new_base = vsag::Dataset::Make();
    new_base->NumElements(1)->Dim(dim)->Float32Vectors(updated_vector.data())->Owner(false);

    auto before = index->CalcDistanceById(updated_vector.data(), kept_id);
    REQUIRE(before.has_value());
    REQUIRE(before.value() > 1e-3F);

    INFO("UpdateVector must skip removed neighbors instead of failing with INVALID_ARGUMENT");
    auto update_result = index->UpdateVector(kept_id, new_base, false);
    REQUIRE(update_result.has_value());
    if (update_result.value()) {
        auto after = index->CalcDistanceById(updated_vector.data(), kept_id);
        REQUIRE(after.has_value());
        REQUIRE(after.value() < 1e-3F);
    }
}

TEST_CASE("HGraph dataset distances match dense queries for live and missing labels",
          "[ft][hgraph][distance][dataset_distance_regression][pr]") {
    const auto use_mci = GENERATE(false, true);
    const std::string quantization = GENERATE("fp32", "sq8");
    CAPTURE(use_mci, quantization);
    const auto config = std::string(R"({"dtype":"float32","metric_type":"l2","dim":4,
        "index_param":{"store_raw_vector":true,"build_thread_count":1,"use_mci":)") +
                        (use_mci ? "true" : "false") + R"(,"base_quantization_type":")" +
                        quantization + R"("}})";
    auto made = vsag::Factory::CreateIndex("hgraph", config);
    REQUIRE(made.has_value());
    auto index = made.value();
    int64_t labels[] = {17, 29, 41};
    float vectors[] = {0, 0, 0, 0, 1, 1, 1, 1, 0.2F, 0.3F, 0.4F, 0.7F};
    auto base =
        vsag::Dataset::Make()->Owner(false)->NumElements(3)->Dim(4)->Ids(labels)->Float32Vectors(
            vectors);
    auto inserted = index->Build(base);
    REQUIRE(inserted.has_value());
    REQUIRE(inserted.value().empty());
    auto removed = index->Remove(29);
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);

    auto query =
        vsag::Dataset::Make()->Owner(false)->NumElements(1)->Dim(4)->Float32Vectors(vectors);
    const int64_t ids[] = {41, 29, 17, 99, 41};
    for (bool precise : {false, true}) {
        CAPTURE(precise);
        auto single = index->CalcDistanceById(query, 41, precise);
        auto reference = index->CalcDistanceById(vectors, 41, precise);
        REQUIRE(single.has_value());
        REQUIRE(reference.has_value());
        CHECK(std::abs(single.value() - reference.value()) < 1e-6F);
        if (precise) {
            CHECK(std::abs(single.value() - 0.78F) < 1e-6F);
        }
        auto batch = index->CalDistanceById(query, ids, 5, precise);
        auto expected = index->CalDistanceById(vectors, ids, 5, precise);
        REQUIRE(batch.has_value());
        REQUIRE(expected.has_value());
        REQUIRE(batch.value()->GetDim() == 5);
        const auto* valids = batch.value()->GetValids();
        const auto* distances = batch.value()->GetDistances();
        REQUIRE(valids != nullptr);
        REQUIRE(distances != nullptr);
        for (int64_t i = 0; i < 5; ++i) {
            const bool live = ids[i] == 17 or ids[i] == 41;
            CHECK(valids[i] == live);
            if (live) {
                CHECK(std::abs(distances[i] - expected.value()->GetDistances()[i]) < 1e-6F);
            } else {
                CHECK((vsag::BitCast<uint32_t>(distances[i]) & 0x7FFFFFFFU) > 0x7F800000U);
                auto missing = index->CalcDistanceById(query, ids[i], precise);
                REQUIRE_FALSE(missing.has_value());
                CHECK(missing.error().type == vsag::ErrorType::INVALID_ARGUMENT);
            }
        }
    }

    auto empty = index->CalDistanceById(query, nullptr, 0);
    REQUIRE(empty.has_value());
    CHECK(empty.value()->GetDim() == 0);
    CHECK(empty.value()->GetValids() == nullptr);
    auto invalid = [](const auto& result) {
        REQUIRE_FALSE(result.has_value());
        CHECK(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    };
    invalid(index->CalDistanceById(query, nullptr, 1));
    invalid(index->CalDistanceById(query, ids, -1));
    auto check_query = [&](const vsag::DatasetPtr& bad) {
        invalid(index->CalcDistanceById(bad, 17));
        invalid(index->CalDistanceById(bad, ids, 1));
    };
    check_query(nullptr);
    check_query(base);
    check_query(vsag::Dataset::Make()->Owner(false)->NumElements(1)->Dim(4));
    check_query(query->Dim(3));
}

TEST_CASE("HGraph distance queries keep labels paired with codes during force removal",
          "[ft][concurrent][hgraph][distance][remove][distance_force_remove_regression][pr]") {
    constexpr int64_t dim = 32;
    class QueryAllocator : public vsag::DefaultAllocator {
    public:
        void*
        Allocate(uint64_t size) override {
            // FP32 prepares its query buffer after resolving labels and before reading codes.
            if (size == dim * sizeof(float) and on_query) {
                std::exchange(on_query, nullptr)();
            }
            return DefaultAllocator::Allocate(size);
        }
        std::function<void()> on_query;
    } allocator;

    const std::string config = R"({
        "dtype":"float32","metric_type":"l2","dim":32,
        "index_param":{"base_quantization_type":"fp32","store_raw_vector":true,
                       "graph_type":"nsw","use_mci":false,"support_force_remove":true,
                       "build_thread_count":1}
    })";
    auto index = vsag::Factory::CreateIndex("hgraph", config, &allocator).value();
    int64_t ids[] = {10, 20, 30};
    float vectors[3 * dim] = {};
    vectors[dim] = 1;
    vectors[2 * dim] = 2;
    auto base =
        vsag::Dataset::Make()->Owner(false)->Dim(dim)->NumElements(3)->Ids(ids)->Float32Vectors(
            vectors);
    REQUIRE(index->Build(base).value().empty());
    auto query =
        vsag::Dataset::Make()->Owner(false)->Dim(dim)->NumElements(1)->Float32Vectors(vectors);

    const bool batch = GENERATE(false, true);
    const bool dataset = GENERATE(false, true);
    CAPTURE(batch, dataset);
    std::future<uint32_t> removed;
    allocator.on_query = [&] {
        removed = std::async(std::launch::async, [&] {
            return index->Remove(ids[1], vsag::RemoveMode::FORCE_REMOVE).value();
        });
        // Give an unprotected removal time to move row 30 into row 20's slot.
        // A protected removal can only finish once the query returns.
        removed.wait_for(std::chrono::milliseconds(50));
    };
    // Both queried slots stay in bounds after compaction. Label 20 must never score as 30.
    if (batch) {
        auto result = dataset ? index->CalDistanceById(query, ids, 2).value()
                              : index->CalDistanceById(vectors, ids, 2).value();
        REQUIRE(result->GetValids()[0]);
        CHECK(result->GetDistances()[0] == 0);
        REQUIRE(result->GetValids()[1]);
        CHECK(result->GetDistances()[1] == 1);
    } else {
        auto result = dataset ? index->CalcDistanceById(query, ids[1])
                              : index->CalcDistanceById(vectors, ids[1]);
        REQUIRE(result.has_value());
        CHECK(result.value() == 1);
    }
    REQUIRE(removed.valid());
    REQUIRE(removed.get() == 1);
    CHECK(index->CalcDistanceById(query, ids[2]).value() == 4);
    auto raw = index->GetRawVectorByIds(ids + 2, 1).value();
    CHECK(std::equal(vectors + 2 * dim, vectors + 3 * dim, raw->GetFloat32Vectors()));
    auto full = index->GetDataByIds(ids + 2, 1).value();
    REQUIRE(full->GetFloat32Vectors() != nullptr);
    CHECK(std::equal(vectors + 2 * dim, vectors + 3 * dim, full->GetFloat32Vectors()));

    // Non-forced update already holds the force-removal guard while validating distances.
    float next[dim] = {3};
    REQUIRE(index->UpdateVector(ids[2], query->Float32Vectors(next), false).value());
    CHECK(index->CalcDistanceById(vectors, ids[2]).value() == 9);
}

TEST_CASE("HGraph CalcDistanceById of a removed label", "[ft][hgraph][distance][remove][pr]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t count = 100;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.support_remove = true;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);
    TestIndex::TestCalcDistanceByIdRemovedLabel(index, dataset);
}
