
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

#include "ivf_parameter.h"

#include <algorithm>
#include <atomic>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "attr/executor/executor.h"
#include "datacell/bucket_datacell_parameter.h"
#include "datacell/bucket_interface.h"
#include "datacell/graph_datacell_parameter.h"
#include "datacell/graph_interface.h"
#include "impl/allocator/default_allocator.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/reasoning_context.h"
#include "io/memory_io/memory_io_parameter.h"
#include "ivf.h"
#include "ivf_graph_masks.h"
#include "parameter_test.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "rabitq_split_bucket_searcher.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "storage/tlv_section.h"
#include "unittest.h"
#include "utils/util_functions.h"
#include "vsag/factory.h"
#include "vsag/load_parameters.h"
#include "vsag/search_profile.h"
#include "vsag_exception.h"

struct IVFDefaultParam {
    std::string buckect_io_type = "block_memory_io";
    std::string bucket_quantization_type = "sq8";
    int buckets_count = 3;
    bool use_residual = true;
    bool use_reorder = true;
    std::string precise_codes_io_type = "block_memory_io";
    std::string precise_codes_quantization_type = "fp32";
    std::string precise_codes_layout = "flat";
    std::string partition_strategy_type = "ivf";
    std::string ivf_train_type = "kmeans";
    int buckets_per_data = 1;
    bool use_attribute_filter = true;
};

std::string
generate_ivf_param(const IVFDefaultParam& param) {
    static constexpr auto param_str = R"({{
        "type": "ivf",
        "build_thread_count": 3,
        "buckets_params": {{
            "io_params": {{
                "type": "{}"
            }},
            "quantization_params": {{
                "type": "{}"
            }},
            "buckets_count": {},
            "use_residual": {}
        }},
        "use_reorder": {},
        "precise_codes_layout": "{}",
        "partition_strategy": {{
            "partition_strategy_type": "{}",
            "ivf_train_type": "{}",
            "gno_imi": {{
                "first_order_buckets_count": 200,
                "second_order_buckets_count": 50
            }}
        }},
        "precise_codes": {{
            "io_params": {{
                "type": "{}"
            }},
            "quantization_params": {{
                "type": "{}"
            }}
        }},
        "buckets_per_data": {},
        "use_attribute_filter": {}
    }})";
    return fmt::format(param_str,
                       param.buckect_io_type,
                       param.bucket_quantization_type,
                       param.buckets_count,
                       param.use_residual,
                       param.use_reorder,
                       param.precise_codes_layout,
                       param.partition_strategy_type,
                       param.ivf_train_type,
                       param.precise_codes_io_type,
                       param.precise_codes_quantization_type,
                       param.buckets_per_data,
                       param.use_attribute_filter);
}

TEST_CASE("IVF Parameters Test", "[ut][IVFParameter]") {
    IVFDefaultParam index_param;
    auto param_str = generate_ivf_param(index_param);

    vsag::JsonType param_json = vsag::JsonType::Parse(param_str);
    auto param = std::make_shared<vsag::IVFParameter>();
    param->FromJson(param_json);
    REQUIRE(param->bucket_param->buckets_count == 3);
    REQUIRE(param->ivf_partition_strategy_parameter->partition_strategy_type ==
            vsag::IVFPartitionStrategyType::IVF);
    REQUIRE(param->ivf_partition_strategy_parameter->partition_train_type ==
            vsag::IVFNearestPartitionTrainerType::KMeansTrainer);
    REQUIRE(param->buckets_per_data == 1);
    REQUIRE(param->use_reorder == true);
    REQUIRE(param->build_thread_count == 3);
    REQUIRE(param->precise_codes_param->quantizer_parameter->GetTypeName() == "fp32");
    REQUIRE(param->precise_codes_layout == "flat");
    REQUIRE(param->train_sample_count == 65536L);  // buckets_count=3, so max(65536, 3*64)=65536

    index_param.ivf_train_type = "random";
    index_param.partition_strategy_type = "gno_imi";
    index_param.buckets_per_data = 2;
    param_str = generate_ivf_param(index_param);
    param_json = vsag::JsonType::Parse(param_str);
    param = std::make_shared<vsag::IVFParameter>();
    param->FromJson(param_json);
    REQUIRE(param->bucket_param->buckets_count == 200 * 50);
    REQUIRE(param->ivf_partition_strategy_parameter->partition_strategy_type ==
            vsag::IVFPartitionStrategyType::GNO_IMI);
    REQUIRE(param->ivf_partition_strategy_parameter->partition_train_type ==
            vsag::IVFNearestPartitionTrainerType::RandomTrainer);
    REQUIRE(param->ivf_partition_strategy_parameter->gnoimi_param->first_order_buckets_count ==
            200);
    REQUIRE(param->ivf_partition_strategy_parameter->gnoimi_param->second_order_buckets_count ==
            50);
    REQUIRE(param->buckets_per_data == 2);
    // buckets_count=10000, so train_sample_count=max(65536, 10000*64)=640000
    REQUIRE(param->train_sample_count == 640000);

    // Test explicit train_sample_count overrides automatic scaling
    param_json["train_sample_count"].SetInt(1000000);
    param = std::make_shared<vsag::IVFParameter>();
    param->FromJson(param_json);
    REQUIRE(param->train_sample_count == 1000000);

    vsag::ParameterTest::TestToJson(param);

    param_str = R"(
    {
        "ivf": {
            "scan_buckets_count": 10
        }
    })";
    auto search_param = vsag::IVFSearchParameters::FromJson(param_str);
    REQUIRE(search_param.scan_buckets_count == 10);
    REQUIRE(search_param.first_order_scan_ratio == 1.0f);

    param_str = R"(
    {
        "ivf": {
            "scan_buckets_count": 20,
            "first_order_scan_ratio": 0.1
        }
    })";
    search_param = vsag::IVFSearchParameters::FromJson(param_str);
    REQUIRE(search_param.scan_buckets_count == 20);
    REQUIRE(search_param.first_order_scan_ratio == 0.1f);
}

TEST_CASE("IVF precise codes layout parameter", "[ut][IVFParameter]") {
    SECTION("missing layout defaults to flat") {
        IVFDefaultParam index_param;
        auto param_json = vsag::JsonType::Parse(generate_ivf_param(index_param));
        param_json.Erase(vsag::PRECISE_CODES_LAYOUT_KEY);

        auto param = std::make_shared<vsag::IVFParameter>();
        param->FromJson(param_json);

        REQUIRE(param->precise_codes_layout == vsag::PRECISE_CODES_LAYOUT_VALUE_FLAT);
        REQUIRE(param->ToJson()[vsag::PRECISE_CODES_LAYOUT_KEY].GetString() ==
                vsag::PRECISE_CODES_LAYOUT_VALUE_FLAT);
    }

    SECTION("bucket layout supports one posting per data") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "bucket";

        auto param = std::make_shared<vsag::IVFParameter>();
        param->FromString(generate_ivf_param(index_param));

        REQUIRE(param->precise_codes_layout == vsag::PRECISE_CODES_LAYOUT_VALUE_BUCKET);
        REQUIRE(param->buckets_per_data == 1);
        vsag::ParameterTest::TestToJson(param);
    }

    SECTION("bucket layout rejects multiple postings per data") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "bucket";
        index_param.buckets_per_data = 2;

        auto param = std::make_shared<vsag::IVFParameter>();
        try {
            param->FromString(generate_ivf_param(index_param));
            FAIL("multiple postings should be rejected for bucket-aligned precise codes");
        } catch (const vsag::VsagException& error) {
            REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(error.error_.message ==
                    "precise_codes_layout=bucket requires buckets_per_data=1");
        }
    }

    SECTION("reject invalid layout") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "invalid";
        auto param = std::make_shared<vsag::IVFParameter>();
        REQUIRE_THROWS(param->FromString(generate_ivf_param(index_param)));
    }

    SECTION("bucket layout requires reorder") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "bucket";
        index_param.use_reorder = false;
        auto param = std::make_shared<vsag::IVFParameter>();
        REQUIRE_THROWS(param->FromString(generate_ivf_param(index_param)));
    }

    SECTION("bucket layout requires precise reorder source") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "bucket";
        auto param_json = vsag::JsonType::Parse(generate_ivf_param(index_param));
        param_json[vsag::REORDER_SOURCE_KEY].SetString(vsag::HGRAPH_REORDER_SOURCE_BASE);

        auto param = std::make_shared<vsag::IVFParameter>();
        REQUIRE_THROWS(param->FromJson(param_json));
    }

    SECTION("bucket layout requires ordinary flatten precise codes") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "bucket";
        auto param_json = vsag::JsonType::Parse(generate_ivf_param(index_param));
        param_json[vsag::PRECISE_CODES_KEY][vsag::CODES_TYPE_KEY].SetString(
            vsag::RABITQ_SPLIT_CODES);
        param_json[vsag::PRECISE_CODES_KEY][vsag::QUANTIZATION_PARAMS_KEY][vsag::TYPE_KEY]
            .SetString(vsag::QUANTIZATION_TYPE_VALUE_RABITQ);

        auto param = std::make_shared<vsag::IVFParameter>();
        REQUIRE_THROWS(param->FromJson(param_json));
    }

    SECTION("bucket layout rejects pqfs") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "bucket";
        auto param_json = vsag::JsonType::Parse(generate_ivf_param(index_param));
        param_json[vsag::PRECISE_CODES_KEY][vsag::QUANTIZATION_PARAMS_KEY][vsag::TYPE_KEY]
            .SetString(vsag::QUANTIZATION_TYPE_VALUE_PQFS);

        auto param = std::make_shared<vsag::IVFParameter>();
        REQUIRE_THROWS(param->FromJson(param_json));
    }

    SECTION("bucket layout rejects mmap io") {
        IVFDefaultParam index_param;
        index_param.precise_codes_layout = "bucket";
        index_param.precise_codes_io_type = "mmap_io";
        auto param_json = vsag::JsonType::Parse(generate_ivf_param(index_param));
        param_json[vsag::PRECISE_CODES_KEY][vsag::IO_PARAMS_KEY][vsag::IO_FILE_PATH_KEY].SetString(
            "ivf_precise_mmap_test");

        auto param = std::make_shared<vsag::IVFParameter>();
        try {
            param->FromJson(param_json);
            FAIL("mmap_io should be rejected for bucket-aligned precise codes");
        } catch (const vsag::VsagException& error) {
            REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
        }
    }
}

TEST_CASE("IVF rejects reader IO for base codes", "[ut][IVFParameter]") {
    IVFDefaultParam index_param;
    auto param_json = vsag::JsonType::Parse(generate_ivf_param(index_param));
    param_json[vsag::BUCKET_PARAMS_KEY][vsag::IO_PARAMS_KEY][vsag::TYPE_KEY].SetString(
        vsag::IO_TYPE_VALUE_READER_IO);

    auto param = std::make_shared<vsag::IVFParameter>();
    try {
        param->FromJson(param_json);
        FAIL("reader_io should be rejected for IVF base codes");
    } catch (const vsag::VsagException& error) {
        REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(error.error_.message == "IVF base codes do not support reader_io");
    }
}

TEST_CASE("IVF rejects unsupported external datatypes", "[ut][IVFParameter]") {
    auto external_param = vsag::JsonType::Parse(R"({"use_route_graph": false})");
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    REQUIRE_NOTHROW(vsag::IVF::CheckAndMappingExternalParam(external_param, common_param));

    common_param.data_type_ =
        GENERATE(vsag::DataTypes::DATA_TYPE_INT8, vsag::DataTypes::DATA_TYPE_SPARSE);
    const auto expected_message =
        common_param.data_type_ == vsag::DataTypes::DATA_TYPE_INT8
            ? std::string("IVF not support int8 datatype")
            : fmt::format("IVF requires float32, float16 or bfloat16 datatype, got {}",
                          vsag::ToString(common_param.data_type_));
    try {
        vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
        FAIL("IVF should reject unsupported input");
    } catch (const vsag::VsagException& error) {
        REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(error.error_.message == expected_message);
    }
}

TEST_CASE("IVF public creation accepts half input", "[ut][IVFParameter]") {
    const auto data_type =
        GENERATE(vsag::DataTypes::DATA_TYPE_FP16, vsag::DataTypes::DATA_TYPE_BF16);
    auto result = vsag::Factory::CreateIndex(
        "ivf",
        fmt::format(R"({{"dtype":"{}","metric_type":"l2","dim":64,"ivf":{{}}}})",
                    vsag::ToString(data_type)));
    REQUIRE(result.has_value());
}

TEST_CASE("IVF constructor rejects unsupported input", "[ut][IVFParameter]") {
    auto external_param = vsag::JsonType::Parse(R"({"use_route_graph": false})");
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto param = std::dynamic_pointer_cast<vsag::IVFParameter>(
        vsag::IVF::CheckAndMappingExternalParam(external_param, common_param));
    REQUIRE(param != nullptr);
    REQUIRE_NOTHROW(vsag::IVF(param, common_param));

    common_param.data_type_ =
        GENERATE(vsag::DataTypes::DATA_TYPE_INT8, vsag::DataTypes::DATA_TYPE_SPARSE);
    const auto expected_message =
        common_param.data_type_ == vsag::DataTypes::DATA_TYPE_INT8
            ? std::string("IVF not support int8 datatype")
            : fmt::format("IVF requires float32, float16 or bfloat16 datatype, got {}",
                          vsag::ToString(common_param.data_type_));
    try {
        vsag::IVF index(param, common_param);
        FAIL("IVF constructor should reject unsupported input");
    } catch (const vsag::VsagException& error) {
        REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(error.error_.message == expected_message);
    }
}

TEST_CASE("FLOAT IVF checks non-empty dataset float32 pointers", "[ut][IVFParameter]") {
    const bool half_only = GENERATE(false, true);
    CAPTURE(half_only);
    IVFDefaultParam index_param;
    index_param.bucket_quantization_type = "fp32";
    index_param.use_residual = false;
    index_param.use_reorder = false;
    index_param.use_attribute_filter = false;
    index_param.ivf_train_type = "random";
    auto param = std::make_shared<vsag::IVFParameter>();
    param->FromString(generate_ivf_param(index_param));
    param->ivf_partition_strategy_parameter->use_route_graph = false;
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::IVF index(param, common_param);

    constexpr int64_t count = 8;
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(count * common_param.dim_, 1.0F);
    std::vector<uint16_t> half_vectors(count * common_param.dim_, 0x3c00);
    auto valid = vsag::Dataset::Make();
    valid->Dim(common_param.dim_)
        ->NumElements(count)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
    auto malformed = vsag::Dataset::Make();
    malformed->Dim(common_param.dim_)->NumElements(count)->Ids(ids.data())->Owner(false);
    if (half_only) {
        malformed->Float16Vectors(half_vectors.data());
    }
    REQUIRE(malformed->GetFloat32Vectors() == nullptr);
    auto require_invalid_pointer = [&](auto&& operation) {
        try {
            operation();
            FAIL("non-empty IVF input without float32 vectors should be rejected");
        } catch (const vsag::VsagException& error) {
            REQUIRE(error.error_.type == vsag::ErrorType::INVALID_ARGUMENT);
            REQUIRE(error.error_.message == "IVF requires float32 vectors for non-empty datasets");
        }
    };

    SECTION("direct Train rejects before sampling or partition training") {
        require_invalid_pointer([&] { index.Train(malformed); });
        REQUIRE(index.GetNumElements() == 0);
        REQUIRE(index.Build(valid).empty());
        REQUIRE(index.GetNumElements() == count);
    }
    SECTION("direct Build rejects before training or publishing data") {
        require_invalid_pointer([&] { index.Build(malformed); });
        REQUIRE(index.GetNumElements() == 0);
        REQUIRE(index.Build(valid).empty());
        REQUIRE(index.GetNumElements() == count);
    }
    SECTION("direct Add on a trained index rejects before consuming vectors") {
        index.Train(valid);
        require_invalid_pointer([&] { index.Add(malformed); });
        REQUIRE(index.GetNumElements() == 0);
        REQUIRE(index.Add(valid).empty());
        REQUIRE(index.GetNumElements() == count);
    }
    SECTION("already trained Train remains a no-op") {
        index.Train(valid);
        REQUIRE_NOTHROW(index.Train(malformed));
        REQUIRE(index.GetNumElements() == 0);
    }
    SECTION("zero-count input still does not require float32 vectors") {
        index.Train(valid);
        malformed->NumElements(0);
        REQUIRE_NOTHROW(index.Train(malformed));
        REQUIRE(index.Add(malformed).empty());
        REQUIRE(index.Build(malformed).empty());
        REQUIRE(index.GetNumElements() == 0);
    }
}

TEST_CASE("IVF maps use_route_graph external parameter", "[ut][IVFParameter]") {
    REQUIRE(std::string(vsag::IVF_USE_ROUTE_GRAPH) == "use_route_graph");
    auto external_param = vsag::JsonType::Parse(R"({
        "partition_strategy_type": "ivf",
        "use_route_graph": false
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
    auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);
    REQUIRE(ivf_param != nullptr);
    REQUIRE_FALSE(ivf_param->ivf_partition_strategy_parameter->use_route_graph);
}

TEST_CASE("IVF maps RabitQ external parameters", "[ut][IVFParameter]") {
    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "rabitq_pca_dim": 32,
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 4,
        "rabitq_version": "standard",
        "rabitq_error_rate": 1.25,
        "rabitq_use_fht": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
    auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);

    REQUIRE(ivf_param != nullptr);
    REQUIRE(ivf_param->bucket_param != nullptr);
    auto rabitq_param = std::dynamic_pointer_cast<vsag::RaBitQuantizerParameter>(
        ivf_param->bucket_param->quantizer_parameter);
    REQUIRE(rabitq_param != nullptr);
    REQUIRE(rabitq_param->pca_dim_ == 32);
    REQUIRE(rabitq_param->num_bits_per_dim_query_ == 32);
    REQUIRE(rabitq_param->num_bits_per_dim_base_ == 4);
    REQUIRE(rabitq_param->rabitq_version_ == "standard");
    REQUIRE(std::abs(rabitq_param->rabitq_error_rate_ - 1.25F) < 1e-5F);
    REQUIRE(rabitq_param->use_fht_);
}

#define TEST_COMPATIBILITY_CASE(section_name, param_member, val1, val2, expect_compatible) \
    SECTION(section_name) {                                                                \
        IVFDefaultParam param1;                                                            \
        IVFDefaultParam param2;                                                            \
        param1.param_member = val1;                                                        \
        param2.param_member = val2;                                                        \
        auto param_str1 = generate_ivf_param(param1);                                      \
        auto param_str2 = generate_ivf_param(param2);                                      \
        auto ivf_param1 = std::make_shared<vsag::IVFParameter>();                          \
        auto ivf_param2 = std::make_shared<vsag::IVFParameter>();                          \
        ivf_param1->FromString(param_str1);                                                \
        ivf_param2->FromString(param_str2);                                                \
        if (expect_compatible) {                                                           \
            REQUIRE(ivf_param1->CheckCompatibility(ivf_param2));                           \
        } else {                                                                           \
            REQUIRE_FALSE(ivf_param1->CheckCompatibility(ivf_param2));                     \
        }                                                                                  \
    }

TEST_CASE("IVF Parameters CheckCompatibility", "[ut][IVFParameter][CheckCompatibility]") {
    SECTION("wrong parameter type") {
        IVFDefaultParam index_param;
        auto param_str = generate_ivf_param(index_param);
        auto param = std::make_shared<vsag::IVFParameter>();
        param->FromString(param_str);
        REQUIRE(param->CheckCompatibility(param));
        REQUIRE_FALSE(param->CheckCompatibility(std::make_shared<vsag::EmptyParameter>()));
    }

    SECTION("global graph degree must match the stored build parameters") {
        IVFDefaultParam index_param;
        auto json = vsag::JsonType::Parse(generate_ivf_param(index_param));
        auto legacy = std::make_shared<vsag::IVFParameter>();
        legacy->FromJson(json);
        auto make_param = [&](int degree) {
            json["global_graph_degree"].SetInt(degree);
            auto param = std::make_shared<vsag::IVFParameter>();
            param->FromJson(json);
            return param;
        };
        REQUIRE(legacy->CheckCompatibility(make_param(0)));
        auto stored = std::make_shared<vsag::IVFParameter>();
        stored->FromJson(make_param(16)->ToJson());
        REQUIRE(stored->CheckCompatibility(make_param(16)));
        for (const auto& other : {legacy, make_param(32)}) {
            CHECK_FALSE(stored->CheckCompatibility(other));
            CHECK_FALSE(other->CheckCompatibility(stored));
        }
    }

    SECTION("missing layout is compatible with explicit flat layout") {
        IVFDefaultParam index_param;
        auto legacy_json = vsag::JsonType::Parse(generate_ivf_param(index_param));
        legacy_json.Erase(vsag::PRECISE_CODES_LAYOUT_KEY);

        auto legacy_param = std::make_shared<vsag::IVFParameter>();
        legacy_param->FromJson(legacy_json);
        auto explicit_flat_param = std::make_shared<vsag::IVFParameter>();
        explicit_flat_param->FromString(generate_ivf_param(index_param));

        REQUIRE(legacy_param->CheckCompatibility(explicit_flat_param));
        REQUIRE(explicit_flat_param->CheckCompatibility(legacy_param));
    }

    TEST_COMPATIBILITY_CASE("ivf buckets_count", buckets_count, 3, 4, false);
    TEST_COMPATIBILITY_CASE(
        "ivf bucket io type", buckect_io_type, "block_memory_io", "memory_io", true);
    TEST_COMPATIBILITY_CASE(
        "ivf bucket quantization type", bucket_quantization_type, "sq8", "fp32", false);
    TEST_COMPATIBILITY_CASE("ivf buckect use_residual", use_residual, true, false, false);
    TEST_COMPATIBILITY_CASE("ivf use_reorder", use_reorder, true, false, false);
    TEST_COMPATIBILITY_CASE(
        "ivf precise_codes io type", precise_codes_io_type, "block_memory_io", "memory_io", true);
    TEST_COMPATIBILITY_CASE("ivf precise_codes quantization type",
                            precise_codes_quantization_type,
                            "fp32",
                            "sq8",
                            false);
    TEST_COMPATIBILITY_CASE(
        "ivf partition_strategy_type", partition_strategy_type, "ivf", "gno_imi", false);
    TEST_COMPATIBILITY_CASE("ivf ivf_train_type", ivf_train_type, "kmeans", "random", true);
    TEST_COMPATIBILITY_CASE(
        "ivf precise_codes_layout", precise_codes_layout, "flat", "bucket", false);
    TEST_COMPATIBILITY_CASE("ivf buckets_per_data", buckets_per_data, 3, 2, false);
    TEST_COMPATIBILITY_CASE("ivf use_attribute_filter", use_attribute_filter, true, false, false);
}

TEST_CASE("SampleTrainingData Function Test", "[ut][sample_train_data]") {
    // Create allocator
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();

    // Test with small dataset that should not be sampled
    auto small_dataset = vsag::Dataset::Make();
    const int64_t small_dim = 10;
    const int64_t small_count = 500;

    // Create test data
    std::vector<float> small_data(small_dim * small_count);
    std::iota(small_data.begin(), small_data.end(), 0.0f);

    std::vector<int64_t> small_ids(small_count);
    std::iota(small_ids.begin(), small_ids.end(), 0);

    small_dataset->Dim(small_dim)
        ->NumElements(small_count)
        ->Ids(small_ids.data())
        ->Float32Vectors(small_data.data())
        ->Owner(false);

    // Test that small dataset is returned as is
    auto result =
        vsag::sample_train_data(small_dataset, small_count, small_dim, 10000, allocator.get());
    REQUIRE(result == small_dataset);

    // Test with large dataset that should be sampled
    auto large_dataset = vsag::Dataset::Make();
    const int64_t large_dim = 10;
    const int64_t large_count = 10000;
    const int64_t sample_count = 5000;

    // Create test data
    std::vector<float> large_data(large_dim * large_count);
    std::iota(large_data.begin(), large_data.end(), 0.0f);

    std::vector<int64_t> large_ids(large_count);
    std::iota(large_ids.begin(), large_ids.end(), 0);

    large_dataset->Dim(large_dim)
        ->NumElements(large_count)
        ->Ids(large_ids.data())
        ->Float32Vectors(large_data.data())
        ->Owner(false);

    // Test that large dataset is sampled
    result = vsag::sample_train_data(
        large_dataset, large_count, large_dim, sample_count, allocator.get());
    REQUIRE(result != large_dataset);
    REQUIRE(result->GetNumElements() == sample_count);
    REQUIRE(result->GetDim() == large_dim);

    // Test with train_sample_count less than min_train_size
    // In this case, the function should use min_train_size (512) as the sample count
    const int64_t normal_count = 20000;
    auto normal_dataset = vsag::Dataset::Make();
    std::vector<float> normal_data(large_dim * normal_count);
    std::iota(normal_data.begin(), normal_data.end(), 0.0f);

    std::vector<int64_t> normal_ids(normal_count);
    std::iota(normal_ids.begin(), normal_ids.end(), 0);

    normal_dataset->Dim(large_dim)
        ->NumElements(normal_count)
        ->Ids(normal_ids.data())
        ->Float32Vectors(normal_data.data())
        ->Owner(false);

    // When train_sample_count is less than min_train_size (512),
    // the function should use MIN_TRAIN_SIZE as the sample count
    const int64_t small_sample_count = 100;  // Less than min_train_size (512)
    result = vsag::sample_train_data(
        normal_dataset, normal_count, large_dim, small_sample_count, allocator.get());
    REQUIRE(result != normal_dataset);
    REQUIRE(result->GetNumElements() == 512);  // Should use min_train_size
    REQUIRE(result->GetDim() == large_dim);
}

TEST_CASE("sample_train_data honors large explicit values", "[ut][sample_train_data]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    const int64_t dim = 10;
    const int64_t total = 100000;
    const int64_t requested = 70000;  // Above former 65536 cap

    std::vector<float> data(dim * total);
    std::iota(data.begin(), data.end(), 0.0f);
    std::vector<int64_t> ids(total);
    std::iota(ids.begin(), ids.end(), 0);

    auto dataset = vsag::Dataset::Make();
    dataset->Dim(dim)
        ->NumElements(total)
        ->Ids(ids.data())
        ->Float32Vectors(data.data())
        ->Owner(false);

    auto result = vsag::sample_train_data(dataset, total, dim, requested, allocator.get());
    REQUIRE(result != dataset);
    REQUIRE(result->GetNumElements() == requested);
    REQUIRE(result->GetDim() == dim);
}

TEST_CASE("IVF maps fast RaBitQ to base and precise quantizers", "[ut][IVFParameter]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 4,
        "fast_encode_rabitq": false,
        "fast_encode_rabitq_rounds": 10,
        "use_reorder": true
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto mapped = vsag::IVF::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::IVFParameter>(mapped);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->bucket_param != nullptr);
    REQUIRE(typed_param->precise_codes_param != nullptr);
    const auto base_json = typed_param->bucket_param->ToJson();
    const auto precise_json = typed_param->precise_codes_param->ToJson();
    REQUIRE_FALSE(base_json["quantization_params"]["fast_encode_rabitq"].GetBool());
    REQUIRE(base_json["quantization_params"]["fast_encode_rabitq_rounds"].GetInt() == 10);
    REQUIRE_FALSE(precise_json["quantization_params"]["fast_encode_rabitq"].GetBool());
    REQUIRE(precise_json["quantization_params"]["fast_encode_rabitq_rounds"].GetInt() == 10);
}

TEST_CASE("IVF maps RaBitQ split storage parameters", "[ut][IVFParameter][rabitq_split]") {
    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "base_io_type": "block_memory_io",
        "base_supplement_io_type": "async_io",
        "base_file_path": "/tmp/ivf_rabitq_split",
        "rabitq_bits_per_dim_query": 32,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "use_reorder": true,
        "buckets_count": 16,
        "ivf_train_type": "random",
        "train_sample_count": 512
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto mapped = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::IVFParameter>(mapped);

    REQUIRE(typed_param != nullptr);
    REQUIRE(typed_param->use_reorder);
    REQUIRE(typed_param->bucket_param->supplement_io_parameter != nullptr);
    REQUIRE(typed_param->bucket_param->supplement_io_parameter->GetTypeName() == "async_io");
    auto rabitq_param = std::dynamic_pointer_cast<vsag::RaBitQuantizerParameter>(
        typed_param->bucket_param->quantizer_parameter);
    REQUIRE(rabitq_param != nullptr);
    REQUIRE(rabitq_param->rabitq_version_ == vsag::RaBitQuantizerParameter::RABITQ_VERSION_SPLIT);
    REQUIRE(rabitq_param->num_bits_per_dim_query_ == 32);
    REQUIRE(rabitq_param->num_bits_per_dim_filter_ == 3);
    REQUIRE(rabitq_param->num_bits_per_dim_base_ == 8);
}

TEST_CASE("IVF rejects invalid RaBitQ split storage parameters",
          "[ut][IVFParameter][rabitq_split]") {
    const auto make_valid_param = []() {
        return vsag::JsonType::Parse(R"({
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 3,
            "rabitq_bits_per_dim_precise": 5,
            "use_reorder": true
        })");
    };
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    SECTION("requires reorder") {
        auto param = make_valid_param();
        param["use_reorder"].SetBool(false);
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("requires RaBitQ precise quantization") {
        auto param = make_valid_param();
        param["precise_quantization_type"].SetString("fp32");
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("limits total stored bits") {
        auto param = make_valid_param();
        param["rabitq_bits_per_dim_base"].SetInt(4);
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("requires a 32-bit query") {
        auto param = make_valid_param();
        param["rabitq_bits_per_dim_query"].SetInt(4);
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("rejects multi-assignment") {
        auto param = make_valid_param();
        param["buckets_per_data"].SetInt(2);
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(param, common_param));
    }
    SECTION("rejects bucket graphs") {
        auto param = make_valid_param();
        param["graph_build_threshold"].SetInt(10);
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(param, common_param));
    }
}

TEST_CASE("IVF maps GPU build external parameters", "[ut][IVFParameter]") {
    auto external_param = vsag::JsonType::Parse(R"({
        "buckets_count": 64,
        "enable_gpu_build": true,
        "gpu_device_id": 2,
        "gpu_memory_budget": 536870912,
        "gpu_min_work_threshold": 4294967296
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
    auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);
    REQUIRE(ivf_param != nullptr);

    const auto& strategy = ivf_param->ivf_partition_strategy_parameter;
    REQUIRE(strategy != nullptr);
    REQUIRE(strategy->enable_gpu_build);
    REQUIRE(strategy->gpu_device_id == 2);
    REQUIRE(strategy->gpu_memory_budget == 536870912ULL);
    REQUIRE(strategy->gpu_min_work_threshold == 4294967296ULL);
}

TEST_CASE("IVF leaves the GPU build off when it is not asked for", "[ut][IVFParameter]") {
    auto external_param = vsag::JsonType::Parse(R"({"buckets_count": 64})");
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
    auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);
    REQUIRE(ivf_param != nullptr);
    REQUIRE_FALSE(ivf_param->ivf_partition_strategy_parameter->enable_gpu_build);
}

TEST_CASE("IVF refuses GPU parameters outside the range they land in", "[ut][IVFParameter]") {
    // The two unsigned knobs stop at INT64_MAX rather than at UINT64_MAX, which
    // WorthOffloading's own overflow argument rests on, and a value past it has to
    // be refused rather than wrapped. GetInt turns one into a negative, so this
    // pins which bound each value breaks as well as that it is refused.
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    const auto mapped = [&](const std::string& body) {
        return vsag::IVF::CheckAndMappingExternalParam(vsag::JsonType::Parse(body), common_param);
    };

    SECTION("a budget past INT64_MAX") {
        REQUIRE_THROWS(
            mapped(R"({"buckets_count": 64, "gpu_memory_budget": 18446744073709551615})"));
    }
    SECTION("a threshold past INT64_MAX") {
        REQUIRE_THROWS(
            mapped(R"({"buckets_count": 64, "gpu_min_work_threshold": 18446744073709551615})"));
    }
    SECTION("a negative budget") {
        REQUIRE_THROWS(mapped(R"({"buckets_count": 64, "gpu_memory_budget": -1})"));
    }
    SECTION("a device beyond int32") {
        REQUIRE_THROWS(mapped(R"({"buckets_count": 64, "gpu_device_id": 2147483648})"));
    }
    SECTION("INT64_MAX itself is taken") {
        auto param = std::dynamic_pointer_cast<vsag::IVFParameter>(
            mapped(R"({"buckets_count": 64, "gpu_memory_budget": 9223372036854775807})"));
        REQUIRE(param != nullptr);
        REQUIRE(param->ivf_partition_strategy_parameter->gpu_memory_budget ==
                static_cast<uint64_t>(std::numeric_limits<int64_t>::max()));
    }
    SECTION("a budget written as a float is still taken") {
        auto param = std::dynamic_pointer_cast<vsag::IVFParameter>(
            mapped(R"({"buckets_count": 64, "gpu_memory_budget": 1e9})"));
        REQUIRE(param != nullptr);
        REQUIRE(param->ivf_partition_strategy_parameter->gpu_memory_budget == 1000000000ULL);
    }
}

TEST_CASE("IVF maps kmeans_iter_count external parameter", "[ut][IVFParameter]") {
    REQUIRE(std::string(vsag::IVF_KMEANS_ITER_COUNT_KEY) == "kmeans_iter_count");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    SECTION("defaults per strategy when unset") {
        auto external_param = vsag::JsonType::Parse(R"({
            "partition_strategy_type": "ivf"
        })");
        auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
        auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);
        REQUIRE(ivf_param != nullptr);
        REQUIRE(ivf_param->ivf_partition_strategy_parameter->kmeans_iter_count == -1);
        REQUIRE(ivf_param->ivf_partition_strategy_parameter->GetKMeansIterCount() == 25);
    }

    SECTION("GNO-IMI keeps its historical default of 30") {
        auto external_param = vsag::JsonType::Parse(R"({
            "partition_strategy_type": "gno_imi",
            "first_order_buckets_count": 4,
            "second_order_buckets_count": 4
        })");
        auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
        auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);
        REQUIRE(ivf_param != nullptr);
        REQUIRE(ivf_param->ivf_partition_strategy_parameter->GetKMeansIterCount() == 30);
    }

    SECTION("explicit value overrides the default for both strategies") {
        auto external_param = vsag::JsonType::Parse(R"({
            "partition_strategy_type": "ivf",
            "kmeans_iter_count": 7
        })");
        auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
        auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);
        REQUIRE(ivf_param != nullptr);
        REQUIRE(ivf_param->ivf_partition_strategy_parameter->kmeans_iter_count == 7);
        REQUIRE(ivf_param->ivf_partition_strategy_parameter->GetKMeansIterCount() == 7);

        auto gnoimi_param = vsag::JsonType::Parse(R"({
            "partition_strategy_type": "gno_imi",
            "kmeans_iter_count": 7,
            "first_order_buckets_count": 4,
            "second_order_buckets_count": 4
        })");
        auto gnoimi_mapped = vsag::IVF::CheckAndMappingExternalParam(gnoimi_param, common_param);
        auto gnoimi_ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(gnoimi_mapped);
        REQUIRE(gnoimi_ivf_param != nullptr);
        REQUIRE(gnoimi_ivf_param->ivf_partition_strategy_parameter->GetKMeansIterCount() == 7);
    }

    SECTION("rejects non-positive values") {
        auto zero_param = vsag::JsonType::Parse(R"({
            "partition_strategy_type": "ivf",
            "kmeans_iter_count": 0
        })");
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(zero_param, common_param));

        auto negative_param = vsag::JsonType::Parse(R"({
            "partition_strategy_type": "ivf",
            "kmeans_iter_count": -3
        })");
        REQUIRE_THROWS(vsag::IVF::CheckAndMappingExternalParam(negative_param, common_param));
    }
}

TEST_CASE("IVF kmeans_iter_count survives JSON round-trip", "[ut][IVFParameter]") {
    // FromJson() reads ivf_train_type and partition_strategy_type unconditionally, so the
    // payloads below carry both keys exactly as build_default_ivf_param() produces them.
    SECTION("explicit value is preserved") {
        auto json = vsag::JsonType::Parse(R"({
            "ivf_train_type": "kmeans",
            "partition_strategy_type": "ivf",
            "kmeans_iter_count": 12
        })");
        auto param = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        param->FromJson(json);
        REQUIRE(param->GetKMeansIterCount() == 12);

        auto dumped = param->ToJson();
        REQUIRE(dumped[vsag::IVF_KMEANS_ITER_COUNT_KEY].GetInt() == 12);

        auto reloaded = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        reloaded->FromJson(dumped);
        REQUIRE(reloaded->GetKMeansIterCount() == 12);
    }

    SECTION("unset value is dumped as the resolved per-strategy default") {
        // An unset value must serialize as a concrete number so that a reload does not
        // silently re-derive a different default.
        auto unset_json = vsag::JsonType::Parse(R"({
            "ivf_train_type": "kmeans",
            "partition_strategy_type": "ivf"
        })");
        auto unset_param = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        unset_param->FromJson(unset_json);
        REQUIRE(unset_param->kmeans_iter_count == -1);
        REQUIRE(unset_param->ToJson()[vsag::IVF_KMEANS_ITER_COUNT_KEY].GetInt() == 25);

        auto gnoimi_param = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        // Direct FromJson() input nests the GNO-IMI parameters under "gno_imi"; the
        // top-level first_order_buckets_count form is only used by the external mapper.
        gnoimi_param->FromJson(vsag::JsonType::Parse(R"({
            "ivf_train_type": "kmeans",
            "partition_strategy_type": "gno_imi",
            "gno_imi": {
                "first_order_buckets_count": 4,
                "second_order_buckets_count": 4
            }
        })"));
        REQUIRE(gnoimi_param->ToJson()[vsag::IVF_KMEANS_ITER_COUNT_KEY].GetInt() == 30);
    }

    SECTION("configured value survives a full IVFParameter round-trip") {
        auto external_param = vsag::JsonType::Parse(R"({
            "partition_strategy_type": "ivf",
            "kmeans_iter_count": 9
        })");
        vsag::IndexCommonParam common_param;
        common_param.dim_ = 64;
        common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
        auto param = vsag::IVF::CheckAndMappingExternalParam(external_param, common_param);
        auto ivf_param = std::dynamic_pointer_cast<vsag::IVFParameter>(param);
        REQUIRE(ivf_param != nullptr);
        REQUIRE(ivf_param->ivf_partition_strategy_parameter->GetKMeansIterCount() == 9);
        REQUIRE(
            ivf_param->ivf_partition_strategy_parameter->ToJson()[vsag::IVF_KMEANS_ITER_COUNT_KEY]
                .GetInt() == 9);
    }
}

TEST_CASE("IVF kmeans_iter_count participates in compatibility checks", "[ut][IVFParameter]") {
    const auto make_param = [](const std::string& extra) {
        auto param = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        param->FromJson(vsag::JsonType::Parse(fmt::format(
            R"({{"ivf_train_type": "kmeans", "partition_strategy_type": "ivf"{}}})", extra)));
        return param;
    };

    SECTION("a different explicit value is rejected") {
        auto left = make_param(R"(, "kmeans_iter_count": 10)");
        auto right = make_param(R"(, "kmeans_iter_count": 40)");
        REQUIRE(left->GetKMeansIterCount() == 10);
        REQUIRE(right->GetKMeansIterCount() == 40);
        REQUIRE_FALSE(left->CheckCompatibility(right));
        REQUIRE_FALSE(right->CheckCompatibility(left));
    }

    SECTION("the same explicit value is accepted") {
        auto left = make_param(R"(, "kmeans_iter_count": 10)");
        auto right = make_param(R"(, "kmeans_iter_count": 10)");
        REQUIRE(left->CheckCompatibility(right));
    }

    SECTION("an unset reader matches an index stored with the strategy default") {
        // ToJson() persists the resolved value, so a reader that never set the key must still
        // be compatible with an index trained under the 25-iteration default.
        auto reader = make_param("");
        auto stored = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        stored->FromJson(reader->ToJson());
        REQUIRE(reader->kmeans_iter_count == -1);
        REQUIRE(stored->kmeans_iter_count == 25);
        REQUIRE(reader->CheckCompatibility(stored));
        REQUIRE(stored->CheckCompatibility(reader));
    }

    SECTION("an unset reader matches a GNO-IMI index stored with its own default") {
        auto gnoimi_json = vsag::JsonType::Parse(R"({
            "ivf_train_type": "kmeans",
            "partition_strategy_type": "gno_imi",
            "gno_imi": {
                "first_order_buckets_count": 4,
                "second_order_buckets_count": 4
            }
        })");
        auto reader = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        reader->FromJson(gnoimi_json);
        REQUIRE(reader->kmeans_iter_count == -1);

        auto stored = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        stored->FromJson(reader->ToJson());
        REQUIRE(stored->kmeans_iter_count == 30);
        REQUIRE(reader->CheckCompatibility(stored));
        REQUIRE(stored->CheckCompatibility(reader));
    }
}

TEST_CASE("IVF maps SAQ parameters", "[ut][IVFParameter][SAQ]") {
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "saq",
        "saq_avg_bits": 5,
        "saq_segment_count": 2,
        "saq_random_rotation": false,
        "buckets_count": 8
    })");

    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    auto mapped = vsag::IVF::CheckAndMappingExternalParam(param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::IVFParameter>(mapped);

    REQUIRE(typed_param != nullptr);
    const auto bucket_json = typed_param->bucket_param->ToJson();
    const auto quantization = bucket_json["quantization_params"];
    REQUIRE(quantization["type"].GetString() == std::string("saq"));
    REQUIRE(quantization["saq_avg_bits"].GetFloat() == 5.0F);
    REQUIRE(quantization["saq_segment_count"].GetUint64() == 2);
    REQUIRE_FALSE(quantization["saq_random_rotation"].GetBool());
}

TEST_CASE("IVF e_means training parameters", "[ut][IVFParameter]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 64;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    SECTION("external params map to the partition strategy") {
        auto external_param = vsag::JsonType::Parse(R"({
            "ivf_train_type": "e_means",
            "e_means_epochs": 5
        })");
        auto mapped = std::dynamic_pointer_cast<vsag::IVFParameter>(
            vsag::IVF::CheckAndMappingExternalParam(external_param, common_param));
        REQUIRE(mapped != nullptr);
        auto param = mapped->ivf_partition_strategy_parameter;
        REQUIRE(param->partition_train_type == vsag::IVFNearestPartitionTrainerType::EMeansTrainer);
        REQUIRE(param->e_means_epochs == 5);

        auto reloaded = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        reloaded->FromJson(param->ToJson());
        REQUIRE(reloaded->partition_train_type ==
                vsag::IVFNearestPartitionTrainerType::EMeansTrainer);
        REQUIRE(reloaded->e_means_epochs == 5);
    }

    SECTION("epochs default and validation") {
        auto param = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        param->FromJson(vsag::JsonType::Parse(R"({
            "ivf_train_type": "e_means",
            "partition_strategy_type": "ivf"
        })"));
        REQUIRE(param->e_means_epochs == vsag::DEFAULT_IVF_E_MEANS_EPOCHS);

        auto bad = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        REQUIRE_THROWS(bad->FromJson(vsag::JsonType::Parse(R"({
            "ivf_train_type": "e_means",
            "partition_strategy_type": "ivf",
            "e_means_epochs": 0
        })")));
    }

    SECTION("epochs outside int32 range are rejected") {
        auto param = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        REQUIRE_THROWS(param->FromJson(vsag::JsonType::Parse(R"({
            "ivf_train_type": "e_means",
            "partition_strategy_type": "ivf",
            "e_means_epochs": -2147483649
        })")));
    }

    SECTION("epochs participate in compatibility") {
        auto a = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        auto b = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        auto json = vsag::JsonType::Parse(R"({
            "ivf_train_type": "e_means",
            "partition_strategy_type": "ivf",
            "e_means_epochs": 5
        })");
        a->FromJson(json);
        b->FromJson(json);
        REQUIRE(a->CheckCompatibility(b));
        b->e_means_epochs = 7;
        REQUIRE_FALSE(a->CheckCompatibility(b));
    }

    SECTION("e_means is rejected for gno_imi") {
        auto param = std::make_shared<vsag::IVFPartitionStrategyParameters>();
        REQUIRE_THROWS(param->FromJson(vsag::JsonType::Parse(R"({
            "ivf_train_type": "e_means",
            "partition_strategy_type": "gno_imi",
            "gno_imi": {
                "first_order_buckets_count": 4,
                "second_order_buckets_count": 4
            }
        })")));
    }
}

namespace {

struct StreamingBlockRecord {
    vsag::StreamBlockHeader header;
    std::string payload;
};

struct ParsedStreamingData {
    vsag::MetadataPtr metadata;
    std::vector<StreamingBlockRecord> blocks;
};

ParsedStreamingData
parse_ivf_streaming_bytes(const std::string& bytes) {
    std::istringstream iss(bytes);
    vsag::IOStreamReader reader(iss);
    ParsedStreamingData parsed;
    parsed.metadata = vsag::StreamHeader::Read(reader);
    while (true) {
        auto header = vsag::StreamBlockHeader::Read(reader);
        if (header.IsSectionEnd()) {
            break;
        }
        std::string payload(header.value_len, '\0');
        if (header.value_len > 0) {
            reader.Read(payload.data(), header.value_len);
        }
        parsed.blocks.push_back({header, std::move(payload)});
    }
    return parsed;
}

std::string
encode_ivf_streaming_bytes(const ParsedStreamingData& data) {
    std::ostringstream oss;
    vsag::IOStreamWriter writer(oss);
    vsag::StreamHeader::Write(writer, data.metadata);
    for (const auto& block : data.blocks) {
        auto header = block.header;
        header.value_len = block.payload.size();
        header.payload_checksum = vsag::StreamHeader::CalculateChecksum(block.payload);
        vsag::StreamBlockHeader::Write(writer, header);
        if (not block.payload.empty()) {
            writer.Write(block.payload.data(), block.payload.size());
        }
    }
    vsag::StreamBlockHeader::WriteSectionEnd(writer);
    return oss.str();
}

vsag::IndexCommonParam
make_ivf_coverage_common_param(int64_t dim = 16) {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    return common_param;
}

std::shared_ptr<vsag::IVFParameter>
make_ivf_coverage_param(const IVFDefaultParam& cfg, int64_t graph_build_threshold = 0) {
    auto json = vsag::JsonType::Parse(generate_ivf_param(cfg));
    if (graph_build_threshold > 0) {
        json[vsag::GRAPH_BUILD_THRESHOLD_KEY].SetInt(graph_build_threshold);
    }
    auto param = std::make_shared<vsag::IVFParameter>();
    param->FromJson(json);
    param->ivf_partition_strategy_parameter->use_route_graph = false;
    return param;
}

vsag::DatasetPtr
make_ivf_coverage_dataset(int64_t count,
                          int64_t dim,
                          std::vector<float>& vectors,
                          std::vector<int64_t>& ids) {
    vectors.resize(static_cast<uint64_t>(count * dim));
    ids.resize(static_cast<uint64_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        ids[static_cast<uint64_t>(i)] = i;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[static_cast<uint64_t>(i * dim + d)] =
                static_cast<float>((i * 7 + d * 3) % 29) * 0.1F + 0.05F;
        }
    }
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(dim)
        ->Ids(ids.data())
        ->Float32Vectors(vectors.data())
        ->Owner(false);
}

std::string
serialize_graph_bytes(const vsag::GraphInterfacePtr& graph) {
    std::ostringstream oss;
    vsag::IOStreamWriter writer(oss);
    graph->Serialize(writer);
    return oss.str();
}

std::string
make_footer_bucket_graphs_payload(
    int64_t threshold,
    const std::string& graph_param_json,
    const std::vector<std::pair<vsag::BucketIdType, std::string>>& graphs) {
    std::ostringstream oss;
    vsag::IOStreamWriter writer(oss);
    vsag::StreamWriter::WriteObj(writer, threshold);
    vsag::StreamWriter::WriteString(writer, graph_param_json);
    const auto graph_count = static_cast<int64_t>(graphs.size());
    vsag::StreamWriter::WriteObj(writer, graph_count);
    for (const auto& [bid, graph_bytes] : graphs) {
        vsag::StreamWriter::WriteObj(writer, bid);
        writer.Write(graph_bytes.data(), graph_bytes.size());
    }
    return oss.str();
}

std::string
make_streaming_bucket_graphs_payload(
    int64_t threshold,
    const std::string& graph_param_json,
    uint64_t declared_graph_count,
    const std::vector<std::pair<vsag::BucketIdType, std::string>>& graphs) {
    std::ostringstream oss;
    vsag::IOStreamWriter writer(oss);
    vsag::StreamWriter::WriteObj(writer, threshold);
    vsag::StreamWriter::WriteString(writer, graph_param_json);
    vsag::StreamWriter::WriteObj(writer, declared_graph_count);
    for (const auto& [bid, graph_bytes] : graphs) {
        bool has_graph = true;
        vsag::StreamWriter::WriteObj(writer, has_graph);
        vsag::StreamWriter::WriteObj(writer, bid);
        writer.Write(graph_bytes.data(), graph_bytes.size());
    }
    return oss.str();
}

class BucketPredicateFilter final : public vsag::Filter {
public:
    explicit BucketPredicateFilter(std::function<bool(int64_t)> pred) : pred_(std::move(pred)) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return pred_(id);
    }

private:
    std::function<bool(int64_t)> pred_;
};

class BucketPredicateExecutor final : public vsag::Executor {
public:
    BucketPredicateExecutor(vsag::Allocator* allocator, std::function<bool(int64_t)> pred)
        : BucketPredicateExecutor(allocator,
                                  vsag::AttributeInvertedInterface::MakeInstance(allocator, false),
                                  std::move(pred)) {
    }

    vsag::Filter*
    Run(vsag::BucketIdType /*bucket_id*/) override {
        return &owned_filter_;
    }

private:
    BucketPredicateExecutor(vsag::Allocator* allocator,
                            vsag::AttrInvertedInterfacePtr attr_index,
                            std::function<bool(int64_t)> pred)
        : vsag::Executor(allocator, nullptr, attr_index),
          owned_attr_index_(std::move(attr_index)),
          owned_filter_(std::move(pred)) {
    }

    vsag::AttrInvertedInterfacePtr owned_attr_index_;
    BucketPredicateFilter owned_filter_;
};

}  // namespace

TEST_CASE("IVF serialization covers streaming, legacy v0.14, footer, and reader_io errors",
          "[ut][ivf][coverage]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 16;
    auto common_param = make_ivf_coverage_common_param(dim);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto dataset = make_ivf_coverage_dataset(count, dim, vectors, ids);

    IVFDefaultParam cfg;
    cfg.bucket_quantization_type = "fp32";
    cfg.buckets_count = 2;
    cfg.use_residual = false;
    cfg.use_reorder = true;
    cfg.use_attribute_filter = true;
    cfg.ivf_train_type = "random";

    // High threshold ensures no bucket has a fresh graph -> covers has_any_fresh_bucket_graph false.
    auto param = make_ivf_coverage_param(cfg, 100);
    vsag::IVF index(param, common_param);
    REQUIRE(index.Build(dataset).empty());

    // Footer serialize and streaming serialize.
    std::ostringstream footer_out;
    {
        vsag::IOStreamWriter writer(footer_out);
        index.Serialize(writer);
    }
    const std::string footer_bytes = footer_out.str();

    std::ostringstream stream_out;
    index.SerializeStreaming(stream_out);
    const std::string stream_bytes = stream_out.str();

    SECTION("streaming round-trip with attribute filter and incompatibility errors") {
        vsag::IVF restored(param, common_param);
        std::istringstream in(stream_bytes);
        REQUIRE_NOTHROW(restored.DeserializeStreaming(in));
        REQUIRE(restored.GetNumElements() == count);

        IVFDefaultParam mismatch_cfg = cfg;
        mismatch_cfg.buckets_count = 3;
        vsag::IVF mismatch_index(make_ivf_coverage_param(mismatch_cfg), common_param);
        std::istringstream mismatch_stream(stream_bytes);
        REQUIRE_THROWS_AS(mismatch_index.DeserializeStreaming(mismatch_stream),
                          vsag::VsagException);

        std::istringstream mismatch_footer(footer_bytes);
        vsag::IOStreamReader mismatch_footer_reader(mismatch_footer);
        REQUIRE_THROWS_AS(mismatch_index.Deserialize(mismatch_footer_reader), vsag::VsagException);
    }

    SECTION("streaming missing attribute filter block and unsupported block versions") {
        auto parsed = parse_ivf_streaming_bytes(stream_bytes);

        // Missing attribute filter block.
        ParsedStreamingData no_attr = parsed;
        no_attr.blocks.erase(
            std::remove_if(no_attr.blocks.begin(),
                           no_attr.blocks.end(),
                           [](const StreamingBlockRecord& rec) {
                               return rec.header.tag ==
                                      static_cast<uint32_t>(
                                          vsag::StreamSerializationTag::ATTRIBUTE_FILTER);
                           }),
            no_attr.blocks.end());
        vsag::IVF missing_attr_idx(param, common_param);
        std::istringstream no_attr_in(encode_ivf_streaming_bytes(no_attr));
        REQUIRE_THROWS_AS(missing_attr_idx.DeserializeStreaming(no_attr_in), vsag::VsagException);

        // Critical block with unsupported version throws.
        ParsedStreamingData bad_crit = parsed;
        bad_crit.blocks[0].header.block_version = 999;
        bad_crit.blocks[0].header.flags = vsag::StreamBlockHeader::kCriticalFlag;
        vsag::IVF bad_crit_idx(param, common_param);
        std::istringstream bad_crit_in(encode_ivf_streaming_bytes(bad_crit));
        REQUIRE_THROWS_AS(bad_crit_idx.DeserializeStreaming(bad_crit_in), vsag::VsagException);

        // Non-critical block with unsupported version is skipped cleanly.
        ParsedStreamingData skip_noncrit = parsed;
        StreamingBlockRecord extra;
        extra.header.tag = static_cast<uint32_t>(vsag::StreamSerializationTag::IVF_BUCKET_GRAPH);
        extra.header.block_version = 999;
        extra.header.flags = 0;
        extra.payload = "skip";
        skip_noncrit.blocks.push_back(extra);
        vsag::IVF skip_idx(param, common_param);
        std::istringstream skip_in(encode_ivf_streaming_bytes(skip_noncrit));
        REQUIRE_NOTHROW(skip_idx.DeserializeStreaming(skip_in));
        REQUIRE(skip_idx.GetNumElements() == count);
    }

    SECTION("streaming reader_io precise_codes validates precise_reader presence and non-null") {
        IVFDefaultParam reader_cfg = cfg;
        reader_cfg.precise_codes_io_type = "reader_io";
        auto reader_param = make_ivf_coverage_param(reader_cfg);

        // Missing LoadParameters (load_parameters == nullptr).
        vsag::IVF reader_idx1(reader_param, common_param);
        std::istringstream in1(stream_bytes);
        REQUIRE_THROWS_AS(reader_idx1.DeserializeStreaming(in1), vsag::VsagException);

        // LoadParameters with null precise_reader.
        vsag::IVF reader_idx2(reader_param, common_param);
        std::istringstream in2(stream_bytes);
        vsag::IOStreamReader stream_reader(in2);
        auto metadata = vsag::StreamHeader::Read(stream_reader);
        vsag::LoadParameters load_params;
        load_params.SetReader("precise_reader", nullptr);
        REQUIRE_THROWS_AS(reader_idx2.LoadStreamingBody(stream_reader, metadata, load_params),
                          vsag::VsagException);
    }

    SECTION("empty footer and legacy v0.14 format without footer") {
        // Empty index footer returns early.
        auto empty_meta = std::make_shared<vsag::Metadata>();
        empty_meta->SetEmptyIndex(true);
        std::ostringstream empty_oss;
        {
            vsag::IOStreamWriter w(empty_oss);
            vsag::Footer empty_footer(empty_meta);
            empty_footer.Write(w);
        }
        std::istringstream empty_iss(empty_oss.str());
        vsag::IOStreamReader empty_reader(empty_iss);
        vsag::IVF empty_idx(param, common_param);
        REQUIRE_NOTHROW(empty_idx.Deserialize(empty_reader));

        // Reconstruct a v0.14 (footer-less) stream from the datacell slices in footer_bytes.
        std::istringstream footer_iss(footer_bytes);
        vsag::IOStreamReader footer_reader(footer_iss);
        auto parsed_footer = vsag::Footer::Parse(footer_reader);
        REQUIRE(parsed_footer != nullptr);
        auto meta = parsed_footer->GetMetadata();
        auto offsets = meta->Get(vsag::DATACELL_OFFSETS);
        auto sizes = meta->Get(vsag::DATACELL_SIZES);

        std::ostringstream v014_oss;
        {
            vsag::IOStreamWriter w(v014_oss);
            int64_t total_elems = count;
            bool use_reorder = true;
            bool is_trained = true;
            vsag::StreamWriter::WriteObj(w, total_elems);
            vsag::StreamWriter::WriteObj(w, use_reorder);
            vsag::StreamWriter::WriteObj(w, is_trained);
            for (const char* name : {"bucket",
                                     "partition_strategy",
                                     "label_table",
                                     "reorder_codes",
                                     "attr_filter_index"}) {
                const auto off = static_cast<uint64_t>(offsets[name].GetInt());
                const auto sz = static_cast<uint64_t>(sizes[name].GetInt());
                w.Write(footer_bytes.data() + off, sz);
            }
        }
        std::istringstream v014_iss(v014_oss.str());
        vsag::IOStreamReader v014_reader(v014_iss);
        vsag::IVF v014_idx(param, common_param);
        REQUIRE_NOTHROW(v014_idx.Deserialize(v014_reader));
        REQUIRE(v014_idx.GetNumElements() == count);
    }

    SECTION("precise_bucket rejects missing INDEX_PARAM and legacy v0.14 format") {
        IVFDefaultParam pb_cfg = cfg;
        pb_cfg.precise_codes_layout = "bucket";
        pb_cfg.use_attribute_filter = false;
        auto pb_param = make_ivf_coverage_param(pb_cfg);
        vsag::IVF pb_index(pb_param, common_param);
        REQUIRE(pb_index.Build(dataset).empty());

        // Legacy v0.14 (no footer) rejected when precise_bucket_ != nullptr.
        std::string raw_no_footer(64, '\0');
        std::istringstream legacy_iss(raw_no_footer);
        vsag::IOStreamReader legacy_reader(legacy_iss);
        vsag::IVF pb_target1(pb_param, common_param);
        REQUIRE_THROWS_AS(pb_target1.Deserialize(legacy_reader), vsag::VsagException);

        // Footer without INDEX_PARAM rejected when precise_bucket_ != nullptr.
        std::ostringstream pb_footer_oss;
        {
            vsag::IOStreamWriter w(pb_footer_oss);
            pb_index.Serialize(w);
        }
        const std::string pb_footer_bytes = pb_footer_oss.str();
        std::istringstream pb_iss(pb_footer_bytes);
        vsag::IOStreamReader pb_reader(pb_iss);
        auto parsed_footer = vsag::Footer::Parse(pb_reader);
        REQUIRE(parsed_footer != nullptr);
        auto meta = parsed_footer->GetMetadata();
        auto basic_info = meta->Get(vsag::BASIC_INFO);
        basic_info.Erase(vsag::INDEX_PARAM);
        meta->Set(vsag::BASIC_INFO, basic_info);

        std::ostringstream patched_footer_oss;
        {
            vsag::IOStreamWriter w(patched_footer_oss);
            const auto body_len = pb_footer_bytes.size() - parsed_footer->Length();
            w.Write(pb_footer_bytes.data(), body_len);
            vsag::Footer new_footer(meta);
            new_footer.Write(w);
        }
        std::istringstream patched_iss(patched_footer_oss.str());
        vsag::IOStreamReader patched_reader(patched_iss);
        vsag::IVF pb_target2(pb_param, common_param);
        REQUIRE_THROWS_AS(pb_target2.Deserialize(patched_reader), vsag::VsagException);

        // Streaming without INDEX_PARAM rejected when precise_bucket_ != nullptr.
        std::ostringstream pb_stream_oss;
        pb_index.SerializeStreaming(pb_stream_oss);
        auto parsed_stream = parse_ivf_streaming_bytes(pb_stream_oss.str());
        auto stream_basic = parsed_stream.metadata->Get(vsag::BASIC_INFO);
        stream_basic.Erase(vsag::INDEX_PARAM);
        parsed_stream.metadata->Set(vsag::BASIC_INFO, stream_basic);
        std::istringstream bad_stream_iss(encode_ivf_streaming_bytes(parsed_stream));
        vsag::IVF pb_target3(pb_param, common_param);
        REQUIRE_THROWS_AS(pb_target3.DeserializeStreaming(bad_stream_iss), vsag::VsagException);
    }
}

TEST_CASE("IVF bucket graph serialization rejects corrupt parameters and graph payloads",
          "[ut][ivf][coverage]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 12;
    auto common_param = make_ivf_coverage_common_param(dim);
    std::vector<float> vectors;
    std::vector<int64_t> ids;
    auto dataset = make_ivf_coverage_dataset(count, dim, vectors, ids);

    IVFDefaultParam cfg;
    cfg.bucket_quantization_type = "fp32";
    cfg.buckets_count = 1;
    cfg.use_residual = false;
    cfg.use_reorder = false;
    cfg.use_attribute_filter = false;
    cfg.ivf_train_type = "random";

    auto param = make_ivf_coverage_param(cfg, 4);
    vsag::IVF index(param, common_param);
    REQUIRE(index.Build(dataset).empty());
    index.RebuildBucketGraphs();

    std::ostringstream footer_oss;
    {
        vsag::IOStreamWriter w(footer_oss);
        index.Serialize(w);
    }
    const std::string footer_bytes = footer_oss.str();

    std::ostringstream stream_oss;
    index.SerializeStreaming(stream_oss);
    const auto parsed_stream = parse_ivf_streaming_bytes(stream_oss.str());

    // Helper to build a valid GraphInterface with customizable degree/count/neighbors.
    auto make_graph = [&](uint32_t max_degree,
                          vsag::InnerIdType total_nodes,
                          const std::vector<vsag::InnerIdType>& node0_nbrs,
                          uint32_t override_max_degree = 0) {
        auto gp = std::make_shared<vsag::GraphDataCellParameter>();
        gp->io_parameter_ = std::make_shared<vsag::MemoryIOParameter>();
        gp->max_degree_ = max_degree;
        gp->support_remove_ = false;
        gp->init_max_capacity_ = total_nodes;
        auto g = vsag::GraphInterface::MakeInstance(gp, common_param);
        g->Resize(total_nodes);
        g->SetTotalCount(total_nodes);
        vsag::Vector<vsag::InnerIdType> empty_nbrs(common_param.allocator_.get());
        for (vsag::InnerIdType nid = 0; nid < total_nodes; ++nid) {
            g->InsertNeighborsById(nid, empty_nbrs);
        }
        if (not node0_nbrs.empty()) {
            vsag::Vector<vsag::InnerIdType> nbrs(
                node0_nbrs.begin(), node0_nbrs.end(), common_param.allocator_.get());
            g->InsertNeighborsById(0, nbrs);
        }
        if (override_max_degree > 0) {
            g->SetMaximumDegree(override_max_degree);
        }
        return serialize_graph_bytes(g);
    };

    const std::string valid_graph_param =
        R"({"graph_storage_type":"flat","io_params":{"type":"memory_io"},"max_degree":4,"support_remove":false})";

    // Helper to patch footer bytes with a custom bucket_graphs payload and test Deserialize.
    auto check_footer_graph_error = [&](const std::string& bad_graph_payload) {
        std::istringstream iss(footer_bytes);
        vsag::IOStreamReader reader(iss);
        auto parsed_footer = vsag::Footer::Parse(reader);
        REQUIRE(parsed_footer != nullptr);
        auto meta = parsed_footer->GetMetadata();
        auto offsets = meta->Get(vsag::DATACELL_OFFSETS);
        auto sizes = meta->Get(vsag::DATACELL_SIZES);
        const uint64_t body_len = footer_bytes.size() - parsed_footer->Length();
        offsets["bucket_graphs"].SetInt(static_cast<int64_t>(body_len));
        sizes["bucket_graphs"].SetInt(static_cast<int64_t>(bad_graph_payload.size()));
        meta->Set(vsag::DATACELL_OFFSETS, offsets);
        meta->Set(vsag::DATACELL_SIZES, sizes);

        std::ostringstream patched;
        {
            vsag::IOStreamWriter w(patched);
            w.Write(footer_bytes.data(), body_len);
            w.Write(bad_graph_payload.data(), bad_graph_payload.size());
            vsag::Footer new_footer(meta);
            new_footer.Write(w);
        }
        std::istringstream patched_iss(patched.str());
        vsag::IOStreamReader patched_reader(patched_iss);
        vsag::IVF target(param, common_param);
        REQUIRE_THROWS_AS(target.Deserialize(patched_reader), vsag::VsagException);
    };

    // Helper to patch streaming IVF_BUCKET_GRAPH payload and test DeserializeStreaming.
    auto check_stream_graph_error = [&](const std::string& bad_graph_payload) {
        ParsedStreamingData modified = parsed_stream;
        bool replaced = false;
        for (auto& blk : modified.blocks) {
            if (blk.header.tag ==
                static_cast<uint32_t>(vsag::StreamSerializationTag::IVF_BUCKET_GRAPH)) {
                blk.payload = bad_graph_payload;
                replaced = true;
            }
        }
        REQUIRE(replaced);
        std::istringstream iss(encode_ivf_streaming_bytes(modified));
        vsag::IVF target(param, common_param);
        REQUIRE_THROWS_AS(target.DeserializeStreaming(iss), vsag::VsagException);
    };

    // 1. Invalid graph_param JSON variants (covers get_ivf_graph_param lines 44, 51, 57).
    check_footer_graph_error(
        make_footer_bucket_graphs_payload(4, R"({"graph_storage_type":"invalid"})", {}));
    check_footer_graph_error(make_footer_bucket_graphs_payload(
        4,
        R"({"graph_storage_type":"flat","io_params":{"type":"memory_io"},"max_degree":4,"support_remove":true})",
        {}));
    check_footer_graph_error(make_footer_bucket_graphs_payload(
        4,
        R"({"graph_storage_type":"flat","io_params":{"type":"mmap_io","file_path":"/tmp/ivf_graph_bad_io"},"max_degree":4,"support_remove":false})",
        {}));

    // 2. Streaming graph_count > bucket_count (lines 433, 435).
    check_stream_graph_error(make_streaming_bucket_graphs_payload(4, valid_graph_param, 5, {}));

    // 3. Corrupt total count != expected bucket size (lines 453 and 629).
    const std::string bad_total_graph = make_graph(4, 2, {1});
    check_footer_graph_error(
        make_footer_bucket_graphs_payload(4, valid_graph_param, {{0, bad_total_graph}}));
    check_stream_graph_error(
        make_streaming_bucket_graphs_payload(4, valid_graph_param, 1, {{0, bad_total_graph}}));

    // 4. Corrupt neighbor count > maximum degree (lines 459 and 635).
    const std::string bad_degree_graph = make_graph(4, count, {1, 2, 3}, 2);
    check_footer_graph_error(
        make_footer_bucket_graphs_payload(4, valid_graph_param, {{0, bad_degree_graph}}));
    check_stream_graph_error(
        make_streaming_bucket_graphs_payload(4, valid_graph_param, 1, {{0, bad_degree_graph}}));
}

TEST_CASE("RaBitQSplitBucketSearcher covers fallback stats, executors, filters, and range search",
          "[ut][ivf][coverage]") {
    constexpr int64_t dim = 4;
    auto common_param = make_ivf_coverage_common_param(dim);
    auto* alloc = common_param.allocator_.get();

    auto bucket_param = std::make_shared<vsag::BucketDataCellParameter>();
    bucket_param->buckets_count = 1;
    bucket_param->io_parameter = std::make_shared<vsag::MemoryIOParameter>();
    bucket_param->quantizer_parameter = std::make_shared<vsag::FP32QuantizerParameter>();
    auto bucket = vsag::BucketInterface::MakeInstance(bucket_param, common_param);
    REQUIRE(bucket != nullptr);
    REQUIRE_FALSE(bucket->SupportSplitCodeStorage());

    const float train_vec[dim] = {0.0F, 0.0F, 0.0F, 0.0F};
    bucket->Train(train_vec, 1);

    // Leave offset 0 as a hole (InnerIdType::max()) and populate offsets 1..6.
    const float vecs[6][dim] = {
        {0.5F, 0.0F, 0.0F, 0.0F},
        {1.0F, 0.0F, 0.0F, 0.0F},
        {1.5F, 0.0F, 0.0F, 0.0F},
        {2.0F, 0.0F, 0.0F, 0.0F},
        {10.0F, 0.0F, 0.0F, 0.0F},
        {std::numeric_limits<float>::quiet_NaN(), 0.0F, 0.0F, 0.0F},
    };
    for (vsag::InnerIdType i = 0; i < 6; ++i) {
        bucket->InsertVectorWithOffset(vecs[i], 0, i + 1, i + 1);
    }

    const float query[dim] = {0.0F, 0.0F, 0.0F, 0.0F};
    auto computer = bucket->FactoryComputer(query);
    vsag::RaBitQSplitBucketSearcher searcher;
    vsag::Vector<float> dist_buf(alloc);
    vsag::Vector<vsag::InnerIdType> scanned_ids(alloc);

    SECTION("KNN fast path skips holes and records fallback approximate distance stats") {
        vsag::SearchStatistics stats;
        vsag::QueryContext qctx;
        qctx.alloc = alloc;
        qctx.stats = &stats;

        vsag::InnerSearchParam param;
        param.search_mode = vsag::KNN_SEARCH;
        param.enable_reorder = false;
        param.query_context = &qctx;

        vsag::DistHeapPtr heap = std::make_shared<vsag::StandardHeap<true, false>>(alloc, -1);
        searcher.Search(0, bucket, computer, param, 0, 2, 1, heap, dist_buf, scanned_ids, nullptr);
        REQUIRE(heap->Size() == 2);
        REQUIRE(stats.distance_evaluations.load() > 0);
    }

    SECTION("KNN filtered path covers executor, distance_threshold, and reasoning rejections") {
        vsag::ReasoningContext reasoning_ctx(alloc);
        auto attr_exec = std::make_shared<BucketPredicateExecutor>(
            alloc, [](int64_t offset) { return offset != 2; });
        auto id_filter = std::make_shared<BucketPredicateFilter>(
            [](int64_t origin_id) { return origin_id != 3; });

        vsag::InnerSearchParam param;
        param.search_mode = vsag::KNN_SEARCH;
        param.enable_reorder = false;
        param.distance_threshold = 5.0F;
        param.is_inner_id_allowed = id_filter;
        param.executors.push_back(attr_exec);

        vsag::DistHeapPtr heap = std::make_shared<vsag::StandardHeap<true, false>>(alloc, -1);
        searcher.Search(
            0, bucket, computer, param, 0, 1, 1, heap, dist_buf, scanned_ids, &reasoning_ctx);
        REQUIRE(heap->Size() == 1);
        REQUIRE(heap->Top().second == 1);
    }

    SECTION("RANGE_SEARCH covers holes, executor, id filter, eviction, and reasoning") {
        vsag::ReasoningContext reasoning_ctx(alloc);
        auto attr_exec = std::make_shared<BucketPredicateExecutor>(
            alloc, [](int64_t offset) { return offset != 2; });
        auto id_filter = std::make_shared<BucketPredicateFilter>(
            [](int64_t origin_id) { return origin_id != 3; });

        vsag::InnerSearchParam param;
        param.search_mode = vsag::RANGE_SEARCH;
        param.radius = 5.0F;
        param.is_inner_id_allowed = id_filter;
        param.executors.push_back(attr_exec);

        // Push offset 4 (dist=4.0) before offset 1 (dist=0.25) by pre-filling or using topk=1:
        // offset 1 is pushed first (size=1, cur_heap_top=0.25), so let's test topk=1 with radius=5
        // and a second search where offset 1 is larger than offset 4 so eviction triggers!
        const float query_near_four[dim] = {2.0F, 0.0F, 0.0F, 0.0F};
        auto comp_near_four = bucket->FactoryComputer(query_near_four);
        vsag::DistHeapPtr heap = std::make_shared<vsag::StandardHeap<true, false>>(alloc, -1);
        searcher.Search(
            0, bucket, comp_near_four, param, 0, 1, 1, heap, dist_buf, scanned_ids, &reasoning_ctx);
        REQUIRE(heap->Size() == 1);
        REQUIRE(heap->Top().second == 4);
    }
}

TEST_CASE("IVF graph parameter bounds", "[ut][ivf_global_graph]") {
    auto json = vsag::JsonType::Parse(R"({"ivf":{"scan_buckets_count":1}})");
    REQUIRE(vsag::IVFSearchParameters::FromJson(json.Dump()).graph_score_budget == 0);
    auto budget = json["ivf"]["graph_score_budget"];
    for (int64_t value : {0LL, 2147483648LL, 4294967295LL}) {
        budget.SetInt64(value);
        REQUIRE(vsag::IVFSearchParameters::FromJson(json.Dump()).graph_score_budget ==
                static_cast<uint64_t>(value));
    }
    for (int64_t bad : {-1LL, 4294967296LL, 4294967301LL}) {
        budget.SetInt64(bad);
        REQUIRE_THROWS_AS(vsag::IVFSearchParameters::FromJson(json.Dump()), vsag::VsagException);
    }
    budget.SetDouble(0.5);
    REQUIRE_THROWS_AS(vsag::IVFSearchParameters::FromJson(json.Dump()), vsag::VsagException);
    auto build = vsag::JsonType::Parse(generate_ivf_param(IVFDefaultParam{}));
    vsag::IVFParameter param;
    build["global_graph_degree"].SetInt64(4294967301LL);
    REQUIRE_THROWS_AS(param.FromJson(build), vsag::VsagException);
    build["global_graph_degree"].SetDouble(2.5);
    REQUIRE_THROWS_AS(param.FromJson(build), vsag::VsagException);
}

TEST_CASE("IVF graph bitmap allocation for a single score on a large index",
          "[ut][ivf_global_graph]") {
    class CountingAllocator : public vsag::DefaultAllocator {
    public:
        void*
        Allocate(uint64_t size) override {
            bytes += size;
            return DefaultAllocator::Allocate(size);
        }
        uint64_t bytes{0};
    };
    constexpr uint64_t rows = 100000003;
    for (auto workers : {1, 8}) {
        CountingAllocator alloc;
        vsag::IVFGraphMasks masks(rows, workers, &alloc);
        masks.Allow(rows - 1);
        masks.Allow(rows - 1);
        REQUIRE(masks.Count() == 1);
        REQUIRE(masks.TryVisit(rows - 1));
        REQUIRE_FALSE(masks.TryVisit(rows - 1));
        REQUIRE_FALSE(masks.TryBridge(rows - 1));
        REQUIRE_FALSE(masks.TryVisit(0));
        REQUIRE(masks.TryBridge(0));
        REQUIRE_FALSE(masks.TryBridge(0));
        REQUIRE(alloc.bytes == ((rows + 63) / 64) * sizeof(uint64_t) * 2);
    }
}

TEST_CASE("IVF graph fallback scans unseen eligible IDs in order", "[ut][ivf_global_graph]") {
    vsag::DefaultAllocator alloc;
    vsag::InnerIdType id = 42;
    uint64_t cursor = 0;
    vsag::IVFGraphMasks empty(0, 1, &alloc);
    REQUIRE_FALSE(empty.NextAllowed(cursor, id));
    REQUIRE(cursor == 0);
    REQUIRE(id == 42);
    for (auto workers : {1, 8}) {
        vsag::IVFGraphMasks masks(259, workers, &alloc);
        for (auto row : {0, 1, 63, 64, 65, 66, 127, 258, 258}) {
            masks.Allow(row);
        }
        cursor = 1;
        REQUIRE(masks.TryBridge(62));
        REQUIRE(masks.TryVisit(1));
        REQUIRE(masks.NextAllowed(cursor, id));
        REQUIRE(id == 63);
        REQUIRE(cursor == 64);
        REQUIRE(masks.TryVisit(65));
        for (auto expected : {64U, 66U, 127U, 258U}) {
            REQUIRE(masks.NextAllowed(cursor, id));
            REQUIRE(id == expected);
            REQUIRE(cursor == expected + 1);
            REQUIRE_FALSE(masks.TryVisit(id));
        }
        REQUIRE_FALSE(masks.NextAllowed(cursor, id));
        REQUIRE(cursor == 259);
        cursor = 0;
        REQUIRE(masks.NextAllowed(cursor, id));
        REQUIRE(id == 0);
        REQUIRE_FALSE(masks.NextAllowed(cursor, id));
        REQUIRE(cursor == 259);
        REQUIRE(masks.Count() == 8);
    }
}

TEST_CASE("IVF graph profiling preserves the legacy SearchProfile layout",
          "[ut][ivf_global_graph]") {
    struct LegacyProfile {
        vsag::SearchProfile::Wall wall;
        std::vector<vsag::SearchProfile::Worker> workers;
        bool complete{false};
        std::atomic<bool> active{false};
    };
    STATIC_REQUIRE(sizeof(vsag::SearchProfile) == sizeof(LegacyProfile));
    STATIC_REQUIRE(alignof(vsag::SearchProfile) == alignof(LegacyProfile));
    vsag::SearchProfile profile;
    LegacyProfile legacy;
    const auto offset = [](const auto& object, const auto& member) {
        return reinterpret_cast<uintptr_t>(&member) - reinterpret_cast<uintptr_t>(&object);
    };
    REQUIRE(offset(profile, profile.complete) == offset(legacy, legacy.complete));
    REQUIRE(offset(profile, profile.graph_eligible_postings) >=
            offset(legacy, legacy.active) + sizeof(legacy.active));
    profile.graph_eligible_postings = 17;
    REQUIRE(profile.Begin());
    REQUIRE(profile.graph_eligible_postings == 0);
    profile.graph_eligible_postings = 42;
    REQUIRE_FALSE(profile.Begin());
    REQUIRE(profile.graph_eligible_postings == 42);
    profile.Finish();
    REQUIRE(profile.Begin());
    REQUIRE(profile.graph_eligible_postings == 0);
    profile.Finish();
}

TEST_CASE("IVF global graph rejects oversized FP32 records before allocating SQ8 buckets",
          "[ut][ivf_global_graph]") {
    IVFDefaultParam config;
    config.bucket_quantization_type = "sq8";
    config.use_reorder = false;
    config.use_residual = false;
    auto param = make_ivf_coverage_param(config);
    param->global_graph_degree = 16;
    constexpr int64_t max_floats = std::numeric_limits<uint32_t>::max() / sizeof(float);
    for (auto dim : {max_floats + 1, max_floats + 2}) {
        auto common = make_ivf_coverage_common_param(dim);
        REQUIRE_THROWS_WITH(vsag::IVF(param, common),
                            Catch::Matchers::ContainsSubstring("global graph FP32 record"));
    }
    auto cosine = make_ivf_coverage_common_param(max_floats);
    cosine.metric_ = vsag::MetricType::METRIC_TYPE_COSINE;
    REQUIRE_THROWS_WITH(vsag::IVF(param, cosine),
                        Catch::Matchers::ContainsSubstring("global graph FP32 record"));
}
