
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

#include "quantizer_adapter.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "index_common_param.h"
#include "metric_type.h"
#include "quantization/fp32_quantizer.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "quantization/int8_quantizer_parameter.h"
#include "quantization/product_quantization/pq_fastscan_quantizer.h"
#include "quantization/product_quantization/pq_fastscan_quantizer_parameter.h"
#include "quantization/product_quantization/product_quantizer.h"
#include "quantization/quantizer_headers.h"
#include "quantization/quantizer_parameter.h"
#include "quantization/rabitq_quantization/rabitq_quantizer.h"
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "quantization/scalar_quantization/half_precision_quantizer.h"
#include "quantization/scalar_quantization/half_precision_quantizer_parameter.h"
#include "quantization/scalar_quantization/scalar_quantizer.h"
#include "quantization/scalar_quantization/scalar_quantizer_parameter.h"
#include "quantization/scalar_quantization/sq4_uniform_quantizer_parameter.h"
#include "quantization/scalar_quantization/sq8_uniform_quantizer_parameter.h"
#include "quantization/sparse_quantization/sparse_quantizer_parameter.h"
#include "quantization/transform_quantization/transform_quantizer_parameter.h"
#include "quantizer_adapter_test.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "typing.h"
#include "unittest.h"
#include "vsag/constants.h"
#include "vsag/engine.h"
#include "vsag/resource.h"
#include "vsag_exception.h"

using namespace vsag;

struct QuantizerTestConfig {
    QuantizerType quantizer_type;
    std::string metric_str;
    MetricType metric_type;
    std::vector<int> dims;
    std::vector<int> counts;
    float error_threshold;
    float error_multiplier_encode_decode;
    float error_multiplier_compute;
    float error_multiplier_serialize;
};

static const std::vector<QuantizerTestConfig> quantizer_test_configs = {
    {QuantizerType::QUANTIZER_TYPE_PQ,
     "l2",
     MetricType::METRIC_TYPE_L2SQR,
     {128, 256},
     {300},
     8.0F / 255.0F,
     10.0F,
     1.0F,
     5.0F},
    // TODO: Add configurations for other quantizer types:
    // - SQ8: dims from fixtures::get_common_used_dims(), counts {10, 101}, error 1e-2f
    // - FP32: dims {64, 128}, counts {10, 101}, error 2e-5f
    // - RaBitQ: dims from fixtures::get_common_used_dims(), counts {100}
};

constexpr auto dims = {64, 128, 256};
constexpr auto counts = {10, 101, 500};
constexpr MetricType metrics[3] = {
    MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_COSINE, MetricType::METRIC_TYPE_IP};

QuantizerParamPtr
CreateQuantizerParam(const QuantizerType& quantization_type, uint64_t dim) {
    switch (quantization_type) {
        case QuantizerType::QUANTIZER_TYPE_PQ: {
            JsonType params;
            params[PRODUCT_QUANTIZATION_DIM_KEY].SetInt(dim);
            auto pq_param = std::make_shared<ProductQuantizerParameter>();
            pq_param->FromJson(params);
            return pq_param;
        }
        case QuantizerType::QUANTIZER_TYPE_PQFS: {
            JsonType params;
            params[PRODUCT_QUANTIZATION_DIM_KEY].SetInt(dim);
            auto pqfs_param = std::make_shared<PQFastScanQuantizerParameter>();
            pqfs_param->FromJson(params);
            return pqfs_param;
        }
        case QuantizerType::QUANTIZER_TYPE_SQ8:
        case QuantizerType::QUANTIZER_TYPE_SQ8_UNIFORM: {
            // dim is not required for test parameter construction
            JsonType params;
            auto sq8_param = std::make_shared<SQ8UniformQuantizerParameter>();
            sq8_param->FromJson(params);
            return sq8_param;
        }
        case QuantizerType::QUANTIZER_TYPE_SQ4:
        case QuantizerType::QUANTIZER_TYPE_SQ4_UNIFORM: {
            // dim is not required for test parameter construction
            JsonType params;
            auto sq4_param = std::make_shared<SQ4UniformQuantizerParameter>();
            sq4_param->FromJson(params);
            return sq4_param;
        }
        case QuantizerType::QUANTIZER_TYPE_FP32: {
            // dim is not required for test parameter construction
            JsonType params;
            auto fp32_param = std::make_shared<FP32QuantizerParameter>();
            fp32_param->FromJson(params);
            return fp32_param;
        }
        case QuantizerType::QUANTIZER_TYPE_FP16:
            return std::make_shared<FP16QuantizerParameter>();
        case QuantizerType::QUANTIZER_TYPE_BF16:
            return std::make_shared<BF16QuantizerParameter>();
        case QuantizerType::QUANTIZER_TYPE_INT8: {
            // dim is not required for test parameter construction
            JsonType params;
            auto int8_param = std::make_shared<INT8QuantizerParameter>();
            int8_param->FromJson(params);
            return int8_param;
        }
        case QuantizerType::QUANTIZER_TYPE_RABITQ: {
            // dim is not required for test parameter construction
            JsonType params;
            auto rabitq_param = std::make_shared<RaBitQuantizerParameter>();
            rabitq_param->FromJson(params);
            return rabitq_param;
        }
        case QuantizerType::QUANTIZER_TYPE_SPARSE: {
            // dim is not required for test parameter construction
            JsonType params;
            auto sparse_param = std::make_shared<SparseQuantizerParameter>();
            sparse_param->FromJson(params);
            return sparse_param;
        }
        case QuantizerType::QUANTIZER_TYPE_TQ: {
            // dim is not required for test parameter construction
            JsonType params;
            auto tq_param = std::make_shared<TransformQuantizerParameter>();
            tq_param->FromJson(params);
            return tq_param;
        }
        default:
            return nullptr;
    }
}

IndexCommonParam
CreateIndexCommonParam(uint64_t dim,
                       std::shared_ptr<Resource> res,
                       MetricType metric_type = MetricType::METRIC_TYPE_L2SQR,
                       const std::string& dtype = DATATYPE_INT8) {
    std::string metric_str;
    switch (metric_type) {
        case MetricType::METRIC_TYPE_L2SQR:
            metric_str = "l2";
            break;
        case MetricType::METRIC_TYPE_IP:
            metric_str = "ip";
            break;
        case MetricType::METRIC_TYPE_COSINE:
            metric_str = "cosine";
            break;
        default:
            metric_str = "l2";
            break;
    }

    JsonType params;
    params[PARAMETER_DTYPE].SetString(dtype.c_str());
    params[PARAMETER_METRIC_TYPE].SetString(metric_str);
    params[PARAMETER_DIM].SetInt(dim);
    return IndexCommonParam::CheckAndCreate(params, res);
}

template <typename QuantT, MetricType metric>
void
TestQuantizerAdapterEncodeDecodeINT8(QuantizerType quantizer_type,
                                     uint64_t dim,
                                     int count,
                                     float error = 1e-5) {
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
    try {
        const QuantizerParamPtr quantizer_param = CreateQuantizerParam(quantizer_type, dim);
        if (quantizer_param == nullptr) {
            return;
        }
        const IndexCommonParam common_param =
            CreateIndexCommonParam(dim, std::make_shared<Resource>(resource), metric);
        auto adapter =
            std::make_shared<QuantizerAdapter<QuantT, int8_t>>(quantizer_param, common_param);
        TestQuantizerAdapterEncodeDecode<QuantizerAdapter<QuantT, int8_t>, int8_t>(
            *adapter, dim, count, error);
    } catch (const vsag::VsagException& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        throw;
    }
}

TEST_CASE("QuantizerAdapter Encode and Decode", "[ut][QuantizerAdapter][EncodeDecode]") {
    for (const auto& config : quantizer_test_configs) {
        for (auto dim : config.dims) {
            for (auto count : config.counts) {
                float error = config.error_threshold * config.error_multiplier_encode_decode;
                TestQuantizerAdapterEncodeDecodeINT8<
                    ProductQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                    MetricType::METRIC_TYPE_L2SQR>(config.quantizer_type, dim, count, error);
                // TODO: Add tests for IP and COSINE metrics when needed
            }
        }
    }
}

template <typename QuantT, MetricType metric>
void
TestQuantizerAdapterCompute(QuantizerType quantizer_type,
                            uint64_t dim,
                            int count,
                            float error = 1e-5) {
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
    try {
        const QuantizerParamPtr quantizer_param = CreateQuantizerParam(quantizer_type, dim);
        if (quantizer_param == nullptr) {
            return;
        }
        const IndexCommonParam common_param =
            CreateIndexCommonParam(dim, std::make_shared<Resource>(resource), metric);
        auto adapter =
            std::make_shared<QuantizerAdapter<QuantT, int8_t>>(quantizer_param, common_param);
        TestQuantizerAdapterComputeCodes<QuantizerAdapter<QuantT, int8_t>, metric, int8_t>(
            *adapter, dim, count, error);
        TestQuantizerAdapterComputer<QuantizerAdapter<QuantT, int8_t>, metric, int8_t>(
            *adapter, dim, count, error);
    } catch (const vsag::VsagException& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        throw;
    }
}
TEST_CASE("QuantizerAdapter Compute", "[ut][QuantizerAdapter][Compute]") {
    for (const auto& config : quantizer_test_configs) {
        for (auto dim : config.dims) {
            for (auto count : config.counts) {
                float error = config.error_threshold * config.error_multiplier_compute;
                TestQuantizerAdapterCompute<ProductQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                                            MetricType::METRIC_TYPE_L2SQR>(
                    config.quantizer_type, dim, count, error);
            }
        }
    }
}

template <typename QuantT, MetricType metric>
void
TestAdapterSerializeAndDeserialize(QuantizerType quantizer_type,
                                   uint64_t dim,
                                   int count,
                                   float error = 1e-5) {
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
    try {
        const QuantizerParamPtr quantizer_param = CreateQuantizerParam(quantizer_type, dim);
        if (quantizer_param == nullptr) {
            return;
        }
        const IndexCommonParam common_param =
            CreateIndexCommonParam(dim, std::make_shared<Resource>(resource), metric);
        auto adapter1 =
            std::make_shared<QuantizerAdapter<QuantT, int8_t>>(quantizer_param, common_param);
        auto adapter2 =
            std::make_shared<QuantizerAdapter<QuantT, int8_t>>(quantizer_param, common_param);
        TestQuantizerAdapterSerializeAndDeserialize<QuantizerAdapter<QuantT, int8_t>,
                                                    metric,
                                                    int8_t>(
            *adapter1, *adapter2, dim, count, error);
    } catch (const vsag::VsagException& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        throw;
    }
}
TEST_CASE("QuantizerAdapter Serialize AND Deserialize",
          "[ut][QuantizerAdapter][Serialize][nightly_matrix]") {
    for (const auto& config : quantizer_test_configs) {
        for (auto dim : config.dims) {
            for (auto count : config.counts) {
                float error = config.error_threshold * config.error_multiplier_serialize;
                TestAdapterSerializeAndDeserialize<ProductQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                                                   MetricType::METRIC_TYPE_L2SQR>(
                    config.quantizer_type, dim, count, error);
            }
        }
    }
}

// ==================== FP16/BF16 Data Type Tests ====================

template <typename QuantT, MetricType metric>
void
TestQuantizerAdapterEncodeDecodeUInt16(QuantizerType quantizer_type,
                                       uint64_t dim,
                                       int count,
                                       const std::string& dtype,
                                       float error = 1e-5) {
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
    try {
        const QuantizerParamPtr quantizer_param = CreateQuantizerParam(quantizer_type, dim);
        if (quantizer_param == nullptr) {
            return;
        }
        const IndexCommonParam common_param =
            CreateIndexCommonParam(dim, std::make_shared<Resource>(resource), metric, dtype);
        auto adapter =
            std::make_shared<QuantizerAdapter<QuantT, uint16_t>>(quantizer_param, common_param);
        TestQuantizerAdapterEncodeDecode<QuantizerAdapter<QuantT, uint16_t>, uint16_t>(
            *adapter, dim, count, error, true, dtype);
    } catch (const vsag::VsagException& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        throw;
    }
}

template <typename QuantT, MetricType metric>
void
TestQuantizerAdapterComputeUInt16(QuantizerType quantizer_type,
                                  uint64_t dim,
                                  int count,
                                  const std::string& dtype,
                                  float error = 1e-5) {
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
    try {
        const QuantizerParamPtr quantizer_param = CreateQuantizerParam(quantizer_type, dim);
        if (quantizer_param == nullptr) {
            return;
        }
        const IndexCommonParam common_param =
            CreateIndexCommonParam(dim, std::make_shared<Resource>(resource), metric, dtype);
        auto adapter =
            std::make_shared<QuantizerAdapter<QuantT, uint16_t>>(quantizer_param, common_param);
        TestQuantizerAdapterComputeCodes<QuantizerAdapter<QuantT, uint16_t>, metric, uint16_t>(
            *adapter, dim, count, error, true, dtype);
        TestQuantizerAdapterComputer<QuantizerAdapter<QuantT, uint16_t>, metric, uint16_t>(
            *adapter, dim, count, error, 1.0f, true, 1.0f, 1.0f, dtype);
    } catch (const vsag::VsagException& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        throw;
    }
}

template <typename QuantT, MetricType metric>
void
TestAdapterSerializeAndDeserializeUInt16(QuantizerType quantizer_type,
                                         uint64_t dim,
                                         int count,
                                         const std::string& dtype,
                                         float error = 1e-5) {
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
    try {
        const QuantizerParamPtr quantizer_param = CreateQuantizerParam(quantizer_type, dim);
        if (quantizer_param == nullptr) {
            return;
        }
        const IndexCommonParam common_param =
            CreateIndexCommonParam(dim, std::make_shared<Resource>(resource), metric, dtype);
        auto adapter1 =
            std::make_shared<QuantizerAdapter<QuantT, uint16_t>>(quantizer_param, common_param);
        auto adapter2 =
            std::make_shared<QuantizerAdapter<QuantT, uint16_t>>(quantizer_param, common_param);
        TestQuantizerAdapterSerializeAndDeserialize<QuantizerAdapter<QuantT, uint16_t>,
                                                    metric,
                                                    uint16_t>(
            *adapter1, *adapter2, dim, count, error, 1.0f, 1.0f, 1.0f, true, dtype);
    } catch (const vsag::VsagException& e) {
        std::cerr << "Exception: " << e.what() << std::endl;
        throw;
    }
}

TEST_CASE("QuantizerAdapter FP16/BF16 Encode and Decode", "[ut][QuantizerAdapter][FP16][BF16]") {
    for (const auto type :
         {QuantizerType::QUANTIZER_TYPE_FP16, QuantizerType::QUANTIZER_TYPE_BF16}) {
        const std::string dtype =
            (type == QuantizerType::QUANTIZER_TYPE_FP16) ? DATATYPE_FLOAT16 : DATATYPE_BFLOAT16;
        for (auto dim : dims) {
            for (auto count : counts) {
                if (type == QuantizerType::QUANTIZER_TYPE_FP16) {
                    TestQuantizerAdapterEncodeDecodeUInt16<
                        FP16Quantizer<MetricType::METRIC_TYPE_L2SQR>,
                        MetricType::METRIC_TYPE_L2SQR>(type, dim, count, dtype);
                } else {
                    TestQuantizerAdapterEncodeDecodeUInt16<
                        BF16Quantizer<MetricType::METRIC_TYPE_L2SQR>,
                        MetricType::METRIC_TYPE_L2SQR>(type, dim, count, dtype);
                }
            }
        }
    }
}

TEST_CASE("QuantizerAdapter FP16/BF16 Compute", "[ut][QuantizerAdapter][FP16][BF16]") {
    for (const auto type :
         {QuantizerType::QUANTIZER_TYPE_FP16, QuantizerType::QUANTIZER_TYPE_BF16}) {
        const std::string dtype =
            (type == QuantizerType::QUANTIZER_TYPE_FP16) ? DATATYPE_FLOAT16 : DATATYPE_BFLOAT16;
        for (auto dim : dims) {
            for (auto count : counts) {
                if (type == QuantizerType::QUANTIZER_TYPE_FP16) {
                    TestQuantizerAdapterComputeUInt16<FP16Quantizer<MetricType::METRIC_TYPE_L2SQR>,
                                                      MetricType::METRIC_TYPE_L2SQR>(
                        type, dim, count, dtype);
                } else {
                    TestQuantizerAdapterComputeUInt16<BF16Quantizer<MetricType::METRIC_TYPE_L2SQR>,
                                                      MetricType::METRIC_TYPE_L2SQR>(
                        type, dim, count, dtype);
                }
            }
        }
    }
}

TEST_CASE("QuantizerAdapter FP16/BF16 Serialize AND Deserialize",
          "[ut][QuantizerAdapter][FP16][BF16]") {
    for (const auto type :
         {QuantizerType::QUANTIZER_TYPE_FP16, QuantizerType::QUANTIZER_TYPE_BF16}) {
        const std::string dtype =
            (type == QuantizerType::QUANTIZER_TYPE_FP16) ? DATATYPE_FLOAT16 : DATATYPE_BFLOAT16;
        for (auto dim : dims) {
            for (auto count : counts) {
                if (type == QuantizerType::QUANTIZER_TYPE_FP16) {
                    TestAdapterSerializeAndDeserializeUInt16<
                        FP16Quantizer<MetricType::METRIC_TYPE_L2SQR>,
                        MetricType::METRIC_TYPE_L2SQR>(type, dim, count, dtype);
                } else {
                    TestAdapterSerializeAndDeserializeUInt16<
                        BF16Quantizer<MetricType::METRIC_TYPE_L2SQR>,
                        MetricType::METRIC_TYPE_L2SQR>(type, dim, count, dtype);
                }
            }
        }
    }
}

TEST_CASE("Half adapter rejects missing nonempty training input", "[ut][half_adapter_null_train]") {
    constexpr auto metric = MetricType::METRIC_TYPE_L2SQR;
    constexpr uint64_t dim = 2;
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), nullptr);
    for (const std::string dtype : {DATATYPE_FLOAT16, DATATYPE_BFLOAT16}) {
        const auto param = CreateQuantizerParam(QuantizerType::QUANTIZER_TYPE_FP32, dim);
        const auto common =
            CreateIndexCommonParam(dim, std::make_shared<Resource>(resource), metric, dtype);
        QuantizerAdapter<FP32Quantizer<metric>, uint16_t> adapter(param, common);
        REQUIRE_FALSE(adapter.Train(nullptr, 1));
        const uint16_t row[dim] = {};
        REQUIRE(adapter.Train(reinterpret_cast<const float*>(row), 1));
        REQUIRE_FALSE(adapter.ReTrain(nullptr, 1));
    }
}

TEST_CASE("QuantizerAdapter bounded half batch, row scan, and threshold paths",
          "[ut][QuantizerAdapter][coverage]") {
    constexpr auto metric = MetricType::METRIC_TYPE_L2SQR;
    constexpr uint64_t dim = 16;
    constexpr uint64_t count = 8;
    auto resource = std::make_shared<Resource>(Engine::CreateDefaultAllocator(), nullptr);

    for (const std::string& dtype :
         {std::string(DATATYPE_FLOAT16), std::string(DATATYPE_BFLOAT16)}) {
        auto sq8_param = std::make_shared<ScalarQuantizerParameter<8>>();
        auto common = CreateIndexCommonParam(dim, resource, metric, dtype);
        QuantizerAdapter<SQ8Quantizer<metric>, uint16_t> adapter(sq8_param, common);

        std::vector<uint16_t> half_data(count * dim);
        for (uint64_t i = 0; i < count * dim; ++i) {
            const float val = static_cast<float>(i % 13) * 0.25F - 1.0F;
            half_data[i] =
                dtype == DATATYPE_FLOAT16 ? generic::FloatToFP16(val) : generic::FloatToBF16(val);
        }

        REQUIRE(adapter.Train(reinterpret_cast<const float*>(half_data.data()), count));

        std::vector<uint8_t> codes(count * adapter.GetCodeSize(), 0);
        REQUIRE(adapter.EncodeBatch(nullptr, codes.data(), 0));
        const uint64_t huge_count =
            static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(uint16_t) /
                dim +
            1;
        REQUIRE_THROWS_AS(
            adapter.EncodeBatch(
                reinterpret_cast<const float*>(half_data.data()), codes.data(), huge_count),
            std::invalid_argument);
        REQUIRE(adapter.EncodeBatch(
            reinterpret_cast<const float*>(half_data.data()), codes.data(), count));

        std::vector<uint16_t> decoded(count * dim, 0);
        REQUIRE(adapter.DecodeBatch(codes.data(), reinterpret_cast<float*>(decoded.data()), 0));
        REQUIRE_THROWS_AS(
            adapter.DecodeBatch(codes.data(), reinterpret_cast<float*>(decoded.data()), huge_count),
            std::invalid_argument);
        REQUIRE(adapter.DecodeBatch(codes.data(), reinterpret_cast<float*>(decoded.data()), count));

        auto computer = adapter.FactoryComputer();
        computer->SetQuery(reinterpret_cast<const float*>(half_data.data()));

        std::vector<float> row_dists(count, -1.0F);
        adapter.ScanRowBatchDists(*computer, count, codes.data(), row_dists.data());
        for (uint64_t i = 0; i < count; ++i) {
            REQUIRE(std::isfinite(row_dists[i]));
        }

        float threshold_dist = -1.0F;
        (void)adapter.ComputeDistWithThreshold(*computer, codes.data(), 100.0F, &threshold_dist);
        REQUIRE(std::isfinite(threshold_dist));
    }
}

TEST_CASE("QuantizerAdapter RaBitQ PCA training overflow, decode failure, and lower bound",
          "[ut][QuantizerAdapter][coverage]") {
    constexpr auto metric = MetricType::METRIC_TYPE_L2SQR;
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 72;
    auto resource = std::make_shared<Resource>(Engine::CreateDefaultAllocator(), nullptr);

    auto rabitq_param = std::make_shared<RaBitQuantizerParameter>();
    rabitq_param->pca_dim_ = 32;
    auto common = CreateIndexCommonParam(dim, resource, metric, DATATYPE_FLOAT16);
    QuantizerAdapter<RaBitQuantizer<metric>, uint16_t> adapter(rabitq_param, common);

    std::vector<uint16_t> half_data(count * dim);
    for (uint64_t i = 0; i < count * dim; ++i) {
        const float val = static_cast<float>((i * 7 + 3) % 31) * 0.1F - 1.5F;
        half_data[i] = generic::FloatToFP16(val);
    }

    const uint64_t overflow_count =
        static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
            (dim * sizeof(uint16_t)) +
        1;
    REQUIRE_THROWS_AS(
        adapter.Train(reinterpret_cast<const float*>(half_data.data()), overflow_count),
        std::invalid_argument);

    REQUIRE(adapter.Train(reinterpret_cast<const float*>(half_data.data()), count));

    std::vector<uint8_t> codes(2 * adapter.GetCodeSize(), 0);
    REQUIRE(adapter.EncodeBatch(reinterpret_cast<const float*>(half_data.data()), codes.data(), 2));

    std::vector<uint16_t> decoded(2 * dim, 0);
    REQUIRE_FALSE(adapter.DecodeOne(codes.data(), reinterpret_cast<float*>(decoded.data())));
    REQUIRE_FALSE(adapter.DecodeBatch(codes.data(), reinterpret_cast<float*>(decoded.data()), 2));

    auto computer = adapter.FactoryComputer();
    computer->SetQuery(reinterpret_cast<const float*>(half_data.data()));
    float dist = 0.0F;
    float lower_bound = 0.0F;
    (void)adapter.ComputeDistWithLowerBound(*computer, codes.data(), &dist, &lower_bound);
    REQUIRE(std::isfinite(dist));
}

TEST_CASE("QuantizerAdapter PQFastScan Package32 and Unpack32",
          "[ut][QuantizerAdapter][coverage]") {
    constexpr auto metric = MetricType::METRIC_TYPE_L2SQR;
    constexpr uint64_t dim = 32;
    constexpr uint64_t count = 32;
    auto resource = std::make_shared<Resource>(Engine::CreateDefaultAllocator(), nullptr);

    auto pqfs_param = CreateQuantizerParam(QuantizerType::QUANTIZER_TYPE_PQFS, dim);
    auto common = CreateIndexCommonParam(dim, resource, metric, DATATYPE_FLOAT16);
    QuantizerAdapter<PQFastScanQuantizer<metric>, uint16_t> adapter(pqfs_param, common);

    std::vector<uint16_t> half_data(count * dim);
    for (uint64_t i = 0; i < count * dim; ++i) {
        const float val = static_cast<float>((i * 5 + 1) % 23) * 0.2F - 2.0F;
        half_data[i] = generic::FloatToFP16(val);
    }
    REQUIRE(adapter.Train(reinterpret_cast<const float*>(half_data.data()), count));

    const uint64_t code_size = adapter.GetCodeSize();
    std::vector<uint8_t> codes(count * code_size, 0);
    REQUIRE(
        adapter.EncodeBatch(reinterpret_cast<const float*>(half_data.data()), codes.data(), count));

    std::vector<uint8_t> packaged(count * code_size, 0);
    std::vector<uint8_t> unpacked(count * code_size, 0);
    adapter.Package32(codes.data(), packaged.data(), -1);
    adapter.Unpack32(packaged.data(), unpacked.data());
    REQUIRE(unpacked == codes);
}
