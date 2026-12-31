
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

#include "sq8_uniform_quantizer.h"

#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <cmath>
#include <cstring>
#include <sstream>
#include <type_traits>
#include <vector>

#include "impl/allocator/safe_allocator.h"
#include "quantization/quantizer_test.h"
#include "scalar_quantizer_test_utils.h"
#include "sq4_uniform_quantizer.h"
#include "unittest.h"
using namespace vsag;

const auto dims = fixtures::get_common_used_dims();
const auto counts = {10, 101};

TEMPLATE_TEST_CASE("Uniform SQ rounds base and query coordinates to the nearest level",
                   "[ut][SQ4UniformQuantizer][SQ8UniformQuantizer]",
                   SQ4UniformQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                   SQ8UniformQuantizer<MetricType::METRIC_TYPE_L2SQR>) {
    constexpr float max_code =
        std::is_same_v<TestType, SQ4UniformQuantizer<MetricType::METRIC_TYPE_L2SQR>> ? 15 : 255;
    constexpr float half_step = 0.5F / max_code;
    const std::array<float, 5> values = {
        std::nextafter(half_step, 0.0F), half_step, 7.75F / max_code, -1.0F, 2.0F};
    const std::array<float, 5> expected = {0.0F, 1.0F / max_code, 8.0F / max_code, 0.0F, 1.0F};
    const float train[] = {0, 0, 0, 0, 0, 1, 1, 1, 1, 1};
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    TestType quantizer(values.size(), allocator.get());
    REQUIRE(quantizer.Train(train, 2));
    std::vector<uint8_t> codes(quantizer.GetCodeSize());
    std::array<float, 5> decoded{};
    REQUIRE(quantizer.EncodeOne(values.data(), codes.data()));
    REQUIRE(quantizer.DecodeOne(codes.data(), decoded.data()));
    REQUIRE(decoded == expected);

    REQUIRE(quantizer.EncodeOne(train, codes.data()));
    auto computer = quantizer.FactoryComputer();
    computer->SetQuery(values.data());
    float distance = 0;
    computer->ComputeDist(codes.data(), &distance);
    REQUIRE(distance == Catch::Approx(1.0F + 65.0F / (max_code * max_code)));
}

TEMPLATE_TEST_CASE("Uniform SQ inner products match decoded vectors for scalar and batch paths",
                   "[ut][SQ4UniformQuantizer][SQ8UniformQuantizer][uniform_ip_regression]",
                   SQ4UniformQuantizer<MetricType::METRIC_TYPE_IP>,
                   SQ4UniformQuantizer<MetricType::METRIC_TYPE_COSINE>,
                   SQ8UniformQuantizer<MetricType::METRIC_TYPE_IP>,
                   SQ8UniformQuantizer<MetricType::METRIC_TYPE_COSINE>) {
    // Exercise odd dimensions, rounding and nonzero coordinate sums. The sums
    // must use the same grid as the integer dot product.
    constexpr uint64_t dim = 5;
    constexpr uint64_t count = 5;
    const float data[count][dim] = {{0.5F, -0.5F, 0.5F, -0.5F, 0},
                                    {-0.5F, 0.5F, -0.5F, 0.5F, 0},
                                    {0.1F, 0.2F, 0.3F, 0.4F, 0.5F},
                                    {-0.2F, 0.11F, -0.31F, 0.03F, 0.5F},
                                    {-0.5F, -0.5F, -0.5F, -0.5F, -0.5F}};
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    TestType quantizer(dim, allocator.get());
    REQUIRE(quantizer.Train(data[0], count));
    const auto stride = quantizer.GetCodeSize();
    std::vector<uint8_t> codes(stride * count);
    auto row = [&](uint64_t i) { return codes.data() + i * stride; };
    float decoded[count][dim]{};
    for (uint64_t i = 0; i < count; ++i) {
        REQUIRE(quantizer.EncodeOne(data[i], row(i)));
        REQUIRE(quantizer.DecodeOne(row(i), decoded[i]));
    }

    auto computer = quantizer.FactoryComputer();
    for (uint64_t q = 0; q < count; ++q) {
        computer->SetQuery(data[q]);
        float scan[count]{};
        float batch[4]{};
        computer->ScanBatchDists(count, codes.data(), scan);
        computer->ComputeDistsBatch4(
            row(0), row(1), row(2), row(3), batch[0], batch[1], batch[2], batch[3]);
        for (uint64_t i = 0; i < count; ++i) {
            CAPTURE(q, i);
            double expected = 1.0;
            for (uint64_t d = 0; d < dim; ++d) {
                expected -= static_cast<double>(decoded[q][d]) * decoded[i][d];
            }
            const auto distance = Catch::Approx(expected).margin(1e-5);
            float single = 0;
            computer->ComputeDist(row(i), &single);
            CHECK(quantizer.Compute(row(q), row(i)) == distance);
            CHECK(single == distance);
            CHECK(scan[i] == distance);
            if (i < 4) {
                CHECK(batch[i] == distance);
            }
        }
    }
}

TEMPLATE_TEST_CASE("SQ8 Uniform legacy sums survive updates and another reload",
                   "[ut][SQ8UniformQuantizer][uniform_ip_regression]",
                   SQ8UniformQuantizer<MetricType::METRIC_TYPE_IP>,
                   SQ8UniformQuantizer<MetricType::METRIC_TYPE_COSINE>) {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 4;
    const float values[] = {0.5F, -0.5F, 0.5F, -0.5F, 0.6F, 0.8F, 0, 0};
    TestType quantizer(dim, allocator.get());
    REQUIRE(quantizer.Train(values, 2));
    const auto stride = quantizer.GetCodeSize();
    std::vector<uint8_t> rows(stride * 2);
    const float* query = values + dim;
    REQUIRE(quantizer.EncodeOne(query, rows.data()));
    // The old IP/cosine layout stored the original sum and a zero norm offset.
    const float input_sum = 1.4F;
    std::memcpy(rows.data() + dim, &input_sum, sizeof(input_sum));
    std::stringstream snapshot;
    IOStreamWriter writer(snapshot);
    quantizer.Serialize(writer);
    auto bytes = snapshot.str();
    const uint64_t zero = 0;
    REQUIRE(bytes.size() >= 2 * sizeof(uint64_t));
    std::memcpy(bytes.data() + bytes.size() - 2 * sizeof(uint64_t), &zero, sizeof(zero));
    std::stringstream legacy(bytes);
    IOStreamReader reader(legacy);
    quantizer.Deserialize(reader);
    REQUIRE(quantizer.EncodeOne(query, rows.data() + stride));
    std::stringstream saved;
    IOStreamWriter output(saved);
    quantizer.Serialize(output);
    TestType restored(dim, allocator.get());
    IOStreamReader input(saved);
    restored.Deserialize(input);
    float decoded[dim]{};
    REQUIRE(restored.DecodeOne(rows.data(), decoded));
    double expected = 1.0;
    for (auto value : decoded) {
        expected -= static_cast<double>(value) * value;
    }
    const auto distance = Catch::Approx(expected).margin(1e-5);
    auto computer = restored.FactoryComputer();
    computer->SetQuery(query);
    float scan[2]{};
    computer->ScanBatchDists(2, rows.data(), scan);
    CHECK(scan[0] == distance);
    CHECK(scan[1] == distance);
    CHECK(restored.Compute(rows.data(), rows.data() + stride) == distance);
}

template <MetricType metric>
void
TestQuantizerEncodeDecodeMetricSQ8Uniform(uint64_t dim,
                                          int count,
                                          float error = 1e-5,
                                          float error_same = 1e-2) {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SQ8UniformQuantizer<metric> quantizer(dim, allocator.get());
    TestQuantizerEncodeDecode(quantizer, dim, count, error);
    TestQuantizerEncodeDecodeSame(quantizer, dim, count, 255, error_same);
}

TEST_CASE("SQ8 Uniform Encode and Decode", "[ut][SQ8UniformQuantizer]") {
    constexpr MetricType metrics[2] = {MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP};
    float error = 2 * 1.0f / 255.0f;
    for (auto dim : dims) {
        for (auto count : counts) {
            auto error_same = (float)(dim * 255 * 0.01);
            TestQuantizerEncodeDecodeMetricSQ8Uniform<metrics[0]>(dim, count, error, error_same);
            TestQuantizerEncodeDecodeMetricSQ8Uniform<metrics[1]>(dim, count, error, error_same);
        }
    }
}

TEST_CASE("SQ8 Uniform encodes zero range to zero", "[ut][SQ8UniformQuantizer]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 4;
    SQ8UniformQuantizer<MetricType::METRIC_TYPE_L2SQR> quantizer(dim, allocator.get());
    TestUniformZeroRangeEncodesToZero(quantizer, dim, dim);
}

template <MetricType metric>
void
TestComputeMetricSQ8Uniform(uint64_t dim, int count, float error = 1e-5) {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SQ8UniformQuantizer<metric> quantizer(dim, allocator.get());
    TestComputeCodesSame<SQ8UniformQuantizer<metric>, metric>(quantizer, dim, count, error);
}

TEST_CASE("SQ8 Uniform Compute", "[ut][SQ8UniformQuantizer]") {
    constexpr MetricType metrics[2] = {MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP};
    float error = 4 * 1.0f / 255.0f;
    for (auto dim : dims) {
        for (auto count : counts) {
            TestComputeMetricSQ8Uniform<metrics[0]>(dim, count, error);
            TestComputeMetricSQ8Uniform<metrics[1]>(dim, count, error);
        }
    }
}

template <MetricType metric>
void
TestSerializeAndDeserializeMetricSQ8Uniform(uint64_t dim, int count, float error = 1e-5) {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SQ8UniformQuantizer<metric> quantizer1(dim, allocator.get());
    SQ8UniformQuantizer<metric> quantizer2(dim, allocator.get());
    TestSerializeAndDeserialize<SQ8UniformQuantizer<metric>, metric, true>(
        quantizer1, quantizer2, dim, count, error);
}

TEST_CASE("SQ8 Uniform Serialize and Deserialize", "[ut][SQ8UniformQuantizer]") {
    constexpr MetricType metrics[3] = {
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_COSINE, MetricType::METRIC_TYPE_IP};
    for (auto dim : dims) {
        float error = 4 * 1.0f / 255.0f;
        for (auto count : counts) {
            TestSerializeAndDeserializeMetricSQ8Uniform<metrics[0]>(dim, count, error);
            //            TestSerializeAndDeserializeMetricSQ8Uniform<metrics[1]>(dim, count, error);
            TestSerializeAndDeserializeMetricSQ8Uniform<metrics[2]>(dim, count, error);
        }
    }
}
