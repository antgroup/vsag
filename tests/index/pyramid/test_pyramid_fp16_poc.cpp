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

// Half input buffers and paths below are borrowed by Owner(false) datasets.
// Keep the fixture alive until all Build/Add/Search calls using it have finished.

#include <algorithm>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "json_types.h"
#include "json_wrapper.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "vsag/vsag.h"

namespace vsag {
namespace {

constexpr int64_t HALF_DIM = 32;
constexpr int64_t HALF_COUNT = 128;
constexpr int64_t BUILD_COUNT = 96;
constexpr int64_t TOPK = 5;
const std::string SEARCH_PARAM = R"({"pyramid":{"ef_search":256}})";

struct HalfInputFixture {
    int64_t dim;
    std::vector<float> floats;
    std::vector<uint16_t> halves;
    std::vector<int64_t> ids;
    std::vector<std::string> paths;
    std::vector<std::string> source_ids;

    explicit HalfInputFixture(bool bf16, int64_t dimension = HALF_DIM)
        : dim(dimension),
          floats(dim * HALF_COUNT),
          halves(dim * HALF_COUNT),
          ids(HALF_COUNT),
          paths(HALF_COUNT, "all/half/leaf"),
          source_ids(HALF_COUNT) {
        std::mt19937 rng(42);
        for (int64_t i = 0; i < dim * HALF_COUNT; ++i) {
            // Non-binary fractions exercise rounding. Stay in the normal range:
            // the legacy generic FP16 converter does not handle zero/subnormals.
            const auto sample = static_cast<int>(rng() % 128) - 64;
            const float input = (sample < 0 ? sample : sample + 1) / 65.0F;
            halves[i] = bf16 ? generic::FloatToBF16(input) : generic::FloatToFP16(input);
            // Compare identical represented values, not the pre-rounding input.
            floats[i] = bf16 ? generic::BF16ToFloat(halves[i]) : generic::FP16ToFloat(halves[i]);
        }
        for (int64_t i = 0; i < HALF_COUNT; ++i) {
            ids[i] = 1000 + 3 * i;  // Never confuse external IDs with row offsets.
            source_ids[i] = "half_source_" + std::to_string(i);
        }
    }

    DatasetPtr
    Dataset(int64_t start, int64_t count, bool half = true) const {
        auto data = vsag::Dataset::Make()
                        ->NumElements(count)
                        ->Dim(dim)
                        ->Ids(ids.data() + start)
                        ->Paths(paths.data() + start)
                        ->SourceID(source_ids.data() + start)
                        ->Owner(false);
        if (half) {
            data->Float16Vectors(halves.data() + start * dim);
        } else {
            data->Float32Vectors(floats.data() + start * dim);
        }
        return data;
    }

    std::vector<std::pair<float, int64_t>>
    Neighbors(int64_t row, int64_t count) const {
        std::vector<std::pair<float, int64_t>> distances;
        for (int64_t i = 0; i < count; ++i) {
            float distance = 0;
            for (int64_t j = 0; j < dim; ++j) {
                const auto delta = floats[row * dim + j] - floats[i * dim + j];
                distance += delta * delta;
            }
            distances.emplace_back(distance, ids[i]);
        }
        std::sort(distances.begin(), distances.end());
        return distances;
    }
};

std::string
HalfPyramidParam(const std::string& dtype,
                 const std::string& quantization,
                 const std::string& graph = "nsw",
                 bool reorder = false,
                 int64_t dim = HALF_DIM) {
    const auto root = graph == "odescent" ? "single_layer" : "multi_layer";
    return R"({"dtype":")" + dtype + R"(","metric_type":"l2","dim":)" + std::to_string(dim) + R"(,
        "index_param":{"max_degree":16,"ef_construction":16,
        "build_thread_count":1,"alpha":1.2,"graph_type":")" +
           graph + R"(","root_graph_type":")" + root + R"(","no_build_levels":[1,2],
        "base_quantization_type":")" +
           quantization + R"(","precise_quantization_type":"fp32","use_reorder":)" +
           (reorder ? "true" : "false") +
           R"(,"index_min_size":8,"persist_source_id":true,"store_paths":true}})";
}

IndexPtr
MakeHalfIndex(const std::string& param) {
    auto made = Factory::CreateIndex("pyramid", param);
    INFO("Pyramid factory parameters: " << param);
    if (not made.has_value()) {
        INFO("Pyramid factory error: " << made.error().message);
        REQUIRE(made.has_value());
    }
    REQUIRE(made.has_value());
    return made.value();
}

void
CheckHalfSearch(const IndexPtr& index,
                const HalfInputFixture& data,
                int64_t count,
                bool half = true) {
    REQUIRE(index->GetNumElements() == count);
    // First, middle, and last rows detect byte-stride errors, including Add's
    // final row. The expected neighbors are computed independently of VSAG.
    for (const auto row : {int64_t{0}, count / 2, count - 1}) {
        CAPTURE(row, count, half);
        auto query = data.Dataset(row, 1, half);
        const auto expected = data.Neighbors(row, count);
        auto knn = index->KnnSearch(query, TOPK, SEARCH_PARAM);
        REQUIRE(knn.has_value());
        REQUIRE(knn.value()->GetNumElements() == 1);
        REQUIRE(knn.value()->GetDim() == TOPK);
        for (int64_t i = 0; i < TOPK; ++i) {
            CAPTURE(i, expected[i].first, knn.value()->GetDistances()[i]);
            // SIMD reduction/FMA ordering can differ from scalar accumulation.
            // Allow 2e-5 relative distance error only; IDs below must still have
            // the exact scalar distance at this rank (apart from genuine ties).
            REQUIRE(knn.value()->GetDistances()[i] ==
                    Catch::Approx(expected[i].first).epsilon(2e-5F).margin(1e-4F));
            // Permit legitimate equal-distance ties, but not arbitrary IDs.
            const auto id = knn.value()->GetIds()[i];
            const auto match = std::find_if(
                expected.begin(), expected.end(), [id](const auto& e) { return e.second == id; });
            REQUIRE(match != expected.end());
            REQUIRE(match->first == expected[i].first);
        }
        REQUIRE(knn.value()->GetIds()[0] == data.ids[row]);
        REQUIRE(expected[1].first > 0.01F);
        auto range = index->RangeSearch(query, 0.01F, SEARCH_PARAM);
        REQUIRE(range.has_value());
        REQUIRE(range.value()->GetNumElements() == 1);
        REQUIRE(range.value()->GetDim() == 1);
        REQUIRE(range.value()->GetIds()[0] == data.ids[row]);
        REQUIRE(range.value()->GetDistances()[0] == Catch::Approx(0.0F).margin(1e-4F));
    }
}

void
CheckHalfRoundTrip(const IndexPtr& index,
                   const std::string& param,
                   const HalfInputFixture& data,
                   int64_t count) {
    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored = MakeHalfIndex(param);
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    CheckHalfSearch(restored, data, count);
}

}  // namespace

TEST_CASE("Pyramid half input Build Add and search roundtrip",
          "[ft][pyramid][fp16][bf16][half_input]") {
    const bool bf16 = GENERATE(false, true);
    const std::string graph = GENERATE("nsw", "odescent");
    const int64_t dim = GENERATE(int64_t{32}, int64_t{33});
    CAPTURE(bf16, graph, dim);
    HalfInputFixture data(bf16, dim);
    const auto quantization = bf16 ? "bf16" : "fp16";
    const auto param =
        HalfPyramidParam(bf16 ? "bfloat16" : "float16", quantization, graph, false, dim);
    auto index = MakeHalfIndex(param);
    auto built = index->Build(data.Dataset(0, BUILD_COUNT));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    CheckHalfSearch(index, data, BUILD_COUNT);
    auto added = index->Add(data.Dataset(BUILD_COUNT, HALF_COUNT - BUILD_COUNT));
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    CheckHalfSearch(index, data, HALF_COUNT);
    CheckHalfRoundTrip(index, param, data, HALF_COUNT);

    auto baseline = MakeHalfIndex(HalfPyramidParam("float32", "fp32", graph, false, dim));
    auto baseline_build = baseline->Build(data.Dataset(0, HALF_COUNT, false));
    REQUIRE(baseline_build.has_value());
    REQUIRE(baseline_build.value().empty());
    CheckHalfSearch(baseline, data, HALF_COUNT, false);
}

TEST_CASE("Pyramid half input supports sq8 and fp32 quantization",
          "[ft][pyramid][fp16][bf16][half_input][half_quantization]") {
    const bool bf16 = GENERATE(false, true);
    const std::string quantization = GENERATE("sq8", "fp32");
    CAPTURE(bf16, quantization);
    HalfInputFixture data(bf16);
    // Precise fp32 reordering must also accept half inputs. No permissive
    // factory/build failure branch: these are supported production combinations.
    const auto param = HalfPyramidParam(bf16 ? "bfloat16" : "float16", quantization, "nsw", true);
    auto index = MakeHalfIndex(param);
    auto built = index->Build(data.Dataset(0, BUILD_COUNT));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    auto added = index->Add(data.Dataset(BUILD_COUNT, HALF_COUNT - BUILD_COUNT));
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    CheckHalfSearch(index, data, HALF_COUNT);
    CheckHalfRoundTrip(index, param, data, HALF_COUNT);
}

TEST_CASE("Pyramid half input cache warm build preserves neighbors",
          "[ft][pyramid][fp16][bf16][half_input][cache]") {
    const bool bf16 = GENERATE(false, true);
    CAPTURE(bf16);
    HalfInputFixture data(bf16);
    const auto param = HalfPyramidParam(bf16 ? "bfloat16" : "float16", bf16 ? "bf16" : "fp16");
    auto cold = MakeHalfIndex(param);
    auto built = cold->Build(data.Dataset(0, HALF_COUNT));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    std::stringstream cache;
    REQUIRE(cold->ExportCache(cache).has_value());
    REQUIRE(cache.tellp() > 0);
    cache.seekg(0);
    auto warm = MakeHalfIndex(param);
    REQUIRE(warm->ImportCache(cache).has_value());
    auto warm_build = warm->Build(data.Dataset(0, HALF_COUNT));
    REQUIRE(warm_build.has_value());
    REQUIRE(warm_build.value().empty());
    const auto stats = JsonWrapper::Parse(warm->GetStats());
    REQUIRE(stats["build_cache_hit_nodes"].GetInt() > 0);
    REQUIRE(stats["build_cache_restored_edges"].GetInt() > 0);
    CheckHalfSearch(warm, data, HALF_COUNT);
    CheckHalfRoundTrip(warm, param, data, HALF_COUNT);
}

TEST_CASE("Pyramid half storage serializes smaller than fp32 storage",
          "[ft][pyramid][fp16][bf16][half_input][half_storage]") {
    const bool bf16 = GENERATE(false, true);
    CAPTURE(bf16);
    HalfInputFixture data(bf16);
    const auto dtype = bf16 ? "bfloat16" : "float16";
    const auto serialized_bytes = [&](const std::string& storage_quantization) {
        CAPTURE(storage_quantization);
        const auto param = HalfPyramidParam(dtype, storage_quantization);
        auto index = MakeHalfIndex(param);
        auto built = index->Build(data.Dataset(0, HALF_COUNT));
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
        auto binary = index->Serialize();
        REQUIRE(binary.has_value());
        uint64_t size = 0;
        for (const auto& key : binary.value().GetKeys()) {
            size += binary.value().Get(key).size;
        }
        CheckHalfRoundTrip(index, param, data, HALF_COUNT);
        return size;
    };
    const auto half_storage_bytes = serialized_bytes(bf16 ? "bf16" : "fp16");
    const auto fp32_storage_bytes = serialized_bytes("fp32");
    // Total serialized bytes include graphs/metadata, so do not claim that the
    // entire index shrinks by 50%; exact code-size checks belong to datacell UT.
    REQUIRE(half_storage_bytes < fp32_storage_bytes);
}

namespace {

void
CheckPyramidHalfPiPNNQuantizer(bool bf16,
                               const std::string& metric,
                               const std::string& configuration) {
    CAPTURE(bf16, metric, configuration);
    constexpr int64_t count = 544;
    constexpr int64_t dim = 32;
    std::vector<float> decoded(count * dim);
    std::vector<uint16_t> halves(count * dim);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "all/half/leaf");
    std::mt19937 rng(20261104);
    for (int64_t row = 0; row < count; ++row) {
        ids[row] = 1000 + row * 7;
        float norm = 0;
        for (int64_t d = 0; d < dim; ++d) {
            // Independent unit directions have a large nearest-neighbor margin.
            // Avoid zero/subnormal inputs to the legacy generic FP16 converter.
            const auto sample = static_cast<int>(rng() % 2000) - 1000;
            const float value = (sample < 0 ? sample : sample + 1) / 1001.0F;
            decoded[row * dim + d] = value;
            norm += value * value;
        }
        norm = std::sqrt(norm);
        for (int64_t d = 0; d < dim; ++d) {
            const float value = decoded[row * dim + d] / norm;
            auto& bits = halves[row * dim + d];
            bits = bf16 ? generic::FloatToBF16(value) : generic::FloatToFP16(value);
            decoded[row * dim + d] = bf16 ? generic::BF16ToFloat(bits) : generic::FP16ToFloat(bits);
        }
    }
    const auto dataset = [&](int64_t row, int64_t size, bool half) {
        auto data = Dataset::Make()
                        ->NumElements(size)
                        ->Dim(dim)
                        ->Ids(ids.data() + row)
                        ->Paths(paths.data() + row)
                        ->Owner(false);
        return half ? data->Float16Vectors(halves.data() + row * dim)
                    : data->Float32Vectors(decoded.data() + row * dim);
    };
    const auto parameters = [&](const std::string& dtype) {
        auto json = JsonWrapper::Parse(HalfPyramidParam(dtype, "fp32", "pipnn", true, dim));
        json["metric_type"].SetString(metric);
        auto param = json["index_param"];
        param["ef_construction"].SetInt(64);
        // Pyramid public parameters do not expose the HGraph training sample count.
        param["base_pq_dim"].SetInt(8);
        const bool split = configuration.find("split3+5") != std::string::npos;
        const bool transform = configuration.find(',') != std::string::npos;
        param["base_quantization_type"].SetString(transform ? "tq"
                                                            : (split ? "rabitq" : configuration));
        if (transform) {
            param["tq_chain"].SetString(split ? "mrle, rabitq" : configuration);
            param["rabitq_pca_dim"].SetInt(configuration.find("pca") != std::string::npos ? 16 : 0);
            // Full rank isolates input plumbing from MRLE projection loss.
            param["mrle_dim"].SetInt(dim);
        }
        if (split) {
            // x=3 filter + y=5 supplement, exactly as original FP32 tests.
            param["precise_quantization_type"].SetString("rabitq");
            param["rabitq_bits_per_dim_base"].SetInt(3);
            param["rabitq_bits_per_dim_precise"].SetInt(5);
            param["rabitq_bits_per_dim_query"].SetInt(32);
        }
        return json.Dump();
    };
    const auto half_param = parameters(bf16 ? "bfloat16" : "float16");
    const auto control_param = parameters("float32");
    auto half_index = MakeHalfIndex(half_param);
    auto control = MakeHalfIndex(control_param);
    for (const bool half : {true, false}) {
        auto target = half ? half_index : control;
        auto built = target->Build(dataset(0, count, half));
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
        REQUIRE(target->GetNumElements() == count);
    }
    const auto check = [&](const auto& target, bool half) {
        for (const int64_t row : {int64_t{0}, int64_t{257}, count - 1}) {
            CAPTURE(row, half);
            auto result =
                target->KnnSearch(dataset(row, 1, half), 1, R"({"pyramid":{"ef_search":1000}})");
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == 1);
            REQUIRE(std::isfinite(result.value()->GetDistances()[0]));
            // Lossy distances need not be exact or nonnegative (IP).
            REQUIRE(result.value()->GetIds()[0] == ids[row]);
        }
    };
    check(half_index, true);
    check(control, false);  // Same quantizer and identical decoded coordinates.
    for (const bool half : {true, false}) {
        auto binary = (half ? half_index : control)->Serialize();
        REQUIRE(binary.has_value());
        auto restored = MakeHalfIndex(half ? half_param : control_param);
        REQUIRE(restored->Deserialize(binary.value()).has_value());
        REQUIRE(restored->GetNumElements() == count);
        check(restored, half);
    }
}

void
CheckPyramidHalfPiPNNRepresentative(const std::string& metric) {
    const bool bf16 = GENERATE(false, true);
    const std::string configuration = GENERATE("fp32", "sq8", "pq", "rom, sq8_uniform", "split3+5");
    CheckPyramidHalfPiPNNQuantizer(bf16, metric, configuration);
}

}  // namespace

TEST_CASE("Pyramid PiPNN half input representative quantizers l2",
          "[ft][pyramid][pipnn][half_input][half_quantization][quantizer_matrix]") {
    CheckPyramidHalfPiPNNRepresentative("l2");
}

TEST_CASE("Pyramid PiPNN half input representative quantizers ip",
          "[ft][pyramid][pipnn][half_input][half_quantization][quantizer_matrix]") {
    CheckPyramidHalfPiPNNRepresentative("ip");
}

TEST_CASE("Pyramid PiPNN half input representative quantizers cosine",
          "[ft][pyramid][pipnn][half_input][half_quantization][quantizer_matrix]") {
    CheckPyramidHalfPiPNNRepresentative("cosine");
}

// The local SQ factories reject TQ, so they are ordinary configurations only.
TEST_CASE("Pyramid PiPNN half input extended quantizer matrix",
          "[ft][pyramid][pipnn][half_input][half_quantization][quantizer_matrix][nightly_matrix]") {
    const bool bf16 = GENERATE(false, true);
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const std::string configuration = GENERATE("fp16",
                                               "bf16",
                                               "sq4",
                                               "sq8_uniform",
                                               "sq4_uniform",
                                               "sq8_local",
                                               "sq4_local",
                                               "pqfs",
                                               "rabitq",
                                               "saq",
                                               "rom, fp32",
                                               "rom, fp16",
                                               "rom, bf16",
                                               "rom, sq8",
                                               "rom, sq4",
                                               "rom, sq4_uniform",
                                               "rom, pq",
                                               "rom, pqfs",
                                               "rom, rabitq",
                                               "rom, saq",
                                               "pca, rom, sq8_uniform",
                                               "fht, sq8_uniform",
                                               "mrle, fp32",
                                               "mrle, split3+5");
    CheckPyramidHalfPiPNNQuantizer(bf16, metric, configuration);
}

TEST_CASE("Pyramid half input rejects missing vectors",
          "[ft][pyramid][fp16][bf16][half_input][negative]") {
    const bool bf16 = GENERATE(false, true);
    const std::string dtype = bf16 ? "bfloat16" : "float16";
    const std::string quantization = bf16 ? "bf16" : "fp16";
    SECTION("Missing half buffer is rejected") {
        HalfInputFixture data(bf16);
        auto index = MakeHalfIndex(HalfPyramidParam(dtype, quantization));
        // A float32 buffer is not a substitute for the declared half input.
        REQUIRE(index->Build(data.Dataset(0, BUILD_COUNT)).has_value());
        auto missing = data.Dataset(0, 1, false);
        auto knn = index->KnnSearch(missing, TOPK, SEARCH_PARAM);
        REQUIRE_FALSE(knn.has_value());
        INFO("Pyramid search error: " << knn.error().message);
        REQUIRE(knn.error().type == ErrorType::INVALID_ARGUMENT);
        auto range = index->RangeSearch(missing, 0.01F, SEARCH_PARAM);
        REQUIRE_FALSE(range.has_value());
        REQUIRE(range.error().type == ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("Pyramid rejects unsupported int8 input", "[ft][pyramid][half_input][negative]") {
    const std::string graph = GENERATE("nsw", "odescent");
    const auto param = HalfPyramidParam("int8", "fp32", graph);
    auto made = Factory::CreateIndex("pyramid", param);
    REQUIRE_FALSE(made.has_value());
    INFO("Pyramid factory error: " << made.error().message);
    REQUIRE(made.error().type == ErrorType::INVALID_ARGUMENT);
    REQUIRE(made.error().message.find("Pyramid does not support this data type") !=
            std::string::npos);
}

TEST_CASE("Pyramid half input native distance by ID", "[ft][pyramid][half_input][half_distance]") {
    const bool bf16 = GENERATE(false, true);
    const bool reorder = GENERATE(false, true);
    const bool precise = GENERATE(false, true);
    CAPTURE(bf16, reorder, precise);
    HalfInputFixture data(bf16, 33);
    const auto param = HalfPyramidParam(
        bf16 ? "bfloat16" : "float16", bf16 ? "bf16" : "fp16", "nsw", reorder, data.dim);
    auto index = MakeHalfIndex(param);
    REQUIRE(index->Build(data.Dataset(0, BUILD_COUNT)).has_value());
    auto baseline = MakeHalfIndex(HalfPyramidParam("float32", "fp32", "nsw", reorder, data.dim));
    REQUIRE(baseline->Build(data.Dataset(0, BUILD_COUNT, false)).has_value());
    constexpr int64_t first_row = 7;
    auto query = data.Dataset(first_row, 1);
    auto float_query = data.Dataset(first_row, 1, false);
    for (const auto row : {int64_t{0}, first_row, BUILD_COUNT - 1}) {
        const auto distance = index->CalcDistanceById(query, data.ids[row], precise);
        const auto expected = baseline->CalcDistanceById(float_query, data.ids[row], precise);
        REQUIRE(distance.has_value());
        REQUIRE(expected.has_value());
        REQUIRE(distance.value() == Catch::Approx(expected.value()).epsilon(2e-5F).margin(1e-4F));
    }
    constexpr int64_t query_rows = 2;
    constexpr int64_t ids_per_query = 3;
    constexpr int64_t all_distances = -1;
    constexpr int64_t limited_topk = 2;
    const auto half_queries = data.Dataset(first_row, query_rows);
    const auto float_queries = data.Dataset(first_row, query_rows, false);
    // IDs are row-major and deliberately differ for the two query rows.
    const int64_t ids[query_rows * ids_per_query] = {data.ids[first_row],
                                                     data.ids[0],
                                                     -123,
                                                     data.ids[BUILD_COUNT - 1],
                                                     -456,
                                                     data.ids[first_row + 1]};
    for (const int64_t topk : {all_distances, limited_topk}) {
        const auto distances =
            index->CalcDistancesById(half_queries, ids, ids_per_query, precise, topk);
        const auto expected =
            baseline->CalcDistancesById(float_queries, ids, ids_per_query, precise, topk);
        REQUIRE(distances.has_value());
        REQUIRE(expected.has_value());
        REQUIRE(distances.value()->GetNumElements() == query_rows);
        REQUIRE(expected.value()->GetNumElements() == query_rows);
        REQUIRE(distances.value()->GetDim() == (topk == all_distances ? ids_per_query : topk));
        REQUIRE(expected.value()->GetDim() == distances.value()->GetDim());
        for (int64_t i = 0; i < query_rows * distances.value()->GetDim(); ++i) {
            REQUIRE(distances.value()->GetValids() != nullptr);
            REQUIRE(expected.value()->GetValids() != nullptr);
            REQUIRE(distances.value()->GetValids()[i] == expected.value()->GetValids()[i]);
            if (distances.value()->GetValids()[i]) {
                REQUIRE(distances.value()->GetDistances()[i] ==
                        Catch::Approx(expected.value()->GetDistances()[i])
                            .epsilon(2e-5F)
                            .margin(1e-4F));
            } else {
                REQUIRE(std::isnan(distances.value()->GetDistances()[i]));
            }
            if (topk != all_distances) {
                REQUIRE(distances.value()->GetIds()[i] == expected.value()->GetIds()[i]);
            }
        }
    }
    const auto raw_single = index->CalcDistanceById(data.floats.data(), data.ids[0], precise);
    REQUIRE_FALSE(raw_single.has_value());
    REQUIRE(raw_single.error().type == ErrorType::INVALID_ARGUMENT);
    const auto raw_batch =
        index->CalcDistancesById(data.floats.data(), ids, ids_per_query, precise);
    REQUIRE_FALSE(raw_batch.has_value());
    REQUIRE(raw_batch.error().type == ErrorType::INVALID_ARGUMENT);
    const auto float_single = index->CalcDistanceById(float_query, data.ids[0], precise);
    REQUIRE_FALSE(float_single.has_value());
    REQUIRE(float_single.error().type == ErrorType::INVALID_ARGUMENT);
    const auto float_batch = index->CalcDistancesById(float_query, ids, ids_per_query, precise);
    REQUIRE_FALSE(float_batch.has_value());
    REQUIRE(float_batch.error().type == ErrorType::INVALID_ARGUMENT);
    auto malformed = data.Dataset(first_row, 1);
    malformed->Dim(data.dim - 1);
    const auto bad_dim_single = index->CalcDistanceById(malformed, data.ids[0], precise);
    REQUIRE_FALSE(bad_dim_single.has_value());
    REQUIRE(bad_dim_single.error().type == ErrorType::INVALID_ARGUMENT);
    const auto bad_dim_batch = index->CalcDistancesById(malformed, ids, ids_per_query, precise);
    REQUIRE_FALSE(bad_dim_batch.has_value());
    REQUIRE(bad_dim_batch.error().type == ErrorType::INVALID_ARGUMENT);
    const auto multiple = index->CalcDistanceById(half_queries, data.ids[0], precise);
    REQUIRE_FALSE(multiple.has_value());
    REQUIRE(multiple.error().type == ErrorType::INVALID_ARGUMENT);
    const auto empty_ids = index->CalcDistancesById(query, nullptr, 0, precise);
    REQUIRE(empty_ids.has_value());
    REQUIRE(empty_ids.value()->GetNumElements() == 1);
    REQUIRE(empty_ids.value()->GetDim() == 0);
    // Existing float32 raw-pointer overloads remain supported.
    REQUIRE(baseline->CalcDistanceById(data.floats.data(), data.ids[0], precise).has_value());
    REQUIRE(
        baseline->CalcDistancesById(data.floats.data(), ids, ids_per_query, precise).has_value());
}

TEST_CASE("Pyramid half input validates Build and Add before mutation",
          "[ft][pyramid][half_input][half_ingest_validation]") {
    const bool bf16 = GENERATE(false, true);
    const std::string graph = GENERATE("nsw", "odescent");
    const bool wrong_type = GENERATE(false, true);
    CAPTURE(bf16, graph, wrong_type);
    HalfInputFixture data(bf16);
    // SQ8 training must never receive the missing half buffer; precise FP32 also
    // exercises the second storage path when valid data is subsequently inserted.
    const auto param = HalfPyramidParam(bf16 ? "bfloat16" : "float16", "sq8", graph, true);
    const auto invalid = [&](int64_t start, int64_t count) {
        auto base = data.Dataset(start, count, false);
        if (not wrong_type) {
            base->Float32Vectors(nullptr);
        }
        return base;
    };
    const auto check_rejected = [](const auto& result) {
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == ErrorType::INVALID_ARGUMENT);
        REQUIRE(result.error().message.find("representation must match index dtype") !=
                std::string::npos);
    };
    SECTION("Build rejection leaves an empty index usable") {
        auto index = MakeHalfIndex(param);
        check_rejected(index->Build(invalid(0, BUILD_COUNT)));
        REQUIRE(index->GetNumElements() == 0);
        auto built = index->Build(data.Dataset(0, BUILD_COUNT));
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
        CheckHalfSearch(index, data, BUILD_COUNT);
    }
    SECTION("First Add rejection does not reserve IDs or train") {
        auto index = MakeHalfIndex(param);
        check_rejected(index->Add(invalid(0, BUILD_COUNT)));
        REQUIRE(index->GetNumElements() == 0);
        auto added = index->Add(data.Dataset(0, BUILD_COUNT));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        CheckHalfSearch(index, data, BUILD_COUNT);
    }
    SECTION("Populated Add rejection preserves prior points and reusable IDs") {
        auto index = MakeHalfIndex(param);
        REQUIRE(index->Build(data.Dataset(0, BUILD_COUNT)).has_value());
        check_rejected(index->Add(invalid(BUILD_COUNT, HALF_COUNT - BUILD_COUNT)));
        REQUIRE(index->GetNumElements() == BUILD_COUNT);
        CheckHalfSearch(index, data, BUILD_COUNT);
        auto added = index->Add(data.Dataset(BUILD_COUNT, HALF_COUNT - BUILD_COUNT));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        CheckHalfSearch(index, data, HALF_COUNT);
    }
    SECTION("Cached Build rejects missing buffers before applying the cache") {
        if (graph == "nsw") {
            auto cold = MakeHalfIndex(param);
            REQUIRE(cold->Build(data.Dataset(0, BUILD_COUNT)).has_value());
            std::stringstream cache;
            REQUIRE(cold->ExportCache(cache).has_value());
            cache.seekg(0);
            auto warm = MakeHalfIndex(param);
            REQUIRE(warm->ImportCache(cache).has_value());
            check_rejected(warm->Build(invalid(0, BUILD_COUNT)));
            REQUIRE(warm->GetNumElements() == 0);
            auto built = warm->Build(data.Dataset(0, BUILD_COUNT));
            REQUIRE(built.has_value());
            REQUIRE(built.value().empty());
            CheckHalfSearch(warm, data, BUILD_COUNT);
        }
    }
    SECTION("Zero-element inputs remain successful no-ops without buffers") {
        auto index = MakeHalfIndex(param);
        auto empty = Dataset::Make()->NumElements(0)->Owner(false);
        REQUIRE(index->Build(empty).has_value());
        REQUIRE(index->Add(empty).has_value());
        REQUIRE(index->GetNumElements() == 0);
        REQUIRE(index->Build(data.Dataset(0, BUILD_COUNT)).has_value());
        REQUIRE(index->Add(empty).has_value());
        REQUIRE(index->GetNumElements() == BUILD_COUNT);
    }
}

namespace {

void
CheckPyramidAnalyzerAboveGraphStatsThreshold(const std::string& dtype) {
    CAPTURE(dtype);
    constexpr int64_t dim = 32;
    constexpr int64_t count = 10000;
    std::vector<float> floats(count * dim);
    std::vector<uint16_t> halves(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<std::string> paths(count, "all/half/leaf");
    std::mt19937 random(20261112);
    for (uint64_t i = 0; i < floats.size(); ++i) {
        const auto value = (1 + random() % 128) / 129.0F;
        const bool bf16 = dtype == "bfloat16";
        halves[i] = bf16 ? generic::FloatToBF16(value) : generic::FloatToFP16(value);
        floats[i] = bf16 ? generic::BF16ToFloat(halves[i]) : generic::FP16ToFloat(halves[i]);
    }
    const auto input = [&](uint64_t row, uint64_t size) {
        auto data = Dataset::Make()
                        ->NumElements(size)
                        ->Dim(dim)
                        ->Owner(false)
                        ->Ids(ids.data() + row)
                        ->Paths(paths.data() + row);
        if (dtype == "float32") {
            data->Float32Vectors(floats.data() + row * dim);
        } else {
            data->Float16Vectors(halves.data() + row * dim);
        }
        return data;
    };
    const auto parameters = std::string(R"({"dtype":")") + dtype +
                            R"(","metric_type":"l2","dim":)" + std::to_string(dim) +
                            R"(,"index_param":{"max_degree":16,
        "ef_construction":64,"build_thread_count":1,"index_min_size":8,
        "base_quantization_type":"sq8","precise_quantization_type":"fp32",
        "use_reorder":true,"graph_storage_type":"compressed"}})";
    auto index = MakeHalfIndex(parameters);
    auto built = index->Build(input(0, count));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    // Smaller fixtures skip leaf graph recall analysis and miss the null query.
    const auto stats = JsonType::Parse(index->GetStats());
    REQUIRE(stats["graph_node_count"].GetInt() == 1);
    REQUIRE(stats["skipped_node_count"].GetInt() == 0);
    REQUIRE(std::isfinite(stats["recall_base"].GetFloat()));
    REQUIRE(stats["recall_base"].GetFloat() > 0.5F);

    constexpr int64_t query_count = 2;
    constexpr int64_t topk = 5;
    SearchRequest request;
    request.query_ = input(0, query_count);
    request.topk_ = topk;
    request.params_str_ = R"({"pyramid":{"ef_search":500}})";
    const auto batch = JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(std::isfinite(batch["quantization_error_query"].GetFloat()));
    REQUIRE(batch["recall_query"].GetFloat() > 0.5F);
    float mean_distance = 0;
    float mean_recall = 0;
    float mean_quantization_error = 0;
    for (uint64_t row = 0; row < query_count; ++row) {
        request.query_ = input(row, 1);
        const auto single = JsonType::Parse(index->AnalyzeIndexBySearch(request));
        mean_distance += single["avg_distance_query"].GetFloat() / query_count;
        mean_recall += single["recall_query"].GetFloat() / query_count;
        auto distances = index->CalcDistancesById(request.query_, ids.data(), count, true);
        REQUIRE(distances.has_value());
        REQUIRE(distances.value()->GetDim() == count);
        const auto* values = distances.value()->GetDistances();
        std::vector<float> sorted(values, values + count);
        std::sort(sorted.begin(), sorted.end());
        const auto reference = std::accumulate(sorted.begin(), sorted.begin() + topk, 0.0F) / topk;
        REQUIRE(single["avg_distance_query"].GetFloat() == Catch::Approx(reference));

        auto neighbors = index->KnnSearch(request.query_, topk, request.params_str_);
        REQUIRE(neighbors.has_value());
        REQUIRE(neighbors.value()->GetDim() == topk);
        auto base_distances =
            index->CalcDistancesById(request.query_, neighbors.value()->GetIds(), topk, false);
        auto precise_distances =
            index->CalcDistancesById(request.query_, neighbors.value()->GetIds(), topk, true);
        REQUIRE(base_distances.has_value());
        REQUIRE(precise_distances.has_value());
        REQUIRE(base_distances.value()->GetDim() == topk);
        REQUIRE(precise_distances.value()->GetDim() == topk);
        float reference_error = 0;
        for (uint64_t i = 0; i < topk; ++i) {
            reference_error += std::abs(base_distances.value()->GetDistances()[i] -
                                        precise_distances.value()->GetDistances()[i]) /
                               topk;
        }
        REQUIRE(single["quantization_error_query"].GetFloat() == Catch::Approx(reference_error));
        mean_quantization_error += reference_error / query_count;
    }
    REQUIRE(batch["avg_distance_query"].GetFloat() == Catch::Approx(mean_distance));
    REQUIRE(batch["recall_query"].GetFloat() == Catch::Approx(mean_recall));
    REQUIRE(mean_quantization_error > 0.0F);
    REQUIRE(batch["quantization_error_query"].GetFloat() == Catch::Approx(mean_quantization_error));
}

}  // namespace

TEST_CASE("Pyramid analyzer preserves native half queries above the graph statistics threshold",
          "[ft][pyramid][fp16][bf16][analyzer][test_tier]") {
    CheckPyramidAnalyzerAboveGraphStatsThreshold("float16");
}

TEST_CASE("Pyramid analyzer graph statistics threshold extended dtypes",
          "[ft][pyramid][fp16][bf16][analyzer][test_tier][nightly_matrix]") {
    CheckPyramidAnalyzerAboveGraphStatsThreshold(GENERATE("float32", "bfloat16"));
}

TEST_CASE("Pyramid half input analyzer measures recall for non-groundtruth labels",
          "[ft][pyramid][fp16][bf16][analyzer][half_recall]") {
    const bool bf16 = GENERATE(false, true);
    CAPTURE(bf16);
    constexpr int64_t dim = 32;
    constexpr int64_t count = 2048;
    constexpr int64_t topk = 5;
    constexpr int64_t query_count = 8;
    const std::string search_param = R"({"pyramid":{"ef_search":5}})";
    std::vector<float> floats(count * dim);
    std::vector<uint16_t> halves(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<std::string> paths(count, "all/half/leaf");
    std::mt19937 random(20261124);
    for (uint64_t i = 0; i < floats.size(); ++i) {
        const auto sample = static_cast<int>(random() % 128) - 64;
        const float input = (sample < 0 ? sample : sample + 1) / 65.0F;
        halves[i] = bf16 ? generic::FloatToBF16(input) : generic::FloatToFP16(input);
        floats[i] = bf16 ? generic::BF16ToFloat(halves[i]) : generic::FP16ToFloat(halves[i]);
    }
    const auto input = [&](uint64_t row, uint64_t size) {
        auto data = Dataset::Make()
                        ->NumElements(size)
                        ->Dim(dim)
                        ->Owner(false)
                        ->Ids(ids.data() + row)
                        ->Paths(paths.data() + row);
        data->Float16Vectors(halves.data() + row * dim);
        return data;
    };
    auto index = MakeHalfIndex(
        HalfPyramidParam(bf16 ? "bfloat16" : "float16", bf16 ? "bf16" : "fp16", "nsw", false, dim));
    auto built = index->Build(input(0, count));
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());

    // Exact L2 top-k computed independently of the index. The analyzer derives its ground truth
    // from all labels, so any approximate result outside this set exercises the per-label
    // distance lookup inside get_search_recall.
    const auto exact_topk = [&](int64_t row) {
        std::vector<std::pair<float, int64_t>> distances;
        distances.reserve(count);
        for (int64_t i = 0; i < count; ++i) {
            float distance = 0.0F;
            for (int64_t j = 0; j < dim; ++j) {
                const float delta = floats[row * dim + j] - floats[i * dim + j];
                distance += delta * delta;
            }
            distances.emplace_back(distance, ids[i]);
        }
        std::partial_sort(distances.begin(), distances.begin() + topk, distances.end());
        std::vector<int64_t> labels(topk);
        for (int64_t i = 0; i < topk; ++i) {
            labels[i] = distances[i].second;
        }
        return labels;
    };
    uint64_t escaped = 0;
    for (int64_t row = 0; row < query_count; ++row) {
        auto knn = index->KnnSearch(input(row, 1), topk, search_param);
        REQUIRE(knn.has_value());
        const auto labels = exact_topk(row);
        for (int64_t i = 0; i < topk; ++i) {
            if (std::find(labels.begin(), labels.end(), knn.value()->GetIds()[i]) == labels.end()) {
                escaped++;
            }
        }
    }
    // Without a missed label the native-distance branch below would not run, and the regression
    // would go unnoticed; fail loudly instead of passing vacuously.
    INFO("escaped=" << escaped);
    REQUIRE(escaped > 0);

    SearchRequest request;
    request.query_ = input(0, query_count);
    request.topk_ = topk;
    request.params_str_ = search_param;
    std::string stats_json;
    REQUIRE_NOTHROW(stats_json = index->AnalyzeIndexBySearch(request));
    const auto stats = JsonType::Parse(stats_json);
    REQUIRE(std::isfinite(stats["recall_query"].GetFloat()));
    REQUIRE(stats["recall_query"].GetFloat() > 0.0F);
}

}  // namespace vsag
