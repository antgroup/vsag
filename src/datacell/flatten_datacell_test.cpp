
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

#include "flatten_datacell.h"

#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <future>
#include <numeric>
#include <sstream>
#include <thread>
#include <utility>

#include "flatten_interface_test.h"
#include "impl/allocator/default_allocator.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "quantization/rabitq_quantization/rabitq_quantizer.h"
#include "rabitq_split_datacell.h"
#include "unittest.h"

using namespace vsag;

void
TestFlattenDataCell(FlattenDataCellParamPtr& param,
                    IndexCommonParam& common_param,
                    float error = 1e-3) {
    auto count = GENERATE(100, 1000);
    auto flatten = FlattenInterface::MakeInstance(param, common_param);

    FlattenInterfaceTest test(flatten, common_param.metric_);
    test.BasicTest(common_param.dim_, count, error);
    auto other = FlattenInterface::MakeInstance(param, common_param);
    test.TestSerializeAndDeserialize(common_param.dim_, other, error);
}

TEST_CASE("FlattenDataCell Basic Test", "[ut][FlattenDataCell] ") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto dim = GENERATE(32, 64, 512);
    std::string io_type = GENERATE("memory_io", "block_memory_io");
    std::vector<std::pair<std::string, float>> quantizer_errors = {{"sq8", 2e-2f}, {"fp32", 1e-5}};
    MetricType metrics[3] = {
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_COSINE, MetricType::METRIC_TYPE_IP};
    constexpr const char* param_temp =
        R"(
        {{
            "io_params": {{
                "type": "{}"
            }},
            "quantization_params": {{
                "type": "{}"
            }}
        }}
        )";
    for (auto& quantizer_error : quantizer_errors) {
        for (auto& metric : metrics) {
            auto param_str = fmt::format(param_temp, io_type, quantizer_error.first);
            auto param_json = JsonType::Parse(param_str);
            auto param = std::make_shared<FlattenDataCellParameter>();
            param->FromJson(param_json);
            IndexCommonParam common_param;
            common_param.allocator_ = allocator;
            common_param.dim_ = dim;
            common_param.metric_ = metric;

            TestFlattenDataCell(param, common_param, quantizer_error.second);
        }
    }
}

TEST_CASE("FP32 FlattenDataCell shrink truncates logical rows before subsequent add",
          "[ut][FlattenDataCell][mci][force_remove]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    const auto io_type = GENERATE("memory_io", "block_memory_io");
    auto param = std::make_shared<FlattenDataCellParameter>();
    auto json = JsonType::Parse(R"({
        "io_params": {"type": "memory_io"},
        "quantization_params": {"type": "fp32"}
    })");
    json["io_params"]["type"].SetString(io_type);
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = 4;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto flatten = FlattenInterface::MakeInstance(param, common);
    constexpr InnerIdType count = 32;
    auto vectors = fixtures::generate_vectors(count, common.dim_);
    flatten->Train(vectors.data(), count);
    flatten->BatchInsertVector(vectors.data(), count);
    flatten->Resize(count * 2);
    flatten->ShrinkToFit(count);
    REQUIRE(flatten->TotalCount() == count);
    flatten->ShrinkToFit(count / 2);
    REQUIRE(flatten->TotalCount() == count / 2);
    flatten->ShrinkToFit(0);
    REQUIRE(flatten->TotalCount() == 0);
    flatten->InsertVector(vectors.data());
    REQUIRE(flatten->TotalCount() == 1);
}

TEST_CASE("FlattenDataCell supports concurrent contiguous batch insertion",
          "[ut][FlattenDataCell][pipnn]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr InnerIdType count = 128;
    constexpr InnerIdType batch_size = 32;
    constexpr uint64_t dim = 32;
    auto vectors = fixtures::generate_vectors(count, dim);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "io_params": {"type": "memory_io"},
        "quantization_params": {"type": "sq8"}
    })"));
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_COSINE;

    auto parallel = FlattenInterface::MakeInstance(param, common_param);
    auto serial = FlattenInterface::MakeInstance(param, common_param);
    parallel->Train(vectors.data(), count);
    parallel->ExportModel(serial);
    parallel->Resize(count);

    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::future<void>> futures;
    for (InnerIdType begin = 0; begin < count; begin += batch_size) {
        futures.emplace_back(std::async(std::launch::async, [&, begin]() {
            parallel->BatchInsertVector(vectors.data() + static_cast<uint64_t>(begin) * dim,
                                        batch_size,
                                        ids.data() + begin);
        }));
    }
    for (auto& future : futures) {
        future.get();
    }
    serial->BatchInsertVector(vectors.data(), count);

    REQUIRE(parallel->TotalCount() == count);
    std::vector<uint8_t> parallel_code(parallel->code_size_);
    std::vector<uint8_t> serial_code(serial->code_size_);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(parallel->GetCodesById(id, parallel_code.data()));
        REQUIRE(serial->GetCodesById(id, serial_code.data()));
        REQUIRE(parallel_code == serial_code);
    }
}

TEST_CASE("RaBitQ split scalar reads account for disk planes and elapsed time",
          "[ut][RaBitQSplitDataCell][split_scalar_io]") {
    // BufferIO allocates the returned buffer inside DirectReadImpl. Delay that
    // allocation so even a cached read exceeds the integer millisecond resolution.
    class DelayedAllocator : public DefaultAllocator {
    public:
        void*
        Allocate(uint64_t size) override {
            if (delay) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            return DefaultAllocator::Allocate(size);
        }
        bool delay{false};
    };
    auto allocator = std::make_shared<DelayedAllocator>();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.dim_ = 64;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    const auto prefix = "/tmp/vsag_split_scalar_" + std::to_string(::getpid());
    struct file_cleanup {
        std::string path;
        ~file_cleanup() {
            std::remove((path + "_onebit").c_str());
            std::remove((path + "_supplement").c_str());
        }
    } cleanup{prefix};
    auto config = JsonType::Parse(R"({
        "codes_type":"rabitq_split",
        "io_params":{"type":"buffer_io"},
        "quantization_params":{"type":"rabitq","rabitq_version":"split",
            "rabitq_bits_per_dim_query":32,"rabitq_bits_per_dim_base":3}
    })");
    config["io_params"]["file_path"].SetString(prefix);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(config);
    auto cell = FlattenInterface::MakeInstance(param, common);
    constexpr InnerIdType count = 32;
    auto vectors = fixtures::generate_vectors(count, common.dim_, true, 23);
    cell->Train(vectors.data(), count);
    cell->BatchInsertVector(vectors.data(), count);
    auto computer = cell->FactoryComputer(vectors.data());
    SearchStatistics stats;
    QueryContext ctx{allocator.get(), &stats};
    const InnerIdType id = 1;
    float hint = 0.0F;
    float bound = 0.0F;
    float distance = 0.0F;
    allocator->delay = true;
    cell->QueryWithDistanceLowerBound(&hint, &bound, computer, &id, 1, &ctx);
    CHECK(stats.io_cnt.load() == 1);
    const auto filter_time = stats.io_time_ms.load();
    CHECK(filter_time >= 1);
    cell->Query(&distance, computer, &id, 1, &ctx);
    CHECK(stats.io_cnt.load() == 3);
    CHECK(stats.io_time_ms.load() >= filter_time + 2);
}

TEST_CASE("RaBitQSplitDataCell direct split compute", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    auto vectors = fixtures::generate_vectors(count, dim);
    auto queries = fixtures::generate_vectors(4, dim, 17);

    constexpr const char* param_temp = R"(
        {{
            "codes_type": "rabitq_split",
            "io_params": {{
                "type": "memory_io"
            }},
            "quantization_params": {{
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": {}
            }}
        }}
        )";

    for (uint64_t base_bits = 1; base_bits <= 8; ++base_bits) {
        auto param_json = JsonType::Parse(fmt::format(param_temp, base_bits));
        auto param = std::make_shared<FlattenDataCellParameter>();
        param->FromJson(param_json);

        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.dim_ = dim;
        common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

        auto flatten = FlattenInterface::MakeInstance(param, common_param);
        flatten->Train(vectors.data(), count);
        flatten->BatchInsertVector(vectors.data(), count);

        std::vector<InnerIdType> idx(count);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<float> dists(count);
        std::vector<float> lower_bounds(count);
        for (uint64_t query_id = 0; query_id < 4; ++query_id) {
            auto* query = queries.data() + query_id * dim;
            auto computer = flatten->FactoryComputer(query);
            auto* rabitq_computer =
                static_cast<Computer<RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>>*>(
                    computer.get());

            flatten->Query(dists.data(), computer, idx.data(), count);
            for (InnerIdType id = 0; id < count; ++id) {
                bool need_release = false;
                const auto* full_code = flatten->GetCodesById(id, need_release);
                float merged_dist = 0.0F;
                rabitq_computer->ComputeDist(full_code, &merged_dist);
                if (need_release) {
                    flatten->Release(full_code);
                }
                REQUIRE(std::abs(dists[id] - merged_dist) <= 1e-6F);
            }

            flatten->QueryWithDistanceLowerBound(
                dists.data(), lower_bounds.data(), computer, idx.data(), count);
            for (InnerIdType id = 0; id < count; ++id) {
                REQUIRE(std::isfinite(dists[id]));
                REQUIRE(std::isfinite(lower_bounds[id]));
                REQUIRE(lower_bounds[id] <= dists[id] + 1e-5F);
            }
        }
    }
}
TEST_CASE("RaBitQSplitDataCell reuses scalar records for one-row graph insertion",
          "[ut][RaBitQSplitDataCell][mci]") {
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 261;
    auto vectors = fixtures::generate_vectors(count + 1, dim);
    auto param = std::make_shared<FlattenDataCellParameter>();
    auto json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 3
        }
    })");
    const auto io = GENERATE("memory_io", "block_memory_io");
    json["io_params"]["type"].SetString(io);
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto make_split = [&]() {
        return std::dynamic_pointer_cast<RaBitQSplitDataCellBase>(
            FlattenInterface::MakeInstance(param, common));
    };
    auto split = make_split();
    REQUIRE(split != nullptr);
    split->Train(vectors.data(), count);
    REQUIRE(split->MakeScalarBuildView(0) == nullptr);
    split->BatchInsertVector(vectors.data(), count);
    const auto original_bytes = split->GetMemoryUsage();
    auto snapshot = [&]() {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        split->Serialize(writer);
        return stream.str();
    };
    const auto original_snapshot = snapshot();
    std::vector<InnerIdType> ids{0, 1, 0, 256, count - 1};
    auto search = [&](const FlattenInterfacePtr& codes) {
        std::vector<float> distances(ids.size());
        auto computer = codes->FactoryComputer(vectors.data() + (count - 1) * dim);
        codes->Query(distances.data(), computer, ids.data(), ids.size());
        return distances;
    };
    const auto packed_dists = search(split);
    auto view = split->MakeScalarBuildView(count - 1);
    REQUIRE(view != nullptr);
    auto check = [&]() {
        const auto dists = search(view);
        for (uint64_t i = 0; i < ids.size(); ++i) {
            REQUIRE(dists[i] == split->ComputePairVectors(count - 1, ids[i]));
            REQUIRE(view->ComputePairVectors(0, ids[i]) == split->ComputePairVectors(0, ids[i]));
        }
    };
    auto ordinary_query = std::async(std::launch::async, [&]() { return search(split); });
    check();
    REQUIRE(ordinary_query.get() == packed_dists);
    const auto cached_bytes = split->GetMemoryUsage();
    REQUIRE(cached_bytes > original_bytes);
    check();
    REQUIRE(split->GetMemoryUsage() == cached_bytes);
    REQUIRE(snapshot() == original_snapshot);
    REQUIRE_THROWS(view->InsertVector(vectors.data()));
    REQUIRE_THROWS(view->Resize(count * 2));
    REQUIRE_THROWS(view->Train(vectors.data(), count));
    REQUIRE_THROWS(view->BatchInsertVector(vectors.data(), count));
    REQUIRE(split->UpdateVector(vectors.data() + dim * count, 0));
    check();
    // A concurrent cache miss must observe a complete packed record from one write.
    const float updated = view->ComputePairVectors(0, 1);
    REQUIRE(split->UpdateVector(vectors.data(), 0));
    const float initial = view->ComputePairVectors(0, 1);
    auto writer = std::async(std::launch::async, [&]() {
        for (int i = 0; i < 50; ++i) {
            if (not split->UpdateVector(vectors.data() + (i % 2) * dim * count, 0)) {
                return false;
            }
        }
        return true;
    });
    for (int i = 0; i < 100; ++i) {
        const float d = view->ComputePairVectors(0, 1);
        REQUIRE((d == updated or d == initial));
    }
    REQUIRE(writer.get());
    REQUIRE(view->ComputePairVectors(0, 1) == updated);
    split->Move(256, 1);
    check();
    split->InsertVector(vectors.data(), count - 1);
    check();
    split->ReleaseScalarBuildCache();
    REQUIRE(split->GetMemoryUsage() == original_bytes);
    check();
    REQUIRE(split->GetMemoryUsage() == original_bytes);

    auto restored = make_split();
    std::stringstream stream(original_snapshot);
    IOStreamReader reader(stream);
    restored->Deserialize(reader);
    REQUIRE(search(restored) == packed_dists);
    restored->InsertVector(vectors.data() + dim * count);
    auto resumed = restored->MakeScalarBuildView(count);
    REQUIRE(resumed != nullptr);
    REQUIRE(resumed->ComputePairVectors(0, count) == restored->ComputePairVectors(0, count));
}

TEST_CASE("RaBitQSplitDataCell serialize and methods", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    auto vectors = fixtures::generate_vectors(count, dim);

    constexpr const char* param_str = R"(
        {
            "codes_type": "rabitq_split",
            "io_params": {
                "type": "memory_io"
            },
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 4
            }
        }
        )";

    auto param_json = JsonType::Parse(param_str);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), count);

    SECTION("InsertVector and UpdateVector") {
        for (InnerIdType i = 0; i < count; ++i) {
            flatten->InsertVector(vectors.data() + i * dim);
        }
        REQUIRE(flatten->TotalCount() == count);

        REQUIRE(flatten->UpdateVector(vectors.data(), 0) == true);
        REQUIRE(flatten->UpdateVector(vectors.data(), count + 10) == false);
    }

    SECTION("BatchInsertVector with explicit ids") {
        std::vector<InnerIdType> ids(count);
        std::iota(ids.begin(), ids.end(), 0);
        flatten->BatchInsertVector(vectors.data(), count, ids.data());
        REQUIRE(flatten->TotalCount() == count);
    }

    SECTION("Serialize and Deserialize") {
        flatten->BatchInsertVector(vectors.data(), count);

        std::stringstream ss;
        IOStreamWriter writer(ss);
        flatten->Serialize(writer);
        ss.seekg(0, std::ios::beg);
        IOStreamReader reader(ss);

        auto other = FlattenInterface::MakeInstance(param, common_param);
        other->Train(vectors.data(), count);
        other->Deserialize(reader);
        REQUIRE(other->TotalCount() == flatten->TotalCount());

        auto query = fixtures::generate_vectors(1, dim, 99);
        auto computer = flatten->FactoryComputer(query.data());
        std::vector<InnerIdType> idx(count);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<float> dists1(count), dists2(count);
        flatten->Query(dists1.data(), computer, idx.data(), count);
        other->Query(dists2.data(), computer, idx.data(), count);
        for (InnerIdType i = 0; i < count; ++i) {
            REQUIRE(dists1[i] == dists2[i]);
        }
    }

    SECTION("GetCodesById") {
        flatten->BatchInsertVector(vectors.data(), count);
        bool need_release = false;
        const auto* code0 = flatten->GetCodesById(0, need_release);
        REQUIRE(code0 != nullptr);
        if (need_release) {
            flatten->Release(code0);
        }
    }

    SECTION("Encode and Decode") {
        flatten->BatchInsertVector(vectors.data(), count);
        auto code_size = flatten->code_size_;
        std::vector<uint8_t> codes(code_size);
        REQUIRE(flatten->Encode(vectors.data(), codes.data()) == true);
        std::vector<float> decoded(dim);
        flatten->Decode(codes.data(), decoded.data());
    }

    SECTION("Resize and ShrinkToFit") {
        flatten->BatchInsertVector(vectors.data(), count);
        flatten->Resize(count * 2);
        flatten->ShrinkToFit(count);
    }

    SECTION("Move") {
        flatten->BatchInsertVector(vectors.data(), count);
        flatten->Move(0, count);
    }

    SECTION("GetCodesById variants") {
        flatten->BatchInsertVector(vectors.data(), count);
        bool need_release = false;
        const auto* codes = flatten->GetCodesById(0, need_release);
        REQUIRE(codes != nullptr);
        if (need_release) {
            flatten->Release(codes);
        }

        auto code_size = flatten->code_size_;
        std::vector<uint8_t> buf(code_size);
        REQUIRE(flatten->GetCodesById(0, buf.data()) == true);
    }

    SECTION("ExportModel") {
        flatten->BatchInsertVector(vectors.data(), count);
        auto other = FlattenInterface::MakeInstance(param, common_param);
        other->Train(vectors.data(), count);
        flatten->ExportModel(other);
    }

    SECTION("MergeOther") {
        flatten->BatchInsertVector(vectors.data(), count / 2);
        auto other_param = std::make_shared<FlattenDataCellParameter>();
        other_param->FromJson(param_json);
        auto other = FlattenInterface::MakeInstance(other_param, common_param);
        auto shifted = vectors;
        shifted.front() += 100.0F;
        other->Train(shifted.data(), count);
        other->BatchInsertVector(shifted.data() + (count / 2) * dim, count / 2);
        REQUIRE_THROWS_AS(flatten->MergeOther(other, count / 2), VsagException);
        REQUIRE(flatten->TotalCount() == count / 2);

        other = FlattenInterface::MakeInstance(other_param, common_param);
        flatten->ExportModel(other);
        other->BatchInsertVector(vectors.data() + (count / 2) * dim, count / 2);
        flatten->MergeOther(other, count / 2);
        REQUIRE(flatten->TotalCount() == count);
    }

    SECTION("Metadata methods") {
        REQUIRE_FALSE(flatten->GetQuantizerName().empty());
        REQUIRE(flatten->GetMetricType() == MetricType::METRIC_TYPE_L2SQR);
        REQUIRE(flatten->InMemory() == true);
        auto memory = flatten->GetMemoryUsage();
        REQUIRE(memory > 0);
    }

    SECTION("QueryWithDistanceFilter") {
        flatten->BatchInsertVector(vectors.data(), count);
        auto query = fixtures::generate_vectors(1, dim, 42);
        auto computer = flatten->FactoryComputer(query.data());
        std::vector<InnerIdType> idx(count);
        std::iota(idx.begin(), idx.end(), 0);
        std::vector<float> dists(count);
        flatten->QueryWithDistanceFilter(
            dists.data(), computer, idx.data(), count, std::numeric_limits<float>::max());
        for (InnerIdType i = 0; i < count; ++i) {
            REQUIRE(std::isfinite(dists[i]));
        }
    }
}

TEST_CASE("RaBitQSplitDataCell multi-center merge and export",
          "[ut][RaBitQSplitDataCell][multicenter]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 64;
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromString(R"({
        "codes_type":"rabitq_split", "io_params":{"type":"memory_io"},
        "quantization_params":{"type":"rabitq","rabitq_version":"split",
            "rabitq_bits_per_dim_base":8,"rabitq_bits_per_dim_filter":3,
            "rabitq_split_cluster_count":16}
    })");
    auto a = FlattenInterface::MakeInstance(param, common);
    auto b = FlattenInterface::MakeInstance(param, common);
    auto data = fixtures::generate_vectors(64, common.dim_);
    a->Train(data.data(), 32);
    b->Train(data.data() + 32 * common.dim_, 32);
    a->BatchInsertVector(data.data(), 32);
    REQUIRE_THROWS(a->MergeOther(b, 32));
    REQUIRE(a->TotalCount() == 32);
    a->ExportModel(b);
    b->BatchInsertVector(data.data() + 32 * common.dim_, 32);
    a->MergeOther(b, 32);
    REQUIRE(a->TotalCount() == 64);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellBase>(a);
    REQUIRE(split != nullptr);
    auto view = split->MakeScalarBuildView(37);
    REQUIRE(view != nullptr);
    REQUIRE(view->ComputePairVectors(37, 38) == a->ComputePairVectors(37, 38));
    REQUIRE(view->ComputePairVectors(37, 38) > 0.0F);
    auto query = data.data() + 37 * common.dim_;
    InnerIdType ids[] = {37, 38};
    float distances[2];
    auto computer = a->FactoryComputer(query);
    a->Query(distances, computer, ids, 2);
    REQUIRE(distances[0] < distances[1]);
    REQUIRE(a->UpdateVector(query, 38));
    REQUIRE(view->ComputePairVectors(37, 38) == 0.0F);
    a->Query(distances, computer, ids, 2);
    REQUIRE(distances[0] == distances[1]);
}

TEST_CASE("RaBitQSplitDataCell IP metric", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 16;
    auto vectors = fixtures::generate_vectors(count, dim);
    auto queries = fixtures::generate_vectors(2, dim, 42);

    constexpr const char* param_str = R"(
        {
            "codes_type": "rabitq_split",
            "io_params": {
                "type": "memory_io"
            },
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 4
            }
        }
        )";

    auto param_json = JsonType::Parse(param_str);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), count);
    flatten->BatchInsertVector(vectors.data(), count);

    REQUIRE(std::dynamic_pointer_cast<RaBitQSplitDataCellBase>(flatten)->MakeScalarBuildView(0) ==
            nullptr);
    std::vector<InnerIdType> idx(count);
    std::iota(idx.begin(), idx.end(), 0);
    std::vector<float> dists(count);
    std::vector<float> lower_bounds(count);

    auto computer = flatten->FactoryComputer(queries.data());
    flatten->Query(dists.data(), computer, idx.data(), count);
    for (InnerIdType i = 0; i < count; ++i) {
        REQUIRE(std::isfinite(dists[i]));
    }

    flatten->QueryWithDistanceLowerBound(
        dists.data(), lower_bounds.data(), computer, idx.data(), count);
    for (InnerIdType i = 0; i < count; ++i) {
        REQUIRE(std::isfinite(dists[i]));
    }
}

TEST_CASE("RaBitQSplitDataCell hybrid IO (1bit in memory, supplement on disk)",
          "[ut][RaBitQSplitDataCell]") {
    // Verifies the mixed IO mode: one-bit traversal codes stay in memory
    // (block_memory_io) while xbit supplement codes are backed by file IO
    // (async_io, which transparently falls back to buffer_io when libaio
    // is unavailable). Behaviour must be numerically identical to the
    // memory-only baseline. Because RaBitQ training uses a random
    // orthogonal projection (std::random_device-seeded), the two cells
    // cannot be trained independently and still produce identical codes.
    // Instead we train + populate the memory-only cell first and then
    // Serialize -> Deserialize into the hybrid cell so both share the
    // same projection matrix and bytes.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 50;
    auto vectors = fixtures::generate_vectors(count, dim);
    auto queries = fixtures::generate_vectors(4, dim, 31);

    const std::string tmp_prefix = "/tmp/vsag_rabitq_split_hybrid_ut_" + std::to_string(::getpid());
    struct TempFileCleanup {
        explicit TempFileCleanup(std::string prefix) : prefix_(std::move(prefix)) {
            cleanup();
        }

        ~TempFileCleanup() {
            cleanup();
        }

        void
        cleanup() const {
            for (const auto& suffix : {"_base", "_base_onebit", "_base_supplement"}) {
                std::remove((prefix_ + suffix).c_str());
            }
        }

        std::string prefix_;
    } cleanup(tmp_prefix);

    struct SplitCase {
        uint64_t base_bits;
        uint64_t filter_bits;
    };
    const SplitCase split_cases[] = {{1, 1}, {4, 1}, {7, 1}, {8, 3}};
    for (const auto split_case : split_cases) {
        auto memory_param_str = fmt::format(R"({{
            "codes_type": "rabitq_split",
            "io_params": {{ "type": "block_memory_io" }},
            "quantization_params": {{
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": {},
                "rabitq_bits_per_dim_filter": {}
            }}
        }})",
                                            split_case.base_bits,
                                            split_case.filter_bits);
        auto hybrid_param_str = fmt::format(R"({{
            "codes_type": "rabitq_split",
            "io_params": {{
                "type": "block_memory_io",
                "file_path": "{}_base"
            }},
            "supplement_io_params": {{
                "type": "async_io"
            }},
            "quantization_params": {{
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": {},
                "rabitq_bits_per_dim_filter": {}
            }}
        }})",
                                            tmp_prefix,
                                            split_case.base_bits,
                                            split_case.filter_bits);

        auto mem_param = std::make_shared<FlattenDataCellParameter>();
        mem_param->FromJson(JsonType::Parse(memory_param_str));
        auto hyb_param = std::make_shared<FlattenDataCellParameter>();
        hyb_param->FromJson(JsonType::Parse(hybrid_param_str));
        REQUIRE(hyb_param->supplement_io_parameter != nullptr);

        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.dim_ = dim;
        common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

        auto mem_cell = FlattenInterface::MakeInstance(mem_param, common_param);
        auto hyb_cell = FlattenInterface::MakeInstance(hyb_param, common_param);

        REQUIRE(mem_cell->InMemory());
        REQUIRE_FALSE(hyb_cell->InMemory());

        mem_cell->Train(vectors.data(), count);
        mem_cell->BatchInsertVector(vectors.data(), count);

        // Sync trained model + codes from mem_cell into hyb_cell so both
        // share the same RaBitQ projection / codes.
        std::stringstream ss;
        IOStreamWriter writer(ss);
        mem_cell->Serialize(writer);
        IOStreamReader reader(ss);
        hyb_cell->Deserialize(reader);
        REQUIRE(hyb_cell->TotalCount() == mem_cell->TotalCount());
        auto hybrid = std::dynamic_pointer_cast<RaBitQSplitDataCellBase>(hyb_cell);
        REQUIRE(hybrid != nullptr);
        REQUIRE(hybrid->MakeScalarBuildView(0) == nullptr);

        std::vector<InnerIdType> idx(count);
        std::iota(idx.begin(), idx.end(), 0);

        for (uint64_t query_id = 0; query_id < 4; ++query_id) {
            auto* query = queries.data() + query_id * dim;
            auto mem_computer = mem_cell->FactoryComputer(query);
            auto hyb_computer = hyb_cell->FactoryComputer(query);

            std::vector<float> mem_dists(count);
            std::vector<float> hyb_dists(count);
            mem_cell->Query(mem_dists.data(), mem_computer, idx.data(), count);
            hyb_cell->Query(hyb_dists.data(), hyb_computer, idx.data(), count);
            for (InnerIdType id = 0; id < count; ++id) {
                REQUIRE(mem_dists[id] == hyb_dists[id]);
            }

            std::vector<float> mem_lb(count), hyb_lb(count);
            mem_cell->QueryWithDistanceLowerBound(
                mem_dists.data(), mem_lb.data(), mem_computer, idx.data(), count);
            hyb_cell->QueryWithDistanceLowerBound(
                hyb_dists.data(), hyb_lb.data(), hyb_computer, idx.data(), count);
            for (InnerIdType id = 0; id < count; ++id) {
                REQUIRE(mem_dists[id] == hyb_dists[id]);
                REQUIRE(mem_lb[id] == hyb_lb[id]);
            }

            std::vector<float> mem_hint_dists(count);
            std::vector<float> hyb_hint_dists(count);
            mem_cell->QueryWithDistanceHint(
                mem_hint_dists.data(), mem_dists.data(), mem_computer, idx.data(), count);
            hyb_cell->QueryWithDistanceHint(
                hyb_hint_dists.data(), hyb_dists.data(), hyb_computer, idx.data(), count);
            for (InnerIdType id = 0; id < count; ++id) {
                REQUIRE(mem_hint_dists[id] == hyb_hint_dists[id]);
            }
        }
    }
}

TEST_CASE("RaBitQ split deserialization clamps empty backing capacity",
          "[ut][FlattenDataCell][RaBitQSplitDataCell][review_round5]") {
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "codes_type":"rabitq_split",
        "io_params":{"type":"memory_io"},
        "quantization_params":{"type":"rabitq","rabitq_bits_per_dim_base":3}
    })"));
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 64;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto empty = FlattenInterface::MakeInstance(param, common);
    auto restored = FlattenInterface::MakeInstance(param, common);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    empty->Serialize(writer);
    stream.seekg(0);
    IOStreamReader reader(stream);
    restored->Deserialize(reader);
    REQUIRE(restored->max_capacity_ == 0);
    constexpr InnerIdType count = 64;
    restored->Resize(count);
    auto vectors = fixtures::generate_vectors(count, common.dim_);
    restored->Train(vectors.data(), count);
    restored->BatchInsertVector(vectors.data(), count);
    REQUIRE(restored->TotalCount() == count);
}

TEST_CASE("Flatten models export into MemoryIO temporary storage",
          "[ut][FlattenDataCell][RaBitQSplitDataCell][review_round5]") {
    const bool split = GENERATE(false, true);
    auto json = JsonType::Parse(R"({
        "io_params":{"type":"block_memory_io"},
        "quantization_params":{"type":"sq8"}
    })");
    if (split) {
        json["codes_type"].SetString("rabitq_split");
        json["quantization_params"]["type"].SetString("rabitq");
        json["quantization_params"]["rabitq_bits_per_dim_base"].SetInt(3);
    }
    auto source_param = std::make_shared<FlattenDataCellParameter>();
    source_param->FromJson(json);
    json["io_params"]["type"].SetString("memory_io");
    auto target_param = std::make_shared<FlattenDataCellParameter>();
    target_param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = 32;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto source = FlattenInterface::MakeInstance(source_param, common);
    auto target = FlattenInterface::MakeInstance(target_param, common);
    constexpr InnerIdType count = 64;
    auto vectors = fixtures::generate_vectors(count, common.dim_);
    source->Train(vectors.data(), count);
    REQUIRE_NOTHROW(source->ExportModel(target));
    REQUIRE(source->code_size_ == target->code_size_);
    std::vector<uint8_t> expected(source->code_size_);
    std::vector<uint8_t> actual(target->code_size_);
    for (InnerIdType id = 0; id < count; ++id) {
        const auto* vector = vectors.data() + static_cast<uint64_t>(id) * common.dim_;
        REQUIRE(source->Encode(vector, expected.data()));
        REQUIRE(target->Encode(vector, actual.data()));
        REQUIRE(actual == expected);
    }
}
