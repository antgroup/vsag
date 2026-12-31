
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
#include <array>
#include <atomic>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <future>
#include <numeric>
#include <sstream>
#include <thread>
#include <tuple>
#include <type_traits>
#include <utility>

#include "allocator/memory_record_allocator.h"
#include "core/temp_dir.h"
#include "flatten_interface_test.h"
#include "flatten_optimized_build_interface.h"
#include "hgraph_rabitq_fused_datacell.h"
#include "impl/allocator/default_allocator.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index_common_param.h"
#include "inner_string_params.h"
#include "io/common/io_type_dispatch.h"
#include "io/memory_io/memory_io_parameter.h"
#include "quantization/fp32_quantizer.h"
#include "quantization/rabitq_quantization/rabitq_quantizer.h"
#include "quantization/transform_quantization/transform_quantizer.h"
#include "rabitq_split_datacell.h"
#include "unittest.h"

using namespace vsag;

namespace {

template <typename Callback>
void
WithRaBitQSplitTestCell(const FlattenInterfacePtr& flatten,
                        const IOParamPtr& io_param,
                        Callback&& callback) {
    VisitIOKind(io_param->Kind(), [&](auto tag) {
        using IO = typename decltype(tag)::Type;
        if constexpr (std::is_void_v<IO> or std::is_same_v<IO, UringIO>) {
            FAIL("unsupported IO in the split RaBitQ regression");
        } else {
            using Split = RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, IO>;
            auto cell = std::dynamic_pointer_cast<Split>(flatten);
            REQUIRE(cell != nullptr);
            callback(*cell);
        }
    });
}

class FailingBatchLayout : public FixedLayout<MemoryIO> {
public:
    using FixedLayout<MemoryIO>::FixedLayout;
    static constexpr bool InMemory = false;

    bool
    MultiRead(const InnerIdType*, uint64_t, uint8_t*, Allocator*) const {
        return false;
    }
};

bool
IsNaNBitPattern(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return (bits & 0x7FFFFFFFU) > 0x7F800000U;
}

class RejectSecondThreadPool final : public ThreadPool {
public:
    ~RejectSecondThreadPool() override {
        this->WaitUntilEmpty();
    }

    void
    WaitUntilEmpty() override {
        release_.store(true, std::memory_order_release);
        if (worker_.joinable()) {
            worker_.join();
        }
    }

    void
    SetQueueSizeLimit(uint64_t) override {
    }

    void
    SetPoolSize(uint64_t) override {
    }

    std::future<void>
    Enqueue(std::function<void(void)> task) override {
        const uint64_t submission = submissions_.fetch_add(1, std::memory_order_relaxed);
        if (submission > 0) {
            release_.store(true, std::memory_order_release);
            throw std::runtime_error("injected enqueue failure");
        }

        worker_ = std::thread([this, task = std::move(task)]() mutable {
            while (not release_.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            task_started_.store(true, std::memory_order_release);
            task();
        });
        return {};
    }

    [[nodiscard]] bool
    TaskStarted() const {
        return task_started_.load(std::memory_order_acquire);
    }

private:
    std::atomic<uint64_t> submissions_{0};
    std::atomic<bool> release_{false};
    std::atomic<bool> task_started_{false};
    std::thread worker_{};
};

}  // namespace

TEST_CASE("FlattenDataCell prefetch stride follows storage type", "[ut][FlattenDataCell]") {
    using Quantizer = FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>;
    FlattenDataCell<Quantizer, FixedLayout<MemoryIO>> memory_cell;
    FlattenDataCell<Quantizer, FailingBatchLayout> file_cell;
    REQUIRE(memory_cell.prefetch_stride_code_ == 6);
    REQUIRE(file_cell.prefetch_stride_code_ == 1);
}

TEST_CASE("SQ8 pairwise tiles preserve stored L2 distances", "[ut][FlattenDataCell][sq8_tile]") {
    auto io = GENERATE("memory_io", "block_memory_io");
    const uint64_t dim = GENERATE(13, 16, 65, 960);
    auto json = JsonType::Parse(R"({"io_params":{"type":"memory_io"},
                                  "quantization_params":{"type":"sq8"}})");
    json["io_params"]["type"].SetString(io);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(json);
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto cell = FlattenInterface::MakeInstance(param, common);
    auto* tile = dynamic_cast<FlattenPairwiseDistanceInterface*>(cell.get());
    REQUIRE(tile != nullptr);
    constexpr InnerIdType count = 75;
    auto data = fixtures::generate_vectors(count, dim, 42);
    cell->Train(data.data(), count);
    cell->BatchInsertVector(data.data(), count);
    std::vector<InnerIdType> targets(count);
    for (InnerIdType i = 0; i < count; ++i) targets[i] = (i * 19) % count;
    const std::array<InnerIdType, 5> sources{70, 2, 13, 2, 49};
    for (const auto diagonal : std::array<std::optional<uint64_t>, 3>{std::nullopt, 0, 68}) {
        std::vector<float> expected(sources.size() * count, -1);
        auto actual = expected;
        for (uint64_t row = 0; row < sources.size(); ++row) {
            const auto end = diagonal ? *diagonal + row : count;
            for (uint64_t col = 0; col < end; ++col)
                expected[row * count + col] = cell->ComputePairVectors(sources[row], targets[col]);
        }
        REQUIRE(tile->ComputePairwiseTile(sources, targets, actual.data(), diagonal));
        REQUIRE(std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0);
    }
    cell->SetExternalReadMutexArray(std::make_shared<PointsMutex>(count, common.allocator_.get()));
    std::vector<float> output(sources.size() * count);
    REQUIRE_FALSE(tile->ComputePairwiseTile(sources, targets, output.data(), 0));
}

TEST_CASE("FlattenDataCell prefetch defaults follow code size", "[ut][FlattenDataCell]") {
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "io_params": {"type": "block_memory_io"},
        "quantization_params": {"type": "fp32"}
    })"));
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    // 64 floats are 256 bytes: a short code, prefetched one line at a time, 6 codes ahead.
    common_param.dim_ = 64;
    auto short_code = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(short_code->code_size_ == 256);
    REQUIRE(short_code->prefetch_stride_code_ == 6);
    REQUIRE(short_code->prefetch_depth_code_ == 1);

    // 65 floats are 260 bytes: a medium code, prefetched whole (5 lines), 4 codes ahead.
    common_param.dim_ = 65;
    auto medium_code = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(medium_code->code_size_ == 260);
    REQUIRE(medium_code->prefetch_stride_code_ == 4);
    REQUIRE(medium_code->prefetch_depth_code_ == 5);

    // 256 floats are 1024 bytes: the longest code that is still prefetched whole (16 lines).
    common_param.dim_ = 256;
    auto longest_whole_code = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(longest_whole_code->code_size_ == 1024);
    REQUIRE(longest_whole_code->prefetch_stride_code_ == 4);
    REQUIRE(longest_whole_code->prefetch_depth_code_ == 16);

    // 257 floats are 1028 bytes: a long code keeps the generic defaults.
    common_param.dim_ = 257;
    auto long_code = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(long_code->code_size_ == 1028);
    REQUIRE(long_code->prefetch_stride_code_ == 1);
    REQUIRE(long_code->prefetch_depth_code_ == 1);
}

TEST_CASE("FlattenDataCell rejects invalid distance reads", "[ut][Flatten][invalid_reads]") {
    IndexCommonParam common;
    common.dim_ = 8;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.allocator_ = std::make_shared<DefaultAllocator>();
    auto quantizer = std::make_shared<FP32QuantizerParameter>();
    auto io = std::make_shared<MemoryIOParameter>();
    using Cell = FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_IP>, FixedLayout<MemoryIO>>;
    Cell cell(quantizer, io, common);
    float vector[8] = {0.25F};
    cell.Train(vector, 1);
    cell.Resize(10);
    cell.InsertVector(vector, 0);
    auto computer = cell.FactoryComputer(vector);
    InnerIdType ids[4] = {0, 0, 0, 1};
    float distances[4] = {};
    SECTION("empty batch accepts null buffers without changing statistics") {
        SearchStatistics stats;
        QueryContext context{.stats = &stats};
        stats.io_cnt.store(7, std::memory_order_relaxed);
        stats.distance_evaluations.store(11, std::memory_order_relaxed);
        cell.Query(nullptr, computer, nullptr, 0, &context);
        CHECK(stats.io_cnt.load(std::memory_order_relaxed) == 7);
        CHECK(stats.distance_evaluations.load(std::memory_order_relaxed) == 11);
    }

    SECTION("reserved and sentinel IDs") {
        CHECK_THROWS_AS(cell.Query(distances, computer, ids + 3, 1), VsagException);
        CHECK_THROWS_AS(cell.Query(distances, computer, ids, 4), VsagException);
        CHECK_THROWS_AS(cell.ComputePairVectors(0, 1), VsagException);
        CHECK_THROWS_AS(cell.ComputePairVectors(1, 0), VsagException);
        ids[0] = std::numeric_limits<InnerIdType>::max();
        CHECK_THROWS_AS(cell.Query(distances, computer, ids, 1), VsagException);
    }
    SECTION("failed leases for valid IDs") {
        cell.SetIO(std::make_shared<MemoryIO>(common.allocator_.get()));
        ids[3] = 0;
        CHECK_THROWS_AS(cell.Query(distances, computer, ids, 1), VsagException);
        CHECK_THROWS_AS(cell.Query(distances, computer, ids, 4), VsagException);
        CHECK_THROWS_AS(cell.ComputePairVectors(0, 0), VsagException);
    }
    SECTION("failed batch read") {
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_IP>, FailingBatchLayout> failing(
            quantizer, io, common);
        failing.InsertVector(vector, 0);
        ids[3] = 0;
        CHECK_THROWS_AS(failing.Query(distances, computer, ids, 4), VsagException);
    }
}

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

namespace {
class MergeCommitLayout : public FixedLayout<MemoryIO> {
public:
    using FixedLayout<MemoryIO>::FixedLayout;
    bool fail_flush{false};
    uint64_t flushes{0};
    void
    Flush() {
        ++flushes;
        if (fail_flush) {
            throw std::runtime_error("injected MergeOther commit failure");
        }
        FixedLayout<MemoryIO>::Flush();
    }
};
}  // namespace

TEST_CASE("Flatten merge commits physical rows before publishing their count",
          "[ut][FlattenDataCell][merge]") {
    // The concrete LayoutTmpl is the existing Flush seam. Fail only its
    // commit and drive the unmodified production FlattenDataCell::MergeOther.
    using Quantizer = FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>;
    using Cell = FlattenDataCell<Quantizer, MergeCommitLayout>;
    auto quantizer_param = std::make_shared<FP32QuantizerParameter>();
    auto io = std::make_shared<MemoryIOParameter>();
    auto common = IndexCommonParam();
    common.dim_ = 4;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto source = std::make_shared<Cell>(quantizer_param, io, common);
    auto target = std::make_shared<Cell>(quantizer_param, io, common);
    const std::vector<float> vector{1, 2, 3, 4};
    source->Train(vector.data(), 1);
    source->InsertVector(vector.data(), 0);
    target->Train(vector.data(), 1);
    target->layout_->fail_flush = true;
    REQUIRE_THROWS_AS(target->MergeOther(source, 0), std::runtime_error);
    REQUIRE(target->TotalCount() == 0);
    target->layout_->fail_flush = false;
    target->MergeOther(source, 0);
    REQUIRE(target->TotalCount() == 1);
    REQUIRE(target->layout_->flushes == 2);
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

TEST_CASE("FlattenDataCell scattered half input preserves stored rows",
          "[ut][FlattenDataCell][half_input][scattered_ids]") {
    const auto dtype = GENERATE(DataTypes::DATA_TYPE_FP16, DataTypes::DATA_TYPE_BF16);
    constexpr uint64_t dim = 5;
    constexpr InnerIdType count = 3;
    const bool is_fp16 = dtype == DataTypes::DATA_TYPE_FP16;
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(fmt::format(R"({{
        "io_params": {{"type": "memory_io"}},
        "quantization_params": {{"type": "{}"}}
    }})",
                                                is_fp16 ? "fp16" : "bf16")));
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.dim_ = dim;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = dtype;
    auto cell = FlattenInterface::MakeInstance(param, common);
    REQUIRE(cell->GetQuantizerCodeSize() == dim * sizeof(uint16_t));

    // Exact encodings of 1, 2, and 4. Padding makes the old float-stride bug
    // fail deterministically on row contents rather than reading out of bounds.
    const std::array<uint16_t, count> values =
        is_fp16 ? std::array<uint16_t, count>{0x3C00, 0x4000, 0x4400}
                : std::array<uint16_t, count>{0x3F80, 0x4000, 0x4080};
    std::array<uint16_t, 2 * count * dim> input{};
    input.fill(is_fp16 ? 0x4800 : 0x4100);  // 8 in the selected format
    for (InnerIdType row = 0; row < count; ++row) {
        std::fill_n(input.data() + row * dim, dim, values[row]);
    }
    InnerIdType ids[count] = {7, 1, 4};
    cell->Train(input.data(), count);
    cell->BatchInsertVector(input.data(), count, ids);
    REQUIRE(cell->TotalCount() == 8);
    for (InnerIdType row = 0; row < count; ++row) {
        std::array<uint8_t, dim * sizeof(uint16_t)> codes{};
        REQUIRE(cell->GetCodesById(ids[row], codes.data()));
        CHECK(std::memcmp(codes.data(), input.data() + row * dim, codes.size()) == 0);
        // Decode follows the adapter input dtype despite its float* interface.
        alignas(float) std::array<uint16_t, dim> decoded{};
        REQUIRE(cell->Decode(codes.data(), reinterpret_cast<float*>(decoded.data())));
        for (const auto value : decoded) {
            CHECK(value == values[row]);
        }
    }
}

TEST_CASE("FlattenDataCell supports SAQ", "[ut][FlattenDataCell][SAQ]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 24;
    auto vectors = fixtures::generate_vectors(count, dim, false, 2026);
    auto query = fixtures::generate_vectors(1, dim, false, 83);

    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "saq",
            "saq_avg_bits": 4,
            "saq_segment_count": 0,
            "saq_random_rotation": false
        }
    })"));

    const std::vector<MetricType> metrics = {
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE};
    for (const auto metric : metrics) {
        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.dim_ = dim;
        common_param.metric_ = metric;

        auto flatten = FlattenInterface::MakeInstance(param, common_param);
        REQUIRE(flatten != nullptr);
        REQUIRE(flatten->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_SAQ);
        REQUIRE_THROWS_AS(flatten->Train(vectors.data(), 1), VsagException);
        flatten->Train(vectors.data(), count);
        flatten->Resize(count);
        flatten->BatchInsertVector(vectors.data(), count);

        std::vector<InnerIdType> ids(count);
        std::iota(ids.begin(), ids.end(), 0);
        std::vector<float> distances(count);
        auto computer = flatten->FactoryComputer(query.data());
        flatten->Query(distances.data(), computer, ids.data(), count);
        REQUIRE(std::all_of(distances.begin(), distances.end(), [](float distance) {
            return std::isfinite(distance);
        }));
    }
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

TEST_CASE("FlattenDataCell only reports a stride for contiguous raw data",
          "[ut][FlattenDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "io_params": {"type": "block_memory_io"},
        "quantization_params": {"type": "fp32"}
    })"));
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = 4;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    uint64_t row_stride = 123;
    REQUIRE(flatten->TryGetContiguousRawFloatData(&row_stride) == nullptr);
    REQUIRE(row_stride == 0);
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

TEST_CASE("RaBitQSplitDataCell adapts prefetch bytes to split record sizes",
          "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 1
        }
    })"));
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = 960;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    using SplitCell = RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO, MemoryIO>;
    auto split_cell = std::dynamic_pointer_cast<SplitCell>(flatten);
    REQUIRE(split_cell != nullptr);
    REQUIRE(split_cell->one_bit_code_size_ == 132);
    REQUIRE(split_cell->supplement_code_size_ == 860);
    REQUIRE(split_cell->GetOneBitPrefetchBytes() == 64);
    REQUIRE(split_cell->GetSupplementPrefetchBytes() == 64);

    UnorderedMap<std::string, float> runtime_params(allocator.get());
    runtime_params[PREFETCH_DEPTH_CODE] = 16;
    REQUIRE(split_cell->SetRuntimeParameters(runtime_params));
    REQUIRE(split_cell->GetOneBitPrefetchBytes() == 3 * 64);
    REQUIRE(split_cell->GetSupplementPrefetchBytes() == 14 * 64);

    runtime_params[PREFETCH_DEPTH_CODE] = 2;
    REQUIRE(split_cell->SetRuntimeParameters(runtime_params));
    REQUIRE(split_cell->GetOneBitPrefetchBytes() == 2 * 64);
    REQUIRE(split_cell->GetSupplementPrefetchBytes() == 2 * 64);

    runtime_params[PREFETCH_DEPTH_CODE] = 0;
    REQUIRE(split_cell->SetRuntimeParameters(runtime_params));
    REQUIRE(split_cell->GetOneBitPrefetchBytes() == 0);
    REQUIRE(split_cell->GetSupplementPrefetchBytes() == 0);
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

TEST_CASE("RaBitQSplitDataCell FastScan LUT is deterministic for the same query",
          "[ut][RaBitQSplitDataCell][serialize][fastscan]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 65;
    constexpr InnerIdType count = 32;
    auto vectors = fixtures::generate_vectors(count, dim, 113);
    auto query = fixtures::generate_vectors(1, dim, 127);

    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": { "type": "memory_io" },
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 1
        }
    })");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto original = FlattenInterface::MakeInstance(param, common_param);
    original->Train(vectors.data(), count);
    original->BatchInsertVector(vectors.data(), count);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    original->Serialize(writer);

    auto restored = FlattenInterface::MakeInstance(param, common_param);
    stream.seekg(0, std::ios::beg);
    IOStreamReader reader(stream);
    restored->Deserialize(reader);

    std::array<InnerIdType, count> ids{};
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<uint8_t> original_block(original->GetFastScan32BlockSize());
    std::vector<uint8_t> restored_block(restored->GetFastScan32BlockSize());
    original->PackageFastScan32(ids.data(), count, original_block.data());
    restored->PackageFastScan32(ids.data(), count, restored_block.data());
    REQUIRE(original_block == restored_block);

    auto original_computer = original->FactoryComputer(query.data());
    auto restored_computer = restored->FactoryComputer(query.data());
    auto original_fastscan = original->FactoryFastScan32Computer(original_computer);
    auto restored_fastscan = restored->FactoryFastScan32Computer(restored_computer);

    std::array<float, count> original_high{};
    std::array<float, count> restored_high{};
    std::array<uint32_t, 1> original_mask{};
    std::array<uint32_t, 1> restored_mask{};

    original->QueryFastScan32Batch(original_high.data(),
                                   original_mask.data(),
                                   original_computer,
                                   original_fastscan,
                                   original_block.data(),
                                   count);
    restored->QueryFastScan32Batch(restored_high.data(),
                                   restored_mask.data(),
                                   restored_computer,
                                   restored_fastscan,
                                   restored_block.data(),
                                   count);
    REQUIRE(original_mask == restored_mask);
    REQUIRE(original_high == restored_high);
}

TEST_CASE("RaBitQSplitDataCell resets residual computers in place", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    constexpr uint64_t query_count = 3;
    constexpr uint64_t bucket_count = 4;
    auto vectors = fixtures::generate_vectors(count, dim, 101);
    auto queries = fixtures::generate_vectors(query_count, dim, 103);
    auto centroids = fixtures::generate_vectors(bucket_count, dim, 107);

    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": { "type": "memory_io" },
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 1
        }
    })");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), count);
    flatten->BatchInsertVector(vectors.data(), count);
    REQUIRE(flatten->SupportResidualQueryTransform());

    const uint64_t transform_size = flatten->GetResidualQueryTransformSize();
    REQUIRE(transform_size >= dim);
    std::vector<float> zero(dim, 0.0F);
    std::vector<float> zero_transform(transform_size);
    std::vector<float> query_transform(transform_size);
    std::vector<float> centroid_transform(transform_size);
    std::vector<float> residual_transform(transform_size);
    flatten->TransformResidualQuery(zero.data(), zero_transform.data());

    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> fresh_dists(count);
    std::vector<float> reset_dists(count);
    ComputerInterfacePtr reset_computer = nullptr;
    ComputerInterface* reset_identity = nullptr;
    uint8_t* reset_buffer = nullptr;
    using Quantizer = RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>;

    for (uint64_t query_id = 0; query_id < query_count; ++query_id) {
        flatten->TransformResidualQuery(queries.data() + query_id * dim, query_transform.data());
        for (uint64_t bucket_id = 0; bucket_id < bucket_count; ++bucket_id) {
            flatten->TransformResidualQuery(centroids.data() + bucket_id * dim,
                                            centroid_transform.data());
            for (uint64_t d = 0; d < transform_size; ++d) {
                residual_transform[d] =
                    query_transform[d] - centroid_transform[d] + zero_transform[d];
            }

            auto fresh_computer =
                flatten->FactoryComputerFromResidualQuery(residual_transform.data());
            flatten->ResetComputerFromResidualQuery(residual_transform.data(), reset_computer);
            auto* typed_reset = static_cast<Computer<Quantizer>*>(reset_computer.get());
            if (reset_identity == nullptr) {
                reset_identity = reset_computer.get();
                reset_buffer = typed_reset->buf_;
                REQUIRE(reset_buffer != nullptr);
            } else {
                REQUIRE(reset_computer.get() == reset_identity);
                REQUIRE(typed_reset->buf_ == reset_buffer);
            }

            flatten->Query(fresh_dists.data(), fresh_computer, ids.data(), count);
            flatten->Query(reset_dists.data(), reset_computer, ids.data(), count);
            for (InnerIdType id = 0; id < count; ++id) {
                INFO("query=" << query_id << ", bucket=" << bucket_id << ", id=" << id);
                const float tolerance = 1e-6F * std::max(1.0F, std::abs(fresh_dists[id]));
                REQUIRE(std::abs(reset_dists[id] - fresh_dists[id]) <= tolerance);
            }
        }
    }
}

TEST_CASE("RaBitQSplitDataCell fused residual clusters", "[ut][RaBitQSplitDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr uint64_t cluster_count = 16;
    constexpr uint64_t vectors_per_cluster = 20;
    constexpr uint64_t count = cluster_count * vectors_per_cluster;
    Vector<float> vectors(count * dim, 0.0F, allocator.get());
    for (uint64_t cluster = 0; cluster < cluster_count; ++cluster) {
        for (uint64_t row = 0; row < vectors_per_cluster; ++row) {
            auto* vector = vectors.data() + (cluster * vectors_per_cluster + row) * dim;
            vector[cluster] = 100.0F;
            vector[(cluster + 17) % dim] = static_cast<float>(row) * 0.001F;
        }
    }

    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 1,
            "use_fht": true
        }
    })");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    REQUIRE(split->FusedFilterBits() == 1);
    REQUIRE(split->FusedSupplementBits() == 7);
    REQUIRE(split->UsesLegacyHnswFusedCodec());
    split->TrainFusedCodec(vectors.data(), count, cluster_count);
    const auto codec_model = split->ExportFusedCodec();
    REQUIRE_FALSE(codec_model.empty());

    auto invalid_centroid_count = codec_model;
    const uint64_t oversized_count = std::numeric_limits<uint64_t>::max();
    std::memcpy(invalid_centroid_count.data() + sizeof(uint32_t),
                &oversized_count,
                sizeof(oversized_count));
    REQUIRE_THROWS(split->ImportFusedCodec(invalid_centroid_count));

    auto trailing_codec_model = codec_model;
    trailing_codec_model.push_back('\0');
    REQUIRE_THROWS(split->ImportFusedCodec(trailing_codec_model));

    Vector<uint8_t> one_bit(split->OneBitCodeSize(), allocator.get());
    Vector<uint8_t> supplement(split->SupplementCodeSize(), allocator.get());
    const float invalid_values[] = {std::numeric_limits<float>::quiet_NaN(),
                                    std::numeric_limits<float>::infinity(),
                                    -std::numeric_limits<float>::infinity()};
    constexpr uint8_t output_sentinel = 0xA5;
    for (const float invalid_value : invalid_values) {
        CAPTURE(invalid_value);
        std::vector<float> invalid_training(vectors.data(), vectors.data() + vectors.size());
        invalid_training[0] = invalid_value;
        REQUIRE_THROWS(split->TrainFusedCodec(invalid_training.data(), count, cluster_count));
        REQUIRE(split->ExportFusedCodec() == codec_model);

        std::vector<float> invalid_vector(vectors.data(), vectors.data() + dim);
        invalid_vector[0] = invalid_value;
        std::fill(one_bit.begin(), one_bit.end(), output_sentinel);
        std::fill(supplement.begin(), supplement.end(), output_sentinel);
        uint32_t invalid_cluster_id = cluster_count;
        REQUIRE_FALSE(split->EncodeFused(
            invalid_vector.data(), one_bit.data(), supplement.data(), &invalid_cluster_id));
        REQUIRE(invalid_cluster_id == cluster_count);
        REQUIRE(std::all_of(one_bit.begin(), one_bit.end(), [](uint8_t value) {
            return value == output_sentinel;
        }));
        REQUIRE(std::all_of(supplement.begin(), supplement.end(), [](uint8_t value) {
            return value == output_sentinel;
        }));
    }

    UnorderedSet<uint32_t> assigned_clusters(allocator.get());
    for (uint64_t cluster = 0; cluster < cluster_count; ++cluster) {
        uint32_t cluster_id = 0;
        REQUIRE(split->EncodeFused(vectors.data() + cluster * vectors_per_cluster * dim,
                                   one_bit.data(),
                                   supplement.data(),
                                   &cluster_id));
        assigned_clusters.insert(cluster_id);
    }
    REQUIRE(assigned_clusters.size() == cluster_count);

    auto computer = split->FactoryFusedComputer(vectors.data());
    uint32_t cluster_id = 0;
    REQUIRE(split->EncodeFused(vectors.data(), one_bit.data(), supplement.data(), &cluster_id));
    float coarse_distance = 0.0F;
    float lower_bound = 0.0F;
    float filter_inner_product = 0.0F;
    REQUIRE(split->ComputeFusedOneBitWithFilterIP(computer,
                                                  cluster_id,
                                                  one_bit.data(),
                                                  supplement.data(),
                                                  &coarse_distance,
                                                  &lower_bound,
                                                  &filter_inner_product,
                                                  nullptr));
    REQUIRE(IsNaNBitPattern(filter_inner_product));
    float full_distance = 0.0F;
    REQUIRE_FALSE(split->ComputeFusedFullWithFilterIP(
        computer, cluster_id, one_bit.data(), supplement.data(), 0.0F, &full_distance, nullptr));
    REQUIRE(split->ComputeFusedFull(
        computer, cluster_id, one_bit.data(), supplement.data(), &full_distance, nullptr));
    REQUIRE(std::isfinite(coarse_distance));
    REQUIRE(std::isfinite(lower_bound));
    REQUIRE(std::isfinite(full_distance));

    QueryContext narrow_context;
    narrow_context.rabitq_error_rate = 0.95F;
    QueryContext wide_context;
    wide_context.rabitq_error_rate = 3.8F;
    float narrow_distance = 0.0F;
    float narrow_lower_bound = 0.0F;
    float wide_distance = 0.0F;
    float wide_lower_bound = 0.0F;
    REQUIRE(split->ComputeFusedOneBitWithFilterIP(computer,
                                                  cluster_id,
                                                  one_bit.data(),
                                                  supplement.data(),
                                                  &narrow_distance,
                                                  &narrow_lower_bound,
                                                  nullptr,
                                                  &narrow_context));
    REQUIRE(split->ComputeFusedOneBitWithFilterIP(computer,
                                                  cluster_id,
                                                  one_bit.data(),
                                                  supplement.data(),
                                                  &wide_distance,
                                                  &wide_lower_bound,
                                                  nullptr,
                                                  &wide_context));
    REQUIRE(std::abs(coarse_distance - narrow_distance) <= 1e-6F);
    REQUIRE(std::abs(coarse_distance - wide_distance) <= 1e-6F);
    const float default_gap = coarse_distance - lower_bound;
    const float narrow_gap = narrow_distance - narrow_lower_bound;
    const float wide_gap = wide_distance - wide_lower_bound;
    REQUIRE(default_gap > 1e-6F);
    REQUIRE(std::abs(narrow_gap - 0.5F * default_gap) <= 1e-4F * default_gap + 1e-6F);
    REQUIRE(std::abs(wide_gap - 2.0F * default_gap) <= 1e-4F * default_gap + 1e-6F);
}

TEST_CASE("RaBitQSplitDataCell native fused bit splits", "[ut][RaBitQSplitDataCell]") {
    const bool external = GENERATE(false, true);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint32_t cluster_count = 16;
    constexpr InnerIdType count = 64;
    struct FusedSplitCase {
        uint32_t filter_bits;
        uint32_t supplement_bits;
        uint64_t dim;
    };
    const FusedSplitCase cases[] = {
        {1, 3, 65},
        {2, 6, 960},
        {3, 5, 65},
        {4, 4, 960},
    };

    constexpr const char* param_template = R"(
        {{
            "codes_type": "rabitq_split",
            "io_params": {{
                "type": "memory_io"
            }},
            "quantization_params": {{
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": {},
                "rabitq_bits_per_dim_filter": {},
                "use_fht": true
            }}
        }}
    )";

    for (const auto& split_case : cases) {
        CAPTURE(split_case.filter_bits, split_case.supplement_bits, split_case.dim);
        const uint32_t base_bits = split_case.filter_bits + split_case.supplement_bits;
        auto param_json =
            JsonType::Parse(fmt::format(param_template, base_bits, split_case.filter_bits));
        auto param = std::make_shared<FlattenDataCellParameter>();
        param->FromJson(param_json);

        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.dim_ = split_case.dim;
        common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

        auto vectors = fixtures::generate_vectors(
            count, split_case.dim, false, 31 + static_cast<int>(split_case.filter_bits));
        auto query = fixtures::generate_vectors(
            1, split_case.dim, false, 71 + static_cast<int>(split_case.filter_bits));
        auto encoded_vectors = fixtures::generate_vectors(
            3, split_case.dim, false, 51 + static_cast<int>(split_case.filter_bits));
        auto flatten = FlattenInterface::MakeInstance(param, common_param);
        flatten->Train(vectors.data(), count);
        auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
        REQUIRE(split != nullptr);
        REQUIRE(split->FusedFilterBits() == split_case.filter_bits);
        REQUIRE(split->FusedSupplementBits() == split_case.supplement_bits);
        REQUIRE_FALSE(split->UsesLegacyHnswFusedCodec());

        split->TrainFusedCodec(vectors.data(), count, cluster_count);
        auto graph_param = std::make_shared<GraphDataCellParameter>();
        graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
        graph_param->max_degree_ = 8;
        graph_param->init_max_capacity_ = 4;
        auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(graph_param,
                                                                 split->OneBitCodeSize(),
                                                                 split->SupplementCodeSize(),
                                                                 common_param,
                                                                 external ? split : nullptr);
        split->AttachFusedCodeStorage(graph.get());
        auto optimized_build = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
        REQUIRE(optimized_build != nullptr);
        auto build_pool = SafeThreadPool::FactoryDefaultThreadPool();
        build_pool->SetPoolSize(4);
        flatten->Resize(4);
        REQUIRE(optimized_build->BeginOptimizedBuild({build_pool, 4}));
        Vector<uint8_t> filter_code(split->OneBitCodeSize(), allocator.get());
        for (InnerIdType id = 0; id < 4; ++id) {
            flatten->InsertVector(
                encoded_vectors.data() + static_cast<uint64_t>(id % 3) * split_case.dim, id);
        }
        REQUIRE(std::isfinite(flatten->ComputePairVectors(0, 3)));
        optimized_build->FinalizeOptimizedBuild();
        REQUIRE_FALSE(optimized_build->IsOptimizedBuildActive());
        Vector<uint8_t> supplement_code(split->SupplementCodeSize(), allocator.get());
        auto computer = split->FactoryFusedComputer(query.data());
        REQUIRE(computer != nullptr);

        for (InnerIdType id = 0; id < 3; ++id) {
            const auto* encoded_vector =
                encoded_vectors.data() + static_cast<uint64_t>(id) * split_case.dim;
            flatten->InsertVector(encoded_vector, id);
            uint32_t cluster_id = cluster_count;
            REQUIRE(split->EncodeFused(
                encoded_vector, filter_code.data(), supplement_code.data(), &cluster_id));
            REQUIRE(cluster_id < cluster_count);
            graph->SetNodeCodes(id,
                                static_cast<LabelType>(id),
                                cluster_id,
                                filter_code.data(),
                                supplement_code.data());

            float coarse_distance = 0.0F;
            float lower_bound = 0.0F;
            float filter_inner_product = 0.0F;
            REQUIRE(split->ComputeFusedOneBitWithFilterIP(computer,
                                                          cluster_id,
                                                          filter_code.data(),
                                                          supplement_code.data(),
                                                          &coarse_distance,
                                                          &lower_bound,
                                                          &filter_inner_product,
                                                          nullptr));
            REQUIRE(std::isfinite(coarse_distance));
            REQUIRE(std::isfinite(lower_bound));
            if (split_case.filter_bits == 1) {
                REQUIRE(IsNaNBitPattern(filter_inner_product));
            } else {
                REQUIRE(std::isfinite(filter_inner_product));
            }

            float direct_full_distance = 0.0F;
            REQUIRE(split->ComputeFusedFull(computer,
                                            cluster_id,
                                            filter_code.data(),
                                            supplement_code.data(),
                                            &direct_full_distance,
                                            nullptr));
            REQUIRE(std::isfinite(direct_full_distance));

            if (split_case.filter_bits >= 2) {
                float hinted_full_distance = 0.0F;
                REQUIRE(split->ComputeFusedFullWithFilterIP(computer,
                                                            cluster_id,
                                                            filter_code.data(),
                                                            supplement_code.data(),
                                                            filter_inner_product,
                                                            &hinted_full_distance,
                                                            nullptr));
                REQUIRE(std::isfinite(hinted_full_distance));
                const float tolerance = 2e-4F * std::max({1.0F,
                                                          std::abs(direct_full_distance),
                                                          std::abs(hinted_full_distance)});
                REQUIRE(std::abs(direct_full_distance - hinted_full_distance) <= tolerance);
                REQUIRE_FALSE(
                    split->ComputeFusedFullWithFilterIP(computer,
                                                        cluster_id,
                                                        filter_code.data(),
                                                        supplement_code.data(),
                                                        std::numeric_limits<float>::quiet_NaN(),
                                                        &hinted_full_distance,
                                                        nullptr));

                RaBitQFusedTraversalQuery traversal_query;
                REQUIRE(split->GetFusedTraversalQuery(computer, &traversal_query));
                std::vector<uint8_t> invalid_filter_code(filter_code.begin(), filter_code.end());
                const float invalid_metadata = std::numeric_limits<float>::quiet_NaN();
                std::memcpy(invalid_filter_code.data() + traversal_query.one_bit_metadata_offset,
                            &invalid_metadata,
                            sizeof(invalid_metadata));
                REQUIRE_FALSE(split->ComputeFusedOneBitWithFilterIP(computer,
                                                                    cluster_id,
                                                                    invalid_filter_code.data(),
                                                                    supplement_code.data(),
                                                                    &coarse_distance,
                                                                    &lower_bound,
                                                                    &filter_inner_product,
                                                                    nullptr));
                REQUIRE(split->ComputeFusedFull(computer,
                                                cluster_id,
                                                invalid_filter_code.data(),
                                                supplement_code.data(),
                                                &direct_full_distance,
                                                nullptr));

                auto invalid_bound_code =
                    std::vector<uint8_t>(filter_code.begin(), filter_code.end());
                const float overflowing_error_unit = std::numeric_limits<float>::max();
                std::memcpy(invalid_bound_code.data() + traversal_query.one_bit_metadata_offset +
                                2U * sizeof(float),
                            &overflowing_error_unit,
                            sizeof(overflowing_error_unit));
                coarse_distance = std::numeric_limits<float>::max();
                REQUIRE_FALSE(split->ComputeFusedOneBitWithFilterIP(computer,
                                                                    cluster_id,
                                                                    invalid_bound_code.data(),
                                                                    supplement_code.data(),
                                                                    &coarse_distance,
                                                                    &lower_bound,
                                                                    &filter_inner_product,
                                                                    nullptr));
                REQUIRE(std::isfinite(coarse_distance));
                REQUIRE(coarse_distance < std::numeric_limits<float>::max());

                graph->SetNodeCodes(id,
                                    static_cast<LabelType>(id),
                                    cluster_id,
                                    invalid_bound_code.data(),
                                    supplement_code.data());
                SearchStatistics no_reorder_stats;
                QueryContext no_reorder_context;
                no_reorder_context.stats = &no_reorder_stats;
                no_reorder_context.enable_rabitq_reorder = false;
                const InnerIdType query_id = id;
                float filtered_distance = std::numeric_limits<float>::max();
                flatten->QueryWithDistanceFilter(&filtered_distance,
                                                 computer,
                                                 &query_id,
                                                 1,
                                                 std::numeric_limits<float>::max(),
                                                 &no_reorder_context);
                REQUIRE(filtered_distance == coarse_distance);
                REQUIRE(no_reorder_stats.rabitq_filter_count.load() == 1);
                REQUIRE(no_reorder_stats.rabitq_full_count.load() == 0);
                REQUIRE(no_reorder_stats.rabitq_filter_fallback_full_count.load() == 0);
                graph->SetNodeCodes(id,
                                    static_cast<LabelType>(id),
                                    cluster_id,
                                    filter_code.data(),
                                    supplement_code.data());
            } else {
                float hinted_full_distance = 0.0F;
                REQUIRE_FALSE(split->ComputeFusedFullWithFilterIP(computer,
                                                                  cluster_id,
                                                                  filter_code.data(),
                                                                  supplement_code.data(),
                                                                  0.0F,
                                                                  &hinted_full_distance,
                                                                  nullptr));
            }
        }

        const std::array<InnerIdType, 5> ids{2, 0, 1, 2, 0};
        std::array<float, 5> expected{}, actual{};
        flatten->Query(expected.data(), computer, ids.data(), ids.size(), nullptr);
        flatten->QueryWithDistanceFilter(actual.data(),
                                         computer,
                                         ids.data(),
                                         ids.size(),
                                         std::numeric_limits<float>::max(),
                                         nullptr);
        if (split_case.filter_bits == 3 and split_case.supplement_bits == 5) {
            // The AVX-512 full-code kernel and the filter-IP refinement sum in a different order.
            for (uint64_t i = 0; i < ids.size(); ++i) {
                REQUIRE_THAT(actual[i], Catch::Matchers::WithinULP(expected[i], 4));
            }
        } else {
            REQUIRE(actual == expected);
        }

        constexpr InnerIdType alias_id = 3;
        flatten->InsertVector(encoded_vectors.data(), alias_id);
        uint32_t alias_cluster_id = cluster_count;
        REQUIRE(split->EncodeFused(
            encoded_vectors.data(), filter_code.data(), supplement_code.data(), &alias_cluster_id));
        graph->SetNodeCodes(alias_id,
                            static_cast<LabelType>(alias_id),
                            alias_cluster_id,
                            filter_code.data(),
                            supplement_code.data());

        Vector<float> decoded(split_case.dim, 0.0F, allocator.get());
        Vector<float> decoded_alias(split_case.dim, 0.0F, allocator.get());
        REQUIRE(split->DecodeFusedById(0, decoded.data()));
        REQUIRE(split->DecodeFusedById(alias_id, decoded_alias.data()));
        float source_norm_sqr = 0.0F;
        float decode_error_sqr = 0.0F;
        for (uint64_t d = 0; d < split_case.dim; ++d) {
            REQUIRE(std::isfinite(decoded[d]));
            REQUIRE(std::abs(decoded[d] - decoded_alias[d]) <= 1e-6F);
            source_norm_sqr += encoded_vectors[d] * encoded_vectors[d];
            const float error = decoded[d] - encoded_vectors[d];
            decode_error_sqr += error * error;
        }
        REQUIRE(decode_error_sqr < source_norm_sqr);
        REQUIRE_FALSE(split->DecodeFusedById(alias_id + 1, decoded.data()));
        REQUIRE_FALSE(split->DecodeFusedById(0, nullptr));
    }
}

TEST_CASE("RaBitQSplitDataCell fused zero residual metadata",
          "[ut][RaBitQSplitDataCell][fused_zero_residual]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    constexpr uint32_t cluster_count = 16;
    constexpr const char* param_template = R"(
        {{
            "codes_type": "rabitq_split",
            "io_params": {{
                "type": "memory_io"
            }},
            "quantization_params": {{
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": {},
                "rabitq_bits_per_dim_filter": {},
                "use_fht": true
            }}
        }}
    )";

    Vector<float> vectors(static_cast<uint64_t>(count) * dim, 0.0F, allocator.get());
    for (uint64_t d = 0; d < dim; ++d) {
        const float value = static_cast<float>(static_cast<int64_t>(d % 13) - 6) * 0.125F;
        for (InnerIdType row = 0; row < count; ++row) {
            vectors[static_cast<uint64_t>(row) * dim + d] = value;
        }
    }
    Vector<float> queries(2 * dim, 0.0F, allocator.get());
    std::copy_n(vectors.data(), dim, queries.data());
    for (uint64_t d = 0; d < dim; ++d) {
        queries[dim + d] = vectors[d] + static_cast<float>(static_cast<int64_t>(d % 7) - 3) * 0.05F;
    }

    for (const auto metric : {MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP}) {
        for (uint32_t filter_bits = 1; filter_bits <= 4; ++filter_bits) {
            CAPTURE(static_cast<int>(metric), filter_bits);
            const uint32_t supplement_bits = filter_bits == 1 ? 3 : 8 - filter_bits;
            const uint32_t base_bits = filter_bits + supplement_bits;
            auto param_json = JsonType::Parse(fmt::format(param_template, base_bits, filter_bits));
            auto param = std::make_shared<FlattenDataCellParameter>();
            param->FromJson(param_json);

            IndexCommonParam common_param;
            common_param.allocator_ = allocator;
            common_param.dim_ = dim;
            common_param.metric_ = metric;
            auto flatten = FlattenInterface::MakeInstance(param, common_param);
            flatten->Train(vectors.data(), count);
            auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
            REQUIRE(split != nullptr);
            REQUIRE_FALSE(split->UsesLegacyHnswFusedCodec());
            split->TrainFusedCodec(vectors.data(), count, cluster_count);

            Vector<uint8_t> one_bit(split->OneBitCodeSize(), allocator.get());
            Vector<uint8_t> supplement(split->SupplementCodeSize(), allocator.get());
            uint32_t cluster_id = cluster_count;
            REQUIRE(
                split->EncodeFused(vectors.data(), one_bit.data(), supplement.data(), &cluster_id));
            REQUIRE(cluster_id < cluster_count);

            auto first_computer = split->FactoryFusedComputer(queries.data());
            RaBitQFusedTraversalQuery traversal_query;
            REQUIRE(split->GetFusedTraversalQuery(first_computer, &traversal_query));
            float filter_add = std::numeric_limits<float>::quiet_NaN();
            float filter_rescale = std::numeric_limits<float>::quiet_NaN();
            float filter_error_unit = std::numeric_limits<float>::quiet_NaN();
            const auto* metadata = one_bit.data() + traversal_query.one_bit_metadata_offset;
            std::memcpy(&filter_add, metadata, sizeof(filter_add));
            std::memcpy(&filter_rescale, metadata + sizeof(float), sizeof(filter_rescale));
            std::memcpy(
                &filter_error_unit, metadata + 2U * sizeof(float), sizeof(filter_error_unit));
            REQUIRE(std::isfinite(filter_add));
            REQUIRE(filter_rescale == 0.0F);
            REQUIRE(filter_error_unit == 0.0F);

            for (uint64_t query_id = 0; query_id < 2; ++query_id) {
                auto computer = split->FactoryFusedComputer(queries.data() + query_id * dim);
                float coarse_distance = std::numeric_limits<float>::max();
                float lower_bound = std::numeric_limits<float>::max();
                float filter_inner_product = std::numeric_limits<float>::quiet_NaN();
                REQUIRE(split->ComputeFusedOneBitWithFilterIP(computer,
                                                              cluster_id,
                                                              one_bit.data(),
                                                              supplement.data(),
                                                              &coarse_distance,
                                                              &lower_bound,
                                                              &filter_inner_product,
                                                              nullptr));
                REQUIRE(std::isfinite(coarse_distance));
                REQUIRE(coarse_distance < std::numeric_limits<float>::max());
                REQUIRE(std::isfinite(lower_bound));
                REQUIRE(lower_bound <= coarse_distance + 1e-5F);
                double expected_distance = metric == MetricType::METRIC_TYPE_IP ? 1.0 : 0.0;
                for (uint64_t d = 0; d < dim; ++d) {
                    const double base = vectors[d];
                    const double query = queries[query_id * dim + d];
                    if (metric == MetricType::METRIC_TYPE_IP) {
                        expected_distance -= base * query;
                    } else {
                        const double difference = base - query;
                        expected_distance += difference * difference;
                    }
                }
                const float expected = static_cast<float>(expected_distance);
                const float expected_tolerance = 5e-4F * std::max(1.0F, std::fabs(expected));
                REQUIRE(std::fabs(coarse_distance - expected) <= expected_tolerance);

                float full_distance = std::numeric_limits<float>::max();
                REQUIRE(split->ComputeFusedFull(computer,
                                                cluster_id,
                                                one_bit.data(),
                                                supplement.data(),
                                                &full_distance,
                                                nullptr));
                REQUIRE(std::isfinite(full_distance));
                REQUIRE(full_distance < std::numeric_limits<float>::max());
                const float tolerance =
                    1e-5F * std::max({1.0F, std::fabs(coarse_distance), std::fabs(full_distance)});
                REQUIRE(std::fabs(full_distance - coarse_distance) <= tolerance);
            }
        }
    }
}

TEST_CASE("RaBitQSplitDataCell fused model-only serialization",
          "[ut][RaBitQSplitDataCell][serialize]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr uint32_t cluster_count = 16;
    constexpr InnerIdType count = 128;
    constexpr uint64_t vectors_per_cluster = count / cluster_count;
    Vector<float> vectors(static_cast<uint64_t>(count) * dim, 0.0F, allocator.get());
    for (uint32_t cluster = 0; cluster < cluster_count; ++cluster) {
        for (uint64_t row = 0; row < vectors_per_cluster; ++row) {
            auto* vector =
                vectors.data() + (static_cast<uint64_t>(cluster) * vectors_per_cluster + row) * dim;
            vector[cluster] = 100.0F;
            vector[(cluster + 17) % dim] = static_cast<float>(row) * 0.01F;
        }
    }

    auto param_json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 1,
            "use_fht": true
        }
    })");
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    graph_param->max_degree_ = 32;
    graph_param->init_max_capacity_ = count;

    auto serialize_flatten = [](const FlattenInterfacePtr& value) {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        value->Serialize(writer);
        return stream.str();
    };
    auto serialize_graph = [](const HGraphRaBitQFusedDataCellPtr& value) {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        value->Serialize(writer);
        return stream.str();
    };
    auto deserialize_flatten = [](const FlattenInterfacePtr& value, const std::string& payload) {
        std::stringstream stream(payload);
        IOStreamReader reader(stream);
        value->Deserialize(reader);
    };
    auto deserialize_graph = [](const HGraphRaBitQFusedDataCellPtr& value,
                                const std::string& payload) {
        std::stringstream stream(payload);
        IOStreamReader reader(stream);
        value->Deserialize(reader);
    };

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->Train(vectors.data(), count);
    flatten->BatchInsertVector(vectors.data(), count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    REQUIRE(split != nullptr);
    split->TrainFusedCodec(vectors.data(), count, cluster_count);

    const auto legacy_payload = serialize_flatten(flatten);
    const uint64_t memory_with_split_codes = flatten->GetMemoryUsage();
    const uint64_t code_payload_size =
        static_cast<uint64_t>(count) * (split->OneBitCodeSize() + split->SupplementCodeSize());

    auto graph = std::make_shared<HGraphRaBitQFusedDataCell>(
        graph_param, split->OneBitCodeSize(), split->SupplementCodeSize(), common_param);
    Vector<uint8_t> one_bit(split->OneBitCodeSize(), allocator.get());
    Vector<uint8_t> supplement(split->SupplementCodeSize(), allocator.get());
    Vector<InnerIdType> empty_neighbors(allocator.get());
    for (InnerIdType id = 0; id < count; ++id) {
        uint32_t cluster_id = 0;
        REQUIRE(split->EncodeFused(vectors.data() + static_cast<uint64_t>(id) * dim,
                                   one_bit.data(),
                                   supplement.data(),
                                   &cluster_id));
        graph->SetNodeCodes(
            id, static_cast<LabelType>(id), cluster_id, one_bit.data(), supplement.data());
        graph->InsertNeighborsById(id, empty_neighbors);
    }
    graph->SetCodecModel(split->ExportFusedCodec());
    split->AttachFusedCodeStorage(graph.get());

    Vector<float> decoded(dim, 0.0F, allocator.get());
    REQUIRE(split->DecodeFusedById(0, decoded.data()));
    for (const float value : decoded) {
        REQUIRE(std::isfinite(value));
    }
    REQUIRE_FALSE(split->DecodeFusedById(count, decoded.data()));
    REQUIRE_FALSE(split->DecodeFusedById(0, nullptr));
    const auto expected_decoded = decoded;

    const auto model_payload = serialize_flatten(flatten);
    const auto graph_payload = serialize_graph(graph);
    REQUIRE(memory_with_split_codes == flatten->GetMemoryUsage() + code_payload_size);
    // The detached (legacy) payload also stores the split supplement layout descriptor
    // (magic, version, dim, reorder bits and supplement code size); the fused model-only
    // payload omits it together with the codes.
    constexpr uint64_t kSupplementLayoutDescriptorSize = sizeof(uint64_t) + sizeof(uint32_t) +
                                                         sizeof(uint64_t) + sizeof(uint32_t) +
                                                         sizeof(uint64_t);
    REQUIRE(static_cast<uint64_t>(legacy_payload.size()) + sizeof(uint32_t) ==
            static_cast<uint64_t>(model_payload.size()) + code_payload_size +
                kSupplementLayoutDescriptorSize);

    auto make_attached_pair = [&]() {
        auto restored_flatten = FlattenInterface::MakeInstance(param, common_param);
        auto restored_split =
            std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(restored_flatten);
        REQUIRE(restored_split != nullptr);
        auto restored_graph =
            std::make_shared<HGraphRaBitQFusedDataCell>(graph_param,
                                                        restored_split->OneBitCodeSize(),
                                                        restored_split->SupplementCodeSize(),
                                                        common_param);
        restored_split->AttachFusedCodeStorage(restored_graph.get());
        return std::make_tuple(restored_flatten, restored_split, restored_graph);
    };

    auto [model_flatten, model_split, model_graph] = make_attached_pair();
    deserialize_flatten(model_flatten, model_payload);
    deserialize_graph(model_graph, graph_payload);
    model_split->ImportFusedCodec(model_graph->CodecModel());
    REQUIRE(model_split->DecodeFusedById(0, decoded.data()));
    for (uint64_t d = 0; d < dim; ++d) {
        REQUIRE(std::abs(decoded[d] - expected_decoded[d]) <= 1e-6F);
    }

    auto query = fixtures::generate_vectors(1, dim, 97);
    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto query_all = [&](const FlattenInterfacePtr& value) {
        auto computer = value->FactoryComputer(query.data());
        std::vector<float> distances(count);
        value->Query(distances.data(), computer, ids.data(), count);
        return distances;
    };
    const auto expected_distances = query_all(flatten);
    const auto model_distances = query_all(model_flatten);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(std::abs(expected_distances[id] - model_distances[id]) <= 1e-6F);
    }

    auto [legacy_flatten, legacy_split, legacy_graph] = make_attached_pair();
    deserialize_flatten(legacy_flatten, legacy_payload);
    deserialize_graph(legacy_graph, graph_payload);
    legacy_split->ImportFusedCodec(legacy_graph->CodecModel());
    REQUIRE(legacy_split->DecodeFusedById(0, decoded.data()));
    for (uint64_t d = 0; d < dim; ++d) {
        REQUIRE(std::abs(decoded[d] - expected_decoded[d]) <= 1e-6F);
    }
    REQUIRE(legacy_split->UsesExternalFusedCodeStorage());
    using MemorySplitDataCell =
        RaBitQSplitDataCell<MetricType::METRIC_TYPE_L2SQR, MemoryIO, MemoryIO>;
    auto legacy_memory_split = std::dynamic_pointer_cast<MemorySplitDataCell>(legacy_flatten);
    REQUIRE(legacy_memory_split != nullptr);
    REQUIRE(legacy_memory_split->x_bit_layout_->GetMemoryUsage() == 0);
    REQUIRE(legacy_memory_split->supplement_layout_->GetMemoryUsage() == 0);
    REQUIRE(legacy_flatten->GetMemoryUsage() == model_flatten->GetMemoryUsage());
    const auto legacy_distances = query_all(legacy_flatten);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(std::abs(expected_distances[id] - legacy_distances[id]) <= 1e-6F);
    }
}

TEST_CASE("RaBitQSplitDataCell supports MRLE transform quantizer",
          "[ut][RaBitQSplitDataCell][MRLE]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr uint64_t mrle_dim = 32;
    constexpr InnerIdType count = 24;
    auto vectors = fixtures::generate_vectors(count, dim);
    auto query = fixtures::generate_vectors(1, dim, 71);

    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": { "type": "memory_io" },
        "quantization_params": {
            "type": "tq",
            "tq_chain": "mrle, rabitq",
            "mrle_dim": 32,
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 3,
            "fast_encode_rabitq": true
        }
    })"));

    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    REQUIRE(flatten->GetQuantizerName() == std::string("tq"));
    flatten->Train(vectors.data(), count);
    flatten->Resize(count);

    auto optimized_build = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
    REQUIRE(optimized_build != nullptr);
    auto finalize_pool = SafeThreadPool::FactoryDefaultThreadPool();
    finalize_pool->SetPoolSize(2);
    FlattenOptimizedBuildContext build_context{finalize_pool, 2};
    REQUIRE(optimized_build->BeginOptimizedBuild(build_context));
    flatten->BatchInsertVector(vectors.data(), count);

    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> build_dists(count);
    auto computer = flatten->FactoryComputer(query.data());
    flatten->Query(build_dists.data(), computer, ids.data(), count);
    optimized_build->FinalizeOptimizedBuild();

    std::vector<float> split_dists(count);
    flatten->Query(split_dists.data(), computer, ids.data(), count);
    using QuantizerT = TransformQuantizer<RaBitQuantizer<MetricType::METRIC_TYPE_L2SQR>,
                                          MetricType::METRIC_TYPE_L2SQR>;
    auto* transform_computer = static_cast<Computer<QuantizerT>*>(computer.get());
    for (InnerIdType id = 0; id < count; ++id) {
        bool need_release = false;
        const auto* full_code = flatten->GetCodesById(id, need_release);
        float merged_dist = 0.0F;
        transform_computer->ComputeDist(full_code, &merged_dist);
        if (need_release) {
            flatten->Release(full_code);
        }
        REQUIRE(std::abs(build_dists[id] - split_dists[id]) <= 1e-4F);
        REQUIRE(std::abs(split_dists[id] - merged_dist) <= 1e-5F);
    }

    auto invalid_json = param->ToJson();
    invalid_json["quantization_params"]["tq_chain"].SetString("pca, rabitq");
    invalid_json["quantization_params"]["pca_dim"].SetInt(mrle_dim);
    auto invalid_param = std::make_shared<FlattenDataCellParameter>();
    invalid_param->FromJson(invalid_json);
    REQUIRE_THROWS(FlattenInterface::MakeInstance(invalid_param, common_param));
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

    SECTION("Reject invalid supplement layout marker") {
        flatten->BatchInsertVector(vectors.data(), count);

        std::stringstream ss;
        IOStreamWriter writer(ss);
        flatten->Serialize(writer);
        std::string serialized = ss.str();

        constexpr uint64_t supplement_storage_magic = 0x3150505553514252ULL;
        std::string encoded_magic(sizeof(supplement_storage_magic), '\0');
        std::memcpy(
            encoded_magic.data(), &supplement_storage_magic, sizeof(supplement_storage_magic));
        const auto marker_offset = serialized.find(encoded_magic);
        REQUIRE(marker_offset != std::string::npos);
        serialized[marker_offset] ^= 1;

        std::stringstream corrupted_stream(serialized);
        IOStreamReader reader(corrupted_stream);
        auto other = FlattenInterface::MakeInstance(param, common_param);
        REQUIRE_THROWS(other->Deserialize(reader));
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
        other->Train(vectors.data(), count);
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

TEST_CASE("RaBitQSplitDataCell exact ordered centroid sum training",
          "[ut][RaBitQSplitDataCell][centroid_fusion]") {
    constexpr uint64_t dim = 64;
    constexpr uint64_t count = 257;
    auto vectors = fixtures::generate_vectors(count, dim, 51);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(R"({
        "codes_type":"rabitq_split",
        "io_params":{"type":"memory_io"},
        "quantization_params":{"type":"rabitq", "rabitq_version":"split",
            "rabitq_bits_per_dim_query":32, "rabitq_bits_per_dim_base":8,
            "rabitq_bits_per_dim_filter":3, "fast_encode_rabitq":true, "use_fht":true}
    })"));
    IndexCommonParam common;
    common.allocator_ =
        std::make_shared<SafeAllocator>(std::make_shared<fixtures::MemoryRecordAllocator>());
    common.dim_ = dim;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = GENERATE(
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE);
    auto expected = FlattenInterface::MakeInstance(param, common);
    auto actual = FlattenInterface::MakeInstance(param, common);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(actual);
    REQUIRE(split != nullptr);
    REQUIRE(split->CanTrainFromCentroidSum());
    std::vector<float> sum(dim, 0.0F);
    for (uint64_t row = 0; row < count; ++row) {
        for (uint64_t d = 0; d < dim; ++d) {
            sum[d] += vectors[row * dim + d];
        }
    }
    // FHT uses a fixed seed; independently trained random orthogonal matrices do not.
    expected->Train(vectors.data(), count);
    split->TrainFromCentroidSum(sum.data(), count);
    REQUIRE_FALSE(split->CanTrainFromCentroidSum());
    std::vector<uint8_t> reference(expected->code_size_);
    std::vector<uint8_t> observed(actual->code_size_);
    for (uint64_t row = 0; row < count; ++row) {
        REQUIRE(expected->Encode(vectors.data() + row * dim, reference.data()));
        REQUIRE(actual->Encode(vectors.data() + row * dim, observed.data()));
        REQUIRE(reference == observed);
    }
}

TEST_CASE("RaBitQSplitDataCell optimized scalar-code build",
          "[ut][RaBitQSplitDataCell][optimized_build]") {
    auto recorded = std::make_shared<fixtures::MemoryRecordAllocator>();
    auto allocator = std::make_shared<SafeAllocator>(recorded);
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 24;
    auto vectors = fixtures::generate_vectors(count, dim);
    auto query = fixtures::generate_vectors(1, dim, 29);
    auto metric = GENERATE(
        MetricType::METRIC_TYPE_L2SQR, MetricType::METRIC_TYPE_IP, MetricType::METRIC_TYPE_COSINE);

    auto bits = GENERATE(std::make_tuple(8U, 3U), std::make_tuple(7U, 2U), std::make_tuple(5U, 4U));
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
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 3,
                "fast_encode_rabitq": true
            }
        }
        )";

    auto param_json = JsonType::Parse(param_str);
    auto io_type = GENERATE("memory_io", "block_memory_io");
    CAPTURE(metric, bits, io_type);
    param_json["io_params"]["type"].SetString(io_type);
    param_json["quantization_params"]["rabitq_bits_per_dim_base"].SetInt(std::get<0>(bits));
    param_json["quantization_params"]["rabitq_bits_per_dim_filter"].SetInt(std::get<1>(bits));
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(param_json);
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = metric;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    auto optimized_build = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
    REQUIRE(optimized_build != nullptr);
    flatten->Train(vectors.data(), count);
    std::vector<uint8_t> expected_codes(flatten->code_size_ * count);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(flatten->Encode(vectors.data() + id * dim,
                                expected_codes.data() + id * flatten->code_size_));
    }

    const uint64_t memory_before_build = flatten->GetMemoryUsage();
    auto finalize_pool = SafeThreadPool::FactoryDefaultThreadPool();
    finalize_pool->SetPoolSize(4);
    FlattenOptimizedBuildContext build_context{finalize_pool, 4};
    REQUIRE(optimized_build->BeginOptimizedBuild(build_context));
    REQUIRE(optimized_build->IsOptimizedBuildActive());
    auto pairwise_interface = std::dynamic_pointer_cast<FlattenPairwiseDistanceInterface>(flatten);
    REQUIRE(pairwise_interface != nullptr);
    REQUIRE(pairwise_interface->FactoryPairwiseDistanceComputer() == nullptr);
    flatten->ShrinkToFit(0);
    REQUIRE_THROWS(flatten->InsertVector(vectors.data()));
    REQUIRE(flatten->TotalCount() == 0);
    const auto memory_before_resize = recorded->GetCurrentMemory();
    flatten->Resize(count);
    // Allow scalar codes, metadata and sums, but not another full split-code allocation.
    REQUIRE(recorded->GetCurrentMemory() - memory_before_resize <= count * (dim + 64));
    flatten->BatchInsertVector(vectors.data(), count);
    REQUIRE(std::isfinite(flatten->ComputePairVectors(0, 1)));
    auto build_computer = optimized_build->FactoryComputerForBuild(vectors.data(), 0);
    std::vector<InnerIdType> build_ids(count);
    std::iota(build_ids.begin(), build_ids.end(), 0);
    std::vector<float> pair_dists(count);
    flatten->Query(pair_dists.data(), build_computer, build_ids.data(), count);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(std::abs(pair_dists[id] - flatten->ComputePairVectors(0, id)) <= 1e-6F);
    }
    std::vector<float> id_dists(count);
    SearchStatistics stats;
    QueryContext ctx{.stats = &stats};
    flatten->QueryById(id_dists.data(), 0, build_ids.data(), count, &ctx);
    auto statistics = JsonType::Parse(stats.Dump());
    REQUIRE(statistics["distance_evaluations_by_backend"]["rabitq"].GetUint64() == count);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(std::abs(id_dists[id] - pair_dists[id]) <= 1e-6F);
    }

    flatten->Resize(count + 8);
    flatten->Move(1, 2);
    std::memcpy(expected_codes.data() + 2 * flatten->code_size_,
                expected_codes.data() + flatten->code_size_,
                flatten->code_size_);
    REQUIRE(std::abs(flatten->ComputePairVectors(0, 2) - flatten->ComputePairVectors(0, 1)) <=
            1e-6F);
    flatten->ShrinkToFit(count);
    flatten->Resize(count + 8);
    REQUIRE(flatten->GetMemoryUsage() > memory_before_build);
    REQUIRE_THROWS(flatten->CalcSerializeSize());

    std::vector<InnerIdType> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> build_dists(count);
    auto computer = flatten->FactoryComputer(query.data());
    flatten->Query(build_dists.data(), computer, ids.data(), count);
    for (InnerIdType id = 0; id < count; ++id) {
        bool need_release = false;
        const auto* full_code = flatten->GetCodesById(id, need_release);
        REQUIRE(need_release);
        REQUIRE(std::memcmp(full_code,
                            expected_codes.data() + id * flatten->code_size_,
                            flatten->code_size_) == 0);
        flatten->Release(full_code);
    }

    const float build_pair_distance = flatten->ComputePairVectors(0, 2);

    optimized_build->FinalizeOptimizedBuild();
    REQUIRE_FALSE(optimized_build->IsOptimizedBuildActive());
    REQUIRE(pairwise_interface->FactoryPairwiseDistanceComputer() != nullptr);
    REQUIRE(std::abs(flatten->ComputePairVectors(0, 2) - build_pair_distance) <= 1e-5F);
    flatten->QueryById(id_dists.data(), 0, build_ids.data(), count, &ctx);
    statistics = JsonType::Parse(stats.Dump());
    REQUIRE(statistics["distance_evaluations_by_backend"]["rabitq"].GetUint64() == 2 * count);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(std::abs(id_dists[id] - flatten->ComputePairVectors(0, id)) <= 1e-5F);
    }

    std::vector<float> split_dists(count);
    flatten->Query(split_dists.data(), computer, ids.data(), count);
    for (InnerIdType id = 0; id < count; ++id) {
        std::vector<uint8_t> merged_code(flatten->code_size_);
        REQUIRE(flatten->GetCodesById(id, merged_code.data()));
        REQUIRE(std::memcmp(merged_code.data(),
                            expected_codes.data() + id * flatten->code_size_,
                            flatten->code_size_) == 0);
        REQUIRE(std::abs(split_dists[id] - build_dists[id]) <= 1e-4F);
    }

    // Re-encode using the ordinary insertion path with the same trained quantizer.
    // This must yield exactly the same packed bytes as optimized-build finalization.
    for (InnerIdType id = 0; id < count; ++id) {
        const auto source_id = id == 2 ? 1 : id;
        flatten->InsertVector(vectors.data() + source_id * dim, id);
        std::vector<uint8_t> merged_code(flatten->code_size_);
        REQUIRE(flatten->GetCodesById(id, merged_code.data()));
        REQUIRE(std::memcmp(merged_code.data(),
                            expected_codes.data() + id * flatten->code_size_,
                            flatten->code_size_) == 0);
    }

    const uint64_t memory_after_finalize = flatten->GetMemoryUsage();
    REQUIRE(memory_after_finalize >=
            static_cast<uint64_t>(flatten->max_capacity_) * flatten->code_size_);
    REQUIRE(optimized_build->BeginOptimizedBuild(build_context));
    REQUIRE(flatten->GetMemoryUsage() > memory_after_finalize);
    optimized_build->AbortOptimizedBuild();
    REQUIRE_FALSE(optimized_build->IsOptimizedBuildActive());
    REQUIRE(flatten->GetMemoryUsage() == memory_after_finalize);
}

TEST_CASE("RaBitQSplitDataCell restores deferred capacity after abort",
          "[ut][RaBitQSplitDataCell][optimized_build]") {
    fixtures::TempDir temp("rabitq_abort");
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    auto initial_count = GENERATE(0U, 8U);
    auto serialize_after_abort = GENERATE(false, true);
    auto io_type = GENERATE("memory_io", "block_memory_io", "buffer_io", "async_io", "mmap_io");
    CAPTURE(initial_count, serialize_after_abort, io_type);
    auto vectors = fixtures::generate_vectors(count, dim);
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    IOParamPtr io_param;
    auto make_cell = [&]() {
        auto json = JsonType::Parse(R"({
            "codes_type": "rabitq_split",
            "io_params": {"type": "memory_io"},
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 3,
                "fast_encode_rabitq": true
            }
        })");
        json["io_params"]["type"].SetString(io_type);
        json["io_params"]["file_path"].SetString(temp.GenerateRandomFile(false));
        auto param = std::make_shared<FlattenDataCellParameter>();
        param->FromJson(json);
        io_param = param->io_parameter;
        return FlattenInterface::MakeInstance(param, common_param);
    };
    auto flatten = make_cell();
    flatten->Train(vectors.data(), count);
    std::vector<uint8_t> expected_codes(flatten->code_size_ * count);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(flatten->Encode(vectors.data() + id * dim,
                                expected_codes.data() + id * flatten->code_size_));
    }
    flatten->ShrinkToFit(0);
    flatten->Resize(initial_count);
    flatten->BatchInsertVector(vectors.data(), initial_count);
    auto check_layout_sizes = [&](InnerIdType capacity) {
        WithRaBitQSplitTestCell(flatten, io_param, [&](const auto& cell) {
            REQUIRE(cell.x_bit_layout_->GetIOSize() == capacity * cell.OneBitCodeSize());
            REQUIRE(cell.supplement_layout_->GetIOSize() == capacity * cell.SupplementCodeSize());
        });
    };
    auto optimized = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
    REQUIRE(optimized != nullptr);
    REQUIRE(optimized->BeginOptimizedBuild({}));
    flatten->Resize(count);
    // Neither final split layout may grow during optimized construction or abort.
    check_layout_sizes(initial_count);
    optimized->AbortOptimizedBuild();
    REQUIRE_FALSE(optimized->IsOptimizedBuildActive());
    REQUIRE(flatten->TotalCount() == initial_count);
    check_layout_sizes(initial_count);

    InnerIdType begin_id = initial_count;
    if (serialize_after_abort) {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        flatten->Serialize(writer);
        auto restored = make_cell();
        IOStreamReader reader(stream);
        restored->Deserialize(reader);
        flatten = restored;
    } else if (initial_count > 0) {
        REQUIRE(flatten->UpdateVector(vectors.data(), 0));
    } else {
        flatten->InsertVector(vectors.data(), 0);
        begin_id = 1;
    }
    // The full reservation must precede concurrent writes, even if the outer index skips Resize.
    check_layout_sizes(count);
    std::vector<std::future<void>> futures;
    for (InnerIdType worker = 0; worker < 4; ++worker) {
        futures.emplace_back(std::async(std::launch::async, [&, worker]() {
            for (InnerIdType id = begin_id + worker; id < count; id += 4) {
                flatten->InsertVector(vectors.data() + id * dim, id);
            }
        }));
    }
    for (auto& future : futures) {
        future.get();
    }
    REQUIRE(flatten->TotalCount() == count);
    for (InnerIdType id = 0; id < count; ++id) {
        std::vector<uint8_t> actual(flatten->code_size_);
        REQUIRE(flatten->GetCodesById(id, actual.data()));
        REQUIRE(std::memcmp(actual.data(),
                            expected_codes.data() + id * flatten->code_size_,
                            flatten->code_size_) == 0);
    }
}

TEST_CASE("RaBitQSplitDataCell restores external filter capacity after abort",
          "[ut][RaBitQSplitDataCell][optimized_build]") {
    fixtures::TempDir temp("rabitq_external_abort");
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 32;
    auto initial_count = GENERATE(0U, 8U);
    auto first_insert_residual = GENERATE(false, true);
    auto io_type = GENERATE("memory_io", "block_memory_io", "buffer_io", "async_io", "mmap_io");
    CAPTURE(initial_count, first_insert_residual, io_type);
    auto vectors = fixtures::generate_vectors(count, dim);
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto json = JsonType::Parse(R"({
        "codes_type": "rabitq_split",
        "io_params": {"type": "memory_io"},
        "quantization_params": {
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 1,
            "fast_encode_rabitq": true
        }
    })");
    json["io_params"]["type"].SetString(io_type);
    json["io_params"]["file_path"].SetString(temp.GenerateRandomFile(false));
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(json);
    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    flatten->EnableExternalFilterCodeStorage();
    flatten->Train(vectors.data(), count);
    auto split = std::dynamic_pointer_cast<RaBitQSplitDataCellInterface>(flatten);
    auto residual = std::dynamic_pointer_cast<RaBitQSplitResidualOriginalQueryInterface>(flatten);
    auto optimized = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
    REQUIRE(split != nullptr);
    REQUIRE(residual != nullptr);
    REQUIRE(optimized != nullptr);
    std::vector<uint8_t> expected_codes(flatten->code_size_ * count);
    for (InnerIdType id = 0; id < count; ++id) {
        REQUIRE(flatten->Encode(vectors.data() + id * dim,
                                expected_codes.data() + id * flatten->code_size_));
    }
    std::vector<uint8_t> filter_codes(split->OneBitCodeSize() * count);
    std::vector<float> full_adds(count, std::numeric_limits<float>::quiet_NaN());
    std::vector<uint8_t> used_residual(count, 0);
    std::vector<float> transformed_centroid(dim, 0.0F);
    auto insert = [&](InnerIdType id, bool use_residual) {
        auto* filter_code = filter_codes.data() + id * split->OneBitCodeSize();
        if (use_residual) {
            residual->InsertVectorWithFilterCodeAndResidualFullFactor(vectors.data() + id * dim,
                                                                      id,
                                                                      transformed_centroid.data(),
                                                                      filter_code,
                                                                      &full_adds[id]);
            used_residual[id] = 1;
        } else {
            flatten->InsertVectorWithFilterCode(vectors.data() + id * dim, id, filter_code);
        }
    };
    auto check_layout_sizes = [&](InnerIdType capacity) {
        WithRaBitQSplitTestCell(flatten, param->io_parameter, [&](const auto& cell) {
            REQUIRE(cell.x_bit_layout_->GetIOSize() == 0);
            REQUIRE(cell.supplement_layout_->GetIOSize() == capacity * cell.SupplementCodeSize());
        });
    };
    flatten->ShrinkToFit(0);
    flatten->Resize(initial_count);
    for (InnerIdType id = 0; id < initial_count; ++id) {
        insert(id, id % 2 == 0);
    }
    REQUIRE(optimized->BeginOptimizedBuild({}));
    flatten->Resize(count);
    check_layout_sizes(initial_count);
    optimized->AbortOptimizedBuild();
    REQUIRE_FALSE(optimized->IsOptimizedBuildActive());
    REQUIRE(flatten->TotalCount() == initial_count);
    check_layout_sizes(initial_count);

    // Each external entry point must restore the whole reservation before later workers write.
    insert(initial_count, first_insert_residual);
    check_layout_sizes(count);
    std::vector<std::future<void>> futures;
    for (InnerIdType worker = 0; worker < 4; ++worker) {
        futures.emplace_back(std::async(std::launch::async, [&, worker]() {
            for (InnerIdType id = initial_count + 1 + worker; id < count; id += 4) {
                insert(id, id % 2 == 0);
            }
        }));
    }
    for (auto& future : futures) {
        future.get();
    }
    REQUIRE(flatten->TotalCount() == count);
    WithRaBitQSplitTestCell(flatten, param->io_parameter, [&](const auto& cell) {
        std::vector<uint8_t> expected_filter(cell.OneBitCodeSize());
        std::vector<uint8_t> expected_supplement(cell.SupplementCodeSize());
        std::vector<uint8_t> actual_supplement(cell.SupplementCodeSize());
        for (InnerIdType id = 0; id < count; ++id) {
            cell.quantizer_->SplitCode(expected_codes.data() + id * flatten->code_size_,
                                       expected_filter.data(),
                                       expected_supplement.data());
            REQUIRE(std::memcmp(filter_codes.data() + id * cell.OneBitCodeSize(),
                                expected_filter.data(),
                                cell.OneBitCodeSize()) == 0);
            REQUIRE(cell.supplement_layout_->Read(id, actual_supplement.data()));
            REQUIRE(std::memcmp(actual_supplement.data(),
                                expected_supplement.data(),
                                cell.SupplementCodeSize()) == 0);
            if (used_residual[id] != 0) {
                REQUIRE(std::isfinite(full_adds[id]));
            }
        }
    });
    check_layout_sizes(count);
}

TEST_CASE("RaBitQSplitDataCell waits submitted finalize tasks after enqueue failure",
          "[ut][RaBitQSplitDataCell][optimized_build]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 16;
    auto vectors = fixtures::generate_vectors(count, dim);
    constexpr const char* param_str = R"(
        {
            "codes_type": "rabitq_split",
            "io_params": { "type": "memory_io" },
            "quantization_params": {
                "type": "rabitq",
                "rabitq_version": "split",
                "rabitq_bits_per_dim_query": 32,
                "rabitq_bits_per_dim_base": 8,
                "rabitq_bits_per_dim_filter": 3,
                "fast_encode_rabitq": true
            }
        }
        )";

    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(param_str));
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    auto optimized_build = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
    REQUIRE(optimized_build != nullptr);
    flatten->Train(vectors.data(), count);
    auto rejecting_pool = std::make_shared<RejectSecondThreadPool>();
    auto safe_pool = std::make_shared<SafeThreadPool>(rejecting_pool);
    FlattenOptimizedBuildContext build_context{safe_pool, 4};
    REQUIRE(optimized_build->BeginOptimizedBuild(build_context));
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);

    const auto begin = std::chrono::steady_clock::now();
    REQUIRE_THROWS(optimized_build->FinalizeOptimizedBuild());
    const auto elapsed = std::chrono::steady_clock::now() - begin;
    REQUIRE(elapsed >= std::chrono::milliseconds(75));
    REQUIRE(rejecting_pool->TaskStarted());
    rejecting_pool->WaitUntilEmpty();

    REQUIRE(optimized_build->IsOptimizedBuildActive());
    optimized_build->AbortOptimizedBuild();
    REQUIRE_FALSE(optimized_build->IsOptimizedBuildActive());
}

TEST_CASE("RaBitQSplitDataCell finalizes mmap storage serially",
          "[ut][RaBitQSplitDataCell][optimized_build]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    constexpr uint64_t dim = 64;
    constexpr InnerIdType count = 16;
    auto vectors = fixtures::generate_vectors(count, dim);
    const std::string tmp_prefix =
        "/tmp/vsag_rabitq_split_mmap_finalize_ut_" + std::to_string(::getpid());
    struct TempFileCleanup {
        explicit TempFileCleanup(std::string prefix) : prefix_(std::move(prefix)) {
            cleanup();
        }
        ~TempFileCleanup() {
            cleanup();
        }
        void
        cleanup() const {
            std::remove((prefix_ + "_onebit").c_str());
            std::remove((prefix_ + "_supplement").c_str());
        }
        std::string prefix_;
    } cleanup(tmp_prefix);

    const auto param_str = fmt::format(R"({{
        "codes_type": "rabitq_split",
        "io_params": {{ "type": "mmap_io", "file_path": "{}" }},
        "quantization_params": {{
            "type": "rabitq",
            "rabitq_version": "split",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 8,
            "rabitq_bits_per_dim_filter": 3,
            "fast_encode_rabitq": true
        }}
    }})",
                                       tmp_prefix);
    auto param = std::make_shared<FlattenDataCellParameter>();
    param->FromJson(JsonType::Parse(param_str));
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.dim_ = dim;
    common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;

    auto flatten = FlattenInterface::MakeInstance(param, common_param);
    auto optimized_build = std::dynamic_pointer_cast<FlattenOptimizedBuildInterface>(flatten);
    REQUIRE(optimized_build != nullptr);
    flatten->Train(vectors.data(), count);
    auto rejecting_pool = std::make_shared<RejectSecondThreadPool>();
    auto safe_pool = std::make_shared<SafeThreadPool>(rejecting_pool);
    FlattenOptimizedBuildContext build_context{safe_pool, 4};
    REQUIRE(optimized_build->BeginOptimizedBuild(build_context));
    flatten->Resize(count);
    flatten->BatchInsertVector(vectors.data(), count);

    REQUIRE_NOTHROW(optimized_build->FinalizeOptimizedBuild());
    REQUIRE_FALSE(optimized_build->IsOptimizedBuildActive());
    REQUIRE_FALSE(rejecting_pool->TaskStarted());
    REQUIRE(std::isfinite(flatten->ComputePairVectors(0, 1)));
}
