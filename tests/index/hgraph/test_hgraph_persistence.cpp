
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
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "hgraph_persistence_test_helpers.h"
#include "hgraph_scenario_helpers.h"
#include "impl/filter/iterator_filter.h"
#include "index/hgraph/hgraph_test_fixture.h"
#include "inner_string_params.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "typing.h"
#include "vsag/deserialize_reader.h"
#include "vsag/engine.h"
#include "vsag/filter.h"
#include "vsag/options.h"
#include "vsag/resource.h"
#include "vsag/search_request.h"
#include "vsag/serialize_writer.h"

using fixtures::hgraph_persistence::RequireHGraphSearchMatches;
using namespace fixtures::hgraph_scenario;

namespace {

class CountingThreadPool : public vsag::ThreadPool {
public:
    explicit CountingThreadPool(std::shared_ptr<vsag::ThreadPool> delegate)
        : delegate_(std::move(delegate)) {
    }

    void
    WaitUntilEmpty() override {
        delegate_->WaitUntilEmpty();
    }

    void
    SetQueueSizeLimit(uint64_t limit) override {
        delegate_->SetQueueSizeLimit(limit);
    }

    void
    SetPoolSize(uint64_t limit) override {
        delegate_->SetPoolSize(limit);
    }

    std::future<void>
    Enqueue(std::function<void(void)> task) override {
        submissions_.fetch_add(1, std::memory_order_relaxed);
        return delegate_->Enqueue(std::move(task));
    }

    [[nodiscard]] uint64_t
    Submissions() const {
        return submissions_.load(std::memory_order_relaxed);
    }

private:
    std::shared_ptr<vsag::ThreadPool> delegate_;
    std::atomic<uint64_t> submissions_{0};
};

class ChunkedBufferWriter : public vsag::SerializeWriter {
public:
    void
    Write(const char* data, uint64_t size) override {
        bytes_.append(data, size);
    }

    std::string bytes_;
};

class FramedChunkedBufferWriter : public vsag::SerializeWriter {
public:
    void
    Write(const char* data, uint64_t size) override {
        if (in_frame_) {
            frame_.append(data, size);
        } else {
            bytes_.append(data, size);
        }
    }

    [[nodiscard]] std::string
    GetCompressorName() const override {
        return "test-frame";
    }

    void
    BeginCompressedFrame() override {
        REQUIRE(not in_frame_);
        in_frame_ = true;
        frame_.clear();
    }

    uint64_t
    EndCompressedFrame() override {
        REQUIRE(in_frame_);
        in_frame_ = false;
        const uint64_t payload_size = frame_.size();
        bytes_.append(reinterpret_cast<const char*>(&payload_size), sizeof(payload_size));
        bytes_.append(frame_);
        ++frame_count_;
        return sizeof(payload_size) + payload_size;
    }

    std::string bytes_;
    uint64_t frame_count_{0};

private:
    bool in_frame_{false};
    std::string frame_;
};

class ChunkedBufferReader : public vsag::DeserializeReader {
public:
    explicit ChunkedBufferReader(std::string bytes) : bytes_(std::move(bytes)) {
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return bytes_.size();
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        if (len > bytes_.size() or offset > bytes_.size() - len) {
            throw std::runtime_error("chunked functional-test read is out of range");
        }
        if (len > 0) {
            std::memcpy(dest, bytes_.data() + offset, len);
        }
    }

protected:
    const std::string bytes_;
};

class FramedChunkedBufferReader : public ChunkedBufferReader {
public:
    using ChunkedBufferReader::ChunkedBufferReader;

    void
    ReadDecompressed(uint64_t offset,
                     uint64_t compressed_size,
                     const std::function<void(std::istream&)>& consume) override {
        uint64_t payload_size = 0;
        Read(offset, sizeof(payload_size), &payload_size);
        if (compressed_size != sizeof(payload_size) + payload_size) {
            throw std::runtime_error("compressed frame size does not match its header");
        }
        std::string payload(payload_size, '\0');
        Read(offset + sizeof(payload_size), payload_size, payload.data());
        std::istringstream stream(payload, std::ios::in | std::ios::binary);
        consume(stream);
    }
};

static void
TestHGraphSerialize(const fixtures::HGraphTestIndexPtr& test_index,
                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestPersistenceRoundTrips(
                    index,
                    dataset,
                    search_param,
                    test_index->name,
                    [&] { return input.Create(test_index->name); },
                    true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Serialize File",
                                "[ft][serialize][hgraph][serialization]",
                                TestHGraphSerialize)

TEST_CASE("HGraph Chunked Serialize And Parallel Deserialize",
          "[ft][serialize][parallel_deserialize][hgraph][pr]") {
    using namespace fixtures;

    HGraphBuildInput input{{"l2", 16, "fp32"}, 100};
    input.build.thread_count = 4;
    const auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(input.build);
    const auto dataset = input.MakeDataset();

    auto delegate = vsag::Engine::CreateThreadPool(4);
    REQUIRE(delegate.has_value());
    auto counting_pool = std::make_shared<CountingThreadPool>(delegate.value());
    auto allocator = vsag::Engine::CreateDefaultAllocator();
    vsag::Resource resource(allocator, counting_pool);
    vsag::Engine engine(&resource);

    auto index = engine.CreateIndex(HGraphTestIndex::name, param);
    REQUIRE(index.has_value());
    TestIndex::TestBuildIndex(index.value(), dataset, true);

    constexpr uint64_t chunk_size = 512;

    SECTION("plain frames") {
        ChunkedBufferWriter writer;
        REQUIRE(index.value()->Serialize(writer, chunk_size).has_value());

        auto restored = engine.CreateIndex(HGraphTestIndex::name, param);
        REQUIRE(restored.has_value());
        ChunkedBufferReader reader(std::move(writer.bytes_));
        const auto submissions_before = counting_pool->Submissions();
        REQUIRE(restored.value()->ParallelDeserialize(reader).has_value());
        REQUIRE(counting_pool->Submissions() > submissions_before);
        REQUIRE(restored.value()->GetNumElements() == index.value()->GetNumElements());
        RequireHGraphSearchMatches(index.value(), restored.value(), dataset);
    }

    SECTION("compressed frames") {
        FramedChunkedBufferWriter writer;
        REQUIRE(index.value()->Serialize(writer, chunk_size).has_value());
        REQUIRE(writer.frame_count_ > 10);

        auto restored = engine.CreateIndex(HGraphTestIndex::name, param);
        REQUIRE(restored.has_value());
        FramedChunkedBufferReader reader(std::move(writer.bytes_));
        const auto submissions_before = counting_pool->Submissions();
        REQUIRE(restored.value()->ParallelDeserialize(reader).has_value());
        REQUIRE(counting_pool->Submissions() > submissions_before);
        REQUIRE(restored.value()->GetNumElements() == index.value()->GetNumElements());
        RequireHGraphSearchMatches(index.value(), restored.value(), dataset);
    }
}

static void
TestHGraphClone(const fixtures::HGraphTestIndexPtr& test_index,
                const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 32;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestClone(index, dataset, search_param);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Clone", "[ft][clone][hgraph]", TestHGraphClone)

static void
TestHGraphExportModel(const fixtures::HGraphTestIndexPtr& test_index,
                      const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr uint64_t extra_info_size = 64;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }
                const HGraphBuildBlockLimit block_size;
                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.extra_info_size = extra_info_size;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto index2 = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestBuildIndex(index, dataset, true);
                TestIndex::TestExportModel(index, index2, dataset, search_param);
            }
        }
    }
}

HGRAPH_TIERED_PR_DAILY_CASE_WITH_PIPNN("HGraph Export Model",
                                       "[ft][export][hgraph]",
                                       TestHGraphExportModel)

}  // namespace
