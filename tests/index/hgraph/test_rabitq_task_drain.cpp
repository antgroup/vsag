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
#include <future>
#include <limits>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include "index/hgraph/rabitq_test_fixture.h"
#include "vsag/engine.h"
#include "vsag/resource.h"
#include "vsag/thread_pool.h"

namespace {

class RejectSecondBuildThreadPool final : public vsag::ThreadPool {
public:
    ~RejectSecondBuildThreadPool() override {
        this->WaitUntilEmpty();
    }

    void
    WaitUntilEmpty() override {
        release_.store(true, std::memory_order_release);
        allow_finish_.store(true, std::memory_order_release);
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
            task();
            // GeneralEnqueue's packaged-task future is ready here, before the underlying pool
            // task returns. Keep that boundary deterministic for the drain regression.
            while (not allow_finish_.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            task_finished_.store(true, std::memory_order_release);
        });
        return {};
    }

    [[nodiscard]] bool
    TaskFinished() const {
        return task_finished_.load(std::memory_order_acquire);
    }

private:
    std::atomic<uint64_t> submissions_{0};
    std::atomic<bool> release_{false};
    std::atomic<bool> allow_finish_{false};
    std::atomic<bool> task_finished_{false};
    std::thread worker_{};
};

}  // namespace

TEST_CASE("HGraph RaBitQ Split drains accepted build tasks after enqueue failure",
          "[ft][rabitq_split][hgraph]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 32;

    auto param =
        HGraphRaBitQSplitTestIndex::GenerateBuildParam("l2", dim, "memory_io", "", 3, 5, true);
    auto param_json = vsag::JsonType::Parse(param);
    param_json["index_param"]["build_thread_count"].SetInt(2);

    auto rejecting_pool = std::make_shared<RejectSecondBuildThreadPool>();
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), rejecting_pool);
    vsag::Engine engine(&resource);
    auto index_result = engine.CreateIndex(HGraphRaBitQSplitTestIndex::name, param_json.Dump());
    REQUIRE(index_result.has_value());

    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto build_result = index_result.value()->Build(dataset->base_);

    REQUIRE_FALSE(build_result.has_value());
    REQUIRE(rejecting_pool->TaskFinished());
}

TEST_CASE("HGraph fused Add drains preencoding tasks before rejecting an enqueue",
          "[ft][rabitq_split][hgraph][preencode]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t count = 32;
    auto param =
        HGraphRaBitQSplitTestIndex::GenerateBuildParam("l2", dim, "memory_io", "", 1, 7, true);
    auto json = vsag::JsonType::Parse(param);
    json["index_param"]["build_thread_count"].SetInt(2);
    json["index_param"]["graph_io_type"].SetString("memory_io");
    json["index_param"]["graph_storage_type"].SetString("flat");
    json["index_param"]["graph_type"].SetString("nsw");
    json["index_param"]["reorder_source"].SetString("base");
    json["index_param"]["rabitq_fused_datacell"].SetBool(true);
    json["index_param"]["rabitq_use_fht"].SetBool(true);
    json["index_param"]["use_mci"].SetBool(false);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    auto source = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, json.Dump(), true);
    REQUIRE(source->Build(dataset->base_).has_value());
    auto binary = source->Serialize();
    REQUIRE(binary.has_value());
    auto rejecting_pool = std::make_shared<RejectSecondBuildThreadPool>();
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), rejecting_pool);
    vsag::Engine engine(&resource);
    auto result = engine.CreateIndex(HGraphRaBitQSplitTestIndex::name, json.Dump());
    REQUIRE(result.has_value());
    auto index = result.value();
    REQUIRE(index->Deserialize(binary.value()).has_value());
    std::vector<int64_t> labels(count);
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = 1000000 + i;
    }
    const bool fail_worker = GENERATE(false, true);
    std::vector<float> vectors(dataset->base_->GetFloat32Vectors(),
                               dataset->base_->GetFloat32Vectors() + count * dim);
    if (fail_worker) {
        // The first accepted range fails encoding while the second enqueue also fails.
        std::fill_n(vectors.data(), dim, std::numeric_limits<float>::max());
    }
    auto batch = vsag::Dataset::Make()
                     ->NumElements(count)
                     ->Dim(dim)
                     ->Ids(labels.data())
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto added = index->Add(batch);
    REQUIRE_FALSE(added.has_value());
    REQUIRE(added.error().message.find("injected enqueue failure") != std::string::npos);
    REQUIRE(rejecting_pool->TaskFinished());
    REQUIRE(index->GetNumElements() == count);
    for (uint64_t i = 0; i < count; ++i) {
        REQUIRE_FALSE(index->CheckIdExist(labels[i]));
    }
}
