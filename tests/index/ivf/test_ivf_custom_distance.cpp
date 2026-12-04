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
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "framework/test_budget_context.h"
#include "functest.h"
#include "index/ivf/ivf_test_fixture.h"
#include "simd/fp32_simd.h"
#include "storage/serialization_tags.h"
#include "storage/serialization_template_test.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/engine.h"

using fixtures::IVFTestIndex;
using fixtures::TestIndex;

namespace {

vsag::DatasetPtr
BorrowCustomDistanceQuery(const float* vectors, int64_t dim) {
    return vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(vectors)->Owner(false);
}

std::string
ScanAllCustomDistanceBuckets(int buckets, int parallelism = 0) {
    if (parallelism == 0) {
        return fmt::format(R"({{"ivf":{{"scan_buckets_count":{}}}}})", buckets);
    }
    return fmt::format(
        R"({{"ivf":{{"scan_buckets_count":{},"parallelism":{}}}}})", buckets, parallelism);
}

}  // namespace

class AllowEveryFourthLabelFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t label) const override {
        return (label >> 16) % 4 == 0;
    }
};

TEST_CASE("IVF custom distance applies general filtering after attribute callback",
          "[ft][search][ivf][attribute][pr]") {
    constexpr int bucket_count = 1;
    constexpr int64_t dim = 4;
    constexpr int64_t count = 12;
    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count * dim]{};
    auto* labels = new int64_t[count];
    auto* attribute_sets = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i << 16;
        auto* attribute = new vsag::AttributeValue<std::string>();
        attribute->name_ = "group";
        attribute->GetValue() = {i % 2 == 0 ? "callback" : "excluded"};
        attribute_sets[i].attrs_.push_back(attribute);
    }
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attribute_sets)
        ->Owner(true);

    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", bucket_count, "kmeans", false, 1, true);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());

    std::vector<int64_t> callback_labels;
    const auto query = BorrowCustomDistanceQuery(vectors, dim);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count);
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<AllowEveryFourthLabelFilter>();
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.distance_batch_size_ = 2;
    request.distance_batch_func_ = [&callback_labels](
                                       const int64_t* ids, uint64_t size, float* distances) {
        callback_labels.insert(callback_labels.end(), ids, ids + size);
        for (uint64_t i = 0; i < size; ++i) {
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(callback_labels.size() == 6);
    for (int64_t i = 0; i < count; ++i) {
        const auto found = std::find(callback_labels.begin(), callback_labels.end(), labels[i]);
        REQUIRE((found != callback_labels.end()) == (i % 2 == 0));
    }
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[i * 4]);
        REQUIRE(result.value()->GetDistances()[i] == static_cast<float>(labels[i * 4]));
    }
}

namespace {
class CountingCustomDistanceFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t label) const override {
        calls.fetch_add(1);
        return (label >> 16) % 4 == 0;
    }
    mutable std::atomic<uint64_t> calls{0};
};
}  // namespace

TEST_CASE("IVF custom distance parallel attribute and post filtering",
          "[ft][search][ivf][attribute][custom_parallel][pr]") {
    constexpr int bucket_count = 8;
    const auto buckets_per_data = GENERATE(1, 2);
    constexpr int64_t count = 256;
    constexpr int64_t dim = 4;
    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count * dim];
    auto* labels = new int64_t[count];
    auto* attrs = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i << 16;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = static_cast<float>((i * (j + 1)) % 37);
        }
        auto* attr = new vsag::AttributeValue<std::string>();
        attr->name_ = "group";
        attr->GetValue() = {i % 2 == 0 ? "callback" : "excluded"};
        attrs[i].attrs_.push_back(attr);
    }
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attrs)
        ->Owner(true);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", bucket_count, "random", false, buckets_per_data, true, 4);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    REQUIRE(index->Build(base).has_value());
    const auto query = BorrowCustomDistanceQuery(vectors, dim);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    request.distance_batch_size_ = 7;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    auto filter = std::make_shared<CountingCustomDistanceFilter>();
    request.filter_ = filter;
    request.enable_filter_ = true;
    for (const auto parallelism : {1, 4}) {
        CAPTURE(buckets_per_data, parallelism);
        std::mutex mutex;
        std::condition_variable cv;
        uint64_t entered = 0;
        bool overlapped = false;
        std::vector<int64_t> seen;
        filter->calls.store(0);
        request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count, parallelism);
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
            std::unique_lock<std::mutex> lock(mutex);
            ++entered;
            cv.notify_all();
            if (parallelism > 1 and entered == 1) {
                overlapped =
                    cv.wait_for(lock, std::chrono::seconds(5), [&] { return entered > 1; });
            }
            seen.insert(seen.end(), ids, ids + size);
            for (uint64_t i = 0; i < size; ++i) {
                scores[i] = static_cast<float>(ids[i] >> 16);
            }
        };
        auto result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        for (int64_t i = 0; i < 3; ++i) {
            REQUIRE(result.value()->GetIds()[i] == labels[i * 4]);
            REQUIRE(result.value()->GetDistances()[i] == static_cast<float>(i * 4));
        }
        REQUIRE(seen.size() == count / 2 * buckets_per_data);
        REQUIRE(request.profile_->complete);
        REQUIRE(request.profile_->workers.size() == parallelism);
        uint64_t scored = 0;
        for (const auto& worker : request.profile_->workers) scored += worker.distance_candidates;
        REQUIRE(scored == seen.size());
        for (auto label : seen) {
            REQUIRE((label >> 16) % 2 == 0);
        }
        REQUIRE(filter->calls.load() < seen.size());
        if (parallelism > 1) {
            REQUIRE(overlapped);
        }
    }
}

TEST_CASE("IVF custom distance prunes before expensive filter and records visits",
          "[ft][search][ivf][custom_parallel][pr]") {
    constexpr int bucket_count = 1;
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 1, "fp32", bucket_count, "random");
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    std::vector<float> vectors(12, 0.0F);
    std::vector<int64_t> labels;
    for (int64_t i = 0; i < 12; ++i) {
        labels.push_back(i << 16);
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(12)->Dim(1)->Float32Vectors(vectors.data())->Ids(labels.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());
    const auto query = BorrowCustomDistanceQuery(vectors.data(), 1);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count);
    request.distance_batch_size_ = 5;
    auto filter = std::make_shared<CountingCustomDistanceFilter>();
    request.filter_ = filter;
    request.enable_filter_ = true;
    request.expected_labels_ = {labels.back()};
    uint64_t scored = 0;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        scored += size;
        for (uint64_t i = 0; i < size; ++i) {
            scores[i] = static_cast<float>(ids[i] >> 16);
        }
    };
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == labels[0]);
    REQUIRE(scored == 12);
    REQUIRE(filter->calls.load() == 1);
    const auto report = nlohmann::json::parse(result.value()->GetReasoning());
    const auto& missed = report["expected_analysis"]["missed_targets"];
    REQUIRE(missed.size() == 1);
    REQUIRE(missed[0]["was_visited"].get<bool>());
    REQUIRE_FALSE(missed[0]["filter_rejected"].get<bool>());

    // Rejected excellent scores must not tighten the gate or fill the heap.
    filter->calls.store(0);
    request.expected_labels_.clear();
    request.topk_ = 3;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        for (uint64_t i = 0; i < size; ++i) {
            const auto id = ids[i] >> 16;
            scores[i] = id % 4 == 0 ? static_cast<float>(id) : -1000.0F;
        }
    };
    result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[i * 4]);
    }
    REQUIRE(filter->calls.load() == 12);

    // Even a score that would fail a full heap's gate must satisfy the contract.
    request.topk_ = 1;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        for (uint64_t i = 0; i < size; ++i) {
            scores[i] = ids[i] == labels[0] ? 0.0F : std::numeric_limits<float>::infinity();
        }
    };
    result = index->SearchWithRequest(request);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("IVF custom distance drains workers on callback errors",
          "[ft][search][ivf][custom_parallel][pr]") {
    constexpr int bucket_count = 8;
    constexpr int worker_count = 4;
    const auto error_kind = GENERATE(0, 1, 2);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 4, "fp32", bucket_count, "random", false, 1, false, worker_count);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(4, 256, "l2");
    REQUIRE(index->Build(dataset->base_).has_value());
    const auto query = BorrowCustomDistanceQuery(dataset->base_->GetFloat32Vectors(), 4);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count, worker_count);
    request.distance_batch_size_ = 1;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<uint64_t> entered{0};
    std::atomic<uint64_t> active{0};
    std::atomic<bool> slow_finished{false};
    std::atomic<bool> overlapped{false};
    request.distance_batch_func_ = [&](const int64_t*, uint64_t size, float* scores) {
        active.fetch_add(1);
        struct ActiveGuard {
            std::atomic<uint64_t>& value;
            ~ActiveGuard() {
                value.fetch_sub(1);
            }
        } guard{active};
        const auto call = entered.fetch_add(1);
        cv.notify_all();
        if (call == 0) {
            std::unique_lock<std::mutex> lock(mutex);
            overlapped.store(
                cv.wait_for(lock, std::chrono::seconds(5), [&] { return entered.load() > 1; }));
            if (error_kind == 0) {
                throw std::runtime_error("custom distance regression error");
            }
            scores[0] = error_kind == 1 ? std::numeric_limits<float>::quiet_NaN()
                                        : std::numeric_limits<float>::infinity();
            return;
        }
        if (call == 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            slow_finished.store(true);
        }
        std::fill(scores, scores + size, 1.0F);
    };
    auto result = index->SearchWithRequest(request);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(overlapped.load());
    REQUIRE(slow_finished.load());
    REQUIRE(active.load() == 0);
    if (error_kind != 0) {
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

namespace {
class RejectSecondSearchSubmissionPool : public vsag::ThreadPool {
public:
    explicit RejectSecondSearchSubmissionPool(std::shared_ptr<vsag::ThreadPool> pool)
        : pool_(std::move(pool)) {
    }
    std::future<void>
    Enqueue(std::function<void()> task) override {
        if (armed and submissions.fetch_add(1) == 1) {
            throw std::runtime_error("injected search submission failure");
        }
        return pool_->Enqueue(std::move(task));
    }
    void
    WaitUntilEmpty() override {
        pool_->WaitUntilEmpty();
    }
    void
    SetQueueSizeLimit(uint64_t limit) override {
        pool_->SetQueueSizeLimit(limit);
    }
    void
    SetPoolSize(uint64_t limit) override {
        pool_->SetPoolSize(limit);
    }
    bool armed{false};
    std::atomic<uint64_t> submissions{0};

private:
    std::shared_ptr<vsag::ThreadPool> pool_;
};
}  // namespace

TEST_CASE("IVF custom distance submission failure drains accepted worker",
          "[ft][search][ivf][custom_parallel][pr]") {
    constexpr int bucket_count = 4;
    constexpr int worker_count = 2;
    auto default_pool = vsag::Engine::CreateThreadPool(worker_count);
    REQUIRE(default_pool.has_value());
    auto pool = std::make_shared<RejectSecondSearchSubmissionPool>(default_pool.value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool);
    vsag::Engine engine(&resource);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 4, "fp32", bucket_count, "random", false, 1, false, worker_count);
    auto created = engine.CreateIndex(fixtures::IVFTestIndex::name, params);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(4, 64, "l2");
    REQUIRE(index->Build(dataset->base_).has_value());
    const auto query = BorrowCustomDistanceQuery(dataset->base_->GetFloat32Vectors(), 4);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count, worker_count);
    std::atomic<uint64_t> scored{0};
    request.distance_batch_func_ = [&](const int64_t*, uint64_t size, float* scores) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::fill(scores, scores + size, 1.0F);
        scored.fetch_add(size);
    };
    pool->armed = true;
    auto result = index->SearchWithRequest(request);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(pool->submissions.load() == 2);
    REQUIRE(scored.load() == 64);
}

TEST_CASE("IVF custom distance parallel request without pool falls back",
          "[ft][search][ivf][custom_parallel][pr]") {
    constexpr int bucket_count = 1;
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(),
                            std::shared_ptr<vsag::ThreadPool>{});
    vsag::Engine engine(&resource);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 1, "fp32", bucket_count, "random");
    auto created = engine.CreateIndex(fixtures::IVFTestIndex::name, params);
    REQUIRE(created.has_value());
    std::vector<float> vectors(3, 0.0F);
    std::vector<int64_t> labels{10, 20, 30};
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Dim(1)->Float32Vectors(vectors.data())->Ids(labels.data())->Owner(false);
    REQUIRE(created.value()->Build(base).has_value());
    const auto query = BorrowCustomDistanceQuery(vectors.data(), 1);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 10;
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count, 4);
    request.distance_batch_size_ = 2;
    const auto caller = std::this_thread::get_id();
    bool on_caller = true;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        on_caller = on_caller and std::this_thread::get_id() == caller;
        for (uint64_t i = 0; i < size; ++i) {
            scores[i] = static_cast<float>(ids[i]);
        }
    };
    auto result = created.value()->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(on_caller);
    REQUIRE(request.profile_->complete);
    REQUIRE(request.profile_->workers.size() == 1);
    REQUIRE(request.profile_->workers[0].start_ns <= request.profile_->wall.scan_ns);
    REQUIRE(request.profile_->workers[0].distance_candidates == 3);
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[i]);
    }
}

TEST_CASE("IVF custom distance profiling isolates concurrent requests",
          "[ft][search][ivf][custom_parallel][profile][pr]") {
    constexpr int bucket_count = 8;
    constexpr int worker_count = 4;
    constexpr int64_t count = 256;
    constexpr int64_t dim = 4;
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i << 16;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * (d + 1)) % 37);
        }
    }
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", bucket_count, "random", false, 1, false, worker_count);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Ids(labels.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    const auto query = BorrowCustomDistanceQuery(vectors.data(), dim);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count, worker_count);
    request.distance_batch_size_ = 7;
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<AllowEveryFourthLabelFilter>();
    request.distance_batch_func_ = [](const int64_t* ids, uint64_t n, float* scores) {
        for (uint64_t i = 0; i < n; ++i) {
            scores[i] = static_cast<float>(ids[i] >> 16);
        }
    };
    auto plain = index->SearchWithRequest(request);
    REQUIRE(plain.has_value());
    {
        auto first = request;
        auto second = request;
        first.profile_ = std::make_shared<vsag::SearchProfile>();
        second.profile_ = std::make_shared<vsag::SearchProfile>();
        // Callers are independent of the index's own worker pool.
        auto a = std::async(std::launch::async, [&] { return index->SearchWithRequest(first); });
        auto b = std::async(std::launch::async, [&] { return index->SearchWithRequest(second); });
        auto result_a = a.get();
        auto result_b = b.get();
        REQUIRE(result_a.has_value());
        REQUIRE(result_b.has_value());
        for (const auto& result : {result_a.value(), result_b.value()}) {
            REQUIRE(result->GetDim() == 3);
            for (int64_t k = 0; k < 3; ++k) {
                REQUIRE(result->GetIds()[k] == plain.value()->GetIds()[k]);
                REQUIRE(result->GetDistances()[k] == plain.value()->GetDistances()[k]);
            }
        }
        for (const auto& profile : {first.profile_, second.profile_}) {
            REQUIRE(profile->complete);
            REQUIRE(profile->wall.total_ns > 0);
            REQUIRE(profile->wall.scan_ns > 0);
            REQUIRE(profile->wall.total_ns >= profile->wall.scan_ns);
            REQUIRE(profile->workers.size() == 4);
            uint64_t scored = 0, buckets = 0;
            for (const auto& worker : profile->workers) {
                scored += worker.distance_candidates;
                buckets += worker.buckets;
#if defined(__linux__)
                REQUIRE(worker.cpu_available);
#endif
                REQUIRE(worker.end_ns >= worker.start_ns);
                REQUIRE(worker.end_ns <= profile->wall.scan_ns);
                REQUIRE(worker.execution_ns >= worker.distance_callback_ns);
            }
            REQUIRE(scored == count);
            REQUIRE(buckets == 8);
            const auto report = profile->ToString(42);
            REQUIRE(report.find("[IVF_PROFILE] query=42") != std::string::npos);
            REQUIRE(report.find("[IVF_WORKER] query=42 worker=3") != std::string::npos);
            REQUIRE(report.find("scan_avg_cores=") != std::string::npos);
            profile->workers[0].cpu_available = false;
            const auto unavailable = profile->ToString(42);
            REQUIRE(unavailable.find("worker_cpu_ms=NA") != std::string::npos);
            REQUIRE(unavailable.find("scan_avg_cores=NA") != std::string::npos);
        }
        // Sequential reuse resets the output instead of accumulating a previous query.
        REQUIRE(index->SearchWithRequest(first).has_value());
        REQUIRE(first.profile_->complete);
        uint64_t reused_count = 0;
        for (const auto& worker : first.profile_->workers)
            reused_count += worker.distance_candidates;
        REQUIRE(reused_count == count);
        first.distance_batch_func_ = [](const int64_t*, uint64_t, float*) {
            throw std::runtime_error("profile callback failure");
        };
        REQUIRE_FALSE(index->SearchWithRequest(first).has_value());
        REQUIRE_FALSE(first.profile_->complete);
        REQUIRE(first.profile_->wall.total_ns > 0);
        first.distance_batch_func_ = request.distance_batch_func_;
        REQUIRE(index->SearchWithRequest(first).has_value());
        REQUIRE(first.profile_->complete);
    }
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    auto original_callback = request.distance_batch_func_;
    std::mutex gate;
    std::condition_variable condition;
    bool entered = false, release = false;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        {
            std::unique_lock<std::mutex> lock(gate);
            entered = true;
            condition.notify_all();
            condition.wait(lock, [&] { return release; });
        }
        original_callback(ids, n, scores);
    };
    auto active = std::async(std::launch::async, [&] { return index->SearchWithRequest(request); });
    bool started;
    {
        std::unique_lock<std::mutex> lock(gate);
        started = condition.wait_for(lock, std::chrono::seconds(10), [&] { return entered; });
    }
    // Do not assert before releasing the waiting callback: an assertion unwinds futures.
    bool rejected = false;
    if (started) {
        rejected = not index->SearchWithRequest(request).has_value();
    }
    {
        std::lock_guard<std::mutex> lock(gate);
        release = true;
    }
    condition.notify_all();
    auto finished = active.get();
    REQUIRE(started);
    REQUIRE(rejected);
    REQUIRE(finished.has_value());
    REQUIRE(request.profile_->complete);
    request.distance_batch_func_ = nullptr;
    REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
}
