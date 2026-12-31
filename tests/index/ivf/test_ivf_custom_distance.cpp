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
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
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
        std::atomic<uint64_t> entered{0};
        std::promise<void> second;
        auto ready = second.get_future();
        bool overlapped = false;
        std::vector<int64_t> seen;
        filter->calls.store(0);
        request.params_str_ = ScanAllCustomDistanceBuckets(bucket_count, parallelism);
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
            const auto ordinal = ++entered;
            if (ordinal == 2) {
                second.set_value();
            } else if (parallelism > 1 and ordinal == 1) {
                overlapped = ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
            }
            std::lock_guard<std::mutex> lock(mutex);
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
        uint64_t rejected = 0;
        for (const auto& worker : request.profile_->workers) {
            scored += worker.distance_candidates;
            rejected += worker.attr_rejected;
        }
        REQUIRE(rejected == count / 2 * buckets_per_data);
        if (parallelism == 1) {
            REQUIRE(request.profile_->ToString().find(
                        fmt::format(" attr_rejected={}\n", rejected)) != std::string::npos);
        }
        REQUIRE(scored == seen.size());
        for (auto label : seen) {
            REQUIRE((label >> 16) % 2 == 0);
        }
        REQUIRE(filter->calls.load() < seen.size());
        if (parallelism > 1) {
            REQUIRE(overlapped);
        }
    }

    // Reuse the same profile on the streaming path, first rejecting everything,
    // then disabling the attribute predicate. No previous counts may survive.
    request.enable_filter_ = false;
    request.filter_.reset();
    request.attribute_filter_str_ = R"(multi_in(group, "missing", "|"))";
    request.distance_batch_func_ = [](const int64_t*, uint64_t n, float* scores) {
        std::fill_n(scores, n, 0.0F);
    };
    for (bool enabled : {true, false}) {
        request.enable_attribute_filter_ = enabled;
        REQUIRE(index->SearchWithRequest(request).has_value());
        REQUIRE(request.profile_->GetRankedStages() == nullptr);
        uint64_t rejected = 0;
        uint64_t scored = 0;
        for (const auto& worker : request.profile_->workers) {
            rejected += worker.attr_rejected;
            scored += worker.distance_candidates;
        }
        const auto total = static_cast<uint64_t>(count * buckets_per_data);
        REQUIRE(rejected == (enabled ? total : 0));
        REQUIRE(scored == (enabled ? 0 : total));
    }
}

namespace {
class OrderedCallbackFilter : public vsag::Filter {
public:
    std::function<bool(int64_t)> callback;

    bool
    CheckValid(int64_t label) const override {
        return callback(label);
    }
};
}  // namespace

TEST_CASE("IVF custom distance globally orders combined filtering by score",
          "[ft][search][ivf][attribute][custom_parallel][ordered_filter][pr]") {
    constexpr int64_t count = 128;
    constexpr int64_t dim = 4;
    constexpr int64_t topk = 3;
    const auto bucket_count = GENERATE(2, 12);
    const auto buckets_per_data = GENERATE(1, 2);
    CAPTURE(bucket_count, buckets_per_data);

    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count * dim];
    auto* labels = new int64_t[count];
    auto* attrs = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = (i + 1) << 16;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * (d + 1)) % 37);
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
        "l2", dim, "fp32", bucket_count, "random", false, buckets_per_data, true, 8);
    auto pool = vsag::Engine::CreateThreadPool(8);
    REQUIRE(pool.has_value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool.value());
    vsag::Engine engine(&resource);
    auto created = engine.CreateIndex("ivf", params);
    REQUIRE(created.has_value());
    const auto index = created.value();
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors)->Owner(false);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.enable_filter_ = true;
    auto filter = std::make_shared<OrderedCallbackFilter>();
    request.filter_ = filter;
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    request.bucket_ids_.resize(1);
    for (int64_t b = bucket_count - 1; b >= 0; --b) {
        request.bucket_ids_[0].push_back(b);
    }

    // GCC 11 TSan cannot intercept pthread_cond_clockwait (used by wait_for).
    // Use system-clock wait_until for timed waits so synchronization remains visible.
    std::mutex mutex;
    std::condition_variable cv;
    const auto row = [](int64_t label) { return (label >> 16) - 1; };
    const auto allowed = [&](int64_t label) { return row(label) % 4 == 2; };
    for (const bool reverse : {true, false}) {
        // An odd multiplier modulo 128 gives a reproducible, unique permutation of scores.
        const auto score = [&](int64_t label) {
            return static_cast<float>(reverse ? count - 1 - row(label) : (73 * row(label)) % count);
        };
        std::vector<int64_t> ranked;
        for (int64_t i = 0; i < count; i += 2) {
            ranked.push_back(labels[i]);
        }
        std::sort(
            ranked.begin(), ranked.end(), [&](auto a, auto b) { return score(a) < score(b); });
        std::vector<int64_t> accepted;
        std::copy_if(ranked.begin(), ranked.end(), std::back_inserter(accepted), allowed);
        REQUIRE(accepted.size() > topk);
        // Exercise no threshold, an inclusive threshold leaving fewer than K, and no eligible score.
        for (const auto threshold : {std::optional<float>{},
                                     std::optional<float>{score(accepted[1])},
                                     std::optional<float>{-1.0F}}) {
            for (const auto parallelism : {1, 8}) {
                CAPTURE(reverse, threshold.has_value(), parallelism);
                request.distance_batch_size_ = parallelism == 1 ? 1 : 7;
                request.threshold_ = threshold;
                request.params_str_ =
                    fmt::format(R"({{"ivf":{{"scan_buckets_count":{},"parallelism":{}}}}})",
                                bucket_count,
                                parallelism);
                std::vector<int64_t> expected;
                size_t prefix = 0, eligible = 0;
                for (auto label : ranked) {
                    if (threshold.has_value() && score(label) > *threshold) {
                        break;
                    }
                    ++eligible;
                    if (expected.size() < topk) {
                        ++prefix;
                        if (allowed(label)) {
                            expected.push_back(label);
                        }
                    }
                }

                std::vector<int64_t> scored, checked, completed;
                bool invalid_batch = false;
                bool filtered_before_scoring_finished = false;
                bool delayed_best_completed_after_worse = false;
                const bool delay_best = reverse && !threshold.has_value() && parallelism == 8 &&
                                        bucket_count > parallelism && buckets_per_data == 1;
                request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
                    std::lock_guard<std::mutex> lock(mutex);
                    invalid_batch |= n == 0 || n > request.distance_batch_size_;
                    scored.insert(scored.end(), ids, ids + n);
                    for (uint64_t i = 0; i < n; ++i) {
                        scores[i] = score(ids[i]);
                    }
                };
                filter->callback = [&](int64_t label) {
                    std::unique_lock<std::mutex> lock(mutex);
                    filtered_before_scoring_finished |=
                        scored.size() != ranked.size() * buckets_per_data;
                    checked.push_back(label);
                    if (delay_best && label == ranked.front()) {
                        // A later successful candidate must finish while the best is still in flight.
                        // A rank-unaware implementation could otherwise return the first K passes.
                        delayed_best_completed_after_worse = cv.wait_until(
                            lock, std::chrono::system_clock::now() + std::chrono::seconds(5), [&] {
                                return std::find(completed.begin(), completed.end(), accepted[3]) !=
                                       completed.end();
                            });
                    }
                    completed.push_back(label);
                    cv.notify_all();
                    return allowed(label);
                };
                const auto result = index->SearchWithRequest(request);
                REQUIRE(result.has_value());
                REQUIRE(result.value()->GetDim() == expected.size());
                for (size_t i = 0; i < expected.size(); ++i) {
                    REQUIRE(result.value()->GetIds()[i] == expected[i]);
                    REQUIRE(result.value()->GetDistances()[i] == score(expected[i]));
                }
                REQUIRE_FALSE(invalid_batch);
                REQUIRE_FALSE(filtered_before_scoring_finished);
                REQUIRE(scored.size() == ranked.size() * buckets_per_data);
                REQUIRE(request.profile_->complete);
                REQUIRE(request.profile_->workers.size() == parallelism);
                const auto* stages = request.profile_->GetRankedStages();
                REQUIRE(stages != nullptr);
                REQUIRE(stages->sort_candidates == eligible * buckets_per_data);
                REQUIRE(stages->dedup_ns == 0);
                REQUIRE(stages->score_ns + stages->merge_ns + stages->sort_ns + stages->filter_ns <=
                        request.profile_->wall.scan_ns);
                if (eligible == 0) {
                    REQUIRE(stages->filter_ns == 0);
                }
                const auto report = request.profile_->ToString();
                for (const auto* key : {"score_wall_ms=",
                                        "merge_wall_ms=",
                                        "sort_wall_ms=",
                                        "dedup_wall_ms=0",
                                        "filter_wall_ms=",
                                        "sort_candidates="}) {
                    REQUIRE(report.find(key) != std::string::npos);
                }
                std::sort(scored.begin(), scored.end());
                for (int64_t i = 0; i < count; ++i) {
                    REQUIRE(std::count(scored.begin(), scored.end(), labels[i]) ==
                            (i % 2 == 0 ? buckets_per_data : 0));
                }
                // No duplicate callback for multi-bucket copies; no work above the threshold.
                const auto max_calls = std::min(eligible, prefix + parallelism - 1);
                REQUIRE(checked.size() >= prefix);
                REQUIRE(checked.size() <= max_calls);
                REQUIRE(completed.size() == checked.size());
                if (parallelism == 1) {
                    REQUIRE(checked ==
                            std::vector<int64_t>(ranked.begin(), ranked.begin() + prefix));
                } else {
                    // Submission order need not equal callback-entry order. The set of checked
                    // candidates, however, must be a prefix of the global rank order.
                    std::sort(checked.begin(), checked.end(), [&](auto a, auto b) {
                        return score(a) < score(b);
                    });
                    REQUIRE(checked ==
                            std::vector<int64_t>(ranked.begin(), ranked.begin() + checked.size()));
                }
                if (delay_best) {
                    REQUIRE(delayed_best_completed_after_worse);
                }
            }
        }
    }

    if (bucket_count == 12 && buckets_per_data == 1) {
        request.threshold_.reset();
        request.distance_batch_size_ = 1;
        request.params_str_ =
            R"({"ivf":{"scan_buckets_count":12,"parallelism":1,"timeout_ms":10000}})";
        uint64_t scored = 0;
        bool filtered_during_scoring = false;
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            scored += n;
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(row(ids[i]));
            }
        };
        filter->callback = [&](int64_t label) {
            filtered_during_scoring |= scored < count / 2;
            return allowed(label);
        };
        auto result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(filtered_during_scoring);
        REQUIRE(request.profile_->GetRankedStages() == nullptr);
        REQUIRE(request.profile_->ToString().find("sort_wall_ms=") == std::string::npos);
        REQUIRE(result.value()->GetDim() == topk);
        for (int64_t i = 0; i < topk; ++i) {
            REQUIRE(result.value()->GetIds()[i] == labels[2 + 4 * i]);
        }

        // Explicit deadlines retain streaming partial results even when scoring a batch
        // consumes the remaining time. Avoid requiring a callback on a heavily loaded host
        // where the budget might expire before the scan starts.
        scored = 0;
        request.params_str_ =
            R"({"ivf":{"scan_buckets_count":12,"parallelism":1,"timeout_ms":30}})";
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            scored += n;
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(row(ids[i]));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        };
        filter->callback = [](int64_t) { return true; };
        result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(scored <= 1);
        REQUIRE(result.value()->GetDim() == scored);

        // A non-finite score in the combined path is still invalid even if it is not
        // needed for the top K, and the external filter must not have started.
        request.params_str_ = R"({"ivf":{"scan_buckets_count":12,"parallelism":8}})";
        std::atomic<uint64_t> checked{0};
        filter->callback = [&](int64_t) {
            ++checked;
            return true;
        };
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = ids[i] == labels[count - 2] ? std::numeric_limits<float>::infinity()
                                                        : static_cast<float>(row(ids[i]));
            }
        };
        result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(checked.load() == 0);

        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(row(ids[i]));
            }
        };
        std::atomic<uint64_t> active{0};
        bool second_entered = false;
        bool second_finished = false;
        bool overlapped = false;
        filter->callback = [&](int64_t label) {
            active.fetch_add(1);
            struct ActiveGuard {
                std::atomic<uint64_t>& active;
                ~ActiveGuard() {
                    active.fetch_sub(1);
                }
            } guard{active};
            if (label == labels[0]) {
                std::unique_lock<std::mutex> lock(mutex);
                overlapped = cv.wait_until(
                    lock, std::chrono::system_clock::now() + std::chrono::seconds(5), [&] {
                        return second_entered;
                    });
                throw std::runtime_error("ordered post-filter error");
            }
            if (label == labels[2]) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    second_entered = true;
                }
                cv.notify_all();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                second_finished = true;
            }
            return true;
        };
        result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(overlapped);
        REQUIRE(second_finished);
        REQUIRE(active.load() == 0);
    }

    // Deleted IDs must not occupy one of the K accepted slots, even with duplicate copies.
    const auto removed = index->Remove(labels[count - 2]);
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);
    request.threshold_.reset();
    request.params_str_ =
        fmt::format(R"({{"ivf":{{"scan_buckets_count":{},"parallelism":8}}}})", bucket_count);
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        for (uint64_t i = 0; i < n; ++i) {
            scores[i] = static_cast<float>(count - 1 - row(ids[i]));
        }
    };
    filter->callback = allowed;
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
    for (int64_t i = 0; i < topk; ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[count - 6 - 4 * i]);
    }
    filter->callback = [](int64_t) { return false; };
    result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
}

TEST_CASE(
    "IVF custom distance bounds filter threads across ranked refills with tied replicas",
    "[ft][search][ivf][attribute][custom_parallel][ordered_filter][concurrent][thread_bound][pr]") {
    // Force refills after the first 4096 and the next 8192 unique candidates. Both
    // copies have the same score, so the last replica in a run may straddle a refill.
    constexpr int64_t count = 12288 + 33;
    constexpr int64_t replicas = 2;
    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count];
    auto* labels = new int64_t[count];
    auto* attrs = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        vectors[i] = static_cast<float>(i);
        labels[i] = (count - i) << 16;  // Reverse label order to test the inner-ID tie break.
        auto* attr = new vsag::AttributeValue<std::string>();
        attr->name_ = "group";
        attr->GetValue() = {"callback"};
        attrs[i].attrs_.push_back(attr);
    }
    base->NumElements(count)
        ->Dim(1)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attrs)
        ->Owner(true);
    const bool wide_pool = GENERATE(false, true);
    auto pool = vsag::Engine::CreateThreadPool(wide_pool ? 32 : 2);
    REQUIRE(pool.has_value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool.value());
    vsag::Engine engine(&resource);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 1, "fp32", 4, "random", false, replicas, true, 2);
    auto created = engine.CreateIndex("ivf", params);
    REQUIRE(created.has_value());
    const auto index = created.value();
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors)->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.bucket_ids_ = {{3, 2, 1, 0}};
    request.params_str_ = R"({"ivf":{"scan_buckets_count":4,"parallelism":8}})";
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.enable_filter_ = true;
    request.distance_batch_size_ = 600;
    request.distance_batch_func_ = [](const int64_t*, uint64_t n, float* scores) {
        std::fill_n(scores, n, 1.0F);
    };

    if (wide_pool) {
        // The filter binds one resource per thread until the entire query ends.
        for (int width : {1, 3, 8}) {
            CAPTURE(width);
            request.params_str_ = ScanAllCustomDistanceBuckets(4, width);
            std::mutex mutex;
            std::set<std::thread::id> owners;
            int calls = 0;
            int active = 0;
            int peak = 0;
            auto filter = std::make_shared<OrderedCallbackFilter>();
            filter->callback = [&](int64_t) {
                std::unique_lock<std::mutex> lock(mutex);
                owners.insert(std::this_thread::get_id());
                peak = std::max(peak, ++active);
                if (++calls % 128 == 1) {
                    lock.unlock();
                    std::this_thread::yield();
                    lock.lock();
                }
                --active;
                return false;
            };
            request.filter_ = filter;
            auto result = created.value()->SearchWithRequest(request);
            REQUIRE(result.has_value());
            CHECK(calls == count);
            CHECK(peak <= width);
            CHECK(owners.size() <= static_cast<uint64_t>(width));
        }
        return;
    }

    // A throw at the first rank of a refill must not poison the next search.
    auto throwing = std::make_shared<OrderedCallbackFilter>();
    throwing->callback = [&](int64_t label) {
        if (label == labels[4096]) {
            throw std::runtime_error("ranked refill filter error");
        }
        return false;
    };
    request.filter_ = throwing;
    const auto failed = index->SearchWithRequest(request);
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(failed.error().message.find("ranked refill filter error") != std::string::npos);

    // Each query gets its own oracle and trace. No worker waits for another query's
    // callback: the shared pool has fewer threads than one request's parallelism.
    std::array<std::vector<int64_t>, 2> checked;
    auto search = [&](int offset) {
        auto req = request;
        std::mutex mutex;
        auto filter = std::make_shared<OrderedCallbackFilter>();
        filter->callback = [&](int64_t label) {
            std::lock_guard<std::mutex> guard(mutex);
            checked[offset].push_back(label);
            return label == labels[4095 + offset] || label == labels[12287 + offset] ||
                   label == labels[12288 + offset] || label == labels[12289 + offset];
        };
        req.filter_ = filter;
        return index->SearchWithRequest(req);
    };
    auto first = std::async(std::launch::async, search, 0);
    auto second = std::async(std::launch::async, search, 1);
    for (int offset : {0, 1}) {
        const auto result = offset == 0 ? first.get() : second.get();
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        const auto* ids = result.value()->GetIds();
        std::vector<int64_t> actual(ids, ids + 3);
        std::sort(actual.begin(), actual.end());
        const std::vector<int64_t> expected{
            labels[12288 + offset], labels[12287 + offset], labels[4095 + offset]};
        REQUIRE(actual == expected);
        auto& calls = checked[offset];
        const uint64_t prefix = 12289 + offset;
        REQUIRE(calls.size() >= prefix);
        REQUIRE(calls.size() <= prefix + 7);
        std::sort(calls.begin(), calls.end(), std::greater<int64_t>());
        REQUIRE(std::equal(calls.begin(), calls.end(), labels));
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
    std::promise<void> entered;
    std::promise<void> release;
    auto released = release.get_future().share();
    std::once_flag first_entry;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        std::call_once(first_entry, [&] { entered.set_value(); });
        released.wait();
        original_callback(ids, n, scores);
    };
    auto active = std::async(std::launch::async, [&] { return index->SearchWithRequest(request); });
    const bool started =
        entered.get_future().wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    // Do not assert before releasing the waiting callback: an assertion unwinds futures.
    bool rejected = false;
    if (started) {
        rejected = not index->SearchWithRequest(request).has_value();
    }
    release.set_value();
    auto finished = active.get();
    REQUIRE(started);
    REQUIRE(rejected);
    REQUIRE(finished.has_value());
    REQUIRE(request.profile_->complete);
    request.distance_batch_func_ = nullptr;
    REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
}

namespace {
constexpr int64_t graph_dim = 16;
constexpr int graph_buckets = 64;

vsag::DatasetPtr
GraphDataset(int64_t count) {
    std::mt19937 rng(335);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    auto* vectors = new float[count * graph_dim];
    auto* labels = new int64_t[count];
    auto* attrs = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i << 16;
        for (int64_t d = 0; d < graph_dim; ++d) {
            vectors[i * graph_dim + d] = uniform(rng);
        }
        auto* attr = new vsag::AttributeValue<std::string>();
        attr->name_ = "group";
        attr->GetValue() = {i % 8 < 5 ? "callback" : "excluded"};
        attrs[i].attrs_.push_back(attr);
    }
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(graph_dim)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attrs)
        ->Owner(true);
}

std::string
GraphBuildParams(int copies, bool graph = true) {
    auto params = nlohmann::json::parse(IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", graph_dim, "fp32", graph_buckets, "kmedoids", false, copies, true, 8, 1024));
    if (graph) {
        params["index_param"]["global_graph_degree"] = 16;
    }
    return params.dump();
}

std::string
GraphQueryParams(int scan, int budget, int parallelism) {
    return nlohmann::json{{"ivf",
                           {{"scan_buckets_count", scan},
                            {"parallelism", parallelism},
                            {"graph_score_budget", budget}}}}
        .dump();
}
}  // namespace

TEST_CASE("IVF global graph accounts for scoring waves and bounds scan scratch",
          "[ft][ivf][ivf_global_graph]") {
    class CountingAllocator : public fixtures::MemoryRecordAllocator {
    public:
        void*
        Allocate(uint64_t size) override {
            bytes += size;
            return MemoryRecordAllocator::Allocate(size);
        }
        std::atomic<uint64_t> bytes{0};
    };
    constexpr int64_t count = 1024;
    auto base = GraphDataset(count);
    auto pool = vsag::Engine::CreateThreadPool(2);
    REQUIRE(pool.has_value());
    auto allocator = std::make_shared<CountingAllocator>();
    vsag::Resource resource(allocator, pool.value());
    vsag::Engine engine(&resource);
    auto created = engine.CreateIndex("ivf", GraphBuildParams(2));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(base).has_value());
    vsag::SearchRequest request;
    request.query_ = BorrowCustomDistanceQuery(base->GetFloat32Vectors(), graph_dim);
    request.topk_ = 1;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<AllowEveryFourthLabelFilter>();
    request.bucket_ids_.resize(1);
    for (int b = 0; b < graph_buckets; ++b) {
        request.bucket_ids_[0].push_back(b);
    }
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    request.params_str_ = GraphQueryParams(graph_buckets, 137, 1);
    request.distance_batch_size_ = 7;
    uint64_t calls = 0;
    request.distance_batch_func_ = [&](const int64_t*, uint64_t n, float* scores) {
        ++calls;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::fill_n(scores, n, 1.0F);
    };
    REQUIRE(index->SearchWithRequest(request).has_value());
    REQUIRE(calls > 1);
    REQUIRE(request.profile_->complete);
    REQUIRE(request.profile_->workers.size() == 1);
    const auto& worker = request.profile_->workers.front();
    REQUIRE(worker.distance_candidates == 137);
    REQUIRE(worker.attr_rejected == 768);
    REQUIRE(request.profile_->graph_eligible_postings == 1280);
    REQUIRE(worker.distance_callback_ns > 0);
    REQUIRE(worker.execution_ns >= worker.distance_callback_ns);
    REQUIRE(worker.end_ns >= worker.start_ns + worker.execution_ns);

    // Keep the graph work identical; changing the batch cap must not allocate
    // index-sized posting IDs, labels or scores during the eligibility scan.
    request.params_str_ = GraphQueryParams(graph_buckets, 1, 1);
    request.distance_batch_func_ = [](const int64_t*, uint64_t n, float* scores) {
        std::fill_n(scores, n, 1.0F);
    };
    auto measure = [&](uint64_t cap) {
        request.distance_batch_size_ = cap;
        allocator->bytes = 0;
        REQUIRE(index->SearchWithRequest(request).has_value());
        REQUIRE(request.profile_->workers.at(0).distance_candidates == 1);
        REQUIRE(request.profile_->graph_eligible_postings == 1280);
        return allocator->bytes.load();
    };
    const auto small = measure(1);
    const auto large = measure(count);
    REQUIRE(small > 0);
    REQUIRE(large < small + count * sizeof(float));
}

TEST_CASE("IVF global graph scores unique allowed labels before ranked filtering",
          "[ft][ivf][ivf_global_graph]") {
    constexpr int64_t count = 1024;
    auto base = GraphDataset(count);
    auto pool = vsag::Engine::CreateThreadPool(2);
    REQUIRE(pool.has_value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool.value());
    vsag::Engine engine(&resource);
    const bool graph = GENERATE(true, false);
    auto created = engine.CreateIndex("ivf", GraphBuildParams(2, graph));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(base).has_value());
    vsag::SearchRequest request;
    request.query_ = BorrowCustomDistanceQuery(base->GetFloat32Vectors(), graph_dim);
    request.topk_ = 11;
    request.distance_batch_size_ = 7;
    request.enable_attribute_filter_ = true;
    request.enable_filter_ = true;
    auto filter = std::make_shared<OrderedCallbackFilter>();
    request.filter_ = filter;
    request.bucket_ids_.resize(1);
    for (int b = 0; b < graph_buckets; ++b) {
        request.bucket_ids_[0].push_back(b);
    }
    const auto score = [](int64_t label) { return static_cast<float>((label >> 16) % 13); };
    for (int budget : {0, 1, 137, 640, 1024}) {
        for (int parallelism : {1, 8}) {
            CAPTURE(graph, budget, parallelism);
            request.params_str_ = GraphQueryParams(graph_buckets, budget, parallelism);
            const bool empty = budget == 1024 && parallelism == 8;
            request.attribute_filter_str_ =
                empty ? R"(multi_in(group, "none", "|"))" : R"(multi_in(group, "callback", "|"))";
            request.threshold_ = 8.0F;
            std::mutex mutex;
            std::vector<int64_t> scored, checked;
            request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
                if (n == 0 || n > request.distance_batch_size_) {
                    throw std::runtime_error("bad graph batch");
                }
                std::lock_guard<std::mutex> lock(mutex);
                for (uint64_t i = 0; i < n; ++i) {
                    scores[i] = score(ids[i]);
                    scored.push_back(ids[i]);
                }
            };
            filter->callback = [&](int64_t label) {
                std::lock_guard<std::mutex> lock(mutex);
                checked.push_back(label);
                return (label >> 16) % 4 == 0;
            };
            auto result = index->SearchWithRequest(request);
            REQUIRE(result.has_value());
            const bool guided = graph && budget > 0;
            REQUIRE(scored.size() == static_cast<uint64_t>(empty    ? 0
                                                           : guided ? std::min(budget, 640)
                                                                    : 1280));
            REQUIRE(std::all_of(scored.begin(), scored.end(), [](int64_t label) {
                return label >= 0 && label < (count << 16) && (label & 65535) == 0 &&
                       (label >> 16) % 8 < 5;
            }));
            std::sort(scored.begin(), scored.end(), [&](auto a, auto b) {
                return std::make_pair(score(a), a) < std::make_pair(score(b), b);
            });
            scored.erase(std::unique(scored.begin(), scored.end()), scored.end());
            REQUIRE(scored.size() == static_cast<uint64_t>(empty    ? 0
                                                           : guided ? std::min(budget, 640)
                                                                    : 640));
            std::vector<int64_t> expected;
            uint64_t prefix = 0;
            for (auto id : scored) {
                if (score(id) > *request.threshold_ || expected.size() == 11) {
                    break;
                }
                ++prefix;
                if ((id >> 16) % 4 == 0) {
                    expected.push_back(id);
                }
            }
            REQUIRE(checked.size() >= prefix);
            REQUIRE(checked.size() <= prefix + (parallelism - 1));
            std::sort(checked.begin(), checked.end());
            REQUIRE(std::adjacent_find(checked.begin(), checked.end()) == checked.end());
            REQUIRE(std::all_of(checked.begin(), checked.end(), [&](auto id) {
                return score(id) <= *request.threshold_ &&
                       std::find(scored.begin(), scored.end(), id) != scored.end();
            }));
            REQUIRE(result.value()->GetDim() == static_cast<int64_t>(expected.size()));
            std::vector<int64_t> actual;
            for (uint64_t i = 0; i < expected.size(); ++i) {
                actual.push_back(result.value()->GetIds()[i]);
                REQUIRE(result.value()->GetDistances()[i] == score(expected[i]));
                REQUIRE(result.value()->GetDistances()[i] == score(actual.back()));
            }
            std::sort(actual.begin(), actual.end());
            std::sort(expected.begin(), expected.end());
            REQUIRE(actual == expected);
        }
    }
    request.params_str_ = GraphQueryParams(graph_buckets, 137, 8);
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.filter_ = std::make_shared<AllowEveryFourthLabelFilter>();
    std::atomic<int> calls{0};
    request.distance_batch_func_ = [&](const int64_t*, uint64_t n, float* scores) {
        if (calls.fetch_add(1) == 3) {
            throw std::runtime_error("graph callback failed");
        }
        std::fill_n(scores, n, 1.0F);
    };
    REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
    REQUIRE(index->SearchWithRequest(request).has_value());
    if (graph) {
        auto run = [&] {
            auto local = request;
            local.profile_ = std::make_shared<vsag::SearchProfile>();
            auto result = index->SearchWithRequest(local);
            uint64_t scored = 0;
            for (const auto& worker : local.profile_->workers) {
                scored += worker.distance_candidates;
            }
            return result.has_value() && scored == 137;
        };
        auto first = std::async(std::launch::async, run);
        auto second = std::async(std::launch::async, run);
        REQUIRE(first.get());
        REQUIRE(second.get());
        request.params_str_ = GraphQueryParams(graph_buckets, -1, 1);
        REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
        // Exercise single-row batches with a nearly exhaustive budget.
        request.params_str_ = GraphQueryParams(graph_buckets, 639, 1);
        request.distance_batch_size_ = 1;
        calls = 0;
        request.distance_batch_func_ = [&](const int64_t*, uint64_t n, float* scores) {
            calls += n;
            std::fill_n(scores, n, 1.0F);
        };
        REQUIRE(index->SearchWithRequest(request).has_value());
        REQUIRE(calls.load() == 639);
        auto extra = GraphDataset(1);
        const int64_t label = count << 16;
        auto row = vsag::Dataset::Make()
                       ->NumElements(1)
                       ->Dim(graph_dim)
                       ->Float32Vectors(extra->GetFloat32Vectors())
                       ->Ids(&label)
                       ->AttributeSets(extra->GetAttributeSets())
                       ->Owner(false);
        REQUIRE(index->Add(row).has_value());
        calls = 0;
        REQUIRE(index->SearchWithRequest(request).has_value());
        REQUIRE(calls.load() == 1282);
    }
}

// Explicit opt-in: functests '[ivf_graph_bench]'. Fixed data and queries, one shared index;
// training and parallel graph construction can still vary between invocations.
TEST_CASE("IVF global graph synthetic scan comparison", "[.][ivf_graph_bench]") {
    const bool large = std::getenv("VSAG_POC_LARGE") != nullptr;
    const int64_t count = large ? 655360 : 16384;
    const int query_count = large ? 20 : 40;
    const int k = large ? 263 : 30;
    constexpr uint64_t batch = 600;
    constexpr int scan = 19;
    auto base = GraphDataset(count);
    const auto* vectors = base->GetFloat32Vectors();
    auto pool = vsag::Engine::CreateThreadPool(8);
    REQUIRE(pool.has_value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool.value());
    vsag::Engine engine(&resource);
    auto created = engine.CreateIndex("ivf", GraphBuildParams(1));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(base).has_value());
    struct Trial {
        int budget;
        uint64_t scored{0}, batches{0}, post{0};
        uint64_t truth_hits{0}, scan_hits{0};
        double ms{0};
    };
    for (bool weak : {false, true}) {
        std::vector<Trial> trials{{0}, {600}, {1200}, {1800}, {2400}};
        if (large) {
            trials = {{0}, {30000}, {40000}, {50000}, {60000}, {80000}};
        }
        std::mt19937 rng(7335);
        std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
        for (int q = -1; q < query_count; ++q) {
            std::array<float, graph_dim> query{};
            for (auto& x : query) {
                x = uniform(rng);
            }
            auto l2 = [&](int64_t row) {
                float sum = 0;
                for (int64_t j = 0; j < graph_dim; ++j) {
                    const auto delta = vectors[row * graph_dim + j] - query[j];
                    sum += delta * delta;
                }
                return sum;
            };
            // Permute rows to weaken the link between graph geometry and model distance.
            auto score = [&](int64_t row) {
                return weak ? 0.2F * l2(row) + 0.8F * l2((row * 7919 + 17) % count) : l2(row);
            };
            auto passes = [](int64_t id) { return (id >> 16) % 5 == 0; };
            std::vector<std::pair<float, int64_t>> truth;
            for (int64_t row = 0; row < count; ++row) {
                if (row % 8 < 5 && passes(row << 16)) {
                    truth.emplace_back(score(row), row << 16);
                }
            }
            std::partial_sort(truth.begin(), truth.begin() + k, truth.end());
            std::set<int64_t> gold;
            for (int i = 0; i < k; ++i) {
                gold.insert(truth[i].second);
            }
            std::vector<std::set<int64_t>> outputs(trials.size());
            for (uint64_t step = 0; step < trials.size(); ++step) {
                const auto t = (step + q + 1) % trials.size();
                auto& trial = trials[t];
                CAPTURE(weak, q, trial.budget);
                vsag::SearchRequest request;
                request.query_ = BorrowCustomDistanceQuery(query.data(), graph_dim);
                request.topk_ = k;
                request.params_str_ = GraphQueryParams(scan, trial.budget, 8);
                request.distance_batch_size_ = batch;
                request.enable_attribute_filter_ = true;
                request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
                request.enable_filter_ = true;
                auto filter = std::make_shared<OrderedCallbackFilter>();
                request.filter_ = filter;
                std::atomic<uint64_t> post{0}, calls{0}, scored{0};
                filter->callback = [&](int64_t id) {
                    post.fetch_add(1, std::memory_order_relaxed);
                    return passes(id);
                };
                request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
                    // All medoids fit in the first synchronous callback, before candidate scoring.
                    const bool routing = calls.fetch_add(1, std::memory_order_relaxed) == 0;
                    if (n == 0 || n > batch || (routing && n != graph_buckets)) {
                        throw std::runtime_error("unexpected medoid/candidate batch");
                    }
                    if (!routing) {
                        scored.fetch_add(n, std::memory_order_relaxed);
                    }
                    for (uint64_t i = 0; i < n; ++i) {
                        const auto row = ids[i] >> 16;
                        if (row < 0 || row >= count || (!routing && row % 8 >= 5)) {
                            throw std::runtime_error("bad graph candidate");
                        }
                        scores[i] = score(row);
                    }
                };
                auto start = std::chrono::steady_clock::now();
                auto result = index->SearchWithRequest(request);
                const auto ms = std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - start)
                                    .count();
                REQUIRE(result.has_value());
                REQUIRE(result.value()->GetDim() == k);
                REQUIRE(calls.load() > 1);
                if (trial.budget > 0) {
                    REQUIRE(scored.load() <= static_cast<uint64_t>(trial.budget));
                }
                for (int i = 0; i < k; ++i) {
                    outputs[t].insert(result.value()->GetIds()[i]);
                }
                REQUIRE(outputs[t].size() == k);
                if (q >= 0) {
                    trial.scored += scored.load();
                    trial.batches += calls.load() - 1;
                    trial.post += post.load();
                    trial.ms += ms;
                }
            }
            if (q >= 0) {
                for (uint64_t t = 0; t < trials.size(); ++t) {
                    for (auto id : outputs[t]) {
                        trials[t].truth_hits += gold.count(id);
                        trials[t].scan_hits += outputs.front().count(id);
                    }
                }
            }
        }
        for (const auto& t : trials) {
            std::cout << fmt::format(
                "IVF_GRAPH model={} q={} k={} scan={}/{} budget={} recall={:.4f} "
                "overlap_scan={:.4f} routing={} scored={:.2f} batches={:.2f} fill={:.4f} "
                "post={:.2f} mean_ms={:.4f}\n",
                weak ? "weak" : "l2",
                query_count,
                k,
                scan,
                graph_buckets,
                t.budget,
                double(t.truth_hits) / (k * query_count),
                double(t.scan_hits) / (k * query_count),
                graph_buckets,
                double(t.scored) / query_count,
                double(t.batches) / query_count,
                double(t.scored) / (batch * t.batches),
                double(t.post) / query_count,
                t.ms / query_count);
        }
    }
}
