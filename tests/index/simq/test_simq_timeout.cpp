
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

#include <fmt/format.h>

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>

#include "simq_test_fixture.h"
#include "vsag/vsag.h"

using namespace vsag;
using namespace fixtures::simq;

TEST_CASE("SIMQ timeout search", "[simq][timeout]") {
    TempFile tf;
    auto build_param = make_build_param(tf.path);
    constexpr int64_t coarse_k = 10;
    constexpr int64_t rerank_k = 1000;
    constexpr float radius = 100.0F;
    const auto search_param = make_search_param(coarse_k, rerank_k);
    const auto deadline_params = [&](int64_t candidates, std::chrono::milliseconds timeout) {
        return fmt::format(R"({{"simq":{{"coarse_k":{},"rerank_k":{},"timeout_ms":{}}}}})",
                           coarse_k,
                           candidates,
                           timeout.count());
    };
    const auto timeout_param = deadline_params(rerank_k, std::chrono::milliseconds(0));
    const auto generous_param = deadline_params(rerank_k, std::chrono::milliseconds(60000));
    const auto require_timeout_stat =
        [](const DatasetPtr& result, bool timed_out, const char* stage) {
            CAPTURE(stage);
            const auto stats = result->GetStatistics({"is_timeout"});
            REQUIRE(stats.size() == 1);
            REQUIRE(stats[0] == (timed_out ? "true" : "false"));
        };
    auto ds = generate_dataset();
    auto r = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r.has_value());
    auto index = r.value();

    REQUIRE(index->Build(ds.base_dataset).has_value());
    const auto query_ds = ds.QueryRows(0);

    // Test with a very short timeout — should trigger timeout
    auto sr = index->KnnSearch(query_ds, TOP_K, timeout_param, vsag::FilterPtr(nullptr));
    REQUIRE(sr.has_value());
    require_timeout_stat(sr.value(), true, "KNN zero deadline");

    // Test without timeout — should complete normally
    auto normal = index->KnnSearch(query_ds, TOP_K, search_param, FilterPtr{});
    REQUIRE(normal.has_value());
    const auto normal_result = normal.value();
    require_timeout_stat(normal_result, false, "KNN no deadline");

    auto complete = index->KnnSearch(query_ds, TOP_K, generous_param);
    REQUIRE(complete.has_value());
    REQUIRE(complete.value()->GetDim() == normal_result->GetDim());
    require_timeout_stat(complete.value(), false, "KNN generous deadline");
    for (int64_t i = 0; i < normal_result->GetDim(); ++i) {
        REQUIRE(complete.value()->GetIds()[i] == normal_result->GetIds()[i]);
        REQUIRE(complete.value()->GetDistances()[i] == normal_result->GetDistances()[i]);
    }

    auto range =
        index->RangeSearch(query_ds, radius, timeout_param, vsag::FilterPtr(nullptr), TOP_K);
    REQUIRE(range.has_value());
    require_timeout_stat(range.value(), true, "Range zero deadline");
    REQUIRE(range.value()->GetDim() == 0);
    range = index->RangeSearch(query_ds, radius, generous_param, vsag::FilterPtr(nullptr), TOP_K);
    REQUIRE(range.has_value());
    require_timeout_stat(range.value(), false, "Range generous deadline");
    auto normal_range =
        index->RangeSearch(query_ds, radius, search_param, vsag::FilterPtr(nullptr), TOP_K);
    REQUIRE(normal_range.has_value());
    REQUIRE(normal_range.value()->GetDim() <= TOP_K);
    REQUIRE(normal_range.value()->GetDim() > 0);
    REQUIRE(range.value()->GetDim() == normal_range.value()->GetDim());
    for (int64_t i = 0; i < normal_range.value()->GetDim(); ++i) {
        REQUIRE(range.value()->GetIds()[i] == normal_range.value()->GetIds()[i]);
        REQUIRE(range.value()->GetDistances()[i] == normal_range.value()->GetDistances()[i]);
    }

    // Deadlines are cooperative: even a callback on the final candidate must
    // be reflected in the returned statistics. Rejecting it avoids rerank work.
    class SlowRejectFilter : public vsag::Filter {
    public:
        explicit SlowRejectFilter(std::chrono::milliseconds delay) : delay_(delay) {
        }

        bool
        CheckValid(int64_t) const override {
            std::this_thread::sleep_for(delay_);
            return false;
        }

    private:
        std::chrono::milliseconds delay_;
    };
    constexpr auto timeout = std::chrono::milliseconds(1);
    const auto short_param = deadline_params(1, timeout);
    // Exercise the real clock with a delay well beyond the budget. Scheduling
    // delays may lengthen the sleep; this test asserts no wall-clock upper bound.
    auto filter = std::make_shared<SlowRejectFilter>(10 * timeout);
    auto filtered = index->KnnSearch(query_ds, 1, short_param, filter);
    REQUIRE(filtered.has_value());
    REQUIRE(filtered.value()->GetDim() == 0);
    require_timeout_stat(filtered.value(), true, "KNN slow filter");
    range = index->RangeSearch(query_ds, radius, short_param, filter, 1);
    REQUIRE(range.has_value());
    REQUIRE(range.value()->GetDim() == 0);
    require_timeout_stat(range.value(), true, "Range slow filter");
}
