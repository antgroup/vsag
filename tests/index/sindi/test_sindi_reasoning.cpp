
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

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <limits>
#include <nlohmann/json.hpp>

#include "allocator/memory_record_allocator.h"
#include "framework/daily_test_plan.h"
#include "sindi_test_fixture.h"

namespace {

using fixtures::BorrowFirstSparseQuery;

constexpr int64_t reasoning_topk = 5;
constexpr int64_t unknown_label = 99999999;
constexpr int64_t sindi_v2_window_size = 10000;
constexpr int64_t sindi_v2_base_count = sindi_v2_window_size + 1;

std::string
SindiV2ReasoningBuildParams() {
    return fmt::format(R"({{
        "dim": 16, "dtype": "sparse", "metric_type": "ip",
        "index_param": {{
            "use_reorder": true, "doc_prune_ratio": 0.0, "window_size": {},
            "term_id_limit": 2000, "use_quantization": false, "remap_term_ids": false
        }}
    }})",
                       sindi_v2_window_size);
}

constexpr auto sindi_v2_search_params = R"({"sindi_v2":{
    "n_candidate": 20, "query_prune_ratio": 0.0, "term_prune_ratio": 0.0
}})";

// RejectAllFilter for testing
class RejectAllFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t) const override {
        return false;
    }
    bool
    CheckValid(const char*) const override {
        return false;
    }
};

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Reasoning Missed Target",
                             "[ft][sindi][reasoning][pr]") {
    fixtures::SINDIParam param;
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    vsag::SearchRequest req;
    req.topk_ = reasoning_topk;
    req.params_str_ = fixtures::SINDITestIndex::search_param;
    req.query_ = query;
    req.expected_labels_.assign(1, unknown_label);

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(result.value()->GetReasoning().find("bucket_selection") != std::string::npos);
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Reasoning Found Target",
                             "[ft][sindi][reasoning][pr]") {
    fixtures::SINDIParam param;
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    vsag::SearchRequest req_no_reasoning;
    req_no_reasoning.topk_ = reasoning_topk;
    req_no_reasoning.params_str_ = fixtures::SINDITestIndex::search_param;
    req_no_reasoning.query_ = query;

    auto result_no_reasoning = index->SearchWithRequest(req_no_reasoning);
    REQUIRE(result_no_reasoning.has_value());
    REQUIRE(result_no_reasoning.value()->GetNumElements() > 0);
    REQUIRE(result_no_reasoning.value()->GetIds() != nullptr);

    REQUIRE(result_no_reasoning.value()->GetDim() == reasoning_topk);

    auto req = req_no_reasoning;
    req.expected_labels_.assign(result_no_reasoning.value()->GetIds(),
                                result_no_reasoning.value()->GetIds() + reasoning_topk);

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetDim() == reasoning_topk);
    for (int64_t i = 0; i < reasoning_topk; ++i) {
        REQUIRE(result.value()->GetIds()[i] == result_no_reasoning.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] ==
                result_no_reasoning.value()->GetDistances()[i]);
    }
    auto report = vsag::JsonType::Parse(result.value()->GetReasoning());
    REQUIRE(report["expected_analysis"]["summary"].GetString() ==
            "5/5 expected labels found, 0 missed");
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() == 0);
    REQUIRE(statistics["distance_evaluations"].GetUint64() ==
            statistics["distance_evaluations_by_phase"]["rerank"].GetUint64());
    REQUIRE_FALSE(statistics["complete"].GetBool());
    SECTION("Range reasoning metadata matches request") {
        req.mode_ = vsag::SearchMode::RANGE_SEARCH;
        req.radius_ = 100.0F;
        req.limited_size_ = 10;
        auto range_result = index->SearchWithRequest(req);
        REQUIRE(range_result.has_value());
        REQUIRE(range_result.value()->GetDim() > 0);
        auto report = vsag::JsonType::Parse(range_result.value()->GetReasoning());
        REQUIRE(report["meta"]["search_mode"].GetString() == "range");
        REQUIRE(report["meta"]["topk"].GetInt() == -1);
    }
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Reasoning Request Allocator",
                             "[ft][sindi][reasoning][allocator][pr]") {
    class CountingAllocator : public fixtures::MemoryRecordAllocator {
    public:
        void*
        Allocate(uint64_t size) override {
            ++allocation_calls;
            return MemoryRecordAllocator::Allocate(size);
        }
        void*
        Reallocate(void* ptr, uint64_t size) override {
            ++allocation_calls;
            return MemoryRecordAllocator::Reallocate(ptr, size);
        }
        std::atomic<uint64_t> allocation_calls{0};
    } index_allocator;

    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(false, true);
    auto created =
        vsag::Factory::CreateIndex("sindi", GenerateBuildParameter(param), &index_allocator);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);
    auto query = BorrowFirstSparseQuery(dataset->base_);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = reasoning_topk;
    request.params_str_ = search_param;
    request.mode_ = DAILY_GENERATE(vsag::SearchMode::KNN_SEARCH, vsag::SearchMode::RANGE_SEARCH);
    request.radius_ = 100.0F;
    request.limited_size_ = reasoning_topk;
    auto baseline = index->SearchWithRequest(request);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() == reasoning_topk);

    uint64_t single_label_index_calls = 0;
    uint64_t single_label_request_peak = 0;
    for (bool all_labels : {false, true}) {
        CAPTURE(all_labels, param.use_reorder, request.mode_);
        request.expected_labels_ = {baseline.value()->GetIds()[0]};
        if (all_labels) {
            request.expected_labels_.assign(dataset->base_->GetIds(),
                                            dataset->base_->GetIds() + base_count);
        }
        // A fresh allocator per search makes peak comparisons independent of prior requests.
        fixtures::MemoryRecordAllocator request_allocator;
        request.search_allocator_ = &request_allocator;
        const auto index_calls_before = index_allocator.allocation_calls.load();
        const auto index_memory_before = index_allocator.GetCurrentMemory();
        {
            auto result = index->SearchWithRequest(request);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == baseline.value()->GetDim());
            REQUIRE(result.value()->GetNumElements() == baseline.value()->GetNumElements());
            for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
                REQUIRE(result.value()->GetIds()[i] == baseline.value()->GetIds()[i]);
                REQUIRE(result.value()->GetDistances()[i] == baseline.value()->GetDistances()[i]);
            }
            auto report = vsag::JsonType::Parse(result.value()->GetReasoning());
            const auto found = all_labels ? reasoning_topk : 1;
            const auto expected = all_labels ? base_count : 1;
            REQUIRE(
                report["expected_analysis"]["summary"].GetString() ==
                fmt::format(
                    "{}/{} expected labels found, {} missed", found, expected, expected - found));
            // The returned Dataset owns request-allocated buffers after search scratch is gone.
            REQUIRE(request_allocator.GetCurrentMemory() >=
                    result.value()->GetDim() * (sizeof(int64_t) + sizeof(float)));
        }
        REQUIRE(request_allocator.GetCurrentMemory() == 0);
        REQUIRE(index_allocator.GetCurrentMemory() == index_memory_before);
        const auto index_calls = index_allocator.allocation_calls - index_calls_before;
        if (all_labels) {
            // More targets must grow request scratch, not index-allocated reasoning containers.
            REQUIRE(request_allocator.GetMemoryPeak() > single_label_request_peak);
            REQUIRE(index_calls == single_label_index_calls);
        } else {
            single_label_index_calls = index_calls;
            single_label_request_peak = request_allocator.GetMemoryPeak();
        }
        request.search_allocator_ = nullptr;
    }
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Reasoning Empty Labels No Overhead",
                             "[ft][sindi][reasoning][pr]") {
    fixtures::SINDIParam param;
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    vsag::SearchRequest req;
    req.topk_ = reasoning_topk;
    req.params_str_ = fixtures::SINDITestIndex::search_param;
    req.query_ = query;
    req.expected_labels_ = {};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Reasoning With Filter",
                             "[ft][sindi][reasoning][pr]") {
    fixtures::SINDIParam param;
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    vsag::SearchRequest req;
    req.topk_ = reasoning_topk;
    req.params_str_ = fixtures::SINDITestIndex::search_param;
    req.query_ = query;
    req.expected_labels_ = {dataset->base_->GetIds()[0]};
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<RejectAllFilter>();

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI_V2 Reasoning Basic",
                             "[ft][sindi_v2][reasoning][pr]") {
    const auto build_param = SindiV2ReasoningBuildParams();
    auto index = TestFactory("sindi_v2", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(sindi_v2_base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    vsag::SearchRequest req;
    req.topk_ = reasoning_topk;
    req.params_str_ = sindi_v2_search_params;
    req.query_ = query;
    req.expected_labels_.assign(1, unknown_label);

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("SINDI_V2") != std::string::npos);
}
TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI_V2 Reasoning Parity",
                             "[ft][sindi_v2][reasoning][pr]") {
    const auto build_param = SindiV2ReasoningBuildParams();
    auto index = TestFactory("sindi_v2", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(sindi_v2_base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    vsag::SearchRequest req_no_reasoning;
    req_no_reasoning.topk_ = reasoning_topk;
    req_no_reasoning.params_str_ = sindi_v2_search_params;
    req_no_reasoning.query_ = query;

    auto result_no_reasoning = index->SearchWithRequest(req_no_reasoning);
    REQUIRE(result_no_reasoning.has_value());

    auto req = req_no_reasoning;
    REQUIRE(result_no_reasoning.value()->GetDim() == reasoning_topk);
    req.expected_labels_.assign(result_no_reasoning.value()->GetIds(),
                                result_no_reasoning.value()->GetIds() + reasoning_topk);

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == result_no_reasoning.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == result_no_reasoning.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] ==
                result_no_reasoning.value()->GetDistances()[i]);
    }
    auto report = vsag::JsonType::Parse(result.value()->GetReasoning());
    REQUIRE(report["expected_analysis"]["summary"].GetString() ==
            "5/5 expected labels found, 0 missed");
    REQUIRE(report["meta"]["supports_range"].GetBool());
    REQUIRE(report["bucket_selection"]["selected_bucket_count"].GetInt() > 1);
    REQUIRE(report["meta"]["total_distance_computations"].GetInt() > 0);

    SECTION("Unknown remapped terms record zero-IP heap evictions") {
        auto remap_param = nlohmann::json::parse(build_param);
        remap_param["index_param"]["remap_term_ids"] = true;
        remap_param["index_param"]["use_reorder"] = false;
        auto remapped_index = TestFactory("sindi_v2", remap_param.dump(), true);
        TestBuildIndex(remapped_index, dataset, true);
        uint32_t term = 1000000;
        float value = 1.0F;
        vsag::SparseVector unknown;
        unknown.len_ = 1;
        unknown.ids_ = &term;
        unknown.vals_ = &value;
        auto unknown_query = vsag::Dataset::Make();
        unknown_query->NumElements(1)->SparseVectors(&unknown)->Owner(false);
        req.query_ = unknown_query;
        req.topk_ = 1;
        req.expected_labels_.assign(dataset->base_->GetIds(),
                                    dataset->base_->GetIds() + sindi_v2_base_count);
        auto result = remapped_index->SearchWithRequest(req);
        REQUIRE(result.has_value());
        auto report = nlohmann::json::parse(result.value()->GetReasoning());
        const auto& missed = report.at("expected_analysis").at("missed_targets");
        REQUIRE(missed.size() == sindi_v2_base_count - 1);
        uint64_t evicted_count = 0;
        for (const auto& target : missed) {
            REQUIRE(target.at("was_visited").get<bool>());
            REQUIRE(target.at("quantized_distance").get<float>() == 1.0F);
            evicted_count += target.at("was_evicted").get<bool>() ? 1 : 0;
        }
        REQUIRE(evicted_count > 0);
    }
    SECTION("Rerank truncation records actual visited candidates") {
        req.topk_ = 1;
        auto truncated = index->SearchWithRequest(req);
        REQUIRE(truncated.has_value());
        REQUIRE(truncated.value()->GetDim() == 1);
        auto truncated_report = nlohmann::json::parse(truncated.value()->GetReasoning());
        const auto& missed = truncated_report.at("expected_analysis").at("missed_targets");
        REQUIRE(missed.size() == reasoning_topk - 1);
        for (const auto& target : missed) {
            REQUIRE(target.at("was_visited").get<bool>());
            REQUIRE(target.at("reorder_evicted").get<bool>());
        }
    }
    SECTION("Empty public index returns status report") {
        auto empty_index = TestFactory("sindi_v2", build_param, true);
        auto empty_result = empty_index->SearchWithRequest(req);
        REQUIRE(empty_result.has_value());
        REQUIRE(empty_result.value()->GetDim() == 0);
        auto empty_report = vsag::JsonType::Parse(empty_result.value()->GetReasoning());
        REQUIRE(empty_report["meta"]["status"].GetString() == "empty_index");
        req.expected_labels_.clear();
        auto disabled = empty_index->SearchWithRequest(req);
        REQUIRE(disabled.has_value());
        REQUIRE(disabled.value()->GetReasoning() == "{}");
    }
    SECTION("Null filter is disabled safely") {
        req.enable_filter_ = true;
        req.filter_ = nullptr;
        auto without_filter = index->SearchWithRequest(req);
        REQUIRE(without_filter.has_value());
        REQUIRE(without_filter.value()->GetDim() == reasoning_topk);
    }
    SECTION("External label filters match KnnSearch") {
        class AllowLabel final : public vsag::Filter {
        public:
            explicit AllowLabel(int64_t label) : label_(label) {
            }
            bool
            CheckValid(int64_t id) const override {
                ++calls_;
                return id == label_;
            }

            mutable uint64_t calls_{0};

        private:
            int64_t label_;
        };
        auto filter = std::make_shared<AllowLabel>(result_no_reasoning.value()->GetIds()[0]);
        auto baseline = index->KnnSearch(query, req.topk_, req.params_str_, filter);
        REQUIRE(baseline.has_value());
        REQUIRE(baseline.value()->GetDim() == 1);
        const auto baseline_calls = filter->calls_;
        filter->calls_ = 0;
        req.enable_filter_ = true;
        req.filter_ = filter;
        auto filtered = index->SearchWithRequest(req);
        REQUIRE(filtered.has_value());
        REQUIRE(filtered.value()->GetDim() == baseline.value()->GetDim());
        REQUIRE(filtered.value()->GetIds()[0] == baseline.value()->GetIds()[0]);
        REQUIRE(filter->calls_ == baseline_calls);
        auto filtered_report = nlohmann::json::parse(filtered.value()->GetReasoning());
        const auto& missed = filtered_report.at("expected_analysis").at("missed_targets");
        REQUIRE(missed.size() == reasoning_topk - 1);
        for (const auto& target : missed) {
            REQUIRE(target.at("was_visited").get<bool>());
            REQUIRE(target.at("filter_rejected").get<bool>());
            REQUIRE(target.at("diagnosis").get<std::string>() == "filter_rejected");
        }
    }
    SECTION("Invalid requests return errors") {
        auto invalid = req;
        invalid.query_ = nullptr;
        REQUIRE_FALSE(index->SearchWithRequest(invalid).has_value());
        invalid = req;
        invalid.topk_ = 0;
        REQUIRE_FALSE(index->SearchWithRequest(invalid).has_value());
        invalid.topk_ = std::numeric_limits<int64_t>::max();
        REQUIRE_FALSE(index->SearchWithRequest(invalid).has_value());
        invalid = req;
        invalid.mode_ = vsag::SearchMode::RANGE_SEARCH;
        invalid.limited_size_ = std::numeric_limits<int64_t>::max();
        REQUIRE_FALSE(index->SearchWithRequest(invalid).has_value());
    }
}
