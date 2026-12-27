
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

#include "index/ivf/ivf_test_fixture.h"

using fixtures::IVFTestIndex;
using fixtures::TestIndex;

namespace {
// RejectAllFilter for testing empty results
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

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF request filter flag contract",
                             "[ft][ivf][reasoning][filter_contract][pr]") {
    auto param = GenerateIVFBuildParametersString("l2", 1, "fp32", 1, "random");
    auto index = TestFactory(IVFTestIndex::name, param, true);
    std::vector<float> vectors = {0.0F, 1.0F};
    std::vector<int64_t> labels = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(labels.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);

    const auto mode = GENERATE(vsag::SearchMode::KNN_SEARCH, vsag::SearchMode::RANGE_SEARCH);
    const bool has_filter = GENERATE(false, true);
    const bool enable_filter = GENERATE(false, true);
    CAPTURE(mode, has_filter, enable_filter);
    vsag::FilterPtr filter = has_filter ? std::make_shared<RejectAllFilter>() : nullptr;
    vsag::SearchRequest request;
    request.query_ = query;
    request.mode_ = mode;
    request.topk_ = 2;
    request.radius_ = 2.0F;
    request.limited_size_ = 2;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";
    request.filter_ = filter;
    request.enable_filter_ = enable_filter;
    request.expected_labels_ = labels;
    const bool filter_active = has_filter && enable_filter;
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    const auto report = vsag::JsonType::Parse(result.value()->GetReasoning());
    CHECK(report["meta"]["filter_active"].GetBool() == filter_active);
    CHECK(report["meta"]["search_mode"].GetString() ==
          (mode == vsag::SearchMode::KNN_SEARCH ? "knn" : "range"));
    CHECK(report["expected_analysis"]["summary"].GetString() ==
          (filter_active ? "0/2 expected labels found, 2 missed"
                         : "2/2 expected labels found, 0 missed"));
    REQUIRE(result.value()->GetDim() == (filter_active ? 0 : 2));
    if (not filter_active) {
        REQUIRE(result.value()->GetIds()[0] == labels[0]);
        REQUIRE(result.value()->GetIds()[1] == labels[1]);
    }

    // Legacy APIs accept a filter without a separate enable flag.
    auto legacy = mode == vsag::SearchMode::KNN_SEARCH
                      ? index->KnnSearch(query, 2, request.params_str_, filter)
                      : index->RangeSearch(query, 2.0F, request.params_str_, filter, 2);
    REQUIRE(legacy.has_value());
    REQUIRE(legacy.value()->GetDim() == (has_filter ? 0 : 2));
    if (not has_filter) {
        REQUIRE(legacy.value()->GetIds()[0] == labels[0]);
        REQUIRE(legacy.value()->GetIds()[1] == labels[1]);
    }
}

namespace {
struct IVFReasoningInput {
    static constexpr int64_t dim = 32;
    static constexpr uint64_t base_count = 200;
    static constexpr int bucket_count = 10;
    static constexpr int64_t topk = 5;
    static constexpr auto metric = "l2";

    std::string
    BuildParameters(const std::string& quantizer = "fp32") const {
        return fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
            metric, dim, quantizer, bucket_count);
    }

    vsag::SearchRequest
    Request() const {
        vsag::SearchRequest request;
        request.topk_ = topk;
        request.params_str_ = fmt::format(fixtures::ivf_search_param_tmp, bucket_count);
        request.query_ = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(dim)
                             ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                             ->Owner(false);
        return request;
    }

    const fixtures::TestDatasetPtr dataset =
        fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
};
}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Basic",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    auto req = input.Request();
    req.expected_labels_ = {input.dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(result.value()->GetReasoning().find("bucket_selection") != std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Found Target",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    // First search to find a result.
    auto req_no_reasoning = input.Request();

    auto result_no_reasoning = index->SearchWithRequest(req_no_reasoning);
    REQUIRE(result_no_reasoning.has_value());
    REQUIRE(result_no_reasoning.value()->GetDim() > 0);

    auto found_label = result_no_reasoning.value()->GetIds()[0];

    // Now search with reasoning for that label
    auto req = req_no_reasoning;
    req.expected_labels_ = {found_label};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") != std::string::npos);
    SECTION("Range reasoning metadata matches request") {
        auto range_request = req;
        range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
        range_request.radius_ = 100.0F;
        range_request.limited_size_ = 10;
        auto range_result = index->SearchWithRequest(range_request);
        REQUIRE(range_result.has_value());
        REQUIRE(range_result.value()->GetDim() > 0);
        auto report = vsag::JsonType::Parse(range_result.value()->GetReasoning());
        REQUIRE(report["meta"]["search_mode"].GetString() == "range");
        REQUIRE(report["meta"]["topk"].GetInt() == -1);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Request Allocator",
                             "[ft][ivf][reasoning][allocator][pr]") {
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

    const auto quantization = GENERATE("fp32", "sq8,fp32");
    const IVFReasoningInput input;
    constexpr auto count = IVFReasoningInput::base_count;
    auto param = input.BuildParameters(quantization);
    auto created = vsag::Factory::CreateIndex("ivf", param, &index_allocator);
    REQUIRE(created.has_value());
    auto index = created.value();
    TestBuildIndex(index, input.dataset, true);

    auto request = input.Request();
    request.mode_ = GENERATE(vsag::SearchMode::KNN_SEARCH, vsag::SearchMode::RANGE_SEARCH);
    request.radius_ = 100.0F;
    request.limited_size_ = 5;
    auto baseline = index->SearchWithRequest(request);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() == 5);

    uint64_t single_label_index_calls = 0;
    uint64_t single_label_request_peak = 0;
    for (bool all_labels : {false, true}) {
        CAPTURE(all_labels, quantization, request.mode_);
        request.expected_labels_ = {baseline.value()->GetIds()[0]};
        if (all_labels) {
            request.expected_labels_.assign(input.dataset->base_->GetIds(),
                                            input.dataset->base_->GetIds() + count);
        }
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
            const auto found = all_labels ? 5 : 1;
            const auto expected = all_labels ? count : 1;
            REQUIRE(
                report["expected_analysis"]["summary"].GetString() ==
                fmt::format(
                    "{}/{} expected labels found, {} missed", found, expected, expected - found));
            // Dataset destruction, not manual buffer frees, must return request memory.
            REQUIRE(request_allocator.GetCurrentMemory() >=
                    result.value()->GetDim() * (sizeof(int64_t) + sizeof(float)));
        }
        REQUIRE(request_allocator.GetCurrentMemory() == 0);
        REQUIRE(index_allocator.GetCurrentMemory() == index_memory_before);
        const auto index_calls = index_allocator.allocation_calls - index_calls_before;
        if (all_labels) {
            REQUIRE(request_allocator.GetMemoryPeak() > single_label_request_peak);
            // IVF still uses index-allocated search/computer scratch. Its allocation count
            // must not grow with expected labels on an otherwise identical search path.
            REQUIRE(index_calls == single_label_index_calls);
        } else {
            single_label_index_calls = index_calls;
            single_label_request_peak = request_allocator.GetMemoryPeak();
        }
        request.search_allocator_ = nullptr;
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Empty Labels No Overhead",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    auto req = input.Request();
    req.expected_labels_ = {};  // empty

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    // Empty expected_labels means no reasoning report
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning With Filter All",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    auto req = input.Request();
    req.expected_labels_ = {input.dataset->base_->GetIds()[0]};
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<RejectAllFilter>();

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
}
