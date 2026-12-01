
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
#include <catch2/generators/catch_generators.hpp>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <unordered_set>

#include "allocator/memory_record_allocator.h"
#include "framework/daily_test_plan.h"
#include "functest.h"
#include "test_index.h"
#include "vsag/engine.h"
#include "vsag/search_resource.h"

namespace fixtures {

struct SINDIParam {
    bool use_reorder = true;
    float doc_prune_ratio = 0.0;
    int window_size = 10000;
    bool deserialize_without_footer = false;
    bool deserialize_without_buffer = false;
    int term_id_limit = 2000;
    std::string sparse_value_quant_type = "fp32";
    bool remap_term_ids = false;
};

class SINDITestIndex : public fixtures::TestIndex {
public:
    static TestDatasetPool pool;
    constexpr static uint64_t base_count = 1000;
    constexpr static const char* search_param = R"(
        {
            "sindi":
            {
                "n_candidate": 20,
                "query_prune_ratio": 0.0,
                "term_prune_ratio": 0.0
            }
        })";

    static std::string
    GenerateBuildParameter(const SINDIParam& param) {
        constexpr static const char* build_param_template = R"(
        {{
            "dim": 16,
            "dtype": "sparse",
            "metric_type": "ip",
            "index_param": {{
                "use_reorder": {},
                "doc_prune_ratio": {},
                "window_size": {},
                "term_id_limit": {},
                "deserialize_without_footer": {},
                "deserialize_without_buffer": {},
                "use_quantization": {},
                "remap_term_ids": {}
            }}
        }})";
        return fmt::format(build_param_template,
                           param.use_reorder,
                           param.doc_prune_ratio,
                           param.window_size,
                           param.term_id_limit,
                           param.deserialize_without_footer,
                           param.deserialize_without_buffer,
                           param.sparse_value_quant_type == "fp16"
                               ? R"("fp16")"
                               : (param.sparse_value_quant_type == "sq8" ? "true" : "false"),
                           param.remap_term_ids);
    }

    static std::string
    GenerateSearchParameter(float query_prune_ratio) {
        constexpr static const char* search_param_template = R"(
        {{
            "sindi":
            {{
                "n_candidate": 20,
                "query_prune_ratio": {},
                "term_prune_ratio": 0.0
            }}
        }})";
        return fmt::format(search_param_template, query_prune_ratio);
    }
};
TestDatasetPool SINDITestIndex::pool{};

}  // namespace fixtures

namespace {

class ScopedBlockSizeLimit {
public:
    explicit ScopedBlockSizeLimit(uint64_t limit)
        : original_(vsag::Options::Instance().block_size_limit()) {
        vsag::Options::Instance().set_block_size_limit(limit);
    }
    ScopedBlockSizeLimit(const ScopedBlockSizeLimit&) = delete;
    ScopedBlockSizeLimit&
    operator=(const ScopedBlockSizeLimit&) = delete;
    ~ScopedBlockSizeLimit() {
        vsag::Options::Instance().set_block_size_limit(original_);
    }

private:
    uint64_t original_;
};

vsag::DatasetPtr
BorrowFirstSparseQuery(const vsag::DatasetPtr& base) {
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(base->GetSparseVectors())->Owner(false);
    return query;
}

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

}  // namespace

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

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "Invalid Build and Search Parameter",
                             "[ft][build][search][sindi]") {
    const fixtures::SINDIParam baseline;
    const auto require_invalid_build = [](const fixtures::SINDIParam& params) {
        const auto result = vsag::Factory::CreateIndex("sindi", GenerateBuildParameter(params));
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    };

    SECTION("invalid doc_prune_ratio") {
        auto params = baseline;
        params.doc_prune_ratio = 0.99;
        REQUIRE_NOTHROW(TestFactory("sindi", GenerateBuildParameter(params), true));
        for (const float ratio : {1.0F, -0.1F}) {
            CAPTURE(ratio);
            params.doc_prune_ratio = ratio;
            require_invalid_build(params);
        }
    }

    SECTION("invalid window_size") {
        for (const int window_size : {5000, 1100000}) {
            CAPTURE(window_size);
            auto params = baseline;
            params.window_size = window_size;
            require_invalid_build(params);
        }
    }

    auto index = TestFactory("sindi", GenerateBuildParameter(baseline), true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == vsag::IndexType::SINDI);
    TestBuildIndex(index, dataset, true);

    for (const auto* invalid_search :
         {R"({"sindi":{"n_candidate":-1,"query_prune_ratio":0.0,"term_prune_ratio":0.0}})",
          R"({"sindi":{"n_candidate":10,"query_prune_ratio":1.0,"term_prune_ratio":0.0}})",
          R"({"sindi":{"n_candidate":10,"query_prune_ratio":0.0,"term_prune_ratio":-0.1}})"}) {
        CAPTURE(invalid_search);
        TestKnnSearch(index, dataset, invalid_search, 0.99, false);
    }

    // invalid multi data
    constexpr int64_t good_id = 114;
    constexpr int64_t bad_id = 514;
    int64_t ids[2] = {good_id, bad_id};
    vsag::SparseVector invalid_sv_array[2];
    std::vector<uint32_t> sv_ids = {100};
    std::vector<float> sv_vals = {0.5};
    invalid_sv_array[0].len_ = 1;
    invalid_sv_array[0].ids_ = sv_ids.data();
    invalid_sv_array[0].vals_ = sv_vals.data();
    invalid_sv_array[1].len_ = 0;

    auto invalid_data = vsag::Dataset::Make();
    invalid_data->NumElements(2)->SparseVectors(invalid_sv_array)->Ids(ids)->Owner(false);
    auto insert_result = index->Add(invalid_data);
    REQUIRE(insert_result.has_value());
    auto failed_ids = insert_result.value();
    REQUIRE(failed_ids.size() == 1);
    REQUIRE(failed_ids[0] == bad_id);

    // invalid single data
    constexpr int64_t invalid_id = 7777;
    vsag::SparseVector sparse_vector;
    sparse_vector.len_ = 0;
    auto data = vsag::Dataset::Make();
    data->NumElements(1)->Owner(false)->SparseVectors(&sparse_vector)->Ids(&invalid_id);
    insert_result = index->Add(data);
    REQUIRE(insert_result.has_value());
    failed_ids = insert_result.value();
    REQUIRE(failed_ids.size() == 1);
    REQUIRE(failed_ids[0] == invalid_id);
    auto search_result = index->KnnSearch(data, 1, search_param);
    REQUIRE_FALSE(search_result.has_value());
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Build and Search",
                             "[ft][build][search][sindi]") {
    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == vsag::IndexType::SINDI);
    TestContinueAdd(index, dataset, true);
    TestGetRawVectorByIds(index, dataset, true);
    constexpr float expected_recall = 0.99F;
    TestKnnSearch(index, dataset, search_param, expected_recall, true);
    TestSearchAllocator(index, dataset, search_param, expected_recall, true);
    TestRangeSearch(index, dataset, search_param, expected_recall, 10, true);
    TestRangeSearch(index, dataset, search_param, 0.49, 5, true);
    TestFilterSearch(index, dataset, search_param, expected_recall, true);
    TestConcurrentKnnSearch(index, dataset, search_param, expected_recall, true);
    TestGetMinAndMaxId(index, dataset, true);
    TestCalcDistanceById(index, dataset, 1e-4, true, true);
    TestBatchCalcDistanceById(index, dataset, 1e-4, true, true);
    TestMultiQueryBatchCalcDistanceById(index, dataset, 1e-4, true, true);
    TestUpdateVectorSparse(index, dataset, true);
    TestUpdateId(index, dataset, search_param, true);
    TestEstimateMemory("sindi", build_param, dataset);
    TestIndexStatus(index);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI threshold backfills after non-finite candidates",
                             "[ft][search][sindi][threshold][nonfinite][pr]") {
    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(false, true);
    param.sparse_value_quant_type = "fp32";
    auto index = TestFactory("sindi", GenerateBuildParameter(param), true);

    std::vector<uint32_t> term_ids = {1};
    std::vector<float> overflow_value = {std::numeric_limits<float>::max()};
    std::vector<float> finite_value = {0.25F};
    vsag::SparseVector base_vectors[2];
    base_vectors[0] = {1, term_ids.data(), overflow_value.data()};
    base_vectors[1] = {1, term_ids.data(), finite_value.data()};
    int64_t ids[] = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Ids(ids)->SparseVectors(base_vectors)->Owner(false);
    REQUIRE(index->Build(base).has_value());
    if (DAILY_GENERATE(false, true)) {
        REQUIRE(index->SetImmutable().has_value());
    }

    std::vector<float> query_value = {2.0F};
    vsag::SparseVector query_vector{1, term_ids.data(), query_value.data()};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    const std::string search_params = R"({"sindi":{"n_candidate":1,"query_prune_ratio":0.0,
        "term_prune_ratio":0.0},"threshold":1.0})";
    auto result = index->KnnSearch(query, 1, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 0.5F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI clears threshold-rejected scores between windows",
                             "[ft][search][sindi][threshold][window][pr]") {
    fixtures::SINDIParam param;
    param.use_reorder = false;
    param.sparse_value_quant_type = "fp32";
    auto index = TestFactory("sindi", GenerateBuildParameter(param), true);

    constexpr int64_t count = 10001;
    uint32_t query_term = 1;
    uint32_t other_term = 2;
    float first_window_value = 0.1F;
    float second_window_value = 0.4F;
    float other_value = 0.1F;
    std::vector<vsag::SparseVector> base_vectors(count,
                                                 vsag::SparseVector{1, &other_term, &other_value});
    base_vectors[0] = {1, &query_term, &first_window_value};
    base_vectors[count - 1] = {1, &query_term, &second_window_value};
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)->Ids(ids.data())->SparseVectors(base_vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    float query_value = 1.0F;
    vsag::SparseVector query_vector{1, &query_term, &query_value};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    const std::string search_params = R"({"sindi":{"n_candidate":1,"query_prune_ratio":0.0,
        "term_prune_ratio":0.0},"threshold":0.5})";
    auto result = index->KnnSearch(query, 1, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI threshold retains safe term-list insertion",
                             "[ft][search][sindi][threshold][term-list][pr]") {
    fixtures::SINDIParam param;
    param.use_reorder = false;
    param.doc_prune_ratio = 0.2F;
    param.sparse_value_quant_type = "fp32";
    auto index = TestFactory("sindi", GenerateBuildParameter(param), true);

    uint32_t query_term = 1;
    uint32_t other_term = 2;
    float matching_value = 0.5F;
    float other_value = 1.0F;
    vsag::SparseVector base_vectors[] = {{1, &query_term, &matching_value},
                                         {1, &other_term, &other_value}};
    int64_t ids[] = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Ids(ids)->SparseVectors(base_vectors)->Owner(false);
    REQUIRE(index->Build(base).has_value());
    if (DAILY_GENERATE(false, true)) {
        REQUIRE(index->SetImmutable().has_value());
    }

    float query_value = 1.0F;
    vsag::SparseVector query_vector{1, &query_term, &query_value};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    const std::string search_params = R"({"sindi":{"n_candidate":2,"query_prune_ratio":0.0,
        "term_prune_ratio":0.0},"threshold":0.5})";
    auto result = index->KnnSearch(query, 2, search_params);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 10);
    REQUIRE(result.value()->GetDistances()[0] == 0.5F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex, "SINDI Analyze", "[ft][analyze][sindi]") {
    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(true, false);
    param.sparse_value_quant_type = DAILY_GENERATE("fp32", "sq8", "fp16");
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == vsag::IndexType::SINDI);
    TestBuildIndex(index, dataset, true);

    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats.Contains("total_count"));
    REQUIRE(stats.Contains("window_count"));
    REQUIRE(stats.Contains("active_term_count"));
    REQUIRE(stats.Contains("posting_length_distribution"));
    REQUIRE(stats.Contains("mean_doc_retained"));
    REQUIRE(stats.Contains("recall_base"));

    constexpr int64_t analysis_query_count = 5;
    constexpr int64_t analysis_topk = 10;
    constexpr float query_prune_ratio = 0.2F;
    REQUIRE(dataset->query_->GetNumElements() >= analysis_query_count);
    auto queries = vsag::Dataset::Make();
    queries->NumElements(analysis_query_count)
        ->Dim(dataset->query_->GetDim())
        ->SparseVectors(dataset->query_->GetSparseVectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.topk_ = analysis_topk;
    request.params_str_ = GenerateSearchParameter(query_prune_ratio);
    request.query_ = queries;
    auto analyze = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));

    REQUIRE(analyze.Contains("recall_query"));
    REQUIRE(analyze.Contains("time_cost_query"));
    REQUIRE(analyze.Contains("postings_scanned"));
    REQUIRE(analyze.Contains("doc_prune_recall"));
    if (param.sparse_value_quant_type == "sq8") {
        REQUIRE(analyze.Contains("quantization_recall"));
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Concurrent",
                             "[ft][concurrent][sindi]") {
    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(true, false);
    param.remap_term_ids = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == vsag::IndexType::SINDI);
    TestConcurrentAddSearch(index, dataset, search_param, 0.99, true);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Serialize File",
                             "[ft][serialize][sindi]") {
    fixtures::SINDIParam param;
    param.deserialize_without_footer = DAILY_GENERATE(true, false);
    param.deserialize_without_buffer = true;
    param.use_reorder = DAILY_GENERATE(true, false);
    param.sparse_value_quant_type = DAILY_GENERATE("fp32", "sq8", "fp16");
    param.remap_term_ids = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto search_param_with_prune_ratio =
        fixtures::SINDITestIndex::GenerateSearchParameter(DAILY_GENERATE(0.0F, 0.2F));
    const auto size = DAILY_GENERATE(1024 * 1024 * 2);
    const auto metric_type = DAILY_GENERATE("ip");
    CAPTURE(metric_type,
            param.sparse_value_quant_type,
            param.use_reorder,
            param.remap_term_ids,
            param.deserialize_without_footer);
    const ScopedBlockSizeLimit block_size_guard(size);
    const std::string name = "sindi";
    const auto make_index = [&] { return TestFactory(name, build_param, true); };
    auto index = make_index();
    SECTION("serialize empty index") {
        auto index2 = make_index();
        auto serialize_binary = index->Serialize();
        REQUIRE(serialize_binary.has_value());
        auto deserialize_index = index2->Deserialize(serialize_binary.value());
        REQUIRE(deserialize_index.has_value());
    }
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);
    SECTION("serialize/deserialize by binary") {
        auto index2 = make_index();
        TestSerializeBinarySet(index, index2, dataset, search_param_with_prune_ratio, true);
    }
    SECTION("serialize/deserialize by readerset") {
        auto index2 = make_index();
        TestSerializeReaderSet(index, index2, dataset, search_param_with_prune_ratio, name, true);
    }
    SECTION("serialize/deserialize by file") {
        auto index2 = make_index();
        TestSerializeFile(index, index2, dataset, search_param_with_prune_ratio, true);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "Sindi Duplicate ID Test",
                             "[ft][build][duplicate][sindi]") {
    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(true, false);
    param.remap_term_ids = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestDuplicateAdd(index, dataset);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Remap Build and Search",
                             "[ft][build][search][sindi]") {
    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(true, false);
    param.remap_term_ids = true;
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == vsag::IndexType::SINDI);
    TestBuildIndex(index, dataset, true);
    TestKnnSearch(index, dataset, search_param, 0.99, true);
    TestRangeSearch(index, dataset, search_param, 0.99, 10, true);
    TestFilterSearch(index, dataset, search_param, 0.99, true);

    uint32_t unknown_term = 1'000'000;
    float value = 1.0F;
    vsag::SparseVector sparse_query{
        .len_ = 1, .ids_ = &unknown_term, .vals_ = &value, .token_seq_len_ = 0};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(16)->SparseVectors(&sparse_query)->Owner(false);
    auto result = index->KnnSearch(query, 1, search_param);
    REQUIRE(result.has_value());
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == 0);
    REQUIRE(statistics["complete"].GetBool());

    auto range_result = index->RangeSearch(query, 1.0F, search_param, 10);
    REQUIRE(range_result.has_value());
    statistics = vsag::JsonType::Parse(range_result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations"].GetUint64() == 0);
    REQUIRE(statistics["complete"].GetBool());
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex, "SINDI Mark Remove", "[ft][remove][sindi]") {
    fixtures::SINDIParam param;
    param.use_reorder = DAILY_GENERATE(true, false);
    auto build_param = fixtures::SINDITestIndex::GenerateBuildParameter(param);
    auto index = TestFactory("sindi", build_param, true);
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    REQUIRE(index->GetIndexType() == vsag::IndexType::SINDI);
    TestBuildIndex(index, dataset, true);

    auto base_num = dataset->base_->GetNumElements();
    const auto* ids = dataset->base_->GetIds();
    REQUIRE(index->GetNumElements() == base_num);
    REQUIRE(index->GetNumberRemoved() == 0);

    // FORCE_REMOVE is not supported by SINDI
    auto force_result = index->Remove(ids[0], vsag::RemoveMode::FORCE_REMOVE);
    REQUIRE_FALSE(force_result.has_value());

    // mark remove half of the base data
    int64_t remove_count = base_num / 2;
    std::vector<int64_t> remove_ids(ids, ids + remove_count);
    const std::unordered_set<int64_t> removed_labels(remove_ids.begin(), remove_ids.end());
    auto remove_result = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(remove_result.has_value());
    REQUIRE(remove_result.value() == remove_count);
    REQUIRE(index->GetNumElements() == base_num - remove_count);
    REQUIRE(index->GetNumberRemoved() == remove_count);

    // removing the same ids again should remove nothing
    auto duplicate_remove = index->Remove(remove_ids, vsag::RemoveMode::MARK_REMOVE);
    REQUIRE(duplicate_remove.has_value());
    REQUIRE(duplicate_remove.value() == 0);

    // removed ids must not appear in search results
    for (int64_t i = 0; i < remove_count; ++i) {
        auto query = fixtures::get_one_query(dataset->base_, static_cast<int>(i));
        auto search_result = index->KnnSearch(query, 10, search_param);
        REQUIRE(search_result.has_value());
        for (int64_t j = 0; j < search_result.value()->GetDim(); ++j) {
            REQUIRE(removed_labels.count(search_result.value()->GetIds()[j]) == 0);
        }
    }
}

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
    req.expected_labels_ = {unknown_label};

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
                             "SINDI Timeout Search",
                             "[ft][sindi][timeout][pr]") {
    fixtures::SINDIParam param;
    param.use_reorder = false;
    auto build_param =
        nlohmann::json::parse(fixtures::SINDITestIndex::GenerateBuildParameter(param));
    build_param["index_param"]["immutable"] = true;
    vsag::Resource common(vsag::Engine::CreateDefaultAllocator(), nullptr);
    vsag::SearchResourceOptions queryOptions;
    queryOptions.max_background_workers = 15;
    vsag::SearchResource resources(common, queryOptions);
    vsag::Engine engine(&resources);
    auto created = engine.CreateIndex("sindi", build_param.dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    auto dataset = pool.GetSparseDatasetAndCreate(base_count, 128, 0.8);
    TestBuildIndex(index, dataset, true);

    auto query = BorrowFirstSparseQuery(dataset->base_);

    constexpr int64_t topk = 5;
    constexpr float radius = 100.0F;
    constexpr int64_t immediate_deadline_ms = 0;
    constexpr int64_t generous_deadline_ms = 60000;
    const auto deadline_params = [](int64_t timeout_ms, bool parallel) {
        auto params = nlohmann::json::parse(search_param);
        auto& sindi = params["sindi"];
        sindi["timeout_ms"] = timeout_ms;
        if (parallel) {
            sindi["window_parallelism"] = 2;
        }
        return params.dump();
    };
    const auto timeout_param = deadline_params(immediate_deadline_ms, false);
    auto result = index->KnnSearch(query, topk, timeout_param);
    REQUIRE(result.has_value());
    auto stats = result.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");

    // Test without timeout — should complete normally
    result = index->KnnSearch(query, topk, fixtures::SINDITestIndex::search_param);
    REQUIRE(result.has_value());
    stats = result.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");

    const auto parallel_timeout_param = deadline_params(immediate_deadline_ms, true);
    const auto generous_parallel = deadline_params(generous_deadline_ms, true);
    auto parallel = index->KnnSearch(query, topk, generous_parallel);
    REQUIRE(parallel.has_value());
    REQUIRE(parallel.value()->GetDim() == topk);
    REQUIRE(nlohmann::json::parse(parallel.value()->GetStatistics())["sindi_strategy"] ==
            "accel_v1");
    parallel = index->KnnSearch(query, topk, parallel_timeout_param);
    REQUIRE_FALSE(parallel.has_value());
    REQUIRE(parallel.error().type == vsag::ErrorType::INTERNAL_ERROR);
    REQUIRE(parallel.error().message.find("deadline") != std::string::npos);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    request.params_str_ = generous_parallel;
    auto parallel_request = index->SearchWithRequest(request);
    REQUIRE(parallel_request.has_value());
    REQUIRE(parallel_request.value()->GetDim() == topk);
    REQUIRE(nlohmann::json::parse(parallel_request.value()->GetStatistics())["sindi_strategy"] ==
            "accel_v1");
    request.params_str_ = parallel_timeout_param;
    parallel_request = index->SearchWithRequest(request);
    REQUIRE_FALSE(parallel_request.has_value());
    REQUIRE(parallel_request.error().type == vsag::ErrorType::INTERNAL_ERROR);
    REQUIRE(parallel_request.error().message.find("deadline") != std::string::npos);

    auto range = index->RangeSearch(query, radius, timeout_param, topk);
    REQUIRE(range.has_value());
    stats = range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "true");
    // Cooperative timeout may retain results from the current window.
    REQUIRE(range.value()->GetDim() <= topk);

    auto parallel_range = index->RangeSearch(query, radius, parallel_timeout_param, topk);
    REQUIRE_FALSE(parallel_range.has_value());

    auto normal_range =
        index->RangeSearch(query, radius, fixtures::SINDITestIndex::search_param, topk);
    REQUIRE(normal_range.has_value());
    stats = normal_range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");
    REQUIRE(normal_range.value()->GetDim() > 0);

    const auto generous_param = deadline_params(generous_deadline_ms, false);
    range = index->RangeSearch(query, radius, generous_param, topk);
    REQUIRE(range.has_value());
    stats = range.value()->GetStatistics({"is_timeout"});
    REQUIRE(stats.size() == 1);
    REQUIRE(stats[0] == "false");
    REQUIRE(range.value()->GetDim() == normal_range.value()->GetDim());
    for (int64_t i = 0; i < normal_range.value()->GetDim(); ++i) {
        REQUIRE(range.value()->GetIds()[i] == normal_range.value()->GetIds()[i]);
        REQUIRE(range.value()->GetDistances()[i] == normal_range.value()->GetDistances()[i]);
    }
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
    req.expected_labels_ = {unknown_label};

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
