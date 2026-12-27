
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

#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <nlohmann/json.hpp>
#include <sstream>

#include "algorithm/sindi_v2/sindi_v2.h"
#include "impl/allocator/safe_allocator.h"
#include "unittest.h"

namespace vsag {
namespace {

using Json = nlohmann::json;

struct Corpus {
    std::vector<std::vector<uint32_t>> ids;
    std::vector<std::vector<float>> values;
    std::vector<int64_t> labels;
    std::vector<SparseVector> vectors;

    void
    Add(int64_t label, std::vector<uint32_t> terms, std::vector<float> weights) {
        labels.push_back(label);
        ids.push_back(std::move(terms));
        values.push_back(std::move(weights));
        vectors.push_back(
            {static_cast<uint32_t>(ids.back().size()), ids.back().data(), values.back().data()});
    }

    DatasetPtr
    Data() {
        return Dataset::Make()
            ->NumElements(static_cast<int64_t>(labels.size()))
            ->Ids(labels.data())
            ->SparseVectors(vectors.data())
            ->Owner(false);
    }
};

IndexCommonParam
common() {
    IndexCommonParam param;
    param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    param.metric_ = MetricType::METRIC_TYPE_IP;
    param.dim_ = 32;
    return param;
}

Json
hotel_query() {
    return Json::parse(R"({
        "n_candidate":3,
        "boolean_query":{
            "slots":[
                {"match_terms":[1,2],"entities":[[[1,1]],[[2,1]]]},
                {"match_terms":[3],"entities":[[[3,1]]]},
                {"entities":[[[4,1]]],"soft":{"c":3,"weight":1}},
                {"entities":[[[5,1],[6,0.5]]],"soft":{"c":3}}
            ],
            "aux":[[7,0.5],[8,-2]],
            "rank":{"entities":[[[9,1]],[[10,1]]]},
            "mu":1,"epsilon":0.01,"trace":true
        }
    })");
}

class SkipFirst : public Filter {
public:
    [[nodiscard]] bool
    CheckValid(int64_t id) const override {
        return id != 1;
    }
};

TEST_CASE("SINDI_V2 structured limits, signed slots and empty host statistics",
          "[ut][sindi_v2_boolean]") {
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(
        JsonType::Parse(R"({"term_id_limit":32,"window_size":10000,"use_reorder":true})"));
    const auto param = common();
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(1, {1, 2}, {1, -2});
    std::string host = "present";
    REQUIRE(index.Build(base.Data()->StringMetadata("host", &host)).empty());
    Corpus first;
    first.Add(0, {1}, {1});
    auto query = first.Data();
    const auto hard = Json::parse(R"({"sindi_v2":{"must_terms":[1]}})");
    const auto soft = Json::parse(R"({"sindi_v2":{"andor_query":{"trace":true,"mu":1,
        "slots":[{"entities":[[[2,1]]]}]}}})");
    for (auto params : {hard, soft}) {
        REQUIRE_THROWS(
            index.KnnSearch(query, std::numeric_limits<int64_t>::max(), params.dump(), nullptr));
        params["sindi_v2"]["n_candidate"] = 501;
        REQUIRE_THROWS(index.KnnSearch(query, 1, params.dump(), nullptr));
        params["sindi_v2"]["n_candidate"] = 500;
        auto result = index.KnnSearch(query, 1, params.dump(), nullptr);
        REQUIRE(result->GetDim() == 1);
        REQUIRE(Json::parse(result->GetStatistics()).at("complete") == false);
        if (params["sindi_v2"].contains("andor_query")) {
            REQUIRE(std::abs(result->GetDistances()[0] - (3 - std::log(0.01))) < 1e-5);
        }
    }
    std::string missing = "missing";
    query->StringMetadata("host", &missing);
    const auto empty = [&](const Json& params) {
        auto result = index.KnnSearch(query, 1, params.dump(), nullptr);
        REQUIRE(result->GetDim() == 0);
        auto report = Json::parse(result->GetStatistics());
        REQUIRE(report.at("complete") == true);
        return report;
    };
    REQUIRE(empty(hard).at("hard_and_eligible") == 0);
    const auto report = empty(soft);
    REQUIRE(report.at("boolean_eligible") == 0);
    REQUIRE(report.at("boolean_candidates") == 0);
    REQUIRE(report.at("boolean_stage1") == Json::array());
}

TEST_CASE("SINDI_V2 hard AND filters before top-k without a forward store",
          "[ut][sindi_v2_boolean]") {
    const bool immutable = GENERATE(false, true);
    const auto param = common();
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(
        JsonType::Parse(R"({"term_id_limit":32,"window_size":10000,"remap_term_ids":true})"));
    config->immutable = immutable;
    config->window_size = 2;
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(1, {1, 3}, {3, 100});
    base.Add(2, {1, 2}, {1, 2});
    base.Add(3, {1, 2, 3}, {1, 1, 5});
    base.Add(4, {2, 3}, {1, 200});
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {3}, {1});
    const auto query = first.Data();
    const std::string hard = R"({"sindi_v2":{"must_terms":[1,2,1]}})";
    auto result = index.KnnSearch(query, 1, hard, nullptr);
    REQUIRE(result->GetDim() == 1);
    REQUIRE(result->GetIds()[0] == 3);
    REQUIRE(result->GetDistances()[0] == -4);
    REQUIRE(Json::parse(result->GetStatistics()).at("hard_and_eligible") == 2);
    first.values[0][0] = -1;
    SearchRequest request;
    request.query_ = query;
    request.mode_ = SearchMode::KNN_SEARCH;
    request.topk_ = 4;
    request.params_str_ = hard;
    result = index.SearchWithRequest(request);
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == 2);
    REQUIRE(result->GetDistances()[0] == 1);
    REQUIRE(result->GetIds()[1] == 3);
    REQUIRE(result->GetDistances()[1] == 6);
    for (const auto& bad : {"[]", "null", "[-1]", "[1.2]", "[4294967296]"}) {
        const auto invalid = Json{{"sindi_v2", {{"must_terms", Json::parse(bad)}}}}.dump();
        REQUIRE_THROWS(index.KnnSearch(query, 1, invalid, nullptr));
    }
    REQUIRE(index.KnnSearch(query, 1, R"({"sindi_v2":{"must_terms":[999]}})", nullptr)->GetDim() ==
            0);
    REQUIRE_THROWS(index.RangeSearch(query, 1, hard, nullptr));
    REQUIRE_THROWS_WITH(
        index.KnnSearch(
            query, 1, R"({"sindi_v2":{"must_terms":[1],"rank":{"entities":[[[3,1]]]}}})", nullptr),
        Catch::Matchers::ContainsSubstring("use_reorder=true"));
    REQUIRE_THROWS_WITH(index.KnnSearch(query, 1, R"({"sindi_v2":{"andor_query":{}}})", nullptr),
                        Catch::Matchers::ContainsSubstring("use_reorder=true"));
}

TEST_CASE("SINDI_V2 structured search preserves bitmap boundaries, ties and full term IDs",
          "[ut][sindi_v2_boolean]") {
    auto param = common();
    param.dim_ = 4096;
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(
        JsonType::Parse(R"({"term_id_limit":4096,"window_size":10000,"use_reorder":true})"));
    SINDIV2 index(config, param);
    Corpus base;
    for (int64_t i = 0; i < 130; ++i) {
        if (i == 63 || i == 64 || i == 129) {
            base.Add(130 - i, {1, 1025, 2049}, {2, 3, 100});
        } else {
            base.Add(130 - i, {1}, {1});
        }
    }
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {1}, {1});
    const auto query = first.Data();
    const auto hard =
        index.KnnSearch(query, 2, R"({"sindi_v2":{"must_terms":[[1,1025],1025]}})", nullptr);
    REQUIRE(Json::parse(hard->GetStatistics()).at("hard_and_eligible") == 3);
    REQUIRE(hard->GetIds()[0] == 1);
    REQUIRE(hard->GetIds()[1] == 66);
    const auto soft = index.KnnSearch(query,
                                      2,
                                      R"({"sindi_v2":{"n_candidate":2,
        "andor_query":{"slots":[{"entities":[[[1,1],[1025,2]]]}],"mu":0}}})",
                                      nullptr);
    REQUIRE(Json::parse(soft->GetStatistics()).at("boolean_eligible") == 130);
    REQUIRE(soft->GetIds()[0] == 1);
    REQUIRE(soft->GetIds()[1] == 66);
    REQUIRE(1 - soft->GetDistances()[0] == 8);
}

TEST_CASE("SINDI_V2 Hard AND and RANK share eligibility and first pass", "[ut][sindi_v2_boolean]") {
    const bool immutable = GENERATE(false, true);
    const auto param = common();
    const Json build = {{"term_id_limit", 32},
                        {"window_size", 10000},
                        {"immutable", immutable},
                        {"use_reorder", true},
                        {"remap_term_ids", true}};
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(JsonType::Parse(build.dump()));
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(1, {1, 2, 3}, {3, 3, 3});              // A alone
    base.Add(2, {1, 2, 3, 4, 5}, {2, 2, 2, 2, 3});  // A and both alternatives of B
    base.Add(3, {4, 5}, {100, 100});                // B alone
    base.Add(4, {1, 3, 4}, {100, 100, 100});        // Missing one required term
    base.Add(5, {1, 2, 3, 4}, {1, 1, 1, 100});      // B cannot rescue a truncated hit
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {1, 2, 3}, {1, 1, 1});
    const auto query = first.Data();
    auto opts = Json::parse(R"({"must_terms":[1,2,3],"n_candidate":2})");
    const auto parameters = [&] { return Json{{"sindi_v2", opts}}.dump(); };
    const auto search = [&](int64_t k) { return index.KnnSearch(query, k, parameters(), nullptr); };
    auto result = search(2);
    REQUIRE(result->GetIds()[0] == 1);
    REQUIRE(result->GetIds()[1] == 2);
    REQUIRE(Json::parse(result->GetStatistics()).at("hard_and_eligible") == 3);
    const auto rank = Json::parse(R"({"entities":[[[4,1]],[[5,1]]],"weight":2})");
    opts["rank"] = rank;
    const auto check = [](const DatasetPtr& hits) {
        REQUIRE(hits->GetDim() == 2);
        REQUIRE(hits->GetIds()[0] == 2);
        REQUIRE(hits->GetIds()[1] == 1);
        REQUIRE(1 - hits->GetDistances()[0] == 12);
        REQUIRE(1 - hits->GetDistances()[1] == 9);
        const auto stats = Json::parse(hits->GetStatistics());
        REQUIRE(stats.at("boolean_eligible") == 3);
        REQUIRE(stats.at("boolean_candidates") == 2);
    };
    check(search(2));
    SearchRequest request;
    request.query_ = query;
    request.mode_ = SearchMode::KNN_SEARCH;
    request.topk_ = 2;
    request.params_str_ = parameters();
    check(index.SearchWithRequest(request));
    SINDIV2SearchParameter parsed;
    parsed.FromJson(JsonType::Parse(parameters()));
    REQUIRE(parsed.mode == SINDIV2SearchParameter::Mode::HARD_AND);
    REQUIRE(Json::parse(parsed.ToJson().Dump())["sindi_v2"]["rank"] == rank);
    REQUIRE(Json::parse(parsed.ToJson().Dump())["sindi_v2"]["must_terms"] == opts["must_terms"]);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    index.Serialize(writer);
    auto disk = build;
    disk["term_io"] = {{"type", "reader_io"}};
    auto disk_config = std::make_shared<SINDIV2Parameter>();
    disk_config->FromJson(JsonType::Parse(disk.dump()));
    SINDIV2 restored(disk_config, param);
    restored.Deserialize(stream);
    check(restored.KnnSearch(query, 2, parameters(), nullptr));
    opts["n_candidate"] = 1;
    REQUIRE(search(1)->GetIds()[0] == 1);
    opts.erase("n_candidate");
    REQUIRE(search(1)->GetIds()[0] == 5);
    opts["must_terms"] = Json::parse("[[1,11],2,3]");
    opts["n_candidate"] = 2;
    check(search(2));
    REQUIRE(index.KnnSearch(query, 1, parameters(), std::make_shared<SkipFirst>())->GetIds()[0] ==
            5);
    opts["must_terms"] = Json::parse("[[],2]");
    REQUIRE_THROWS(search(1));
    opts.erase("must_terms");
    REQUIRE_THROWS(search(1));
    opts["andor_query"] = {{"slots", Json::array()}};
    REQUIRE_THROWS(search(1));
    opts.erase("andor_query");
    opts["must_terms"] = {1};
    opts["rank"] = nullptr;
    REQUIRE_THROWS(search(1));
    opts["rank"] = rank;
    opts["boolean_query"] = hotel_query()["boolean_query"];
    REQUIRE_THROWS(search(1));
    opts = hotel_query();
    parsed.FromJson(JsonType::Parse(parameters()));
    REQUIRE(parsed.mode == SINDIV2SearchParameter::Mode::HARD_AND);
    REQUIRE(parsed.ToJson()["sindi_v2"].Contains("boolean_query"));
    parsed.FromJson(JsonType::Parse(R"({"sindi_v2":{}})"));
    REQUIRE(parsed.mode == SINDIV2SearchParameter::Mode::PLAIN);
    REQUIRE(!parsed.expression);
}

TEST_CASE("SINDI_V2 ANDOR uses native signed IP before soft conjunction",
          "[ut][sindi_v2_boolean]") {
    const bool immutable = GENERATE(false, true);
    const auto param = common();
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(JsonType::Parse(R"({"term_id_limit":32,"window_size":10000,
        "remap_term_ids":true,"use_reorder":true})"));
    config->immutable = immutable;
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(1, {1}, {12});
    base.Add(2, {1, 2, 3, 4}, {3, 2, 3, 2});
    base.Add(3, {5}, {2});
    base.Add(4, {6}, {5});
    // Place a competitive document in the next window, including after reload.
    for (int64_t i = 6; i <= 10001; ++i) {
        base.Add(i, {5}, {10});
    }
    base.Add(5, {1, 3}, {3, 3});
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {1, 2, 3, 4, 5}, {1, 1, 1, 0.25F, -1});
    const auto query = first.Data();
    auto params = Json::parse(R"({"sindi_v2":{"n_candidate":5,"andor_query":{"trace":true,
        "slots":[{"entities":[[[1,1]],[[2,1]]]},{"entities":[[[3,1]]]}],
        "aux":[[4,0.25],[5,-1]]}}})");
    auto& opts = params["sindi_v2"];
    const auto search = [&](int64_t k) {
        return index.KnnSearch(query, k, params.dump(), nullptr);
    };
    const auto check = [](const DatasetPtr& result) {
        const auto stats = Json::parse(result->GetStatistics());
        REQUIRE(stats.at("boolean_stage1") == Json::parse("[[1,12],[2,8.5],[5,6],[4,0],[3,-2]]"));
        REQUIRE(result->GetDim() == 5);
        REQUIRE(result->GetIds()[0] == 2);
        REQUIRE(result->GetIds()[1] == 5);
        REQUIRE(result->GetIds()[2] == 1);
        REQUIRE(result->GetIds()[3] == 4);
        REQUIRE(result->GetIds()[4] == 3);
        REQUIRE(std::abs(1 - result->GetDistances()[0] - (6.5 + 30 * std::log(1.01))) < 1e-5);
        REQUIRE(std::abs(1 - result->GetDistances()[2] -
                         (12 + 15 * (std::log(1.01) + std::log(0.01)))) < 1e-5);
        REQUIRE(std::abs(1 - result->GetDistances()[4] - (-2 + 30 * std::log(0.01))) < 1e-5);
    };
    check(search(5));
    std::stringstream stream;
    IOStreamWriter writer(stream);
    index.Serialize(writer);
    auto disk = std::make_shared<SINDIV2Parameter>();
    disk->FromJson(JsonType::Parse(R"({"term_id_limit":32,"window_size":10000,"remap_term_ids":true,
        "use_reorder":true,"term_io":{"type":"reader_io"}})"));
    disk->immutable = immutable;
    SINDIV2 restored(disk, param);
    restored.Deserialize(stream);
    check(restored.KnnSearch(query, 5, params.dump(), nullptr));
    opts["n_candidate"] = 1;
    REQUIRE(search(1)->GetIds()[0] == 1);
    REQUIRE(index.KnnSearch(query, 1, params.dump(), std::make_shared<SkipFirst>())->GetIds()[0] ==
            2);
    REQUIRE_THROWS(search(2));
    opts["n_candidate"] = 2;
    REQUIRE(search(1)->GetIds()[0] == 2);
    opts["andor_query"]["mu"] = 0;
    REQUIRE(search(1)->GetIds()[0] == 1);
    opts["andor_query"]["mu"] = 15;
    opts["andor_query"]["slots"][1]["weight"] = 0;
    REQUIRE(search(1)->GetIds()[0] == 1);
    opts["andor_query"]["slots"][1]["weight"] = 1;
    params["threshold"] = 0;
    REQUIRE(search(2)->GetDim() == 1);
    params.erase("threshold");
    opts["andor_query"]["slots"][0]["match_terms"] = {1};
    REQUIRE_THROWS(search(1));
    opts["andor_query"]["slots"][0].erase("match_terms");
    opts["andor_query"]["c"] = 0;
    REQUIRE_THROWS(search(1));
    opts["andor_query"]["c"] = 3;
    opts["n_candidate"] = 0;
    REQUIRE_THROWS(search(1));
    opts.erase("n_candidate");
    opts["must_terms"] = {1, 3};
    REQUIRE_THROWS(search(1));
    opts.erase("must_terms");
    opts["boolean_query"] = hotel_query()["boolean_query"];
    REQUIRE_THROWS(search(1));
    opts.erase("boolean_query");
    opts.erase("andor_query");
    opts["must_terms"] = {1, 3};
    REQUIRE(search(5)->GetDim() == 2);
}

TEST_CASE("SINDI_V2 ANDOR maximizes complete branches and selects candidate depth",
          "[ut][sindi_v2_boolean]") {
    const auto param = common();
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(
        JsonType::Parse(R"({"term_id_limit":32,"window_size":10000,"use_reorder":true})"));
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(1, {1, 2, 3}, {4, 2, 10});
    base.Add(2, {1, 2, 3}, {3, 4, 6});
    for (int64_t i = 3; i <= 1005; ++i) {
        base.Add(i, {1, 2, 3}, {1, 1, 20});
    }
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {1, 2}, {1, 1});
    auto params = Json::parse(R"({"sindi_v2":{"andor_query":{"mu":0,"branches":[
        {"slots":[{"entities":[[[1,1]]]}],"aux":[[3,-1]]},
        {"slots":[{"entities":[[[2,1]]]}],"aux":[[3,-2]]}]}}})");
    SearchRequest request;
    request.query_ = first.Data();
    request.mode_ = SearchMode::KNN_SEARCH;
    request.topk_ = 2;
    const auto search = [&]() {
        request.params_str_ = params.dump();
        return index.SearchWithRequest(request);
    };
    auto result = search();
    REQUIRE(result->GetIds()[0] == 2);
    REQUIRE(result->GetIds()[1] == 1);
    REQUIRE(result->GetDistances()[0] == 4);
    REQUIRE(result->GetDistances()[1] == 7);
    REQUIRE(Json::parse(result->GetStatistics()).at("boolean_candidates") == 200);
    auto& expr = params["sindi_v2"]["andor_query"];
    expr["branches"][1]["slots"][0]["entities"] = Json::parse("[[[2,1]],[[4,1]],[[5,1]]]");
    REQUIRE(Json::parse(search()->GetStatistics()).at("boolean_candidates") == 1000);
    request.topk_ = 1;
    REQUIRE(Json::parse(search()->GetStatistics()).at("boolean_candidates") == 500);
    SINDIV2SearchParameter parsed;
    parsed.FromJson(JsonType::Parse(params.dump()));
    REQUIRE(!parsed.ToJson()["sindi_v2"].Contains("n_candidate"));
    REQUIRE(parsed.ToJson()["sindi_v2"].Contains("andor_query"));
    parsed.FromJson(JsonType::Parse(R"({"sindi_v2":{"must_terms":[1]}})"));
    REQUIRE(parsed.ToJson()["sindi_v2"].Contains("must_terms"));
    parsed.FromJson(JsonType::Parse(R"({"sindi_v2":{}})"));
    REQUIRE(!parsed.expression);
    expr["branches"] = Json::array();
    REQUIRE_THROWS(search());
}

TEST_CASE("SINDI_V2 Boolean requires a forward store", "[ut][sindi_v2_boolean]") {
    const bool omit = GENERATE(false, true);
    Json build = {{"term_id_limit", 32}, {"window_size", 10000}};
    if (!omit) {
        build["use_reorder"] = false;
    }
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(JsonType::Parse(build.dump()));
    const auto param = common();
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(1, {1, 3}, {2, 1});
    REQUIRE(index.Build(base.Data()).empty());
    const auto query = base.Data();
    const auto ordinary = index.KnnSearch(query, 1, R"({"sindi_v2":{"n_candidate":1}})", nullptr);
    REQUIRE(ordinary->GetDim() == 1);
    REQUIRE(ordinary->GetIds()[0] == 1);
    SearchRequest request;
    request.query_ = query;
    request.mode_ = SearchMode::KNN_SEARCH;
    request.topk_ = 1;
    request.params_str_ = Json{{"sindi_v2", hotel_query()}}.dump();
    REQUIRE_THROWS_WITH(index.KnnSearch(query, 1, request.params_str_, nullptr),
                        Catch::Matchers::ContainsSubstring("use_reorder=true"));
    REQUIRE_THROWS_WITH(index.SearchWithRequest(request),
                        Catch::Matchers::ContainsSubstring("use_reorder=true"));
}

TEST_CASE("SINDI_V2 Boolean uses FP32 forward values for rank-only terms",
          "[ut][sindi_v2_boolean]") {
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(JsonType::Parse(R"({"term_id_limit":32,"window_size":10000,
        "use_reorder":true,"use_quantization":"fp16"})"));
    const auto param = common();
    SINDIV2 index(config, param);
    Corpus base;
    // Both rank weights round to 1 in FP16 postings. Only the forward vectors break the tie.
    base.Add(1, {1, 2}, {1, 1});
    base.Add(2, {1, 2}, {1, 1.0002F});
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {1}, {1});
    const std::string params = R"({"sindi_v2":{"n_candidate":2,
        "must_terms":[1],"rank":{"entities":[[[2,1]]]}
    }})";
    const auto result = index.KnnSearch(first.Data(), 1, params, nullptr);
    REQUIRE(result->GetDim() == 1);
    REQUIRE(result->GetIds()[0] == 2);
    REQUIRE(std::abs(1 - result->GetDistances()[0] - 2.0002F) < 1e-6F);
}

TEST_CASE("SINDI_V2 Boolean two-stage hotel ranking", "[ut][sindi_v2_boolean]") {
    const std::string encoding = GENERATE("fp32", "fp16");
    const bool immutable = GENERATE(false, true);
    CAPTURE(encoding, immutable);
    const auto param = common();
    const Json build = {{"term_id_limit", 32},
                        {"window_size", 10000},
                        {"immutable", immutable},
                        {"use_reorder", true},
                        {"rerank_type", encoding},
                        {"remap_term_ids", true},
                        {"use_quantization", false}};
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(JsonType::Parse(build.dump()));
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(1, {1, 2, 3, 4, 5, 7}, {2, 1, 3, 3, 3, 1});
    base.Add(2, {2, 3, 4, 5, 6, 9}, {2, 3, 3, 2, 2, 2});
    base.Add(3, {1, 3, 4, 7, 8, 10}, {3, 5, 5, 1, 1, 3});
    base.Add(4, {3, 9, 11}, {100, 100, 1});
    base.Add(5, {1, 3, 4, 5}, {2, 3, 2, 1});
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {1, 2, 3, 4, 5, 6, 7, 8}, {1, 1, 1, 1, 1, 0.5F, 0.5F, -2});
    const auto query = first.Data();
    auto params = hotel_query();
    const auto parameters = [&] { return Json{{"sindi_v2", params}}.dump(); };
    const auto search = [&](int64_t k) {
        return index.KnnSearch(query, k, parameters(), FilterPtr{});
    };
    const auto check = [](const DatasetPtr& result) {
        const auto stats = Json::parse(result->GetStatistics());
        REQUIRE(stats.at("boolean_eligible") == 4);
        REQUIRE(stats.at("boolean_candidates") == 3);
        REQUIRE(stats.at("boolean_stage1") == Json::parse("[[1,12.5],[3,11.5],[2,11]]"));
        REQUIRE(result->GetDim() == 2);
        REQUIRE(result->GetIds()[0] == 2);
        REQUIRE(result->GetIds()[1] == 1);
        REQUIRE(std::abs(1 - result->GetDistances()[0] - (13 + 2 * std::log(1.01))) < 1e-5);
        REQUIRE(std::abs(1 - result->GetDistances()[1] - (11.5 + 2 * std::log(1.01))) < 1e-5);
    };
    check(search(2));
    SearchRequest request;
    request.query_ = query;
    request.mode_ = SearchMode::KNN_SEARCH;
    request.topk_ = 2;
    request.params_str_ = parameters();
    check(index.SearchWithRequest(request));

    {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        index.Serialize(writer);
        auto disk = build;
        disk["term_io"] = {{"type", "reader_io"}};
        auto disk_config = std::make_shared<SINDIV2Parameter>();
        disk_config->FromJson(JsonType::Parse(disk.dump()));
        SINDIV2 restored(disk_config, param);
        restored.Deserialize(stream);
        check(restored.KnnSearch(query, 2, parameters(), nullptr));
    }
    params["n_candidate"] = 2;
    const auto narrow = search(2);
    REQUIRE(narrow->GetDim() == 2);
    REQUIRE(narrow->GetIds()[0] == 1);
    REQUIRE(narrow->GetIds()[1] == 3);
    REQUIRE(std::abs(1 - narrow->GetDistances()[1] - (14.5 + std::log(1.01) + std::log(0.01))) <
            1e-5);
    const auto filtered = index.KnnSearch(query, 2, parameters(), std::make_shared<SkipFirst>());
    REQUIRE(filtered->GetIds()[0] == 2);
    REQUIRE(filtered->GetIds()[1] == 3);
    params["n_candidate"] = 10;
    REQUIRE(search(10)->GetDim() == 4);
    auto& slots = params["boolean_query"]["slots"];
    slots[3].erase("soft");
    slots[3]["match_terms"] = {5, 6};
    REQUIRE(search(10)->GetDim() == 3);
    slots[3]["match_terms"] = {999};
    REQUIRE(search(10)->GetDim() == 0);
}

TEST_CASE("SINDI_V2 Boolean HA3 rank and signed candidates across windows",
          "[ut][sindi_v2_boolean]") {
    auto param = common();
    auto config = std::make_shared<SINDIV2Parameter>();
    config->FromJson(
        JsonType::Parse(R"({"term_id_limit":32,"window_size":10000,"use_reorder":true})"));
    config->window_size = 2;
    SINDIV2 index(config, param);
    Corpus base;
    base.Add(10, {1, 2, 3}, {1, 1, 1});
    base.Add(20, {1, 2, 4, 5}, {10, 10, 100, 100});
    base.Add(30, {1, 2, 3, 4, 5, 6}, {1, 1, 1, 1, 2, 1});
    base.Add(40, {4, 5}, {100, 100});
    base.Add(50, {1, 2, 3, 6}, {1, 1, 1, 1});
    REQUIRE(index.Build(base.Data()).empty());
    Corpus first;
    first.Add(0, {6}, {-1});
    const auto query = first.Data();
    Json params = Json::parse(R"({"sindi_v2":{"n_candidate":3,"boolean_query":{
        "slots":[{"match_terms":[1,1],"entities":[[[1,1]]]},
                 {"match_terms":[2],"entities":[[[2,1]]]},
                 {"match_terms":[3],"entities":[[[3,1],[4,1]],[[5,1]]]}],
        "rank":{"entities":[[[4,1]],[[5,1]]],"weight":2},"aux":[[6,-5]]
    }}})");
    const auto search = [&] { return index.KnnSearch(query, 3, params.dump(), nullptr); };
    auto result = search();
    REQUIRE(result->GetDim() == 3);
    REQUIRE(result->GetIds()[0] == 10);
    REQUIRE(result->GetIds()[1] == 30);
    REQUIRE(result->GetIds()[2] == 50);
    REQUIRE(1 - result->GetDistances()[1] == 3);
    REQUIRE(1 - result->GetDistances()[2] == -2);
    // A later window must displace the current winner in a full candidate heap.
    Corpus positive;
    positive.Add(0, {6}, {1});
    params["sindi_v2"]["n_candidate"] = 1;
    const auto winner = index.KnnSearch(positive.Data(), 1, params.dump(), nullptr);
    REQUIRE(winner->GetDim() == 1);
    REQUIRE(winner->GetIds()[0] == 30);
    params["sindi_v2"]["n_candidate"] = 3;
    params["threshold"] = 0;
    REQUIRE(search()->GetDim() == 2);
    params.erase("threshold");
    auto& expr = params["sindi_v2"]["boolean_query"];
    expr["slots"][2]["match_terms"] = {7};
    REQUIRE(search()->GetDim() == 0);
    for (auto& slot : expr["slots"]) {
        slot.erase("match_terms");
    }
    REQUIRE_THROWS(search());
    expr["slots"][1]["match_terms"] = {6};
    result = search();
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == 30);
    REQUIRE(result->GetIds()[1] == 50);
    expr["slots"][0]["soft"] = {{"c", 2}, {"weight", 3}};
    expr["mu"] = 2;
    REQUIRE(std::abs(1 - search()->GetDistances()[0] - (3 + 6 * std::log(0.51))) < 1e-5);
    REQUIRE_THROWS(index.RangeSearch(query, 1, params.dump(), nullptr));
    expr["slots"][0]["soft"]["c"] = 0;
    REQUIRE_THROWS(search());
    for (const auto& bad :
         {"null", "{}", R"({"slots":[]})", R"({"epsilon":0})", R"({"slots":[{"entities":[]}]})"}) {
        expr = Json::parse(bad);
        REQUIRE_THROWS(search());
    }
    for (const auto& bad : {R"({"match_terms":[]})",
                            R"({"match_terms":[-1]})",
                            R"({"match_terms":[1],"soft":{}})",
                            R"({"entities":[[[1,-1]]]})",
                            R"({"entities":[[[1,1],[1,1]]]})",
                            R"({"entities":[[[1]]]})",
                            R"({"match_term":[1]})"}) {
        params["sindi_v2"] = hotel_query();
        params["sindi_v2"]["boolean_query"]["slots"][0].update(Json::parse(bad));
        REQUIRE_THROWS(search());
    }
    for (const auto& bad : {R"({"epsilon":0})",
                            R"({"mu":-1})",
                            R"({"trace":1})",
                            R"({"rank":{"entities":[[[1,1]]],"match_terms":[1]}})"}) {
        params["sindi_v2"] = hotel_query();
        params["sindi_v2"]["boolean_query"].update(Json::parse(bad));
        REQUIRE_THROWS(search());
    }
    params["sindi_v2"] = hotel_query();
    params["sindi_v2"]["n_candidate"] = 2;
    REQUIRE_THROWS(search());
    params["sindi_v2"]["n_candidate"] = 3;
    params["sindi_v2"]["query_prune_ratio"] = 0.5;
    REQUIRE_THROWS(search());
}

}  // namespace
}  // namespace vsag
