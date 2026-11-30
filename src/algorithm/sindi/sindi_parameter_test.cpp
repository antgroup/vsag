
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

#include "sindi_parameter.h"

#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <limits>
#include <string>

#include "inner_string_params.h"
#include "parameter_test.h"
#include "sindi.h"
#include "unittest.h"
using namespace vsag;

#define TEST_COMPATIBILITY_CASE(section_name, param_member, val1, val2, expect_compatible) \
    SECTION(section_name) {                                                                \
        SINDIDefaultParam param1;                                                          \
        SINDIDefaultParam param2;                                                          \
        param1.param_member = val1;                                                        \
        param2.param_member = val2;                                                        \
        auto param_str1 = generate_sindi_param(param1);                                    \
        auto param_str2 = generate_sindi_param(param2);                                    \
        auto sindi_param1 = std::make_shared<vsag::SINDIParameter>();                      \
        auto sindi_param2 = std::make_shared<vsag::SINDIParameter>();                      \
        sindi_param1->FromString(param_str1);                                              \
        sindi_param2->FromString(param_str2);                                              \
        if (expect_compatible) {                                                           \
            REQUIRE(sindi_param1->CheckCompatibility(sindi_param2));                       \
        } else {                                                                           \
            REQUIRE_FALSE(sindi_param1->CheckCompatibility(sindi_param2));                 \
        }                                                                                  \
    }

struct SINDIDefaultParam {
    bool use_reorder = true;
    std::string sparse_value_quant_type = QUANTIZATION_TYPE_VALUE_FP32;
    float doc_prune_ratio = 0.1F;
    int window_size = 55555;
    int term_id_limit = 10000;
    int avg_doc_term_length = 100;
    bool remap_term_ids = false;
    std::string rerank_type = SPARSE_RERANK_TYPE_FP32;
    int64_t dmq_shared_codebook_threshold = DEFAULT_SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD;
    bool immutable = false;
};

std::string
generate_sindi_param(const SINDIDefaultParam& param) {
    vsag::JsonType json;
    json[USE_REORDER_KEY].SetBool(param.use_reorder);
    if (param.sparse_value_quant_type == QUANTIZATION_TYPE_VALUE_FP16) {
        json[USE_QUANTIZATION].SetString(QUANTIZATION_TYPE_VALUE_FP16);
    } else {
        json[USE_QUANTIZATION].SetBool(param.sparse_value_quant_type ==
                                       QUANTIZATION_TYPE_VALUE_SQ8);
    }
    json[SPARSE_DOC_PRUNE_RATIO].SetFloat(param.doc_prune_ratio);
    json[SPARSE_WINDOW_SIZE].SetInt(param.window_size);
    json[SPARSE_TERM_ID_LIMIT].SetInt(param.term_id_limit);
    json[SPARSE_AVG_DOC_TERM_LENGTH].SetInt(param.avg_doc_term_length);
    json[SPARSE_REMAP_TERM_IDS].SetBool(param.remap_term_ids);
    json[SPARSE_RERANK_TYPE].SetString(param.rerank_type);
    json[SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD].SetInt(param.dmq_shared_codebook_threshold);
    json[SPARSE_IMMUTABLE].SetBool(param.immutable);
    return json.Dump();
}

TEST_CASE("SINDI Index Parameters Test", "[ut][SINDIParameter]") {
    SINDIDefaultParam default_param;
    std::string param_str = generate_sindi_param(default_param);
    vsag::JsonType param_json = vsag::JsonType::Parse(param_str);
    auto param = std::make_shared<vsag::SINDIParameter>();
    param->FromJson(param_json);
    REQUIRE(param->use_reorder == default_param.use_reorder);
    REQUIRE(SparseValueQuantizationTypeToString(param->sparse_value_quant_type) ==
            default_param.sparse_value_quant_type);
    REQUIRE(std::abs(param->doc_prune_ratio - default_param.doc_prune_ratio) < 1e-3);
    REQUIRE(param->window_size == default_param.window_size);
    REQUIRE(param->term_id_limit == default_param.term_id_limit);
    REQUIRE(param->avg_doc_term_length == default_param.avg_doc_term_length);
    REQUIRE(param->remap_term_ids == default_param.remap_term_ids);
    REQUIRE(param->rerank_type == default_param.rerank_type);
    REQUIRE(param->dmq_shared_codebook_threshold == default_param.dmq_shared_codebook_threshold);
    REQUIRE(param->immutable == default_param.immutable);

    vsag::ParameterTest::TestToJson(param);
    REQUIRE_FALSE(param->ToJson().Contains(SPARSE_IMMUTABLE));
    REQUIRE_FALSE(param->ToJson().Contains("dmq_bits"));
    REQUIRE_FALSE(param->ToJson().Contains(SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD));

    auto search_param_str = R"({
        "sindi": {
            "query_prune_ratio": 0.2,
            "n_candidate": 20,
            "window_parallelism": 4,
            "parallel_n_candidate_ratio": 2.0,
            "term_prune_ratio": 0.1,
            "term_retain_threshold": 100,
            "filter_callback_limit": 1000
        }
    })";
    auto search_param = std::make_shared<vsag::SINDISearchParameter>();
    vsag::JsonType search_param_json = vsag::JsonType::Parse(search_param_str);
    search_param->FromJson(search_param_json);
    REQUIRE(search_param->term_prune_ratio == 0.1F);
    REQUIRE(search_param->term_retain_threshold == 100);
    REQUIRE(search_param->filter_callback_limit == 1000);
    REQUIRE(search_param->window_parallelism == 4);
    REQUIRE(search_param->parallel_n_candidate_ratio == 2.0);
    REQUIRE_FALSE(search_param->profile_cpu);
    vsag::ParameterTest::TestToJson(search_param);
    REQUIRE(search_param->ToJson()[INDEX_SINDI].Contains("term_prune_ratio"));
    REQUIRE(search_param->ToJson()[INDEX_SINDI].Contains("term_retain_threshold"));
    REQUIRE(search_param->ToJson()[INDEX_SINDI].Contains("filter_callback_limit"));
    REQUIRE(search_param->ToJson()[INDEX_SINDI].Contains("window_parallelism"));
    REQUIRE(search_param->ToJson()[INDEX_SINDI].Contains("parallel_n_candidate_ratio"));
    REQUIRE_THROWS_AS(
        search_param->FromJson(vsag::JsonType::Parse(R"({"sindi":{"window_parallelism":17}})")),
        vsag::VsagException);
    REQUIRE_THROWS_AS(
        search_param->FromJson(vsag::JsonType::Parse(R"({"sindi":{"worker_n_candidate":0}})")),
        vsag::VsagException);
    REQUIRE_FALSE(search_param->ToJson()[INDEX_SINDI].Contains("term_prune"));
    REQUIRE_FALSE(search_param->ToJson()[INDEX_SINDI].Contains("use_term_lists_heap_insert"));

    SINDISearchParameter default_search_param;
    default_search_param.FromJson(JsonType::Parse(R"({"sindi":{}})"));
    auto default_json = default_search_param.ToJson();
    REQUIRE_FALSE(default_json[INDEX_SINDI].Contains("worker_n_candidate"));
    SINDISearchParameter restored_default;
    REQUIRE_NOTHROW(restored_default.FromJson(default_json));
    REQUIRE(restored_default.parallel_n_candidate_ratio == 2.0);

    auto legacy_search_param_str = R"({
        "sindi": {
            "query_prune_ratio": 0.2,
            "n_candidate": 20,
            "term_prune_ratio": 0.1,
            "use_term_lists_heap_insert": false
        }
    })";
    auto legacy_search_param = std::make_shared<vsag::SINDISearchParameter>();
    legacy_search_param->FromJson(vsag::JsonType::Parse(legacy_search_param_str));
    REQUIRE_FALSE(
        legacy_search_param->ToJson()[INDEX_SINDI].Contains("use_term_lists_heap_insert"));
}

TEST_CASE("SINDI Filter Callback Limit Parameters", "[ut][SINDIParameter]") {
    SECTION("uses unlimited default") {
        SINDISearchParameter param;
        param.FromJson(JsonType::Parse(R"({"sindi": {}})"));
        REQUIRE(param.filter_callback_limit == DEFAULT_FILTER_CALLBACK_LIMIT);
        REQUIRE(param.ToJson()[INDEX_SINDI][SPARSE_FILTER_CALLBACK_LIMIT].GetUint64() == 0);
    }

    SECTION("accepts zero and uint64 max") {
        SINDISearchParameter param;
        param.FromJson(JsonType::Parse(R"({"sindi": {"filter_callback_limit": 0}})"));
        REQUIRE(param.filter_callback_limit == 0);

        param.FromJson(
            JsonType::Parse(R"({"sindi": {"filter_callback_limit": 18446744073709551615}})"));
        REQUIRE(param.filter_callback_limit == std::numeric_limits<uint64_t>::max());
    }

    SECTION("rejects invalid values") {
        for (const auto& invalid_param :
             {R"({"sindi": {"filter_callback_limit": -1}})",
              R"({"sindi": {"filter_callback_limit": 1.5}})",
              R"({"sindi": {"filter_callback_limit": 18446744073709551616}})"}) {
            SINDISearchParameter param;
            REQUIRE_THROWS(param.FromJson(JsonType::Parse(invalid_param)));
        }
    }
}

TEST_CASE("SINDI Term Prune Parameters", "[ut][SINDIParameter]") {
    SECTION("uses independent defaults") {
        SINDISearchParameter param;
        param.FromJson(JsonType::Parse(R"({"sindi": {}})"));
        REQUIRE(param.term_prune_ratio == DEFAULT_TERM_PRUNE_RATIO);
        REQUIRE(param.term_retain_threshold == DEFAULT_TERM_RETAIN_THRESHOLD);
    }

    SECTION("accepts ratio without threshold") {
        SINDISearchParameter param;
        param.FromJson(
            JsonType::Parse(R"({"sindi": {"query_prune_ratio": 0.99, "term_prune_ratio": 0.99}})"));
        REQUIRE(param.query_prune_ratio == 0.99F);
        REQUIRE(param.term_prune_ratio == 0.99F);
        REQUIRE(param.term_retain_threshold == DEFAULT_TERM_RETAIN_THRESHOLD);
    }

    SECTION("accepts threshold without ratio") {
        SINDISearchParameter param;
        param.FromJson(JsonType::Parse(R"({"sindi": {"term_retain_threshold": 0}})"));
        REQUIRE(param.term_prune_ratio == DEFAULT_TERM_PRUNE_RATIO);
        REQUIRE(param.term_retain_threshold == 0);
    }

    SECTION("accepts uint64 max threshold") {
        SINDISearchParameter param;
        param.FromJson(
            JsonType::Parse(R"({"sindi": {"term_retain_threshold": 18446744073709551615}})"));
        REQUIRE(param.term_retain_threshold == std::numeric_limits<uint64_t>::max());
    }

    SECTION("does not retain the old threshold key") {
        SINDISearchParameter param;
        param.FromJson(JsonType::Parse(R"({"sindi": {"term_prune_threshold": 10}})"));
        REQUIRE(param.term_retain_threshold == DEFAULT_TERM_RETAIN_THRESHOLD);
        REQUIRE_FALSE(param.ToJson()[INDEX_SINDI].Contains("term_prune_threshold"));
    }

    SECTION("rejects invalid values") {
        const std::vector<std::string> invalid_params = {
            R"({"sindi": {"term_prune_ratio": -0.1}})",
            R"({"sindi": {"term_prune_ratio": 1.0}})",
            R"({"sindi": {"query_prune_ratio": -0.1}})",
            R"({"sindi": {"query_prune_ratio": 1.0}})",
            R"({"sindi": {"term_retain_threshold": -1}})",
            R"({"sindi": {"term_retain_threshold": 1.5}})",
            R"({"sindi": {"term_retain_threshold": 18446744073709551616}})",
        };
        for (const auto& invalid_param : invalid_params) {
            SINDISearchParameter param;
            REQUIRE_THROWS(param.FromJson(JsonType::Parse(invalid_param)));
        }
    }
}

TEST_CASE("SINDI Doc Prune Ratio Boundaries", "[ut][SINDIParameter]") {
    SINDIParameter param;
    REQUIRE_NOTHROW(param.FromJson(JsonType::Parse(R"({"doc_prune_ratio": 0.99})")));
    REQUIRE(param.doc_prune_ratio == 0.99F);

    for (const auto& invalid_param :
         {R"({"doc_prune_ratio": -0.1})", R"({"doc_prune_ratio": 1.0})"}) {
        REQUIRE_THROWS(param.FromJson(JsonType::Parse(invalid_param)));
    }
}

TEST_CASE("SINDI Index Parameters Compatibility Test", "[ut][SINDIParameter]") {
    TEST_COMPATIBILITY_CASE("use_reorder compatibility", use_reorder, true, false, false);
    TEST_COMPATIBILITY_CASE("value quantization compatibility",
                            sparse_value_quant_type,
                            QUANTIZATION_TYPE_VALUE_FP32,
                            QUANTIZATION_TYPE_VALUE_FP16,
                            false);
    TEST_COMPATIBILITY_CASE("doc_prune_ratio compatibility", doc_prune_ratio, 0.2F, 0.3F, false);
    TEST_COMPATIBILITY_CASE("window_size compatibility", window_size, 33333, 55555, false);
    TEST_COMPATIBILITY_CASE("term_id_limit compatibility", term_id_limit, 10000, 10001, false);
    TEST_COMPATIBILITY_CASE(
        "avg_doc_term_length compatibility", avg_doc_term_length, 100, 200, false);
    TEST_COMPATIBILITY_CASE("remap_term_ids compatibility", remap_term_ids, false, true, false);
    TEST_COMPATIBILITY_CASE("immutable compatibility", immutable, false, true, false);
    TEST_COMPATIBILITY_CASE("fp32 ignores dmq shared codebook threshold",
                            dmq_shared_codebook_threshold,
                            1024,
                            1025,
                            true);

    SECTION("dmq shared codebook threshold compatibility") {
        SINDIDefaultParam param1;
        SINDIDefaultParam param2;
        param1.rerank_type = SPARSE_RERANK_TYPE_DMQ8;
        param2.rerank_type = SPARSE_RERANK_TYPE_DMQ8;
        param1.dmq_shared_codebook_threshold = 1024;
        param2.dmq_shared_codebook_threshold = 1025;
        auto sindi_param1 = std::make_shared<vsag::SINDIParameter>();
        auto sindi_param2 = std::make_shared<vsag::SINDIParameter>();
        sindi_param1->FromString(generate_sindi_param(param1));
        sindi_param2->FromString(generate_sindi_param(param2));
        REQUIRE_FALSE(sindi_param1->CheckCompatibility(sindi_param2));
    }

    SECTION("rerank_type compatibility") {
        SINDIDefaultParam fp32_param;
        SINDIDefaultParam fp16_param;
        fp16_param.rerank_type = SPARSE_RERANK_TYPE_FP16;
        auto fp32_param_str = generate_sindi_param(fp32_param);
        auto fp16_param_str = generate_sindi_param(fp16_param);
        auto sindi_param1 = std::make_shared<vsag::SINDIParameter>();
        auto sindi_param2 = std::make_shared<vsag::SINDIParameter>();
        sindi_param1->FromString(fp32_param_str);
        sindi_param2->FromString(fp16_param_str);
        REQUIRE_FALSE(sindi_param1->CheckCompatibility(sindi_param2));
        REQUIRE(sindi_param2->rerank_type == SPARSE_RERANK_TYPE_FP16);
        REQUIRE(sindi_param2->ToJson()[SPARSE_RERANK_TYPE].GetString() == SPARSE_RERANK_TYPE_FP16);
    }

    SECTION("legacy dmq rerank type is rejected") {
        SINDIDefaultParam param1;
        param1.rerank_type = "dmq";
        auto param_str1 = generate_sindi_param(param1);
        auto sindi_param1 = std::make_shared<vsag::SINDIParameter>();
        REQUIRE_THROWS(sindi_param1->FromString(param_str1));
    }

    SECTION("dmq8 requires reorder") {
        SINDIDefaultParam param1;
        param1.use_reorder = false;
        param1.rerank_type = SPARSE_RERANK_TYPE_DMQ8;
        auto param_str1 = generate_sindi_param(param1);
        auto sindi_param1 = std::make_shared<vsag::SINDIParameter>();
        REQUIRE_THROWS(sindi_param1->FromString(param_str1));
    }

    SECTION("fp16 requires reorder") {
        SINDIDefaultParam param1;
        param1.use_reorder = false;
        param1.rerank_type = SPARSE_RERANK_TYPE_FP16;
        auto sindi_param1 = std::make_shared<vsag::SINDIParameter>();
        REQUIRE_THROWS_WITH(
            sindi_param1->FromString(generate_sindi_param(param1)),
            Catch::Matchers::ContainsSubstring("rerank_type=fp16 requires use_reorder=true"));
    }
}

TEST_CASE("SINDI immutable Parameter", "[ut][SINDIParameter]") {
    SECTION("default is false when not specified") {
        auto param_str = R"({"term_id_limit": 1000, "window_size": 50000})";
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromJson(vsag::JsonType::Parse(param_str));
        REQUIRE(param->immutable == false);
    }

    SECTION("serialized only when enabled") {
        SINDIDefaultParam dp;
        dp.immutable = true;
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(generate_sindi_param(dp));
        REQUIRE(param->immutable == true);

        auto json = param->ToJson();
        REQUIRE(json.Contains(SPARSE_IMMUTABLE));
        REQUIRE(json[SPARSE_IMMUTABLE].GetBool());
    }
}

TEST_CASE("SINDI use_quantization Parameter", "[ut][SINDIParameter]") {
    SECTION("legacy false means fp32") {
        SINDIDefaultParam dp;
        dp.sparse_value_quant_type = QUANTIZATION_TYPE_VALUE_FP32;
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(generate_sindi_param(dp));
        REQUIRE(param->sparse_value_quant_type == SparseValueQuantizationType::FP32);
        REQUIRE_FALSE(param->ToJson()["use_quantization"].GetBool());
    }

    SECTION("legacy true means sq8") {
        SINDIDefaultParam dp;
        dp.sparse_value_quant_type = QUANTIZATION_TYPE_VALUE_SQ8;
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(generate_sindi_param(dp));
        REQUIRE(param->sparse_value_quant_type == SparseValueQuantizationType::SQ8);
        REQUIRE(param->ToJson()["use_quantization"].GetBool());
    }

    SECTION("string fp16 means fp16") {
        SINDIDefaultParam dp;
        dp.sparse_value_quant_type = QUANTIZATION_TYPE_VALUE_FP16;
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(generate_sindi_param(dp));
        REQUIRE(param->sparse_value_quant_type == SparseValueQuantizationType::FP16);
        REQUIRE(param->ToJson()["use_quantization"].GetString() == QUANTIZATION_TYPE_VALUE_FP16);
    }

    SECTION("unexpected type throws clear argument error") {
        auto param = std::make_shared<vsag::SINDIParameter>();
        REQUIRE_THROWS_AS(param->FromString(R"({"term_id_limit":1000,"use_quantization":1})"),
                          vsag::VsagException);
    }
}

TEST_CASE("SINDI term_id_limit upper bound", "[ut][SINDIParameter]") {
    SINDIDefaultParam param;
    param.term_id_limit = 50'000'000;
    auto valid_param = std::make_shared<vsag::SINDIParameter>();
    valid_param->FromString(generate_sindi_param(param));
    REQUIRE(valid_param->term_id_limit == 50'000'000);

    param.term_id_limit = 50'000'001;
    auto invalid_param = std::make_shared<vsag::SINDIParameter>();
    REQUIRE_THROWS(invalid_param->FromString(generate_sindi_param(param)));
}

TEST_CASE("SINDI remap_term_ids Parameter", "[ut][SINDIParameter]") {
    SECTION("default is false when not specified") {
        auto param_str = R"({"term_id_limit": 1000, "window_size": 50000})";
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromJson(vsag::JsonType::Parse(param_str));
        REQUIRE(param->remap_term_ids == false);
    }

    SECTION("parse true") {
        SINDIDefaultParam dp;
        dp.remap_term_ids = true;
        auto param_str = generate_sindi_param(dp);
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(param_str);
        REQUIRE(param->remap_term_ids == true);
    }

    SECTION("parse false") {
        SINDIDefaultParam dp;
        dp.remap_term_ids = false;
        auto param_str = generate_sindi_param(dp);
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(param_str);
        REQUIRE(param->remap_term_ids == false);
    }

    SECTION("round-trip: FromJson -> ToJson -> FromJson") {
        SINDIDefaultParam dp;
        dp.remap_term_ids = true;
        auto param_str = generate_sindi_param(dp);
        auto param1 = std::make_shared<vsag::SINDIParameter>();
        param1->FromString(param_str);

        auto json2 = param1->ToJson();
        auto param2 = std::make_shared<vsag::SINDIParameter>();
        param2->FromJson(json2);
        REQUIRE(param2->remap_term_ids == true);
    }
}

TEST_CASE("SINDI DMQ shared codebook threshold Parameter", "[ut][SINDIParameter]") {
    SECTION("default is 1024 when not specified") {
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(
            R"({"term_id_limit":1000,"window_size":50000,"rerank_type":"dmq8","use_reorder":true})");
        REQUIRE(param->dmq_shared_codebook_threshold == 1024);
        REQUIRE(param->ToJson()[SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD].GetInt() == 1024);
    }

    SECTION("zero disables sharing") {
        SINDIDefaultParam default_param;
        default_param.dmq_shared_codebook_threshold = 0;
        auto param = std::make_shared<vsag::SINDIParameter>();
        param->FromString(generate_sindi_param(default_param));
        REQUIRE(param->dmq_shared_codebook_threshold == 0);
    }

    SECTION("negative values are rejected") {
        SINDIDefaultParam default_param;
        default_param.dmq_shared_codebook_threshold = -1;
        auto param = std::make_shared<vsag::SINDIParameter>();
        REQUIRE_THROWS(param->FromString(generate_sindi_param(default_param)));
    }
}

TEST_CASE("SINDI build term prune parameters", "[ut][SINDIParameter]") {
    IndexCommonParam common;
    auto defaults = std::dynamic_pointer_cast<SINDIParameter>(
        SINDI::CheckAndMappingExternalParam(JsonType::Parse("{}"), common));
    REQUIRE(defaults->term_prune_ratio == 0.0F);
    REQUIRE(defaults->term_retain_threshold == 0);
    auto configured = std::dynamic_pointer_cast<SINDIParameter>(SINDI::CheckAndMappingExternalParam(
        JsonType::Parse(R"({"term_prune_ratio":0.5,"term_retain_threshold":2})"), common));
    SINDIParameter restored;
    restored.FromJson(configured->ToJson());
    REQUIRE(restored.term_prune_ratio == 0.5F);
    REQUIRE(restored.term_retain_threshold == 2);
    REQUIRE(configured->CheckCompatibility(std::make_shared<SINDIParameter>(restored)));
    REQUIRE_FALSE(defaults->CheckCompatibility(configured));
    for (const auto* invalid : {R"({"term_prune_ratio":-0.1})",
                                R"({"term_prune_ratio":1})",
                                R"({"term_retain_threshold":-1})",
                                R"({"term_retain_threshold":1.5})"}) {
        REQUIRE_THROWS(SINDI::CheckAndMappingExternalParam(JsonType::Parse(invalid), common));
    }
}

TEST_CASE("SINDI worker parameters require bounded JSON integers", "[ut][SINDIParameter]") {
    for (const auto* key : {"window_parallelism"}) {
        for (const auto* value : {"1.5",
                                  "1.0",
                                  "1e100",
                                  "\"2\"",
                                  "true",
                                  "null",
                                  "[]",
                                  "{}",
                                  "-1",
                                  "0",
                                  "-9223372036854775808",
                                  "9223372036854775807",
                                  "9223372036854775808",
                                  "18446744073709551615",
                                  "18446744073709551616"}) {
            CAPTURE(key, value);
            SINDISearchParameter parameter;
            std::string payload("{\"sindi\":{\"");
            payload.append(key).append("\":").append(value).append("}}");
            REQUIRE_THROWS_AS(parameter.FromJson(JsonType::Parse(payload)), VsagException);
        }
        auto json = JsonType::Parse("{\"sindi\":{}}");
        json["sindi"][key].SetInt(1);
        SINDISearchParameter parameter;
        REQUIRE_NOTHROW(parameter.FromJson(json));
    }
    SINDISearchParameter maximum;
    REQUIRE_NOTHROW(maximum.FromJson(
        JsonType::Parse(R"({"sindi":{"window_parallelism":16,"parallel_n_candidate_ratio":1}})")));
    REQUIRE(maximum.window_parallelism == 16);
    REQUIRE(maximum.parallel_n_candidate_ratio == 1);
    REQUIRE_NOTHROW(maximum.FromJson(JsonType::Parse(R"({"sindi":{"profile_cpu":true}})")));
    REQUIRE(maximum.profile_cpu);
    REQUIRE(maximum.ToJson()[INDEX_SINDI]["profile_cpu"].GetBool());
    REQUIRE_THROWS(maximum.FromJson(JsonType::Parse(R"({"sindi":{"profile_cpu":"true"}})")));
    REQUIRE_THROWS(maximum.FromJson(JsonType::Parse(
        R"({"sindi":{"window_parallelism":2,"parallel_n_candidate_ratio":1,"worker_n_candidate":100}})")));
}

TEST_CASE("SINDI defaults candidate capacity to twice the final budget", "[ut][SINDIParameter]") {
    SINDISearchParameter parameter;
    REQUIRE(parameter.parallel_n_candidate_ratio == 2.0);
    parameter.FromJson(JsonType::Parse(R"({"sindi":{}})"));
    // Library default is zero: the search uses max(n_candidate, topk).
    // Embedding applications may explicitly configure a larger candidate pool.
    REQUIRE(parameter.n_candidate == 0);
    SINDISearchParameter library_default;
    library_default.FromJson(parameter.ToJson());
    REQUIRE(library_default.n_candidate == 0);
    for (auto slots : {1, 4}) {
        auto json = JsonType::Parse(R"({"sindi":{"n_candidate":100}})");
        json[INDEX_SINDI]["window_parallelism"].SetInt(slots);
        parameter.FromJson(json);
        REQUIRE(parameter.window_parallelism == slots);
        REQUIRE(parameter.parallel_n_candidate_ratio == 2.0);
        REQUIRE(parameter.n_candidate == 100);
        SINDISearchParameter restored;
        restored.FromJson(parameter.ToJson());
        REQUIRE(restored.parallel_n_candidate_ratio == 2.0);
        REQUIRE(restored.window_parallelism == slots);
        for (double ratio : {1.0, 1.5, 4.0}) {
            json[INDEX_SINDI]["parallel_n_candidate_ratio"].SetDouble(ratio);
            parameter.FromJson(json);
            REQUIRE(parameter.parallel_n_candidate_ratio == ratio);
            restored.FromJson(parameter.ToJson());
            REQUIRE(restored.parallel_n_candidate_ratio == ratio);
        }
        parameter.FromJson(JsonType::Parse(R"({"sindi":{}})"));
        REQUIRE(parameter.parallel_n_candidate_ratio == 2.0);
        REQUIRE(parameter.window_parallelism == 1);
    }
    for (const auto* invalid : {"0", "0.99", "-1", "1e309", "null", "true", "\"2\""}) {
        REQUIRE_THROWS(parameter.FromJson(JsonType::Parse(
            std::string(R"({"sindi":{"parallel_n_candidate_ratio":)") + invalid + "}}")));
    }
}

TEST_CASE("SINDI rejects removed execution controls for every slot count", "[ut][SINDIParameter]") {
    for (auto slots : {1, 4}) {
        for (const auto* key :
             {"worker_n_candidate", "window_scheduler", "filter_callback_limit_weight"}) {
            auto json = JsonType::Parse(R"({"sindi":{}})");
            json[INDEX_SINDI]["window_parallelism"].SetInt(slots);
            json[INDEX_SINDI][key].SetInt(1);
            SINDISearchParameter parameter;
            REQUIRE_THROWS_AS(parameter.FromJson(json), VsagException);
        }
    }
}

TEST_CASE("Sparse search options survive a fresh JSON round-trip", "[ut][SINDIParameter]") {
    const auto input = JsonType::Parse(
        R"({"sindi":{"parallelism":3,"timeout_ms":9007199254740993,"factor":1.25,
                     "enable_reorder":false}})");
    SINDISearchParameter original;
    original.FromJson(input);
    const auto serialized = original.ToJson();
    REQUIRE(serialized[INDEX_SINDI]["timeout_ms"].GetInt() == 9007199254740993LL);
    SINDISearchParameter restored;
    restored.FromJson(serialized);
    REQUIRE(restored.parallel_search_thread_count == 3);
    REQUIRE(restored.enable_time_record);
    REQUIRE(restored.timeout_ms == original.timeout_ms);
    REQUIRE(restored.topk_factor == 1.25F);
    REQUIRE_FALSE(restored.enable_reorder);
}

TEST_CASE("sindi rejects misspelled sparse search parameters", "[ut][SINDIParameter]") {
    vsag::SINDISearchParameter params;
    REQUIRE_THROWS(params.FromJson(vsag::JsonType::Parse(R"({"sindi":{"n_canddiate":32}})")));
    params.FromJson(vsag::JsonType::Parse(R"({"sindi":{"n_candidate":32},"threshold":0.5})"));
    REQUIRE(params.n_candidate == 32);
}

TEST_CASE("SINDI legacy load flags survive parameter serialization", "[ut][SINDIParameter]") {
    for (bool without_footer : {false, true}) {
        for (bool without_buffer : {false, true}) {
            CAPTURE(without_footer, without_buffer);
            vsag::JsonType input;
            input[vsag::SPARSE_DESERIALIZE_WITHOUT_FOOTER].SetBool(without_footer);
            input[vsag::SPARSE_DESERIALIZE_WITHOUT_BUFFER].SetBool(without_buffer);
            vsag::SINDIParameter original;
            original.FromJson(input);
            const auto json = original.ToJson();
            REQUIRE(json.Contains(vsag::SPARSE_DESERIALIZE_WITHOUT_FOOTER) == without_footer);
            REQUIRE(json.Contains(vsag::SPARSE_DESERIALIZE_WITHOUT_BUFFER) == without_buffer);
            vsag::SINDIParameter restored;
            restored.FromJson(json);
            REQUIRE(restored.deserialize_without_footer == without_footer);
            REQUIRE(restored.deserialize_without_buffer == without_buffer);
        }
    }
}
