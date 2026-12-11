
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

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <string>

#include "algorithm/simq/simq.h"
#include "simq_test_fixture.h"
#include "vsag/vsag.h"

using namespace vsag;
using namespace fixtures::simq;

TEST_CASE("SIMQ rejects unsupported common parameters", "[simq][parameter]") {
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    SECTION("datatype") {
        common_param.data_type_ = DataTypes::DATA_TYPE_INT8;
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType(), common_param),
                          VsagException);
    }

    SECTION("metric") {
        common_param.metric_ = MetricType::METRIC_TYPE_L2SQR;
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType(), common_param),
                          VsagException);
    }
}

TEST_CASE("SIMQParameter: build centroid updates are opt-in and survive JSON round-trip",
          "[simq][parameter]") {
    IndexCommonParam common;
    common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = SIMQ_DIM;

    const auto default_param = SIMQ::CheckAndMappingExternalParam(
        JsonType::Parse(R"({"base_io_type":"memory_io"})"), common);
    REQUIRE(not default_param->ToJson()["enable_build_centroid_updates"].GetBool());

    const auto enabled = SIMQ::CheckAndMappingExternalParam(
        JsonType::Parse(R"({"base_io_type":"memory_io","enable_build_centroid_updates":true})"),
        common);
    SIMQParameter restored;
    restored.FromJson(enabled->ToJson());
    REQUIRE(restored.enable_build_centroid_updates);
}

TEST_CASE("SIMQParameter: support_duplicate JSON round-trip", "[simq][parameter]") {
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = SIMQ_DIM;

    const auto check_round_trip =
        [](const JsonType& serialized, bool expected_support, bool expected_deduplication) {
            SIMQParameter restored;
            // Preload opposite values so this tests restoring both fields, not defaults.
            restored.support_duplicate = not serialized["support_duplicate"].GetBool();
            restored.deduplicate_storage = not serialized["deduplicate_storage"].GetBool();
            restored.FromJson(serialized);
            auto out = restored.ToJson();
            REQUIRE(restored.support_duplicate == serialized["support_duplicate"].GetBool());
            REQUIRE(restored.deduplicate_storage == serialized["deduplicate_storage"].GetBool());
            REQUIRE(out["support_duplicate"].GetBool() == expected_support);
            REQUIRE(out["deduplicate_storage"].GetBool() == expected_deduplication);
        };

    SECTION("default both false") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_default"}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        REQUIRE_NOTHROW(param->ToJson());
        const auto serialized = param->ToJson();
        check_round_trip(serialized, false, false);
    }

    SECTION("support_duplicate=true round-trip") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_sd", "support_duplicate": true}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        const auto serialized = param->ToJson();
        check_round_trip(serialized, true, false);
    }

    SECTION("both true round-trip") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_both", "support_duplicate": true, "deduplicate_storage": true}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        const auto serialized = param->ToJson();
        check_round_trip(serialized, true, true);
    }

    SECTION("support_duplicate=false explicit round-trip") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rt_sd_false", "support_duplicate": false, "deduplicate_storage": false}})");
        auto param = SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param);
        const auto serialized = param->ToJson();
        check_round_trip(serialized, false, false);
    }
}

TEST_CASE("SIMQParameter: deduplicate_storage without support_duplicate is rejected",
          "[simq][parameter]") {
    IndexCommonParam common_param;
    common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = SIMQ_DIM;

    SECTION("deduplicate_storage=true alone") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rej_ds", "deduplicate_storage": true}})");
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param),
                          VsagException);
    }

    SECTION("deduplicate_storage=true with support_duplicate=false") {
        std::string json = fmt::format(
            R"({{"base_io_type": "memory_io", "base_file_path": "/tmp/simq_rej_both", "support_duplicate": false, "deduplicate_storage": true}})");
        REQUIRE_THROWS_AS(SIMQ::CheckAndMappingExternalParam(JsonType::Parse(json), common_param),
                          VsagException);
    }
}

TEST_CASE("SIMQ: Factory creates index with support_duplicate", "[simq][parameter][build]") {
    TempFile tmp;
    const auto build_parameters = [&](const char* flag) {
        return fmt::format(
            R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{"base_io_type":"async_io","base_file_path":"{}","{}":true}}}})",
            SIMQ_DIM,
            tmp.path,
            flag);
    };

    SECTION("Factory accepts support_duplicate=true in parameter") {
        auto ds = generate_dataset();
        auto build_param = build_parameters("support_duplicate");
        auto r = vsag::Factory::CreateIndex("simq", build_param);
        REQUIRE(r.has_value());
        auto index = r.value();
        auto build_result = index->Build(ds.base_dataset);
        REQUIRE(build_result.has_value());
        // This is a build smoke test; the serialization test below checks graph wiring.
        REQUIRE(index->GetNumElements() == static_cast<int64_t>(BASE_DOCS));
    }

    SECTION("Factory rejects deduplicate_storage=true alone") {
        auto build_param = build_parameters("deduplicate_storage");
        auto r = vsag::Factory::CreateIndex("simq", build_param);
        REQUIRE(not r.has_value());
        // Verify the rejection is the intended guard, not a generic parse error.
        REQUIRE(r.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(r.error().message.find("deduplicate_storage requires support_duplicate") !=
                std::string::npos);
    }
}
