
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

#include <catch2/catch_test_macros.hpp>

#include "block_size_limit_guard.h"
#include "framework/daily_test_plan.h"
#include "sindi_test_fixture.h"

TEST_CASE_PERSISTENT_FIXTURE(fixtures::SINDITestIndex,
                             "SINDI Serialize File",
                             "[ft][serialize][sindi]") {
    fixtures::SINDIParam param;
    param.v2 = DAILY_GENERATE(false, true);
    CAPTURE(param.v2);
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
    const fixtures::BlockSizeLimitGuard block_size_guard(size);
    const std::string name = param.Name();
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
