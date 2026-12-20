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
#include <catch2/generators/catch_generators.hpp>

#include "borrow_dense_base_rows.h"
#include "index/hgraph/rabitq_test_fixture.h"

TEST_CASE("HGraph RaBitQ Split Build then batched Add", "[ft][rabitq_split][hgraph]") {
    using namespace fixtures;
    constexpr int64_t dim = 128;
    constexpr uint64_t base_count = 240;
    constexpr uint64_t initial_count = base_count / 2;
    const std::string metric = "l2";

    const auto reload_params =
        HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, "memory_io", "", 3, 5, true);
    auto param_json = vsag::JsonType::Parse(reload_params);
    param_json["index_param"]["store_raw_vector"].SetBool(true);
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param_json.Dump(), true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);

    const auto initial = BorrowDenseBaseRows(dataset->base_, 0, initial_count);
    const auto added =
        BorrowDenseBaseRows(dataset->base_, initial_count, base_count - initial_count);

    auto build_result = index->Build(initial);
    REQUIRE(build_result.has_value());
    REQUIRE(build_result.value().empty());
    auto add_result = index->Add(added);
    REQUIRE(add_result.has_value());
    REQUIRE(add_result.value().empty());
    REQUIRE(index->GetNumElements() == base_count);
    REQUIRE_NOTHROW(index->GetStats());
    TestIndex::TestKnnSearch(index, dataset, kSplitSearchParam, 0.1F, true);

    auto reloaded = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, reload_params, true);
    TestIndex::TestSerializeFile(index, reloaded, dataset, kSplitSearchParam, true);
}

TEST_CASE("HGraph RaBitQ Split rejects unsupported non-empty Add", "[ft][rabitq_split][hgraph]") {
    using namespace fixtures;
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 64;
    constexpr uint64_t initial_count = base_count / 2;
    const std::string metric = "l2";

    auto param =
        HGraphRaBitQSplitTestIndex::GenerateBuildParam(metric, dim, "memory_io", "", 3, 5, true);
    auto index = TestIndex::TestFactory(HGraphRaBitQSplitTestIndex::name, param, true);
    auto dataset = HGraphRaBitQSplitTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);

    const auto initial = BorrowDenseBaseRows(dataset->base_, 0, initial_count);
    const auto added =
        BorrowDenseBaseRows(dataset->base_, initial_count, base_count - initial_count);

    auto build_result = index->Build(initial);
    REQUIRE(build_result.has_value());
    auto add_result = index->Add(added);
    REQUIRE_FALSE(add_result.has_value());
    REQUIRE(index->GetNumElements() == initial_count);
}
