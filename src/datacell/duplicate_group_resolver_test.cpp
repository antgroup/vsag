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

#include "duplicate_group_resolver.h"

#include <catch2/catch_test_macros.hpp>
#include <memory>

#include "compressed_graph_datacell_parameter.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "unittest.h"
using namespace vsag;

namespace {

GraphInterfacePtr
make_graph(const std::shared_ptr<Allocator>& allocator, bool support_duplicate) {
    IndexCommonParam common_param;
    common_param.dim_ = 32;
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<CompressedGraphDatacellParameter>();
    graph_param->support_duplicate_ = support_duplicate;
    return GraphInterface::MakeInstance(graph_param, common_param);
}

}  // namespace

TEST_CASE("DuplicateGroupResolver resolves duplicate groups", "[ut][DuplicateGroupResolver]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();

    SECTION("singleton resolves to itself") {
        auto graph = make_graph(allocator, true);
        DuplicateGroupResolver resolver(graph.get(), allocator.get());
        REQUIRE(resolver.Resolve(3) == 3);
        REQUIRE(resolver.Resolve(3) == 3);
    }

    SECTION("group members resolve to the minimum member") {
        auto graph = make_graph(allocator, true);
        graph->SetDuplicateId(5, 2);
        graph->SetDuplicateId(5, 9);
        graph->SetDuplicateId(5, 7);

        DuplicateGroupResolver resolver(graph.get(), allocator.get());
        for (InnerIdType id = 0; id < 12; ++id) {
            REQUIRE(resolver.Resolve(id) == graph->GetGroupId(id));
        }
        for (const auto id : {2, 5, 7, 9}) {
            REQUIRE(resolver.Resolve(id) == 2);
        }
    }

    SECTION("graph without duplicate tracker resolves to itself") {
        auto graph = make_graph(allocator, false);
        DuplicateGroupResolver resolver(graph.get(), allocator.get());
        REQUIRE(resolver.Resolve(0) == 0);
        REQUIRE(resolver.Resolve(4) == 4);
    }
}
