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
#include <functional>
#include <string>
#include <vector>

#include "search_session_fixture.h"
#include "vsag/search_session.h"

using namespace search_session_test;

namespace {
// Simulates an external implementation compiled without the internal provider interface.
class ExternalSessionIndex final : public vsag::Index {
public:
    tl::expected<std::vector<int64_t>, vsag::Error>
    Build(const vsag::DatasetPtr&) override {
        return std::vector<int64_t>{};
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    KnnSearch(const vsag::DatasetPtr&,
              int64_t,
              const std::string&,
              vsag::BitsetPtr) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    KnnSearch(const vsag::DatasetPtr&,
              int64_t,
              const std::string&,
              const std::function<bool(int64_t)>&) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    RangeSearch(const vsag::DatasetPtr&, float, const std::string&, int64_t) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    RangeSearch(const vsag::DatasetPtr&, float, const std::string&, vsag::BitsetPtr, int64_t)
        const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::DatasetPtr, vsag::Error>
    RangeSearch(const vsag::DatasetPtr&,
                float,
                const std::string&,
                const std::function<bool(int64_t)>&,
                int64_t) const override {
        return vsag::Dataset::Make();
    }
    tl::expected<vsag::BinarySet, vsag::Error>
    Serialize() const override {
        return vsag::BinarySet{};
    }
    tl::expected<void, vsag::Error>
    Deserialize(const vsag::BinarySet&) override {
        return {};
    }
    tl::expected<void, vsag::Error>
    Deserialize(const vsag::ReaderSet&) override {
        return {};
    }
    int64_t
    GetNumElements() const override {
        return 0;
    }
    uint64_t
    GetMemoryUsage() const override {
        return 0;
    }
};
}  // namespace

TEST_CASE("Search session nonvirtual dispatch rejects external indexes without provider",
          "[ut][ft][search_session]") {
    ExternalSessionIndex implementation;
    const vsag::Index& index = implementation;
    float value = 0;
    auto query = MakeSessionQuery(value);
    auto require_unsupported = [](const auto& opened) {
        REQUIRE_FALSE(opened.has_value());
        REQUIRE(opened.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    };
    {
        INFO("OpenSearchSession(query)");
        require_unsupported(index.OpenSearchSession(query));
    }
    {
        INFO("OpenSearchSession(query, page_size, params)");
        require_unsupported(index.OpenSearchSession(query, 4, kSearch));
    }
}
