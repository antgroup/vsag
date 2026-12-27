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

#pragma once

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <vector>

#include "vsag/dataset.h"
#include "vsag/factory.h"
#include "vsag/filter.h"
#include "vsag/index.h"
#include "vsag/index_features.h"
#include "vsag/iterator_context.h"
#include "vsag/search_session.h"

namespace search_session_test {
inline constexpr int64_t kCount = 128;
inline constexpr int64_t kBatch = 8;
inline constexpr float kBeforeFirstVector = -0.25F;

constexpr int64_t
SessionLabelForRow(int64_t row) {
    return 1000 + 3 * row;
}
inline constexpr const char* kSearch =
    R"({"hgraph":{"ef_search":128,"parallelism":1,"brute_force_threshold":0.0}})";

inline vsag::IndexPtr
make_session_index(bool populate = true, int64_t count = kCount) {
    // These lifecycle tests require full pages from the one-dimensional fixture.
    // Parallel insertion can leave a smaller reachable component in the bottom graph.
    auto created = vsag::Factory::CreateIndex("hgraph", R"({
        "dtype":"float32", "metric_type":"l2", "dim":1,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,
        "ef_construction":128,"use_reorder":false,"build_thread_count":1}
    })");
    REQUIRE(created.has_value());
    auto index = created.value();
    if (populate) {
        std::vector<float> vectors(count);
        std::vector<int64_t> ids(count);
        for (int64_t i = 0; i < count; ++i) {
            vectors[i] = static_cast<float>(i);
            // Exercise external labels rather than internal graph offsets.
            ids[i] = SessionLabelForRow(i);
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(count)
            ->Dim(1)
            ->Ids(ids.data())
            ->Float32Vectors(vectors.data())
            ->Owner(false);
        auto built = index->Build(base);
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CONTINUE_SEARCH_SESSION));
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_KNN_ITERATOR_FILTER_SEARCH));
    }
    return index;
}

inline vsag::DatasetPtr
MakeSessionQuery(float& value) {
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(&value)->Owner(false);
    return query;
}

inline void
RequireSamePage(const vsag::DatasetPtr& actual, const vsag::DatasetPtr& expected) {
    REQUIRE(actual != nullptr);
    REQUIRE(expected != nullptr);
    REQUIRE(actual->GetDim() == expected->GetDim());
    for (int64_t i = 0; i < actual->GetDim(); ++i) {
        REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
        REQUIRE(std::abs(actual->GetDistances()[i] - expected->GetDistances()[i]) <=
                1e-5F * std::max(1.0F, std::abs(expected->GetDistances()[i])));
    }
}

class SessionFilter : public vsag::Filter {
public:
    explicit SessionFilter(bool accept) : accept_(accept) {
    }
    bool
    CheckValid(int64_t) const override {
        return accept_;
    }
    bool
    CheckValid(const char*) const override {
        return accept_;
    }
    float
    ValidRatio() const override {
        return accept_ ? 1.0F : 0.0F;
    }

    void
    SetAccept(bool accept) {
        accept_ = accept;
    }

private:
    bool accept_;
};

// Own even an updated legacy context if a REQUIRE unwinds the test.
struct LegacyContext {
    vsag::IteratorContext* value{nullptr};
    ~LegacyContext() {
        delete value;
    }
};

inline void
RequireEmptyPage(const vsag::SearchSession& session, const vsag::DatasetPtr& page, bool has_more) {
    REQUIRE(page != nullptr);
    REQUIRE(page->GetDim() == 0);
    REQUIRE(session.HasMore() == has_more);
}

}  // namespace search_session_test
