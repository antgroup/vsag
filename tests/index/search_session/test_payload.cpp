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
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "search_session_fixture.h"
#include "search_session_statistics.h"
#include "vsag/search_session.h"

using namespace search_session_test;

namespace {
class NativeEvenFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t label) const override {
        return label % 2 == 0;
    }
    bool
    CheckValid(const char* extra) const override {
        return static_cast<uint8_t>(extra[0]) % 2 == 0;
    }
    float
    ValidRatio() const override {
        return 0.5F;
    }
};

constexpr int64_t kPayloadBytes = 1;
constexpr int64_t kPayloadFirstLabel = 1000;
constexpr uint64_t kPayloadSearchEf = 8;

std::string
PayloadSearchParameters(bool filter_by_payload) {
    return SessionSearchParameters(
        kPayloadSearchEf,
        vsag::JsonType::Parse(filter_by_payload ? R"({"hgraph":{"use_extra_info_filter":true}})"
                                                : "{}"));
}

vsag::DatasetPtr
MakePayloadBase(const std::vector<float>& vectors,
                const std::vector<int64_t>& labels,
                const char* payload) {
    return vsag::Dataset::Make()
        ->NumElements(labels.size())
        ->Dim(1)
        ->Ids(labels.data())
        ->Float32Vectors(vectors.data())
        ->ExtraInfos(payload)
        ->ExtraInfoSize(kPayloadBytes)
        ->Owner(false);
}

vsag::IndexPtr
MakePayloadIndex(bool support_duplicate) {
    auto build = vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2","dim":1,
        "index_param":{"base_quantization_type":"fp32","use_reorder":false,
        "max_degree":16,"ef_construction":128}})");
    build["extra_info_size"].SetUint64(kPayloadBytes);
    if (support_duplicate) {
        build["index_param"]["support_duplicate"].SetBool(true);
    }
    auto made = vsag::Factory::CreateIndex("hgraph", build.Dump());
    REQUIRE(made.has_value());
    return made.value();
}

int64_t
RequirePayloadRow(int64_t label, int64_t row_count) {
    REQUIRE(label >= kPayloadFirstLabel);
    const auto row = label - kPayloadFirstLabel;
    REQUIRE(row < row_count);
    return row;
}
}  // namespace

TEST_CASE("HGraph native session preserves label and extra-info filtering and bytes",
          "[ut][hgraph][search_session]") {
    NativeEvenFilter byte_filter;
    for (uint64_t byte = 0; byte < 256; ++byte) {
        const auto extra = static_cast<uint8_t>(byte);
        REQUIRE(byte_filter.CheckValid(reinterpret_cast<const char*>(&extra)) == (byte % 2 == 0));
    }
    constexpr int64_t page_size = 4;
    auto index = MakePayloadIndex(/*support_duplicate=*/false);
    std::vector<float> data(kCount);
    std::vector<int64_t> labels(kCount);
    std::vector<uint8_t> extra(kCount);
    for (int64_t i = 0; i < kCount; ++i) {
        data[i] = static_cast<float>(i);
        labels[i] = kPayloadFirstLabel + i;
        extra[i] = static_cast<uint8_t>(128 + i % 100);
    }
    auto base = MakePayloadBase(data, labels, reinterpret_cast<const char*>(extra.data()));
    REQUIRE(index->Build(base).has_value());
    float value = kBeforeFirstVector;
    auto query = MakeSessionQuery(value);
    auto filter = std::make_shared<NativeEvenFilter>();
    auto label_session = index->OpenSearchSession(
        query, page_size, PayloadSearchParameters(/*filter_by_payload=*/false), filter);
    auto extra_session = index->OpenSearchSession(
        query, page_size, PayloadSearchParameters(/*filter_by_payload=*/true), filter);
    REQUIRE(label_session.has_value());
    REQUIRE(extra_session.has_value());
    index.reset();
    vsag::DatasetPtr retained;
    for (uint64_t call = 0; call < 3; ++call) {
        CAPTURE(call);
        auto a = label_session.value()->Next(page_size);
        auto b = extra_session.value()->Next(page_size);
        REQUIRE(a.has_value());
        REQUIRE(b.has_value());
        REQUIRE(a.value()->GetDim() <= page_size);
        REQUIRE(a.value()->GetDim() > 0);
        RequireSamePage(a.value(), b.value());
        REQUIRE(b.value()->GetExtraInfoSize() == kPayloadBytes);
        for (int64_t i = 0; i < b.value()->GetDim(); ++i) {
            const auto label = b.value()->GetIds()[i];
            CAPTURE(i, label);
            REQUIRE(label % 2 == 0);
            const auto row = RequirePayloadRow(label, kCount);
            REQUIRE(static_cast<uint8_t>(b.value()->GetExtraInfos()[i]) == extra[row]);
        }
        retained = b.value();
    }
    const char saved = retained->GetExtraInfos()[0];
    label_session.value().reset();
    extra_session.value().reset();
    REQUIRE(retained->GetExtraInfos()[0] == saved);
}

TEST_CASE("HGraph native session ordinary duplicate labels preserve extra info",
          "[ut][hgraph][search_session]") {
    constexpr int64_t count = 32;
    constexpr int64_t filtered_count = count / 2;
    constexpr int64_t page_size = 3;
    constexpr float duplicate_coordinate = 1.0F;
    auto index = MakePayloadIndex(/*support_duplicate=*/true);
    std::vector<float> data(count, duplicate_coordinate);
    std::vector<int64_t> labels(count);
    std::vector<char> extra(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = kPayloadFirstLabel + i;
        extra[i] = static_cast<char>(i);
    }
    auto base = MakePayloadBase(data, labels, extra.data());
    REQUIRE(index->Build(base).has_value());
    float value = 0;
    auto opened = index->OpenSearchSession(MakeSessionQuery(value),
                                           page_size,
                                           PayloadSearchParameters(/*filter_by_payload=*/true),
                                           std::make_shared<NativeEvenFilter>());
    REQUIRE(opened.has_value());
    std::set<int64_t> seen;
    while (opened.value()->HasMore()) {
        auto page = opened.value()->Next(page_size);
        REQUIRE(page.has_value());
        if (page.value()->GetDim() == 0) {
            break;  // Current filter is exhausted, but rejected aliases remain available.
        }
        for (int64_t i = 0; i < page.value()->GetDim(); ++i) {
            const auto label = page.value()->GetIds()[i];
            REQUIRE(seen.insert(label).second);
            REQUIRE(label % 2 == 0);
            const auto row = RequirePayloadRow(label, count);
            REQUIRE(page.value()->GetExtraInfos()[i] == extra[row]);
            REQUIRE(page.value()->GetDistances()[i] == 1.0F);
        }
    }
    REQUIRE(seen.size() == filtered_count);
    REQUIRE(opened.value()->HasMore());
    auto remaining = opened.value()->Next(vsag::SearchSessionNextOptions{count, kSearch, nullptr});
    REQUIRE(remaining.has_value());
    REQUIRE(remaining.value()->GetDim() == count - filtered_count);
    REQUIRE(SessionCounter(remaining.value(), "round_scored") == 0);
    REQUIRE(SessionCounter(remaining.value(), "round_expanded") == 0);
    for (int64_t i = 0; i < remaining.value()->GetDim(); ++i) {
        const auto label = remaining.value()->GetIds()[i];
        REQUIRE(seen.insert(label).second);
        REQUIRE(label % 2 == 1);
        const auto row = RequirePayloadRow(label, count);
        REQUIRE(remaining.value()->GetExtraInfos()[i] == extra[row]);
    }
    REQUIRE_FALSE(opened.value()->HasMore());
}
