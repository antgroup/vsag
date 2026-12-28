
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

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <future>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "index/bruteforce/bruteforce_tracking_allocator.h"
#include "vsag/vsag.h"

namespace {
constexpr auto HARD = vsag::RemoveMode::FORCE_REMOVE;
constexpr auto SEARCH = R"({"sindi":{"n_candidate":10,"query_prune_ratio":0.0}})";

std::string
params(const std::string& options) {
    return R"({"dtype":"sparse","dim":16,"metric_type":"ip","index_param":{
        "enable_hard_remove":true,"window_size":10000,"doc_prune_ratio":0.0,)" +
           options + "}}";
}

struct Rows {
    explicit Rows(uint32_t n) : labels(n), terms(n), values(n, 1.0F), vectors(n) {
        for (uint32_t i = 0; i < n; ++i) {
            labels[i] = static_cast<int64_t>(i) - 1;
            terms[i] = (i % 4) + 1;
            vectors[i] = {1, &terms[i], &values[i]};
        }
    }
    vsag::DatasetPtr
    Data(uint32_t i, uint32_t n = 1) {
        return vsag::Dataset::Make()
            ->NumElements(n)
            ->Dim(16)
            ->Ids(labels.data() + i)
            ->SparseVectors(vectors.data() + i)
            ->Owner(false);
    }
    std::vector<int64_t> labels;
    std::vector<uint32_t> terms;
    std::vector<float> values;
    std::vector<vsag::SparseVector> vectors;
};
}  // namespace

TEST_CASE("SINDI hard remove keeps physical slots consistent", "[ft][sindi][hard_remove]") {
    for (const auto* config :
         {R"("use_reorder":false)",
          R"("use_reorder":true)",
          R"("use_reorder":true,"rerank_type":"fp16","use_quantization":"fp16")",
          R"("use_quantization":true,"remap_term_ids":true,"term_id_limit":4)"}) {
        CAPTURE(config);
        auto create = [&] { return vsag::Factory::CreateIndex("sindi", params(config)).value(); };
        auto index = create();
        Rows rows(4);
        rows.values[3] = 0.0F;
        REQUIRE(index->Build(rows.Data(0, 4)).value().empty());
        REQUIRE(index->Remove({0, 0, 99}, HARD).value() == 1);
        REQUIRE(index->Remove(0, HARD).value() == 0);
        REQUIRE(index->Remove(1).value() == 1);
        REQUIRE(index->GetNumElements() == 2);
        REQUIRE(index->GetNumberRemoved() == 1);
        REQUIRE(index->ExportIDs().value()->GetNumElements() == 2);
        REQUIRE_FALSE(index->CheckIdExist(0));
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        auto loaded = vsag::Index::Load(stream);
        REQUIRE(loaded.has_value());
        REQUIRE(loaded.value()->GetNumElements() == 2);
        auto restored = create();
        REQUIRE(restored->Deserialize(index->Serialize().value()).has_value());
        for (const auto& copy : {restored, loaded.value()}) {
            REQUIRE(copy->GetNumberRemoved() == 1);
            REQUIRE(copy->Remove(1, HARD).value() == 1);
            REQUIRE(copy->GetNumberRemoved() == 0);
            Rows fresh(2);
            fresh.labels = {100, 101};
            fresh.terms[0] = 15;
            fresh.terms[1] = 16;
            REQUIRE(copy->Add(fresh.Data(0, 2)).value().empty());
            REQUIRE(copy->GetNumElements() == 4);
            auto old = copy->KnnSearch(rows.Data(1), 1, SEARCH);
            REQUIRE(old.has_value());
            REQUIRE(old.value()->GetDim() == 0);
            auto result = copy->KnnSearch(fresh.Data(0), 1, SEARCH).value();
            REQUIRE(result->GetDim() == 1);
            REQUIRE(result->GetIds()[0] == 100);
            REQUIRE(copy->CalcDistanceById(fresh.Data(0), 100).value() == 0.0F);
            REQUIRE(copy->GetRawVectorByIds(fresh.labels.data(), 1)
                        .value()
                        ->GetSparseVectors()[0]
                        .ids_[0] == 15);
            REQUIRE(copy->Remove(100).value() == 1);
            fresh.terms[0] = 16;
            REQUIRE(copy->Add(fresh.Data(0)).value().empty());
            REQUIRE(copy->GetNumberRemoved() == 0);
            REQUIRE(copy->UpdateId(-1, 0).value());
            REQUIRE(copy->Remove({0, 2, 100, 101}, HARD).value() == 4);
            REQUIRE(copy->GetNumElements() == 0);
            REQUIRE(copy->Add(rows.Data(0)).value().empty());
            REQUIRE(copy->Remove(-1, HARD).value() == 1);
        }
    }
}

TEST_CASE("SINDI hard remove crosses windows and reuses storage", "[ft][sindi][hard_remove]") {
    Rows rows(10005);
    TrackingAllocator allocator;
    auto index =
        vsag::Factory::CreateIndex("sindi", params(R"("use_reorder":true)"), &allocator).value();
    REQUIRE(index->Build(rows.Data(0, 10005)).value().empty());
    allocator.SetAllocationLimit(allocator.AllocatedBytes());
    REQUIRE_FALSE(index->Remove(0, HARD).has_value());
    allocator.SetAllocationLimit(UINT64_MAX);
    REQUIRE(index->CheckIdExist(0));
    REQUIRE(index->GetNumElements() == 10005);
    const std::vector<int64_t> remove(rows.labels.begin() + 9900, rows.labels.end());
    uint64_t steady = 0;
    for (uint32_t i = 0; i < 100; ++i) {
        REQUIRE(index->Remove(remove, HARD).value() == remove.size());
        REQUIRE(index->GetNumElements() == 9900);
        REQUIRE(index->Add(rows.Data(9900, 105)).value().empty());
        if (i == 5) {
            steady = allocator.AllocatedBytes();
        }
        if (i > 5) {
            REQUIRE(allocator.AllocatedBytes() <= steady + 4096);
        }
    }
    REQUIRE(index->GetNumElements() == 10005);
}

TEST_CASE("SINDI hard remove serializes slot reuse against readers", "[ft][sindi][hard_remove]") {
    auto index = vsag::Factory::CreateIndex("sindi", params(R"("use_reorder":true)")).value();
    Rows rows(3);
    REQUIRE(index->Build(rows.Data(0, 2)).value().empty());
    std::atomic<bool> done{false};
    auto reader = std::async(std::launch::async, [&] {
        do {
            auto hit = index->KnnSearch(rows.Data(0), 1, SEARCH);
            if (!hit || (hit.value()->GetDim() && hit.value()->GetIds()[0] != -1)) {
                return __LINE__;
            }
            auto data = index->GetRawVectorByIds(rows.labels.data(), 1);
            if (data && data.value()->GetSparseVectors()[0].ids_[0] != 1) {
                return __LINE__;
            }
            if (!index->Serialize().has_value()) {
                return __LINE__;
            }
        } while (!done.load());
        return 0;
    });
    bool success = true;
    for (uint32_t i = 0; i < 200 && success; ++i) {
        auto from = i % 2 != 0 ? 2 : 0;
        success = index->Remove(rows.labels[from], HARD).value_or(0) == 1 &&
                  index->Add(rows.Data(2 - from)).has_value();
    }
    done = true;
    REQUIRE(reader.get() == 0);
    REQUIRE(success);
}

TEST_CASE("SINDI hard remove rejects incompatible modes and restores all marked slots",
          "[ft][sindi][hard_remove]") {
    for (const auto* options : {R"("immutable":true)",
                                R"("use_reorder":true,"rerank_type":"dmq8")",
                                R"("deserialize_without_footer":true)"}) {
        REQUIRE_FALSE(vsag::Factory::CreateIndex("sindi", params(options)).has_value());
    }
    auto create = [] {
        return vsag::Factory::CreateIndex("sindi", params(R"("use_reorder":true)")).value();
    };
    Rows rows(3);
    auto index = create();
    std::string host = "example";
    int64_t date = 123;
    REQUIRE_FALSE(index->Build(rows.Data(0)->StringMetadata("host", &host)).has_value());
    REQUIRE_FALSE(index->Add(rows.Data(0)->Int64Metadata("publish_time_stamp", &date)).has_value());
    REQUIRE(index->Build(rows.Data(0, 3)).value().empty());
    REQUIRE(index->Remove(rows.labels).value() == 3);
    std::stringstream out;
    REQUIRE(index->SerializeStreaming(out).has_value());
    auto restored = vsag::Index::Load(out).value();
    REQUIRE(restored->GetNumElements() == 0);
    REQUIRE(restored->GetNumberRemoved() == 3);
    REQUIRE(restored->Remove(rows.labels, HARD).value() == 3);
    REQUIRE(restored->Add(rows.Data(0, 3)).value().empty());
    auto binary = restored->Serialize().value();
    auto broken = binary.Get("sindi");
    broken.data[0] ^= 1;
    auto clean = create();
    REQUIRE_FALSE(clean->Deserialize(binary).has_value());
    REQUIRE(clean->GetNumElements() == 0);
    REQUIRE(clean->Add(rows.Data(0, 3)).value().empty());
}

TEST_CASE("SINDI hard removal preserves ordering, pruned rows, filters and wide labels",
          "[ft][sindi][hard_remove]") {
    Rows rows(8);
    for (uint32_t i = 0; i < rows.labels.size(); ++i) {
        rows.labels[i] = (int64_t{1} << 42) + i;
        rows.terms[i] = 7;
        rows.values[i] = static_cast<float>(i + 1);
    }
    for (bool reorder : {false, true}) {
        auto index = vsag::Factory::CreateIndex(
                         "sindi",
                         params(std::string(R"("term_prune_ratio":0.25,"use_reorder":)") +
                                (reorder ? "true" : "false")))
                         .value();
        REQUIRE(index->Build(rows.Data(0, 6)).value().empty());
        REQUIRE(index->Remove({rows.labels[0], rows.labels[3], rows.labels[5]}, HARD).value() == 3);
        REQUIRE(index->Add(rows.Data(6, 2)).value().empty());
        auto best =
            index
                ->KnnSearch(
                    rows.Data(0),
                    1,
                    R"({"sindi":{"n_candidate":1,"term_retain_threshold":1,"query_prune_ratio":0.0}})")
                .value();
        REQUIRE(best->GetDim() == 1);
        REQUIRE(best->GetIds()[0] == rows.labels[7]);
        auto result = index->RangeSearch(rows.Data(0), 1.0F, SEARCH).value();
        REQUIRE(result->GetDim() == 4);
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            REQUIRE(index->CheckIdExist(result->GetIds()[i]));
        }
        auto dist = index->CalcDistancesById(rows.Data(0), rows.labels.data(), 8).value();
        REQUIRE_FALSE(dist->GetValids()[0]);
        REQUIRE_FALSE(dist->GetValids()[5]);
        REQUIRE(dist->GetValids()[7]);
        REQUIRE(dist->GetDistances()[7] == -7.0F);
        auto filtered =
            index
                ->KnnSearch(
                    rows.Data(0), 1, SEARCH, std::function<bool(int64_t)>([&](int64_t label) {
                        return label == rows.labels[7];
                    }))
                .value();
        REQUIRE(filtered->GetDim() == 1);
        REQUIRE(filtered->GetIds()[0] == rows.labels[6]);
    }
}

TEST_CASE("SINDI partial slot writes roll back on allocator failure", "[ft][sindi][hard_remove]") {
    struct FailingAllocator final : TrackingAllocator {
        int64_t remaining{-1};
        void*
        Allocate(uint64_t size) override {
            if (remaining == 0) {
                remaining = -1;
                return nullptr;
            }
            if (remaining > 0) {
                --remaining;
            }
            return TrackingAllocator::Allocate(size);
        }
    };
    Rows rows(5);
    rows.terms[4] = 123;
    for (bool remove : {true, false}) {
        bool completed = false;
        for (int64_t n = 0; n < 128 && !completed; ++n) {
            CAPTURE(remove, n);
            FailingAllocator allocator;
            auto index =
                vsag::Factory::CreateIndex(
                    "sindi", params(R"("remap_term_ids":true,"use_reorder":true)"), &allocator)
                    .value();
            REQUIRE(index->Build(rows.Data(0, 3)).value().empty());
            REQUIRE(index->Remove(0).value() == 1);
            allocator.remaining = n;
            completed = remove ? index->Remove({-1, 0}, HARD).has_value()
                               : index->Add(rows.Data(1, 4)).has_value();
            allocator.remaining = -1;
            if (!completed) {
                REQUIRE(index->GetNumElements() == 2);
                REQUIRE(index->GetNumberRemoved() == 1);
                REQUIRE(index->CheckIdExist(-1));
                REQUIRE_FALSE(index->CheckIdExist(0));
                REQUIRE_FALSE(index->CheckIdExist(3));
                REQUIRE(index->CalcDistanceById(rows.Data(0), -1).value() == 0.0F);
                REQUIRE(index->Remove({-1, 0, 1}, HARD).value() == 3);
                REQUIRE(index->Add(rows.Data(0, 5)).value().empty());
            }
        }
        REQUIRE(completed);
    }
}

TEST_CASE("SINDI hard remove rejects writes inside search callbacks", "[ft][sindi][hard_remove]") {
    auto index = vsag::Factory::CreateIndex("sindi", params(R"("use_reorder":false)")).value();
    Rows rows(2);
    REQUIRE(index->Build(rows.Data(0, 2)).value().empty());
    bool rejected = false;
    const std::function<bool(int64_t)> filter = [&](int64_t id) {
        rejected = !index->Remove(id, HARD).has_value();
        return false;
    };
    REQUIRE(index->KnnSearch(rows.Data(0), 1, SEARCH, filter).value()->GetDim() == 1);
    REQUIRE(rejected);
    REQUIRE(index->Remove(-1, HARD).value() == 1);
}

TEST_CASE("SINDI hard remove matches exact top-k through changing term distributions",
          "[ft][sindi][hard_remove]") {
    constexpr uint32_t n = 128;
    for (bool reorder : {false, true}) {
        auto index = vsag::Factory::CreateIndex(
                         "sindi",
                         params(std::string(R"("remap_term_ids":true,"use_reorder":)") +
                                (reorder ? "true" : "false")))
                         .value();
        std::mt19937 rng(42);
        Rows rows(n);
        Rows query(1);
        std::array<uint32_t, 8> terms{1, 2, 3, 4, 5, 6, 7, 8};
        std::array<float, 8> weights{1, 2, 3, 4, 5, 6, 7, 8};
        query.vectors[0] = {8, terms.data(), weights.data()};
        std::array<std::array<uint32_t, 3>, n> ids{};
        std::array<std::array<float, 3>, n> values{};
        auto generate = [&](uint32_t i) {
            ids[i] = {
                1, static_cast<uint32_t>(2 + rng() % 3), static_cast<uint32_t>(5 + rng() % 4)};
            // The low bits of the score make every rank unique.
            values[i] = {static_cast<float>(i + 1),
                         static_cast<float>(n * (1 + rng() % 30)),
                         static_cast<float>(n * (1 + rng() % 30))};
            rows.vectors[i] = {3, ids[i].data(), values[i].data()};
        };
        for (uint32_t i = 0; i < n; ++i) {
            generate(i);
        }
        REQUIRE(index->Build(rows.Data(0, n)).value().empty());
        for (uint32_t round = 1; round <= 100; ++round) {
            const uint32_t count = round % 10 == 0 ? 123 : 1 + rng() % 32;
            const uint32_t start = rng() % (n - count + 1);
            std::vector<int64_t> removed(rows.labels.begin() + start,
                                         rows.labels.begin() + start + count);
            REQUIRE(index->Remove(removed, HARD).value() == count);
            for (uint32_t i = start; i < start + count; ++i) {
                rows.labels[i] = round * n + i;
                generate(i);
            }
            REQUIRE(index->Add(rows.Data(start, count)).value().empty());
            std::vector<std::pair<float, int64_t>> exact;
            for (uint32_t i = 0; i < n; ++i) {
                float score = 0;
                for (uint32_t j = 0; j < 3; ++j) {
                    score += weights[ids[i][j] - 1] * values[i][j];
                }
                exact.emplace_back(1.0F - score, rows.labels[i]);
            }
            std::sort(exact.begin(), exact.end());
            constexpr auto maxscore =
                R"({"sindi":{"algorithm":"maxscore","n_candidate":10,"query_prune_ratio":0.0}})";
            for (const auto* mode : {SEARCH, maxscore}) {
                auto hit = index->KnnSearch(query.Data(0), 10, mode).value();
                REQUIRE(hit->GetDim() == 10);
                for (int i = 0; i < 10; ++i) {
                    REQUIRE(hit->GetIds()[i] == exact[i].second);
                    REQUIRE(hit->GetDistances()[i] == exact[i].first);
                }
            }
        }
    }
}

TEST_CASE("SINDI recycles a completely empty window across snapshots", "[ft][sindi][hard_remove]") {
    Rows rows(10002);
    auto create = [] {
        return vsag::Factory::CreateIndex("sindi", params(R"("use_quantization":"fp16")")).value();
    };
    auto index = create();
    REQUIRE(index->Build(rows.Data(0, 10002)).value().empty());
    const std::vector<int64_t> first(rows.labels.begin(), rows.labels.begin() + 10000);
    REQUIRE(index->Remove(first, HARD).value() == first.size());
    auto restored = create();
    REQUIRE(restored->Deserialize(index->Serialize().value()).has_value());
    auto hit = restored->KnnSearch(rows.Data(0), 1, SEARCH).value();
    REQUIRE(hit->GetDim() == 1);
    REQUIRE(hit->GetIds()[0] == rows.labels[10000]);
    REQUIRE(restored->Add(rows.Data(0, 10000)).value().empty());
    REQUIRE(restored->GetNumElements() == 10002);
    REQUIRE(restored->SetImmutable().has_value());
    REQUIRE_FALSE(restored->Remove(first, HARD).has_value());
    REQUIRE_FALSE(restored->Add(rows.Data(0)).has_value());
    REQUIRE(restored->GetNumElements() == 10002);
}

TEST_CASE("SINDI dictionary exhaustion rolls back appended rows", "[ft][sindi][hard_remove]") {
    Rows rows(5);
    auto index =
        vsag::Factory::CreateIndex("sindi", params(R"("term_id_limit":3,"remap_term_ids":true)"))
            .value();
    REQUIRE(index->Build(rows.Data(0, 2)).value().empty());
    REQUIRE_FALSE(index->Add(rows.Data(2, 2)).has_value());
    REQUIRE_FALSE(index->CheckIdExist(rows.labels[2]));
    REQUIRE(index->GetNumElements() == 2);
    REQUIRE(index->Remove(rows.labels[0], HARD).value() == 1);
    REQUIRE(index->Add(rows.Data(2, 2)).value().empty());
    REQUIRE(index->KnnSearch(rows.Data(0), 1, SEARCH).value()->GetDim() == 0);
    REQUIRE(index->KnnSearch(rows.Data(2), 1, SEARCH).value()->GetIds()[0] == rows.labels[2]);
}
