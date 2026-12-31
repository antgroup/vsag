// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_tiered.h"

#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <nlohmann/json.hpp>
#include <numeric>
#include <sstream>
#include <type_traits>

#include "allocator/memory_record_allocator.h"
#include "impl/allocator/safe_allocator.h"
#include "tiered_snapshot.h"
#include "unittest.h"
#include "vsag/vsag.h"

namespace vsag {
namespace {
using Json = nlohmann::json;
constexpr auto PARAMS = R"({"dtype":"sparse","metric_type":"ip","dim":1024,
 "index_param":{"head_size":1,"middle_end":2,"window_size":4096}})";

struct CountingFilter final : Filter {
    bool
    CheckValid(int64_t id) const override {
        ++calls;
        return id != 42;
    }
    mutable uint32_t calls{0};
};

DatasetPtr
dataset(SparseVector* rows, int64_t n = 1, int64_t* ids = nullptr) {
    return Dataset::Make()->Dim(1024)->NumElements(n)->SparseVectors(rows)->Ids(ids)->Owner(false);
}

TEST_CASE("Tiered sparse search combines disjoint postings", "[ut][SindiTiered]") {
    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    // Term 9 seeds row 0. The middle of term 9 scores row 1.
    // Row 2 wins only after the forward contribution of term 9.
    uint32_t terms[] = {9, 11, UINT32_MAX};
    uint32_t unsorted[] = {UINT32_MAX, 9};
    float a[] = {1.0F};
    float b[] = {0.75F, 0.5F};
    float c[] = {1.0F, 0.5F};
    float w[] = {1.0F, 1.0F, 1.0F};
    SparseVector docs[] = {{1, terms, a}, {2, terms, b}, {2, unsorted, c}};
    int64_t labels[] = {902, 17, 42};
    auto base = dataset(docs, 3, labels);
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == 3);
    REQUIRE(index->GetMemoryUsage() > 0);
    REQUIRE(!index->Build(base).has_value());
    SparseVector v{3, terms, w};
    auto q = dataset(&v);
    const std::string search = R"({"sindi_tiered":{"n_candidate":3}})";
    auto all = index->KnnSearch(q, 5, search).value();
    REQUIRE(all->GetDim() == 3);
    REQUIRE(all->GetIds()[0] == 42);
    REQUIRE(all->GetIds()[1] == 17);
    REQUIRE(all->GetIds()[2] == 902);
    REQUIRE(std::fabs(all->GetDistances()[0] + 0.5F) < 1e-5F);
    REQUIRE(std::fabs(all->GetDistances()[1] + 0.25F) < 1e-5F);
    REQUIRE(index->KnnSearch(q, 1, search).value()->GetIds()[0] == 42);
    auto filter = std::make_shared<CountingFilter>();
    auto kept = index->KnnSearch(q, 2, search, filter).value();
    REQUIRE(kept->GetDim() == 2);
    REQUIRE(kept->GetIds()[0] == 17);
    REQUIRE(kept->GetIds()[1] == 902);
    REQUIRE(filter->calls == 3);
    filter->calls = 0;
    auto limited =
        index->KnnSearch(q, 3, R"({"sindi_tiered":{"filter_callback_limit":1}})", filter).value();
    REQUIRE(filter->calls == 1);
    REQUIRE(limited->GetDim() == 1);
    REQUIRE(limited->GetIds()[0] == 902);
    REQUIRE(!index->Add(base).has_value());
    REQUIRE(!index->Serialize().has_value());
    REQUIRE(!index->RangeSearch(q, 0.5F, search).has_value());
    REQUIRE(!index->KnnSearch(q, 1, R"({"sindi_tiered":{"n_candidate":0}})").has_value());
    REQUIRE(!index->KnnSearch(q, 1, R"({"sindi_tiered":{"unknown":2}})").has_value());
    REQUIRE(!index->KnnSearch(q, 0, "{}").has_value());
    REQUIRE(!index->KnnSearch(base, 1, "{}").has_value());
    REQUIRE(
        !index->KnnSearch(q, 1, R"({"sindi_tiered":{"filter_callback_limit":-1}})").has_value());
    uint32_t miss = 53;
    v.len_ = 1;
    v.ids_ = &miss;
    REQUIRE(index->KnnSearch(q, 1, search).value()->GetDim() == 0);
}

TEST_CASE("Tiered search handles null result allocations", "[ut][SindiTiered]") {
    struct ResultAllocator final : fixtures::MemoryRecordAllocator {
        void*
        Allocate(uint64_t size) override {
            return size == reject_bytes ? nullptr : MemoryRecordAllocator::Allocate(size);
        }
        uint64_t reject_bytes{0};
    } allocator;

    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    uint32_t term = 9;
    float weight = 1.0F;
    int64_t id = 17;
    SparseVector row{1, &term, &weight};
    REQUIRE(index->Build(dataset(&row, 1, &id)).has_value());

    const std::string params = "{}";
    SearchParam search(false, params, nullptr, &allocator);
    // A single hit needs one ID and one distance. Reject each array separately.
    allocator.reject_bytes = GENERATE(sizeof(int64_t), sizeof(float));
    CAPTURE(allocator.reject_bytes);
    auto result = index->KnnSearch(dataset(&row), 1, search);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == ErrorType::NO_ENOUGH_MEMORY);
    REQUIRE(allocator.GetCurrentMemory() == 0);

    ++term;
    REQUIRE(index->KnnSearch(dataset(&row), 1, search).value()->GetDim() == 0);
}

TEST_CASE("Tiered sparse search keeps row and window boundaries", "[ut][SindiTiered]") {
    const auto width = GENERATE(4096U, 8192U);
    auto params = nlohmann::json::parse(PARAMS);
    params["index_param"] = {{"window_size", width}, {"head_size", 3}, {"middle_end", 4}};
    auto index = Factory::CreateIndex("sindi_tiered", params.dump()).value();
    std::vector<SparseVector> docs(2 * width + 1);
    std::vector<int64_t> labels(docs.size());
    std::iota(labels.begin(), labels.end(), int64_t(1) << 34);
    uint32_t term = 17;
    float val = 1.0F;
    docs[0] = docs[width - 1] = docs[2ULL * width] = SparseVector{1, &term, &val};
    REQUIRE(index->Build(dataset(docs.data(), docs.size(), labels.data())).has_value());
    auto result = index->KnnSearch(dataset(docs.data()), 2, "{}").value();
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == labels[0]);
    REQUIRE(result->GetIds()[1] == labels[width - 1]);
    auto selected =
        index
            ->KnnSearch(
                dataset(docs.data()), 1, "{}", std::function<bool(int64_t)>([&](int64_t id) {
                    return id != labels.back();
                }))
            .value();
    REQUIRE(selected->GetDim() == 1);
    REQUIRE(selected->GetIds()[0] == labels.back());
}

TEST_CASE("Tiered sparse index rejects invalid input without publishing a partial build",
          "[ut][SindiTiered]") {
    const std::string prefix = R"({"dtype":"sparse","metric_type":"ip","dim":1024,"index_param":)";
    for (const auto* bad : {R"({"window_size":123})",
                            R"({"head_size":0})",
                            R"({"middle_end":1})",
                            R"({"min_weight":2})",
                            R"({"tail_threshold":-1})",
                            R"({"unknown":1})"}) {
        REQUIRE(!Factory::CreateIndex("sindi_tiered", prefix + bad + "}").has_value());
    }
    REQUIRE(
        !Factory::CreateIndex("sindi_tiered", R"({"dtype":"sparse","metric_type":"l2","dim":1024})")
             .has_value());
    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    uint32_t ids[] = {8, 8};
    float values[] = {1, 2};
    SparseVector rows[] = {{2, ids, values}, {1, ids, values}};
    int64_t labels[] = {9, 10};
    auto base = dataset(rows, 2, labels);
    REQUIRE(!index->Build(base).has_value());
    ids[1] = 7;
    values[1] = -1;
    REQUIRE(!index->Build(base).has_value());
    values[1] = 1;
    labels[1] = 9;
    REQUIRE(!index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == 0);
    labels[1] = 10;
    REQUIRE(index->Build(base).has_value());
    values[0] = std::numeric_limits<float>::infinity();
    REQUIRE(!index->KnnSearch(dataset(rows), 1, "{}").has_value());
}

TEST_CASE("Tiered candidate cutoff preserves ties across a full shortlist", "[ut][SindiTiered]") {
    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    std::vector<SparseVector> docs(20);
    std::vector<int64_t> labels(docs.size());
    std::iota(labels.begin(), labels.end(), 123);
    std::array<std::array<uint32_t, 2>, 20> ids{};
    float values[] = {1.0F, 0.5F};
    std::array<uint32_t, 21> terms{};
    std::iota(terms.begin(), terms.end(), 0U);
    std::array<float, 21> weights;
    weights.fill(1);
    for (uint32_t i = 0; i < 20; i++) {
        ids[i] = {i + 1, 0};
        docs[i] = {2, ids[i].data(), values};
    }
    index->Build(dataset(docs.data(), 20, labels.data())).value();
    SparseVector q{21, terms.data(), weights.data()};
    auto got = index->KnnSearch(dataset(&q), 3, R"({"sindi_tiered":{"n_candidate":5}})").value();
    REQUIRE(got->GetDim() == 3);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(got->GetIds()[i] == labels[i]);
        REQUIRE(std::fabs(got->GetDistances()[i] + 0.5F) < 1e-5F);
    }
}

TEST_CASE("Tiered search resets rows first seeded in a later window", "[ut][SindiTiered]") {
    auto index = Factory::CreateIndex("sindi_tiered", PARAMS).value();
    // Local row 1 only gets a middle posting in window 0. Its score must not
    // contribute to the first head hit at the same offset in window 1.
    std::vector<SparseVector> docs(4098);
    std::vector<int64_t> labels(docs.size());
    std::iota(labels.begin(), labels.end(), 101);
    uint32_t terms[] = {3, 8};
    float weights[] = {1.0F, 0.75F, 0.5F};
    docs[0] = SparseVector{1, terms, weights};
    docs[1] = SparseVector{1, terms, weights + 1};
    docs[4097] = SparseVector{1, terms + 1, weights + 2};
    REQUIRE(index->Build(dataset(docs.data(), docs.size(), labels.data())).has_value());
    float query_weights[] = {1.0F, 1.0F};
    SparseVector q{2, terms, query_weights};
    const auto result = index->KnnSearch(dataset(&q), 3, "{}").value();
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == labels[0]);
    REQUIRE(result->GetIds()[1] == labels[4097]);
    REQUIRE(result->GetDistances()[0] == 0.0F);
    REQUIRE(result->GetDistances()[1] == 0.5F);
}

auto
make_tiered(const nlohmann::json& options) {
    nlohmann::json params{
        {"dtype", "sparse"}, {"metric_type", "ip"}, {"dim", 1024}, {"index_param", options}};
    return Factory::CreateIndex("sindi_tiered", params.dump());
}

TEST_CASE("Tiered disk postings share the memory scoring path", "[ut][SindiTiered]") {
    fixtures::TempDir dir("tiered_terms");
    const auto path = dir.GenerateRandomFile(false);
    Json opts{{"head_size", 1}, {"middle_end", 2}, {"window_size", 4096}};
    uint32_t terms[]{9, 11, UINT32_MAX};
    uint32_t unsorted[]{UINT32_MAX, 9};
    float weights[]{1, 0.75F, 0.5F};
    SparseVector docs[] = {{1, terms, weights}, {2, terms, weights + 1}, {2, unsorted, weights}};
    int64_t ids[]{902, 17, 42};
    auto base = dataset(docs, 3, ids);
    auto memory = make_tiered(opts).value();
    REQUIRE(memory->Build(base).has_value());
    opts["term_io"] = {{"type", "async_io"}, {"file_path", path}};
    auto disk = make_tiered(opts).value();
    REQUIRE(disk->Build(base).has_value());
    const auto stats = Json::parse(disk->GetStats());
    REQUIRE(stats["blocks"] == Json::parse(memory->GetStats())["blocks"]);
    REQUIRE(stats["blocks"][0]["tail"] == 1);
    REQUIRE(stats["term_disk_bytes"] == 14);
    REQUIRE(std::filesystem::file_size(path) == 14);
    REQUIRE(memory->GetMemoryUsage() == disk->GetMemoryUsage() + 14);

    SparseVector v{3, terms, weights};
    auto q = dataset(&v);
    auto search = [&](const IndexPtr& index) {
        return index->KnnSearch(q, 3, R"({"n_candidate":3})").value();
    };
    const auto expected = search(memory);
    REQUIRE(expected->GetDim() == 3);
    std::vector<std::future<DatasetPtr>> results;
    for (int i = 0; i < 4; ++i) {
        results.push_back(std::async(std::launch::async, search, disk));
    }
    for (auto& result : results) {
        const auto actual = result.get();
        REQUIRE(actual->GetDim() == expected->GetDim());
        for (int i = 0; i < 3; ++i) {
            REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
            REQUIRE(actual->GetDistances()[i] == expected->GetDistances()[i]);
        }
    }
    uint32_t miss = 99;
    SparseVector other{1, &miss, weights};
    REQUIRE(disk->KnnSearch(dataset(&other), 1, "{}").value()->GetDim() == 0);
    std::filesystem::resize_file(path, 0);
    REQUIRE_FALSE(disk->KnnSearch(q, 3, "{}").has_value());
}

TEST_CASE("Tiered snapshots keep postings portable across term backends", "[ut][SindiTiered]") {
    const bool adaptive = GENERATE(true, false);
    fixtures::TempDir dir("tiered_term_snapshot");
    Json opts{{"adaptive", adaptive}, {"term_io", {{"type", "memory_io"}}}};
    if (!adaptive) {
        opts["head_size"] = 1;
        opts["middle_end"] = 2;
        opts["use_reorder"] = true;
        opts["rerank_io"] = {{"type", "memory_io"}};
    }
    uint32_t terms[]{7, 13};
    float weights[]{3, 2, 1};
    SparseVector docs[] = {{2, terms, weights}, {2, terms, weights + 1}, {1, terms, weights + 2}};
    int64_t ids[]{7, 13, 19};
    auto memory = make_tiered(opts).value();
    REQUIRE(memory->Build(dataset(docs, 3, ids)).has_value());
    auto file = opts;
    file["term_io"] = {{"type", "async_io"}, {"file_path", dir.GenerateRandomFile(false)}};
    auto disk = make_tiered(file).value();
    std::stringstream original;
    REQUIRE(memory->Serialize(original).has_value());
    REQUIRE(disk->Deserialize(original).has_value());
    std::stringstream saved;
    REQUIRE(disk->Serialize(saved).has_value());
    REQUIRE(saved.str() == original.str());
    auto copy = make_tiered(opts).value();
    REQUIRE(copy->Deserialize(saved).has_value());
    const auto q = dataset(docs);
    const auto search = R"({"rerank_candidates":0})";
    auto expected = memory->KnnSearch(q, 1, search).value();
    REQUIRE(expected->GetDim() == 1);
    REQUIRE(std::fabs(expected->GetDistances()[0] + 12.0F) < 1e-5F);
    for (const auto& index : {disk, copy}) {
        auto result = index->KnnSearch(q, 1, search).value();
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == 7);
        REQUIRE(result->GetDistances()[0] == expected->GetDistances()[0]);
    }
    if (adaptive) {
        file["memory_budget"] = disk->GetMemoryUsage();
        file["term_io"]["file_path"] = dir.GenerateRandomFile(false);
        auto tight = make_tiered(file).value();
        REQUIRE(tight->Deserialize(memory->Serialize().value()).has_value());
        opts["memory_budget"] = disk->GetMemoryUsage();
        REQUIRE_FALSE(
            make_tiered(opts).value()->Deserialize(disk->Serialize().value()).has_value());
    }
}

TEST_CASE("Tiered rejects invalid or shared posting storage", "[ut][SindiTiered]") {
    for (const auto& io : {Json{{"type", "async_io"}},
                           Json{{"type", "buffer_io"}},
                           Json{{"type", "async_io"}, {"file_path", ""}},
                           Json{{"type", "memory_io"}, {"file_path", "unused"}}}) {
        REQUIRE_FALSE(make_tiered({{"term_io", io}}).has_value());
    }
    const Json io{{"type", "async_io"}, {"file_path", "same"}};
    REQUIRE_FALSE(
        make_tiered({{"term_io", io}, {"use_reorder", true}, {"rerank_io", io}}).has_value());
}

TEST_CASE("Tiered disk blocks use independent posting offsets", "[ut][SindiTiered]") {
    fixtures::TempDir dir("tiered_blocks");
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto io = std::make_shared<AsyncIO>(dir.GenerateRandomFile(false), allocator.get());
    tiered::Config config;
    config.window_size = 4096;
    config.head_size = 1;
    config.middle_end = 2;
    tiered::Scratch work;
    for (uint32_t row : {0U, 4096U}) {
        const uint64_t list[] = {tiered::Term::Pack(7, row, 1.0F),
                                 tiered::Term::Pack(7, row + 1, 0.5F)};
        tiered::Postings p;
        p.Construct({{7, 2, list}}, 4098, config, 0);
        p.Offload(io);
        tiered::Snapshot::Restore(p, 4098, config);
        uint32_t id = 7;
        float weight = 1;
        uint64_t limit = 100;
        p.Search({1, &id, &weight}, 1, 1, limit, [](uint32_t) { return true; }, work);
        REQUIRE(work.hits.size() == 1);
        REQUIRE(work.hits.front().row == row);
    }
    REQUIRE(io->Size() == 12);
}

TEST_CASE("Tiered compact build preserves sorted postings and snapshots", "[ut][SindiTiered]") {
    const auto threads = GENERATE(1, 3);
    const auto width = GENERATE(4096, 8192);
    const bool hard_budget = GENERATE(false, true);
    CAPTURE(threads, width, hard_budget);
    constexpr uint32_t rows = 17011;
    std::vector<SparseVector> docs(rows);
    std::vector<int64_t> labels(rows);
    std::iota(labels.begin(), labels.end(), int64_t(1) << 36);
    // 0 and UINT32_MAX collide in the radix. Break equal-weight ties by row,
    // including rows spanning multiple windows and one zero-only row.
    std::array<uint32_t, 4> ids{UINT32_MAX, 42, 0, 4097};
    std::vector<std::array<float, 4>> values(rows);
    for (uint32_t i = 1; i < rows; ++i) {
        values[i] = {1.0F, static_cast<float>(i % 19) / 19, 0.0001F, (i % 3 != 0) ? 65504.F : 0.F};
        docs[i] = {4, ids.data(), values[i].data()};
    }
    docs[0] = {4, ids.data(), values.front().data()};
    docs[1] = {};
    auto data = dataset(docs.data(), rows, labels.data());
    Json params = {{"adaptive", true}, {"window_size", width}, {"build_thread_count", threads}};
    if (hard_budget) {
        params["memory_budget"] = 345000;
    }
    auto ref = make_tiered(params).value();
    REQUIRE(ref->Build(data).has_value());
    params["low_memory_build"] = true;
    auto compact = make_tiered(params).value();
    REQUIRE(compact->Build(data).has_value());
    REQUIRE(ref->GetStats() == compact->GetStats());
    std::stringstream expected;
    std::stringstream actual;
    REQUIRE(ref->Serialize(expected).has_value());
    REQUIRE(compact->Serialize(actual).has_value());
    REQUIRE(expected.str() == actual.str());

    params.erase("low_memory_build");
    auto reloaded = make_tiered(params).value();
    REQUIRE(reloaded->Deserialize(actual).has_value());
    auto q = dataset(&docs.back());
    auto baseline = ref->KnnSearch(q, 10, "{}").value();
    for (const auto& idx : {compact, reloaded}) {
        auto r = idx->KnnSearch(q, 10, "{}").value();
        REQUIRE(r->GetDim() == baseline->GetDim());
        for (int64_t i = 0; i < r->GetDim(); ++i) {
            REQUIRE(r->GetIds()[i] == baseline->GetIds()[i]);
            REQUIRE(r->GetDistances()[i] == baseline->GetDistances()[i]);
        }
    }
}

TEST_CASE("Tiered compact manual build rejects invalid rows before publication",
          "[ut][SindiTiered]") {
    REQUIRE_FALSE(make_tiered({{"low_memory_build", 1}}).has_value());
    auto params = Json{{"head_size", 1}, {"middle_end", 2}, {"low_memory_build", true}};
    auto index = make_tiered(params).value();
    uint32_t term = UINT32_MAX;
    float weights[]{65536.F, 1.F, 1.F, 0.5F};
    int64_t labels[]{7, 9, 3, 11};
    SparseVector docs[] = {{1, &term, weights},
                           {1, &term, weights + 1},
                           {1, &term, weights + 2},
                           {1, nullptr, weights + 3}};
    auto data = dataset(docs, 4, labels);
    REQUIRE_FALSE(index->Build(data).has_value());
    REQUIRE(index->GetNumElements() == 0);
    docs[3].ids_ = &term;
    REQUIRE(index->Build(data).has_value());
    params["low_memory_build"] = false;
    auto normal = make_tiered(params).value();
    REQUIRE(normal->Build(data).has_value());
    REQUIRE(normal->GetStats() == index->GetStats());
    auto q = dataset(docs + 1);
    auto a = index->KnnSearch(q, 4, "{}").value();
    auto b = normal->KnnSearch(q, 4, "{}").value();
    REQUIRE(a->GetDim() == b->GetDim());
    for (int64_t i = 0; i < a->GetDim(); ++i) {
        REQUIRE(a->GetIds()[i] == b->GetIds()[i]);
        REQUIRE(a->GetDistances()[i] == b->GetDistances()[i]);
    }
}

TEST_CASE("Tiered outliers share the sorted head and survive reload", "[ut][SindiTiered]") {
    uint32_t term = 9;
    float weights[] = {1, 0x1p18F, 0.5F, 0x1p40F};
    SparseVector docs[] = {{1, &term, weights},
                           {1, &term, weights + 1},
                           {1, &term, weights + 2},
                           {1, &term, weights + 3}};
    int64_t ids[] = {17, 42, 55, 71};
    auto base = dataset(docs, 4, ids);
    auto options = Json{{"adaptive", true}, {"memory_budget", 1024}};
    options["low_memory_build"] = GENERATE(false, true);
    const auto index = make_tiered(options).value();
    REQUIRE(index->Build(base).has_value());
    REQUIRE(Json::parse(index->GetStats())["blocks"][0]["outliers"] == 2);
    const auto bytes = index->GetMemoryUsage();
    auto binary = index->Serialize().value();
    options["memory_budget"] = bytes;
    const auto restored = make_tiered(options).value();
    REQUIRE(restored->Deserialize(binary).has_value());
    REQUIRE(restored->GetMemoryUsage() == bytes);
    auto q = dataset(docs);
    for (const auto& candidate : {index, restored}) {
        auto full = candidate->KnnSearch(q, 4, "{}").value();
        REQUIRE(full->GetDim() == 4);
        REQUIRE(full->GetIds()[0] == 71);
        REQUIRE(full->GetIds()[1] == 42);
        REQUIRE(full->GetDistances()[1] == 1.0F - weights[1]);
        REQUIRE(full->GetIds()[2] == 17);
        REQUIRE(std::abs(full->GetDistances()[2]) < 1e-5F);
        auto f = std::make_shared<CountingFilter>();
        auto limited =
            candidate->KnnSearch(q, 4, R"({"sindi_tiered":{"filter_callback_limit":1}})", f)
                .value();
        REQUIRE(f->calls == 1);
        REQUIRE(limited->GetDim() == 1);
        REQUIRE(limited->GetIds()[0] == 17);
        auto filtered = candidate->KnnSearch(q, 4, R"({"threshold":-1})", f).value();
        REQUIRE(filtered->GetDim() == 1);
        REQUIRE(filtered->GetIds()[0] == 71);
    }
    REQUIRE(make_tiered(options).value()->Build(base).has_value());
    options["memory_budget"] = bytes - 1;
    REQUIRE(!make_tiered(options).value()->Build(base).has_value());
    REQUIRE(!make_tiered(options).value()->Deserialize(binary).has_value());
}

TEST_CASE("Tiered preserves ordinary 7-bit scores across windows", "[ut][SindiTiered]") {
    using namespace tiered;
    // A full logical block leaves seven bits per head weight. With one scale,
    // even the smallest nonzero code would outrank the second term's only hit.
    Config config;
    config.adaptive = true;
    const auto last = Postings::MAX_ROWS - 1;
    uint64_t first[] = {Term::PackCode(1, last, WeightProfile::Encode(0x1p20F)),
                        Term::PackCode(1, 8192, WeightProfile::Encode(256)),
                        Term::PackCode(1, 8191, WeightProfile::Encode(1))};
    uint64_t second = Term::PackCode(2, 0, WeightProfile::Encode(2));
    Postings postings;
    postings.Construct({{1, 3, first}, {2, 1, &second}}, Postings::MAX_ROWS, config, 4096);
    REQUIRE(postings.HasOutliers());
    uint32_t terms[] = {1, 2};
    float weights[] = {1, 1};
    Scratch work;
    uint64_t limit = 4;
    postings.Search({2, terms, weights}, 4, 4, limit, [](uint32_t) { return true; }, work);
    REQUIRE(work.hits.size() == 4);
    REQUIRE(work.hits[0].row == last);
    REQUIRE(work.hits[1].score == 256);
    REQUIRE(work.hits[2].row == 0);
    REQUIRE(work.hits[3].row == 8191);
    REQUIRE(std::abs(work.hits[3].score - 1.0F) < 1e-5F);
}

TEST_CASE("Tiered handles underflow of the ordinary head scale", "[ut][SindiTiered]") {
    uint32_t term = 3;
    float w[] = {0x1p-60F, 0x1p80F, 0x1p-80F};
    SparseVector docs[] = {{1, &term, w}, {1, &term, w + 1}};
    int64_t ids[] = {71, 19};
    auto index = make_tiered({{"adaptive", true}}).value();
    REQUIRE(index->Build(dataset(docs, 2, ids)).has_value());
    SparseVector query{1, &term, w + 2};
    auto hits = index->KnnSearch(dataset(&query), 2, "{}").value();
    REQUIRE(hits->GetDim() == 1);
    REQUIRE(hits->GetIds()[0] == 19);
    REQUIRE(hits->GetDistances()[0] == 0.0F);
}

TEST_CASE("Tiered snapshot checks each escaped weight", "[ut][SindiTiered]") {
    using namespace tiered;
    Config config;
    config.adaptive = true;
    uint64_t entries[] = {Term::PackCode(1, 0, WeightProfile::Encode(0x1p30F)),
                          Term::PackCode(1, 1, WeightProfile::Encode(1))};
    Postings postings;
    postings.Construct({{1, 2, entries}}, 2, config, 4096);
    REQUIRE_NOTHROW(Snapshot::Restore(postings, 2, config));
    auto corrupt = [&](auto& field) {
        if constexpr (std::is_same_v<decltype(field), std::vector<OutlierList>&>) {
            REQUIRE(field.size() == 1);
            SECTION("wrong offset") {
                field.front().start = 2;
            }
            SECTION("invalid segment") {
                field.front().segment = 0;
            }
        } else if constexpr (std::is_same_v<decltype(field), std::vector<uint16_t>&>) {
            if (!field.empty()) {
                SECTION("missing") {
                    field.clear();
                }
                SECTION("trailing") {
                    field.push_back(field.front());
                }
                SECTION("invalid weight") {
                    field.front() = GENERATE(0, 65535);
                }
            }
        }
    };
    Snapshot::Visit(corrupt, postings, true);
    REQUIRE_THROWS_AS(Snapshot::Restore(postings, 2, config), VsagException);
}

TEST_CASE("Tiered automatic energy target discounts detached peaks", "[ut][SindiTiered]") {
    tiered::WeightProfile profile;
    profile.Count(0x1p40F);
    profile.Count(0x1p18F);
    for (int i = 0; i < 100; ++i) {
        profile.Count(1.0F);
    }
    REQUIRE(profile.Threshold(4096) == tiered::WeightProfile::Encode(1.0F));
    REQUIRE(profile.Threshold(5) == tiered::WeightProfile::Encode(0x1p18F));
}

TEST_CASE("Tiered snapshot validates each head list independently", "[ut][SindiTiered]") {
    using tiered::Snapshot;
    using tiered::Term;
    tiered::Config config;
    config.window_size = 4096;
    const auto rows = config.window_size + 1;
    const uint64_t entries[] = {Term::Pack(1, 1, 1), Term::Pack(1, rows - 1, 1)};
    tiered::Postings postings;
    postings.Construct({{1, 2, entries}, {2, 2, entries}}, rows, config, 0);
    // A valid row sequence restarts in each list.
    REQUIRE_NOTHROW(Snapshot::Restore(postings, rows, config));
    // Change a single field through the visitor without relying on byte offsets.
    auto corrupt = [&](auto& field) {
        if constexpr (requires { field.front().term; }) {
            SECTION("invalid scale") {
                field.front().scale = GENERATE(-1.0F,
                                               std::numeric_limits<float>::infinity(),
                                               std::numeric_limits<float>::quiet_NaN());
            }
            SECTION("list extends past the postings") {
                field[1].start = UINT32_MAX;
            }
        } else if constexpr (std::is_same_v<decltype(field), std::vector<uint32_t>&>) {
            if (field.empty()) {
                return;  // No tail offsets in this layout.
            }
            REQUIRE(field.size() == 4);
            SECTION("decreasing rows") {
                std::swap(field[0], field[1]);
            }
            SECTION("same row with different quantized weights") {
                field[0] = field[1] - 1;
            }
        }
    };
    Snapshot::Visit(corrupt, postings);
    REQUIRE_THROWS_AS(Snapshot::Restore(postings, rows, config), VsagException);
}

TEST_CASE("Tiered snapshot rejects nonfinite segment parameters", "[ut][SindiTiered]") {
    using tiered::Snapshot;
    using tiered::Term;
    tiered::Config config;
    config.head_size = 1;
    config.middle_end = 2;
    const uint64_t entries[]{Term::Pack(1, 0, 1), Term::Pack(1, 1, 0.5F), Term::Pack(1, 2, 0.25F)};
    tiered::Postings postings;
    postings.Construct({{1, 3, entries}}, 3, config, 0);
    // Singleton middle and tail segments legitimately have zero scale.
    REQUIRE_NOTHROW(Snapshot::Restore(postings, 3, config));
    const auto invalid = GENERATE(std::numeric_limits<float>::quiet_NaN(),
                                  std::numeric_limits<float>::infinity(),
                                  -std::numeric_limits<float>::infinity());
    auto corrupt = [&](auto& field) {
        if constexpr (requires { field.front().tail_scale; }) {
            REQUIRE(field.size() == 1);
            auto& s = field.front();
            for (auto* param : {&s.scale, &s.bias, &s.tail_scale, &s.tail_bias}) {
                const auto saved = *param;
                *param = invalid;
                REQUIRE_THROWS_AS(Snapshot::Restore(postings, 3, config), VsagException);
                *param = saved;
            }
        }
    };
    Snapshot::Visit(corrupt, postings);
}

TEST_CASE("Tiered threshold is an inclusive final distance limit", "[ut][SindiTiered]") {
    auto index = make_tiered({{"head_size", 2}}).value();
    uint32_t term = 3;
    float weights[] = {0.5F, 0.25F, 1.0F};
    SparseVector docs[] = {{1, &term, weights}, {1, &term, weights + 1}};
    int64_t ids[] = {17, 42};
    REQUIRE(index->Build(dataset(docs, 2, ids)).has_value());
    SparseVector query{1, &term, weights + 2};
    const auto q = dataset(&query);
    const auto at = index->KnnSearch(q, 2, R"({"threshold":0.5,"sindi_tiered":{}})").value();
    REQUIRE(at->GetDim() == 1);
    REQUIRE(at->GetIds()[0] == 17);
    REQUIRE(at->GetDistances()[0] == 0.5F);
    REQUIRE(index->KnnSearch(q, 2, R"({"threshold":0})").value()->GetDim() == 0);
    REQUIRE(index->KnnSearch(q, 2, "{}").value()->GetDim() == 2);
    REQUIRE(!index->KnnSearch(q, 2, R"({"threshold":"0.5"})").has_value());
    REQUIRE(!index->KnnSearch(q, 2, R"({"sindi_tiered":{"threshold":1}})").has_value());
}

TEST_CASE("Tiered threshold skips nonfinite final distances before top-k", "[ut][SindiTiered]") {
    const bool rerank = GENERATE(false, true);
    Json opts = {{"use_reorder", rerank}};
    if (rerank) {
        opts["rerank_type"] = "fp32";
        opts["rerank_io"] = {{"type", "memory_io"}};
    }
    auto index = make_tiered(opts).value();
    uint32_t terms[] = {1, 2};
    float values[] = {0.125F, std::numeric_limits<float>::max()};
    SparseVector docs[] = {{2, terms, values}, {1, terms, values}};
    int64_t labels[] = {11, 12};
    REQUIRE(index->Build(dataset(docs, 2, labels)).has_value());
    float weights[] = {4, 2};
    SparseVector query{2, terms, weights};
    // With reranking, hide the overflowing term until the final scoring step.
    Json params = {{"threshold", 1}, {"sindi_tiered", {{"query_prune_ratio", rerank ? 0.5 : 0.0}}}};
    auto hits = index->KnnSearch(dataset(&query), 1, params.dump()).value();
    REQUIRE(hits->GetDim() == 1);
    REQUIRE(hits->GetIds()[0] == 12);
    REQUIRE(hits->GetDistances()[0] == 0.5F);
}

TEST_CASE("Tiered sort keys cover large weights without changing the term or row",
          "[ut][SindiTiered]") {
    using tiered::Term;
    constexpr auto row = tiered::Postings::MAX_ROWS - 1;
    constexpr float limit = 65535.0F / Term::SCALE;
    REQUIRE(Term::Weight(Term::Pack(0, row, Term::BREAK_WEIGHT)) == Term::BREAK_CODE);
    uint64_t previous = UINT64_MAX;
    for (float w : {0.0F,
                    0.038F,
                    limit,
                    std::nextafter(limit, 16.0F),
                    16.0F,
                    63.999F,
                    64.0F,
                    128.0F,
                    65504.0F,
                    65536.0F,
                    std::numeric_limits<float>::max()}) {
        const uint64_t key = Term::Pack(UINT32_MAX, row, w);
        REQUIRE(Term::Row(key) == row);
        REQUIRE((key >> 44) == (UINT32_MAX >> 12));
        REQUIRE(key <= previous);
        previous = key;
        if (w <= limit) {
            REQUIRE(Term::Weight(key) == Term::Rounded(w * Term::SCALE));
        }
        auto value = Term::ManualValue(key);
        REQUIRE(std::isfinite(value));
        REQUIRE(std::fabs(value - w) <= std::max(1.0F / 8192, w / 2048));
    }
    for (uint32_t i = 0; i <= 65535; ++i) {
        const auto key = Term::Pack(5, row, static_cast<float>(i) / Term::SCALE);
        if (Term::Weight(key) != i || Term::Row(key) != row) {
            FAIL("Fixed point key changed at " << i);
        }
    }
}

TEST_CASE("Tiered manual weights survive FP16 disk reranking and reload", "[ut][SindiTiered]") {
    const uint32_t width = GENERATE(4096U, 8192U);
    fixtures::TempDir dir("sindi_tiered_range");
    Json opts{{"window_size", width},
              {"head_size", 2},
              {"middle_end", 4},
              {"use_reorder", true},
              {"rerank_type", "fp16"},
              {"rerank_io", {{"type", "async_io"}, {"file_path", dir.GenerateRandomFile(false)}}}};
    uint32_t terms[] = {9, UINT32_MAX};
    float weights[][2] = {{1, 16}, {1, 32}, {1, 64}, {1, 128}, {1, 4096}, {1, 65536}};
    std::vector<SparseVector> rows;
    for (auto& pair : weights) {
        rows.push_back({2, terms, pair});
    }
    int64_t ids[] = {10, 11, 12, 13, 14, 42};
    auto base = dataset(rows.data(), static_cast<int64_t>(rows.size()), ids);
    auto idx = make_tiered(opts).value();
    REQUIRE(!idx->Build(base).has_value());
    weights[5][1] = 65504;
    REQUIRE(idx->Build(base).has_value());
    float one = 1;
    SparseVector v{1, terms + 1, &one};
    auto query = dataset(&v);
    std::stringstream stream;
    REQUIRE(idx->Serialize(stream).has_value());
    opts["rerank_io"]["file_path"] = dir.GenerateRandomFile(false);
    auto copy = make_tiered(opts).value();
    REQUIRE(copy->Deserialize(stream).has_value());
    for (const auto& index : {idx, copy}) {
        auto coarse = index->KnnSearch(query, 1, R"({"rerank_candidates":0})").value();
        REQUIRE(coarse->GetIds()[0] == 42);
        auto top = index->KnnSearch(query, 2, R"({"rerank_candidates":6})").value();
        REQUIRE(top->GetIds()[0] == 42);
        REQUIRE(top->GetIds()[1] == 14);
        REQUIRE(top->GetDistances()[0] == 1.0F - 65504.0F);
        auto filter = std::make_shared<CountingFilter>();
        auto hit = index->KnnSearch(query, 1, R"({"rerank_candidates":6})", filter).value();
        REQUIRE(hit->GetIds()[0] == 14);
        REQUIRE(hit->GetDistances()[0] == 1.0F - 4096.0F);
    }
}

TEST_CASE("Tiered chooses the layout from documents independently of the weight unit",
          "[ut][SindiTiered]") {
    constexpr uint32_t rows = 4096;
    std::vector<int64_t> labels(rows);
    std::iota(labels.begin(), labels.end(), int64_t(1) << 40);
    std::vector<SparseVector> docs(rows);
    std::vector<float> values(rows);
    uint32_t id = UINT32_MAX;
    std::vector<int64_t> reference;
    nlohmann::json expected;
    auto steep = GENERATE(true, false);
    for (const auto factor : {1.0F, 0.015625F, 128.0F}) {
        for (uint32_t i = 0; i < rows; i++) {
            values[i] = factor * (steep ? 1.0F / (1.0F + static_cast<float>(i)) /
                                              (1.0F + static_cast<float>(i))
                                        : 1.0F);
            docs[i] = SparseVector{1, &id, &values[i]};
        }
        auto index = make_tiered({{"adaptive", true}, {"memory_budget", 1 << 20}}).value();
        REQUIRE(index->Build(dataset(docs.data(), rows, labels.data())).has_value());
        auto layout = nlohmann::json::parse(index->GetStats())["blocks"][0];
        REQUIRE(layout["head_bits"] == 16);
        REQUIRE(layout["middle_bits"] == (steep ? 4 : 3));
        REQUIRE(layout["tail_bits"] == 8);
        REQUIRE(layout["head"].get<int>() > 0);
        REQUIRE(layout["middle"].get<int>() > 0);
        REQUIRE(layout["tail"].get<int>() > 0);
        REQUIRE(index->GetMemoryUsage() <= (1 << 20));
        float w = 1.0F;
        SparseVector v{1, &id, &w};
        auto result = index->KnnSearch(dataset(&v), 10, "{}").value();
        REQUIRE(result->GetDim() == 10);
        std::vector<int64_t> ids(result->GetIds(), result->GetIds() + result->GetDim());
        if (reference.empty()) {
            reference = ids;
            expected = layout;
        }
        REQUIRE(ids == reference);
        REQUIRE(layout == expected);
    }
}

TEST_CASE("Tiered supports real disk reordering and search-time opt-out", "[ut][SindiTiered]") {
    fixtures::TempDir dir("sindi_tiered_disk");
    auto path = dir.GenerateRandomFile(false);
    const auto* format = GENERATE("fp16", "fp32");
    const auto adaptive = GENERATE(true, false);
    uint32_t terms[]{2, 1};
    float weights[][2] = {{0.002F, 1.0F}, {0.03125F, 1.0F}, {1.0F, 1.0F}};
    SparseVector docs[] = {{2, terms, weights[0]}, {2, terms, weights[1]}, {2, terms, weights[2]}};
    int64_t ids[] = {9, int64_t(1) << 39, 42};
    float w[] = {1, 1};
    uint32_t query_terms[]{1, 2};
    SparseVector query{2, query_terms, w};
    const auto base = dataset(docs, 3, ids);
    auto options = nlohmann::json{{"adaptive", adaptive},
                                  {"use_reorder", true},
                                  {"rerank_type", format},
                                  {"rerank_io", {{"type", "async_io"}, {"file_path", path}}}};
    {
        auto index = make_tiered(options).value();
        REQUIRE(index->Build(base).has_value());
        REQUIRE(std::filesystem::file_size(path) == (std::string(format) == "fp16" ? 48 : 60));
        auto filter = std::make_shared<CountingFilter>();
        auto result = index
                          ->KnnSearch(dataset(&query),
                                      1,
                                      R"({"sindi_tiered":{"rerank_candidates":2,"n_candidate":2}})",
                                      filter)
                          .value();
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == ids[1]);
        REQUIRE(std::abs(result->GetDistances()[0] + .03125F) < 1e-5F);
        REQUIRE(filter->calls == 3);
        if (!adaptive) {
            auto coarse =
                index
                    ->KnnSearch(
                        dataset(&query), 1, R"({"sindi_tiered":{"rerank_candidates":0}})", filter)
                    .value();
            REQUIRE(coarse->GetIds()[0] == ids[0]);
        }
        filter->calls = 0;
        auto limited =
            index
                ->KnnSearch(
                    dataset(&query), 2, R"({"sindi_tiered":{"filter_callback_limit":1}})", filter)
                .value();
        REQUIRE(limited->GetDim() == 1);
        REQUIRE(filter->calls == 1);
        auto plain = index->KnnSearch(dataset(&query), 3, "{}").value();
        REQUIRE(plain->GetDim() == 3);
        REQUIRE(plain->GetIds()[0] == 42);
        REQUIRE(plain->GetIds()[2] == 9);
        std::vector<std::future<int64_t>> jobs;
        jobs.reserve(4);
        for (int i = 0; i < 4; ++i) {
            jobs.emplace_back(std::async(std::launch::async, [&] {
                return index->KnnSearch(dataset(&query), 2, "{}").value()->GetIds()[1];
            }));
        }
        for (auto& job : jobs) {
            REQUIRE(job.get() == ids[1]);
        }
    }
    REQUIRE(!std::filesystem::exists(path));
}

TEST_CASE("Tiered reranks in memory using the full query", "[ut][SindiTiered]") {
    const auto adaptive = GENERATE(false, true);
    const std::string type = GENERATE("dmq8", "fp16", "fp32");
    CAPTURE(type, adaptive);
    Json opts{{"adaptive", adaptive}, {"use_reorder", true}, {"rerank_type", type}};
    if (adaptive || type != "dmq8") {
        opts["rerank_io"] = {{"type", "memory_io"}};
    }
    if (adaptive) {
        if (type == "dmq8") {
            opts["dmq_shared_codebook_threshold"] = 0;
        }
        opts["memory_budget"] = 1U << 20;
    }
    auto index = make_tiered(opts).value();
    uint32_t terms[] = {UINT32_MAX, 3};
    float weights[] = {1.0F, 0.75F, 2.0F, 6.0F};
    SparseVector docs[] = {
        {1, terms, weights}, {2, terms, weights + 1}, {1, terms + 1, weights + 3}, {}};
    int64_t labels[] = {17, int64_t(1) << 39, 42, 9};
    auto base = dataset(docs, 4, labels);
    REQUIRE(index->Build(base).has_value());
    const auto stats = Json::parse(index->GetStats());
    const auto bytes = stats.at("rerank_memory_bytes").get<uint64_t>();
    REQUIRE(bytes > 0);
    REQUIRE(stats.at("rerank_disk_bytes") == 0);
    REQUIRE(index->GetMemoryUsageDetail().at("rerank_backend") == bytes);
    REQUIRE(index->GetMemoryUsage() > bytes);

    float qw[] = {1.0F, 0.5F};
    SparseVector query{2, terms, qw};
    auto q = dataset(&query);
    const auto coarse =
        index->KnnSearch(q, 1, R"({"query_prune_ratio":0.5,"rerank_candidates":0})").value();
    REQUIRE(coarse->GetIds()[0] == 17);
    const auto full =
        index->KnnSearch(q, 1, R"({"query_prune_ratio":0.5,"n_candidate":2})").value();
    REQUIRE(full->GetIds()[0] == labels[1]);
    REQUIRE(std::abs(full->GetDistances()[0] + 0.75F) < 0.01F);
    // The winning document only clears the threshold with the unpruned query.
    Json params = {{"threshold", -0.5F}, {"sindi_tiered", {{"query_prune_ratio", 0.5}}}};
    const auto kept = index->KnnSearch(q, 2, params.dump()).value();
    REQUIRE(kept->GetDim() == 1);
    REQUIRE(kept->GetIds()[0] == labels[1]);
    params["sindi_tiered"]["rerank_candidates"] = 0;
    REQUIRE(index->KnnSearch(q, 2, params.dump()).value()->GetDim() == 0);
    auto filter = std::make_shared<CountingFilter>();
    auto ranked = index->KnnSearch(q, 3, R"({"rerank_candidates":3})", filter).value();
    REQUIRE(ranked->GetDim() == 2);
    REQUIRE(ranked->GetIds()[0] == labels[1]);
    REQUIRE(ranked->GetIds()[1] == 17);
    REQUIRE(filter->calls == 3);
    filter->calls = 0;
    auto limited = index->KnnSearch(q, 3, R"({"filter_callback_limit":1})", filter).value();
    REQUIRE(filter->calls == 1);
    REQUIRE(limited->GetDim() <= 1);
    SparseVector empty{};
    REQUIRE(index->KnnSearch(dataset(&empty), 1, "{}").value()->GetDim() == 0);
    auto binary = index->Serialize().value();
    auto copy = make_tiered(opts).value();
    REQUIRE(copy->Deserialize(binary).has_value());
    auto restored = copy->KnnSearch(q, 3, "{}").value();
    auto expected = index->KnnSearch(q, 3, "{}").value();
    REQUIRE(restored->GetDim() == 3);
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(restored->GetIds()[i] == expected->GetIds()[i]);
        REQUIRE(restored->GetDistances()[i] == expected->GetDistances()[i]);
    }
    if (adaptive) {
        auto plain = make_tiered({{"adaptive", true}}).value();
        REQUIRE(!plain->Deserialize(binary).has_value());
        REQUIRE(plain->GetNumElements() == 0);
        opts["memory_budget"] = 16;
        auto small = make_tiered(opts).value();
        REQUIRE(!small->Build(base).has_value());
        REQUIRE(small->GetNumElements() == 0);
        REQUIRE(!small->Deserialize(binary).has_value());
        REQUIRE(small->GetNumElements() == 0);
    }
}

TEST_CASE("Tiered floating point snapshots can change storage backends", "[ut][SindiTiered]") {
    const bool half = GENERATE(true, false);
    const bool load = GENERATE(true, false);
    CAPTURE(half, load);
    fixtures::TempDir dir("tiered_floats");
    Json opts{{"adaptive", true}, {"use_reorder", true}, {"rerank_io", {{"type", "memory_io"}}}};
    if (!half) {
        opts["rerank_type"] = "fp32";
    }
    uint32_t terms[]{2, 1, 3};
    float weights[]{1.000244140625F, 0.5F, 0.125F};
    SparseVector docs[] = {{3, terms, weights}, {2, terms + 1, weights + 1}, {}};
    int64_t ids[]{7, 11, 13};
    auto base = dataset(docs, 3, ids);
    float one = 1;
    SparseVector q{1, terms, &one};
    auto memory = make_tiered(opts).value();
    REQUIRE(memory->Build(base).has_value());
    auto file = opts;
    // A caller-owned file survives close, but its old contents must not survive a rewrite.
    const auto path = dir.GenerateRandomFile();
    std::filesystem::resize_file(path, 4096);
    file["rerank_io"] = {{"type", "async_io"}, {"file_path", path}};
    auto disk = make_tiered(file).value();
    if (load) {
        REQUIRE(disk->Deserialize(memory->Serialize().value()).has_value());
    } else {
        REQUIRE(disk->Build(base).has_value());
    }
    // Include the row headers, FP16 padding and the empty row.
    const uint64_t payload = half ? 44 : 52;
    REQUIRE(Json::parse(disk->GetStats()).at("rerank_disk_bytes") == payload);
    const auto bytes = memory->GetMemoryUsage();
    REQUIRE(bytes == disk->GetMemoryUsage() + payload);
    opts["memory_budget"] = bytes;
    auto restored = make_tiered(opts).value();
    auto snapshot = disk->Serialize().value();
    REQUIRE(restored->Deserialize(snapshot).has_value());
    REQUIRE(restored->GetMemoryUsage() == bytes);
    for (const auto& idx : {memory, disk, restored}) {
        const auto result = idx->KnnSearch(dataset(&q), 1, "{}").value();
        REQUIRE(result->GetIds()[0] == 7);
        REQUIRE(result->GetDistances()[0] == (half ? 0.0F : 1.0F - weights[0]));
    }
    disk.reset();
    REQUIRE(std::filesystem::file_size(path) == payload);
    opts["memory_budget"] = bytes - 1;
    auto small = make_tiered(opts).value();
    REQUIRE(!small->Deserialize(snapshot).has_value());
    REQUIRE(small->GetNumElements() == 0);
    opts["memory_budget"] = memory->GetMemoryUsageDetail().at("rerank_backend") - 1;
    REQUIRE(!make_tiered(opts).value()->Build(base).has_value());

    // A malformed final row must fail on load, before any direct reads.
    auto encoded = snapshot.Get(SindiTiered::NAME);
    REQUIRE(encoded.size >= sizeof(uint32_t));
    const uint32_t bad_length = 1;
    std::memcpy(
        encoded.data.get() + encoded.size - sizeof(bad_length), &bad_length, sizeof(bad_length));
    opts.erase("memory_budget");
    auto bad = make_tiered(opts).value();
    REQUIRE(!bad->Deserialize(snapshot).has_value());
    REQUIRE(bad->GetNumElements() == 0);
}

TEST_CASE("Tiered DMQ8 validates storage and codebook options", "[ut][SindiTiered]") {
    const Json opts{{"use_reorder", true}, {"rerank_type", "dmq8"}};
    for (const auto& io : {Json{{"type", "async_io"}, {"file_path", "unused"}},
                           Json{{"type", "memory_io"}, {"file_path", "unused"}},
                           Json{{"type", "mmap_io"}},
                           Json::array()}) {
        auto invalid = opts;
        invalid["rerank_io"] = io;
        REQUIRE(!make_tiered(invalid).has_value());
    }
    for (const auto& value : {Json(-1), Json(1.5), Json(true), Json(uint64_t{1} << 32)}) {
        auto invalid = opts;
        invalid["dmq_shared_codebook_threshold"] = value;
        REQUIRE(!make_tiered(invalid).has_value());
    }
    REQUIRE(!make_tiered({{"rerank_type", "dmq8"}}).has_value());
    REQUIRE(!make_tiered({{"dmq_shared_codebook_threshold", 0}}).has_value());
    REQUIRE(!make_tiered({{"use_reorder", true},
                          {"rerank_type", "fp16"},
                          {"dmq_shared_codebook_threshold", 128}})
                 .has_value());
}

TEST_CASE("Tiered reranking keeps ties ordered across batches", "[ut][SindiTiered]") {
    const std::string type = GENERATE("dmq8", "fp16", "fp32");
    CAPTURE(type);
    fixtures::TempDir dir("tiered_batches");
    Json options{{"use_reorder", true}, {"rerank_type", type}};
    const bool disk = type != "dmq8" && GENERATE(false, true);
    if (disk) {
        options["rerank_io"] = {{"type", "async_io"}, {"file_path", dir.GenerateRandomFile(false)}};
    } else {
        options["rerank_io"] = {{"type", "memory_io"}};
    }
    constexpr uint32_t count = 513;
    uint32_t term = 9;
    float weight = 2.0F;
    std::vector<SparseVector> docs(count, SparseVector{1, &term, &weight});
    std::vector<int64_t> ids(count);
    std::iota(ids.rbegin(), ids.rend(), int64_t(1) << 35);
    auto idx = make_tiered(options).value();
    REQUIRE(idx->Build(dataset(docs.data(), count, ids.data())).has_value());
    auto query = dataset(docs.data());
    auto run = [&] { return idx->KnnSearch(query, 2, R"({"rerank_candidates":513})").value(); };
    auto other = std::async(std::launch::async, run);
    for (const auto& result : {run(), other.get()}) {
        REQUIRE(result->GetDim() == 2);
        REQUIRE(result->GetIds()[0] == ids.back());
        REQUIRE(result->GetIds()[1] == ids[count - 2]);
        REQUIRE(result->GetDistances()[0] == -3.0F);
    }
}

TEST_CASE("Tiered adaptive options and scratch files fail cleanly", "[ut][SindiTiered]") {
    for (const auto& bad :
         {Json{{"adaptive", 1}},
          Json{{"adaptive", true}, {"min_weight", 0}},
          Json{{"adaptive", true}, {"memory_budget", 0}},
          Json{{"memory_budget", 1000}},
          Json{{"use_reorder", true}},
          Json{{"rerank_type", "fp16"}},
          Json{{"use_reorder", true}, {"rerank_type", "sq8"}},
          Json{{"use_reorder", true},
               {"rerank_io", {{"type", "memory_io"}, {"file_path", "unused"}}}},
          Json{{"use_reorder", true}, {"rerank_io", {{"type", "mmap_io"}}}},
          Json{{"use_reorder", true}, {"rerank_io", {{"type", "async_io"}, {"file_path", ""}}}},
          Json{{"build_thread_count", 0}}}) {
        REQUIRE(!make_tiered(bad).has_value());
    }
    uint32_t id = 10;
    float w = 0.01F;
    int64_t label = -32;
    SparseVector doc{1, &id, &w};
    auto base = dataset(&doc, 1, &label);
    auto tiny = make_tiered({{"adaptive", true}, {"memory_budget", 9}}).value();
    REQUIRE(!tiny->Build(base).has_value());
    REQUIRE(tiny->GetNumElements() == 0);
    auto idx = make_tiered({{"adaptive", true}}).value();
    REQUIRE(idx->Build(base).has_value());
    REQUIRE(idx->KnnSearch(dataset(&doc), 1, "{}").value()->GetIds()[0] == label);
    REQUIRE(!idx->KnnSearch(dataset(&doc), 1, R"({"rerank_candidates":1})").has_value());
    REQUIRE(!idx->KnnSearch(dataset(&doc), 1, R"({"rerank_candidates":-3})").has_value());
    fixtures::TempDir dir("sindi_tiered_zero");
    const auto path = dir.GenerateRandomFile(false);
    Json options{{"adaptive", true},
                 {"use_reorder", true},
                 {"rerank_io", {{"type", "async_io"}, {"file_path", path}}}};
    // A failed build must release its scratch path for the next build.
    options["memory_budget"] = 9;
    REQUIRE(!make_tiered(options).value()->Build(base).has_value());
    REQUIRE(!std::filesystem::exists(path));
    options.erase("memory_budget");
    w = 65536.0F;
    auto half = make_tiered(options).value();
    REQUIRE(!half->Build(base).has_value());
    options["rerank_type"] = "fp32";
    auto full = make_tiered(options).value();
    REQUIRE(full->Build(base).has_value());
    float one = 1.0F;
    SparseVector query{1, &id, &one};
    auto large = full->KnnSearch(dataset(&query), 1, "{}").value();
    REQUIRE(large->GetDim() == 1);
    REQUIRE(large->GetDistances()[0] == 1.0F - w);
}

TEST_CASE("Tiered document offsets span multiple 16 GiB boundaries", "[ut][SindiTiered]") {
    tiered::RowOffsets offsets;
    offsets.Reserve(12);
    constexpr uint64_t span = 1ULL << 34;
    for (int i = 1; i <= 12; i++) {
        offsets.Append((span / 4 + 4) * i);
    }
    for (uint32_t i = 0; i <= 12; i++) {
        REQUIRE(offsets.At(i) == (span / 4 + 4) * i);
    }
}

TEST_CASE("Tiered compact adaptive allocation handles a flat cutoff", "[ut][SindiTiered]") {
    constexpr uint32_t n = 2000;
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 1);
    std::vector<SparseVector> docs(n);
    uint32_t t = 5;
    float w = .005F;
    for (auto& v : docs) {
        v = {1, &t, &w};
    }
    auto idx = make_tiered({{"adaptive", true},
                            {"build_thread_count", 2},
                            {"memory_budget", n * 8 + 4 * 500 + 4 * (n + 1) + 2000}})
                   .value();
    REQUIRE(idx->Build(dataset(docs.data(), n, ids.data())).has_value());
    auto layout = nlohmann::json::parse(idx->GetStats())["blocks"][0];
    REQUIRE(layout["head"] == 500);
    REQUIRE(layout["middle"].get<uint64_t>() + layout["tail"].get<uint64_t>() < 1500);
    REQUIRE(idx->GetMemoryUsage() <= n * 8 + 4 * 500 + 4 * (n + 1) + 2000);
}

TEST_CASE("Tiered energy cutoff skips empty exponent bins", "[ut][SindiTiered]") {
    for (float unit : {1.0F, 0.125F, 32.0F}) {
        tiered::WeightProfile profile;
        profile.Count(unit);
        for (int i = 0; i < 100; ++i) {
            profile.Count(unit / 128);
        }
        // The rank cap would keep all 101 postings. One is enough by energy.
        REQUIRE(profile.Threshold(8192) == tiered::WeightProfile::Encode(unit));
        // A manual budget can store low-weight entries even after the automatic cutoff.
        REQUIRE(profile.Threshold(25, true) == tiered::WeightProfile::Encode(unit / 128));
        REQUIRE(profile.Threshold(1, true) == tiered::WeightProfile::Encode(unit));
        REQUIRE(profile.Threshold(8192, true) == 1);
        profile.Count(unit / 2);
        REQUIRE(profile.Threshold(8192) == tiered::WeightProfile::Encode(unit / 2));
        REQUIRE(profile.Threshold(1) == tiered::WeightProfile::Encode(unit));
    }
}

TEST_CASE("Tiered soft budget retains the strongest term of each nonempty row",
          "[ut][SindiTiered]") {
    // The energy cutoff discards the whole weak row. Equal weights must keep
    // the smallest term ID, even if it appears last in the input.
    constexpr uint32_t width = 160;
    std::vector<uint32_t> terms(width);
    std::iota(terms.rbegin(), terms.rend(), 0U);
    std::vector<float> strong(width, 1.0F);
    std::vector<float> weak(width, 0.001F);
    std::vector<float> zeros(width);
    SparseVector docs[] = {{width, terms.data(), strong.data()},
                           {width, terms.data(), weak.data()},
                           {width, terms.data(), zeros.data()}};
    int64_t labels[] = {5, 7, 9};
    auto index = make_tiered({{"adaptive", true}}).value();
    REQUIRE(index->Build(dataset(docs, 3, labels)).has_value());
    uint32_t term = 0;
    SparseVector query{1, &term, strong.data()};
    auto hits = index->KnnSearch(dataset(&query), 3, "{}").value();
    REQUIRE(hits->GetDim() == 2);
    REQUIRE(hits->GetIds()[1] == 7);
    term = 1;
    REQUIRE(index->KnnSearch(dataset(&query), 3, "{}").value()->GetDim() == 1);
}

TEST_CASE("Tiered planner keeps excess tails in the middle tier", "[ut][SindiTiered]") {
    // Reuse a sorted list to exercise the 14-bit tag limit without a large index.
    constexpr uint32_t rows = 160;
    constexpr uint32_t tags = 1U << 14;
    std::vector<uint64_t> entries(rows);
    for (uint32_t i = 0; i < rows; ++i) {
        entries[i] = tiered::Term::PackCode(0, i, tiered::WeightProfile::Encode(1.0F));
    }
    std::vector<tiered::Term> terms(tags + 1, {0, rows, entries.data()});
    tiered::Plan plan;
    plan.Fit(terms, rows, 32U << 20, 16, 28, true, 8192);
    REQUIRE(plan.tail_bits == 2);
    REQUIRE(plan.cuts.front().middle < rows);
    REQUIRE(plan.cuts[tags - 1].middle < rows);
    REQUIRE(plan.cuts[tags].middle == rows);
    REQUIRE(plan.cuts[tags].end == rows);
}

TEST_CASE("Tiered soft target retains sparse short lists", "[ut][SindiTiered]") {
    constexpr uint32_t n = 2048;
    uint32_t terms[] = {1, 2};
    float vals[] = {1.0F, 0.0001F};
    std::vector<int64_t> labels(n);
    std::iota(labels.begin(), labels.end(), 0);
    std::vector<SparseVector> docs(n, SparseVector{2, terms, vals});
    auto index = make_tiered({{"adaptive", true}}).value();
    REQUIRE(index->Build(dataset(docs.data(), n, labels.data())).has_value());
    const auto stats = nlohmann::json::parse(index->GetStats());
    REQUIRE(stats["blocks"][0]["head"] == 2 * n);
    SparseVector q{1, terms + 1, vals};
    auto result = index->KnnSearch(dataset(&q), n, "{}").value();
    REQUIRE(result->GetDim() == n);
    REQUIRE(result->GetIds()[n - 1] == n - 1);
}

TEST_CASE("Tiered reloads the layout and rerank data through all readers", "[ut][SindiTiered]") {
    const std::string backend = GENERATE("none", "dmq8", "fp16", "fp32");
    const bool floating = backend == "fp16" || backend == "fp32";
    const bool disk = floating && GENERATE(false, true);
    const bool adaptive = backend == "none" ? true : GENERATE(true, false);
    CAPTURE(backend, adaptive, disk);
    fixtures::TempDir dir("tiered_snapshot");
    auto opts = Json{{"adaptive", adaptive}};
    if (backend != "none") {
        opts["use_reorder"] = true;
        opts["rerank_type"] = backend;
    }
    if (disk) {
        opts["rerank_io"] = {{"type", "async_io"}, {"file_path", dir.GenerateRandomFile(false)}};
    } else if (floating) {
        opts["rerank_io"] = {{"type", "memory_io"}};
    }
    constexpr uint32_t n = 4096;
    std::vector<int64_t> labels(n);
    std::iota(labels.begin(), labels.end(), 100000LL);
    std::vector<SparseVector> docs(n);
    std::vector<float> vals(n);
    uint32_t term = 23;
    for (uint32_t i = 0; i < n; ++i) {
        vals[i] = 1.0F / (1.0F + static_cast<float>(i));
        docs[i] = {1, &term, &vals[i]};
    }
    const auto base = dataset(docs.data(), n, labels.data());
    if (adaptive) {
        // 80 KiB fits the disk layout. In memory each one-term row also needs
        // 12 bytes, including FP16 padding.
        opts["memory_budget"] = floating ? 80 * 1024 : 1000000;
        if (floating && !disk) {
            REQUIRE(!make_tiered(opts).value()->Build(base).has_value());
            opts["memory_budget"] = 80 * 1024 + 12 * n;
        }
    } else {
        opts["head_size"] = 512;
        opts["middle_end"] = 1024;
        opts["min_weight"] = 0;
        opts["tail_threshold"] = 0;
    }
    opts["low_memory_build"] = GENERATE(false, true);
    auto built = make_tiered(opts).value();
    REQUIRE(built->Build(base).has_value());
    opts.erase("low_memory_build");
    auto query = dataset(docs.data());
    auto gold = built->KnnSearch(query, 5, "{}").value();
    std::stringstream stream;
    REQUIRE(built->Serialize(stream).has_value());
    auto binary = built->Serialize().value();
    built.reset();
    if (disk) {
        opts["rerank_io"]["file_path"] = dir.GenerateRandomFile(false);
    }
    const auto bytes = binary.Get(SindiTiered::NAME);
    ReaderSet readers;
    readers.Set(SindiTiered::NAME,
                Factory::CreateReadFuncReader(
                    [bytes](uint64_t offset, uint64_t len, void* dst) {
                        std::memcpy(dst, bytes.data.get() + offset, len);
                    },
                    bytes.size));
    for (int format = 0; format < 3; ++format) {
        auto restored = make_tiered(opts).value();
        REQUIRE(restored->SetImmutable().has_value());
        if (format == 0) {
            REQUIRE(restored->Deserialize(stream).has_value());
        } else if (format == 1) {
            REQUIRE(restored->Deserialize(binary).has_value());
        } else {
            REQUIRE(restored->Deserialize(readers).has_value());
        }
        REQUIRE(restored->SetImmutable().has_value());
        REQUIRE(restored->GetNumElements() == n);
        auto result = restored->KnnSearch(query, 5, "{}").value();
        REQUIRE(result->GetDim() == gold->GetDim());
        for (int i = 0; i < 5; ++i) {
            REQUIRE(result->GetIds()[i] == gold->GetIds()[i]);
            REQUIRE(result->GetDistances()[i] == gold->GetDistances()[i]);
        }
    }
    auto retry = make_tiered(opts).value();
    auto text = stream.str();
    std::stringstream truncated(text.substr(0, text.size() - 1));
    REQUIRE(!retry->Deserialize(truncated).has_value());
    REQUIRE(retry->GetNumElements() == 0);
    REQUIRE(retry->Deserialize(binary).has_value());
    if (floating) {
        opts["rerank_type"] = backend == "fp16" ? "fp32" : "fp16";
        if (disk) {
            opts["rerank_io"]["file_path"] = dir.GenerateRandomFile(false);
        }
        auto bad = make_tiered(opts).value();
        REQUIRE(!bad->Deserialize(binary).has_value());
    }
}

TEST_CASE("Tiered scores duplicate hits once across a full and a partial window",
          "[ut][SindiTiered]") {
    const uint32_t width = GENERATE(4096U, 8192U);
    const auto rows = width + 17;
    auto index = make_tiered({{"window_size", width}}).value();
    uint32_t terms[] = {7, 10};
    float weights[] = {1.0F, 1.0F};
    std::vector<SparseVector> docs(rows, SparseVector{2, terms, weights});
    std::vector<int64_t> labels(rows);
    std::iota(labels.begin(), labels.end(), 42);
    REQUIRE(index->Build(dataset(docs.data(), rows, labels.data())).has_value());
    auto filter = std::make_shared<CountingFilter>();
    auto q = dataset(docs.data());
    auto hits = index->KnnSearch(q, rows, "{}", filter).value();
    REQUIRE(filter->calls == rows);
    REQUIRE(hits->GetDim() == rows - 1);
    REQUIRE(std::equal(labels.begin() + 1, labels.end(), hits->GetIds()));
    filter->calls = 0;
    const auto args = nlohmann::json{{"filter_callback_limit", width + 1}}.dump();
    auto limited = index->KnnSearch(q, rows, args, filter).value();
    REQUIRE(filter->calls == width + 1);
    REQUIRE(limited->GetDim() == width);
    REQUIRE(std::equal(labels.begin() + 1, labels.begin() + width + 1, limited->GetIds()));
}

TEST_CASE("Tiered adaptive windows are explicit or selected per block", "[ut][SindiTiered]") {
    const auto width = GENERATE(4096, 8192);
    const Json options{{"adaptive", true}, {"window_size", width}, {"memory_budget", 1 << 20}};
    auto index = make_tiered(options).value();
    constexpr uint32_t rows = 9000;
    uint32_t id = 10;
    float w = 1;
    std::vector<SparseVector> docs(rows, SparseVector{1, &id, &w});
    std::vector<int64_t> labels(rows);
    std::iota(labels.begin(), labels.end(), 45);
    REQUIRE(index->Build(dataset(docs.data(), rows, labels.data())).has_value());
    const auto stats = Json::parse(index->GetStats())["blocks"][0];
    REQUIRE(stats["window_size"] == width);
    REQUIRE(stats["middle_bits"] == (width == 4096 ? 4 : 3));
    REQUIRE(stats["middle"].get<uint64_t>() > 0);
    REQUIRE(index->GetMemoryUsage() <= (1 << 20));
    const auto binary = index->Serialize().value();
    auto reopened = make_tiered({{"adaptive", true}}).value();
    REQUIRE(reopened->Deserialize(binary).has_value());
    REQUIRE(Json::parse(reopened->GetStats())["blocks"][0] == stats);
    auto other =
        make_tiered({{"adaptive", true}, {"window_size", width == 4096 ? 8192 : 4096}}).value();
    REQUIRE(!other->Deserialize(binary).has_value());
    REQUIRE(other->GetNumElements() == 0);
    REQUIRE(!make_tiered({{"adaptive", true}, {"window_size", 0}}).has_value());
    REQUIRE(!make_tiered({{"adaptive", true}, {"window_size", 50000}}).has_value());
    REQUIRE(
        !make_tiered({{"adaptive", true}, {"window_size", width}, {"head_size", 20}}).has_value());
}

TEST_CASE("Tiered query pruning limits coarse scoring and preserves the full rerank query",
          "[ut][SindiTiered]") {
    const bool adaptive = GENERATE(true, false);
    fixtures::TempDir dir("tiered_query_pruning");
    auto index =
        make_tiered(
            {{"adaptive", adaptive},
             {"use_reorder", true},
             {"rerank_io", {{"type", "async_io"}, {"file_path", dir.GenerateRandomFile(false)}}}})
            .value();
    uint32_t ids[] = {8, 3};
    float weights[] = {1.0F, 0.75F, 2.0F, 6.0F};
    SparseVector docs[] = {{1, ids, weights}, {2, ids, weights + 1}, {1, ids + 1, weights + 3}};
    int64_t labels[] = {17, 24, 42};
    REQUIRE(index->Build(dataset(docs, 3, labels)).has_value());
    uint32_t terms[] = {3, 8};
    float qw[] = {0.5F, 1.0F};
    SparseVector query{2, terms, qw};
    const auto q = dataset(&query);
    auto unpruned = index->KnnSearch(q, 3, "{}").value();
    auto zero = index->KnnSearch(q, 3, R"({"query_prune_ratio":0})").value();
    REQUIRE(unpruned->GetDim() == 3);
    REQUIRE(zero->GetDim() == 3);
    REQUIRE(zero->GetIds()[0] == 42);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(zero->GetIds()[i] == unpruned->GetIds()[i]);
        REQUIRE(zero->GetDistances()[i] == unpruned->GetDistances()[i]);
    }
    auto coarse =
        index->KnnSearch(q, 3, R"({"query_prune_ratio":0.5,"rerank_candidates":0})").value();
    REQUIRE(coarse->GetDim() == 2);
    REQUIRE(coarse->GetIds()[0] == 17);
    auto filter = std::make_shared<CountingFilter>();
    auto result =
        index
            ->KnnSearch(q,
                        3,
                        R"({"sindi_tiered":{"query_prune_ratio":0.99,"rerank_candidates":3}})",
                        filter)
            .value();
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == 24);
    REQUIRE(result->GetDistances()[0] == -0.75F);
    REQUIRE(filter->calls == 2);
    filter->calls = 0;
    auto kept =
        index
            ->KnnSearch(
                q, 3, R"({"threshold":-0.75,"sindi_tiered":{"query_prune_ratio":0.5}})", filter)
            .value();
    REQUIRE(kept->GetDim() == 1);
    REQUIRE(kept->GetIds()[0] == 24);
    REQUIRE(filter->calls == 2);
    REQUIRE(
        index->KnnSearch(q, 3, R"({"sindi_tiered":{"timeout_ms":500.0,"query_prune_ratio":0.5}})")
            .has_value());
    REQUIRE(!index->KnnSearch(q, 3, R"({"timeout_ms":0})").has_value());
    REQUIRE(!index->KnnSearch(q, 3, R"({"timeout_ms":-1})").has_value());
    REQUIRE(terms[0] == 3);
    REQUIRE(qw[0] == 0.5F);
    for (const auto* bad : {"-0.1", "1.0", "true", "\"0.1\"", "null"}) {
        REQUIRE(!index->KnnSearch(q, 1, std::string("{\"query_prune_ratio\":") + bad + "}")
                     .has_value());
    }
    SparseVector empty{0, nullptr, nullptr};
    REQUIRE(
        index->KnnSearch(dataset(&empty), 1, R"({"query_prune_ratio":0.5})").value()->GetDim() ==
        0);
}

}  // namespace
}  // namespace vsag
