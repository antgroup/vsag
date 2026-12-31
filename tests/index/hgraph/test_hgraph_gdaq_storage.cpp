// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#if defined(__linux__)
#include <sys/resource.h>

#include <csignal>
#endif
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <sstream>
#include <vector>

#include "vsag/load_parameters.h"
#include "vsag/search_session.h"
#include "vsag/vsag.h"

namespace {
#if HAVE_LIBAIO && defined(__linux__)
// Restore the process settings before Catch prints anything, including on exceptions.
template <typename Callable>
auto
WithGDAQFileLimit(rlim_t bytes, Callable&& callable) {
    struct Limit {
        struct rlimit previous{};
        using Handler = void (*)(int);
        Handler handler;
        explicit Limit(rlim_t bytes) {
            if (getrlimit(RLIMIT_FSIZE, &previous) != 0)
                throw std::runtime_error("getrlimit");
            handler = std::signal(SIGXFSZ, SIG_IGN);
            if (handler == SIG_ERR)
                throw std::runtime_error("signal");
            auto limit = previous;
            limit.rlim_cur = bytes;
            if (setrlimit(RLIMIT_FSIZE, &limit) != 0) {
                std::signal(SIGXFSZ, handler);
                throw std::runtime_error("setrlimit");
            }
        }
        ~Limit() {
            setrlimit(RLIMIT_FSIZE, &previous);
            std::signal(SIGXFSZ, handler);
        }
    } limit(bytes);
    return callable();
}
#endif

auto
CreateAsyncGDAQ(const std::string& extra) {
    return vsag::Factory::CreateIndex(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{"max_degree":16,)"
        R"("ef_construction":64,"build_thread_count":1,"base_quantization_type":"gdaq",)"
        R"("base_supplement_io_type":"async_io")" +
            extra + "}}");
}
}  // namespace

TEST_CASE("HGraph GDAQ requires explicit async supplement storage", "[ft][hgraph][gdaq]") {
    for (const auto* extra :
         {"", R"(,"base_supplement_file_path":"")", R"(,"base_supplement_file_path":false)"}) {
        const auto result = CreateAsyncGDAQ(extra);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

#if HAVE_LIBAIO
TEST_CASE("HGraph GDAQ rejects aliased component paths before file creation",
          "[ft][hgraph][gdaq]") {
    const auto path = std::filesystem::temp_directory_path() /
                      ("gdaq-collision-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto config = R"(,"base_supplement_file_path":")" + path.string() + "\"";
    auto invalid =
        CreateAsyncGDAQ(config + R"(,"store_raw_vector":true,"raw_vector_io_type":"unknown_io")");
    REQUIRE_FALSE(invalid.has_value());
    REQUIRE(invalid.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE_FALSE(std::filesystem::exists(path));
    const auto alias = (path.parent_path() / "." / path.filename()).string();
    for (const auto& extra :
         {R"(,"graph_io_type":"async_io","graph_file_path":")" + path.string() + "\"",
          R"(,"store_raw_vector":true,"raw_vector_io_type":"async_io","raw_vector_file_path":")" +
              alias + "\""}) {
        auto index = CreateAsyncGDAQ(config + extra);
        REQUIRE_FALSE(index.has_value());
        REQUIRE(index.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE_FALSE(std::filesystem::exists(path));
    }
}

TEST_CASE("GDAQ reserves writable files per index", "[ft][hgraph][gdaq]") {
    const std::string component = GENERATE("graph", "raw_vector");
    CAPTURE(component);
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-owner-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto make = [&](const std::string& file) {
        return vsag::Factory::CreateIndex(
            "hgraph",
            R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{"base_quantization_type":"gdaq","store_raw_vector":true,")" +
                component + "_io_type\":\"async_io\"" + file + "}}");
    };
    const auto option = ",\"" + component + "_file_path\":\"" + path + "\"";
    {
        auto owner = make(option);
        REQUIRE(owner.has_value());
        REQUIRE(std::filesystem::exists(path));
        const auto size = std::filesystem::file_size(path);
        CHECK_FALSE(make(option).has_value());
        CHECK(std::filesystem::file_size(path) == size);
    }
    REQUIRE_FALSE(std::filesystem::exists(path));
    CHECK(make(option).has_value());
    std::ofstream(path) << "untouched";
    CHECK_FALSE(make(option).has_value());
    std::string contents;
    std::ifstream(path) >> contents;
    CHECK(contents == "untouched");
    std::filesystem::remove(path);
    CHECK_FALSE(make("").has_value());
}

TEST_CASE("GDAQ isolates graph and raw files with either supplement", "[ft][hgraph][gdaq]") {
    const auto path = std::filesystem::temp_directory_path() /
                      ("gdaq-pair-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto alias = (path.parent_path() / "." / path.filename()).string();
    const auto options =
        R"(,"graph_io_type":"async_io","graph_file_path":")" + path.string() +
        R"(","store_raw_vector":true,"raw_vector_io_type":"async_io","raw_vector_file_path":")" +
        alias + "\"";
    auto result =
        GENERATE(false, true)
            ? CreateAsyncGDAQ(options + R"(,"base_supplement_file_path":")" + path.string() +
                              ".tail\"")
            : vsag::Factory::CreateIndex(
                  "hgraph",
                  R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{"base_quantization_type":"gdaq")" +
                      options + "}}");
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE_FALSE(std::filesystem::exists(path));
    REQUIRE_FALSE(std::filesystem::exists(path.string() + ".tail"));
}

TEST_CASE("GDAQ lazy promotion and estimates cannot reopen external storage",
          "[ft][hgraph][gdaq]") {
    const auto path = std::filesystem::temp_directory_path() /
                      ("gdaq-lazy-" +
                       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const auto make = [](const std::string& options) {
        return vsag::Factory::CreateIndex(
            "lazy_hgraph",
            R"({"dtype":"float32","metric_type":"l2","dim":64,"lazy_hgraph":{"transition_threshold":4,"hgraph":{"base_quantization_type":"gdaq")" +
                options + "}}}");
    };
    const std::string component = GENERATE("graph", "raw_vector", "base_supplement");
    CAPTURE(component);
    std::ofstream(path) << "untouched";
    const auto result =
        make(",\"store_raw_vector\":true,\"" + component + "_io_type\":\"async_io\",\"" +
             component + "_file_path\":\"" + path.string() + "\"");
    CHECK_FALSE(result.has_value());
    if (!result.has_value())
        CHECK(result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
    auto memory = make("");
    REQUIRE(memory.has_value());
    std::vector<float> x(8 * 64);
    std::iota(x.begin(), x.end(), 0.0F);
    std::vector<int64_t> ids{0, 1, 2, 3, 4, 5, 6, 7};
    auto rows = [&](int start) {
        return vsag::Dataset::Make()
            ->Dim(64)
            ->NumElements(4)
            ->Ids(ids.data() + start)
            ->Float32Vectors(x.data() + 64 * start)
            ->Owner(false);
    };
    REQUIRE(memory.value()->Add(rows(0)).has_value());
    REQUIRE(memory.value()->Add(rows(4)).has_value());
    REQUIRE(memory.value()->EstimateMemory(16) > 0);
    REQUIRE(memory.value()->GetNumElements() == 8);
    std::string contents;
    std::ifstream(path) >> contents;
    CHECK(contents == "untouched");
    std::filesystem::remove(path);
}

TEST_CASE("HGraph GDAQ streaming load isolates async supplements", "[ft][hgraph][gdaq]") {
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-stream-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    const auto config = R"(,"base_supplement_file_path":")" + path + "\"";
    const std::string component = GENERATE("", "raw_vector", "graph");
    CAPTURE(component);
    std::string extra = R"(,"store_raw_vector":true)";
    if (!component.empty()) {
        extra += ",\"" + component + R"(_io_type":"async_io",")" + component + R"(_file_path":")" +
                 path + "-other\"";
    }
    auto src = CreateAsyncGDAQ(config + extra);
    REQUIRE(src.has_value());
    constexpr int64_t n = 256;
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(41);
    std::normal_distribution<float> normal;
    std::vector<float> vectors(n * 64);
    for (auto& x : vectors) x = normal(rng);
    auto data = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(64)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    REQUIRE(src.value()->Build(data).has_value());
    std::stringstream snapshot;
    REQUIRE(src.value()->SerializeStreaming(snapshot).has_value());
    REQUIRE_FALSE(CreateAsyncGDAQ(config).has_value());
    const auto restore = [&](const vsag::LoadParameters& params) {
        std::istringstream stream(snapshot.str());
        return vsag::Index::Load(stream, params);
    };
    vsag::LoadParameters params;
    REQUIRE_FALSE(restore(params).has_value());
    params.Set("base_supplement_file_path", path);
    REQUIRE_FALSE(restore(params).has_value());
    params.Set("base_supplement_file_path", path + "-new");
    if (!component.empty()) {
        const auto key = component + "_file_path";
        const auto size = std::filesystem::file_size(path + "-other");
        REQUIRE_FALSE(restore(params).has_value());
        REQUIRE_FALSE(std::filesystem::exists(path + "-new"));
        params.Set(key, path);
        REQUIRE_FALSE(restore(params).has_value());
        params.Set(key, path + "-new");
        REQUIRE_FALSE(restore(params).has_value());
        REQUIRE(std::filesystem::file_size(path + "-other") == size);
        params.Set(key, path + "-copy");
    }
    auto collision = params;
    collision.Set("raw_vector_io_type", "async_io");
    collision.Set("raw_vector_file_path", path + "-new");
    const auto rejected = restore(collision);
    REQUIRE_FALSE(rejected.has_value());
    REQUIRE(rejected.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE_FALSE(std::filesystem::exists(path + "-new"));
    const auto symlink = path + "-symlink";
    const auto hardlink = path + "-hardlink";
    std::filesystem::create_symlink(path, symlink);
    std::filesystem::create_hard_link(path, hardlink);
    const auto original_size = std::filesystem::file_size(path);
    for (const auto& alias : {path, symlink, hardlink}) {
        collision.Set("raw_vector_file_path", alias);
        const auto unsafe = restore(collision);
        REQUIRE_FALSE(unsafe.has_value());
        REQUIRE(unsafe.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE_FALSE(std::filesystem::exists(path + "-new"));
        REQUIRE(std::filesystem::file_size(path) == original_size);
    }
    std::filesystem::remove(symlink);
    std::filesystem::remove(hardlink);
    auto copy = restore(params);
    REQUIRE(copy.has_value());
    REQUIRE(std::filesystem::exists(path + "-new"));
    REQUIRE_FALSE(restore(params).has_value());
    if (!component.empty()) {
        auto reused = params;
        reused.Set("base_supplement_file_path", path + "-third");
        REQUIRE_FALSE(restore(reused).has_value());
        CHECK_FALSE(std::filesystem::exists(path + "-third"));
    }
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(64)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    for (const auto& index : {src.value(), copy.value()}) {
        auto result = index->KnnSearch(query, 1, R"({"hgraph":{"ef_search":64}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 1);
        REQUIRE(result.value()->GetIds()[0] == 0);
    }
}
#endif

TEST_CASE("HGraph GDAQ iterator retains all joint scores for later pages", "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 32;
    constexpr int64_t dim = 64;
    auto created = vsag::Factory::CreateIndex(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{"max_degree":32,)"
        R"("ef_construction":64,"build_thread_count":1,"base_quantization_type":"gdaq"}})");
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<int64_t> labels(n);
    std::iota(labels.begin(), labels.end(), 0);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    std::vector<float> data(n * dim);
    for (auto& x : data) x = normal(rng);
    auto base = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(dim)
                    ->Ids(labels.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(data.data())->Owner(false);
    auto reference =
        index->KnnSearch(query, n, R"({"hgraph":{"ef_search":64,"rabitq_one_bit_search":false}})");
    REQUIRE(reference.has_value());
    REQUIRE(reference.value()->GetDim() == n);
    for (const auto* params : {R"({"hgraph":{"ef_search":64}})",
                               R"({"hgraph":{"ef_search":64,"rabitq_one_bit_search":true}})",
                               R"({"hgraph":{"ef_search":64,"rabitq_one_bit_search":false}})"}) {
        vsag::IteratorContext* context = nullptr;
        for (int64_t i = 0; i < n; ++i) {
            const bool drain = i >= n / 2;
            auto page = index->KnnSearch(query, 1, params, vsag::FilterPtr{}, context, drain);
            REQUIRE(page.has_value());
            REQUIRE(page.value()->GetDim() == 1);
            REQUIRE(page.value()->GetIds()[0] == reference.value()->GetIds()[i]);
            REQUIRE(page.value()->GetDistances()[0] == reference.value()->GetDistances()[i]);
        }
        auto end = index->KnnSearch(query, 1, params, vsag::FilterPtr{}, context, true);
        REQUIRE(end.has_value());
        REQUIRE(end.value()->GetDim() == 0);
        delete context;
    }
}

TEST_CASE("HGraph GDAQ scaled clusters retain joint hits and session thresholds",
          "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 64;
    constexpr int64_t clusters = 16;
    constexpr int64_t k = 8;
    constexpr int64_t n = clusters * k;
    auto created = vsag::Factory::CreateIndex(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{"max_degree":32,)"
        R"("ef_construction":128,"build_thread_count":1,"base_quantization_type":"gdaq"}})");
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> vectors(n * dim), centers(clusters * dim);
    std::mt19937 rng(394);
    std::normal_distribution<float> normal;
    for (auto& x : centers) x = normal(rng) * 100.0F;
    for (int64_t i = 0; i < n; ++i) {
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = centers[(i / k) * dim + j] + 5.0F * normal(rng);
        }
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Owner(false);
    constexpr auto full = R"({"hgraph":{"ef_search":128,"rabitq_one_bit_search":false}})";
    SECTION("scaled held-out queries agree with unpruned reranking") {
        for (int64_t i = 0; i < clusters; ++i) {
            query->Float32Vectors(centers.data() + i * dim);
            auto expected = index->KnnSearch(query, k, full);
            REQUIRE(expected.has_value());
            REQUIRE(expected.value()->GetDim() == k);
            for (auto params : {R"({"hgraph":{"ef_search":128}})",
                                R"({"hgraph":{"ef_search":128,"rabitq_one_bit_search":true}})"}) {
                auto hits = index->KnnSearch(query, k, params);
                REQUIRE(hits.has_value());
                REQUIRE(hits.value()->GetDim() == k);
                for (int64_t j = 0; j < k; ++j) {
                    REQUIRE(hits.value()->GetIds()[j] / k == i);
                    REQUIRE(hits.value()->GetIds()[j] == expected.value()->GetIds()[j]);
                    REQUIRE(hits.value()->GetDistances()[j] == expected.value()->GetDistances()[j]);
                }
            }
        }
    }
    SECTION("a joint hit below the threshold survives a prefix-only session round") {
        query->Float32Vectors(vectors.data());
        auto precise = index->KnnSearch(query, 1, full);
        auto coarse =
            index->KnnSearch(query, 1, R"({"hgraph":{"ef_search":128,"enable_reorder":false}})");
        REQUIRE(precise.has_value());
        REQUIRE(coarse.has_value());
        REQUIRE(precise.value()->GetDim() == 1);
        REQUIRE(coarse.value()->GetDim() == 1);
        const auto fine = precise.value()->GetDistances()[0];
        const auto prefix = coarse.value()->GetDistances()[0];
        REQUIRE(fine < prefix);
        auto session = index->OpenSearchSession(query);
        REQUIRE(session.has_value());
        const auto limit = std::to_string((fine + prefix) * 0.5F) + "}";
        vsag::SearchSessionNextOptions options{
            1,
            R"({"hgraph":{"ef_search":128,"enable_reorder":false},"threshold":)" + limit,
            nullptr};
        auto first = session.value()->Next(options);
        REQUIRE(first.has_value());
        REQUIRE(first.value()->GetDim() == 0);
        options.search_parameters =
            R"({"hgraph":{"ef_search":128,"enable_reorder":true},"threshold":)" + limit;
        auto second = session.value()->Next(options);
        REQUIRE(second.has_value());
        REQUIRE(second.value()->GetDim() == 1);
        REQUIRE(second.value()->GetIds()[0] == precise.value()->GetIds()[0]);
        REQUIRE(second.value()->GetDistances()[0] == fine);
    }
}

#if HAVE_LIBAIO && defined(__linux__)
TEST_CASE("GDAQ rolls back both reservations when the second supplement write fails",
          "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 32, dim = 64;
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-write-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto create = [&](const std::string& suffix) {
        return CreateAsyncGDAQ(R"(,"base_supplement_file_path":")" + path + suffix + "\"").value();
    };
    auto index = create("-live");
    std::vector<float> x((n + 3) * dim, 0);
    std::vector<int64_t> labels(n + 3);
    std::iota(labels.begin(), labels.end(), 100);
    for (int i = 0; i < n + 3; ++i) x[i * dim + i] = 1;
    auto rows = [&](int i, int count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data() + i)
            ->Float32Vectors(x.data() + dim * i)
            ->Owner(false);
    };
    REQUIRE(index->Build(rows(0, n)).has_value());
    auto failed = WithGDAQFileLimit((n + 1) * dim / 2, [&] { return index->Add(rows(n, 2)); });
    REQUIRE_FALSE(failed.has_value());
    INFO(failed.error().message);
    REQUIRE(failed.error().message.find("offset=1056") != std::string::npos);
    auto restored = create("-copy");
    std::stringstream snapshot;
    REQUIRE(index->Serialize(snapshot).has_value());
    REQUIRE(restored->Deserialize(snapshot).has_value());
    for (auto& target : {index, restored}) {
        REQUIRE(target->GetNumElements() == n);
        for (int i : {0, 1}) {
            REQUIRE_FALSE(target->CheckIdExist(labels[n + i]));
            REQUIRE_FALSE(target->CalcDistanceById(rows(n + i, 1), labels[n + i]).has_value());
        }
        auto later = target->Add(rows(n + 2, 1));
        REQUIRE(later.has_value());
        REQUIRE(later.value().empty());
        REQUIRE(target->GetNumElements() == n + 1);
        auto retry = target->Add(rows(n, 2));
        REQUIRE(retry.has_value());
        REQUIRE(retry.value().empty());
        REQUIRE(target->GetNumElements() == n + 3);
        for (int i : {0, 1})
            REQUIRE(target->CalcDistanceById(rows(n + i, 1), labels[n + i]).has_value());
        std::stringstream stream;
        REQUIRE(target->Serialize(stream).has_value());
        auto final_index = create("-final");
        REQUIRE(final_index->Deserialize(stream).has_value());
        REQUIRE(final_index->GetNumElements() == n + 3);
        for (int i : {0, 1}) REQUIRE(final_index->CheckIdExist(labels[n + i]));
    }
}

TEST_CASE("GDAQ preserves committed rows after failed supplement capacity growth",
          "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 64;
    constexpr int64_t n = 32;
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-grow-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto create = [&](const std::string& file) {
        return CreateAsyncGDAQ(R"(,"base_supplement_file_path":")" + file + "\"").value();
    };
    auto index = create(path);
    std::vector<int64_t> labels(n);
    std::iota(labels.begin(), labels.end(), 0);
    std::vector<float> x(n * dim, 0);
    for (int i = 0; i < n; ++i) x[i * dim + i] = 1;
    auto rows = [&](int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data())
            ->Float32Vectors(x.data())
            ->Owner(false);
    };
    REQUIRE(index->Build(rows(n)).has_value());
    const auto bytes = std::filesystem::file_size(path);
    REQUIRE(bytes >= n * dim / 2);
    const auto capacity = bytes / (dim / 2);
    labels.resize(capacity + 1);
    std::iota(labels.begin(), labels.end(), n);
    x.resize(labels.size() * dim, 0);
    const auto failed = WithGDAQFileLimit(bytes, [&] { return index->Add(rows(labels.size())); });
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(index->GetNumElements() == n);
    REQUIRE(std::filesystem::file_size(path) == bytes);
    auto restored = create(path + "-restored");
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    REQUIRE(restored->Deserialize(stream).has_value());
    REQUIRE(restored->GetNumElements() == n);
    for (int64_t i = 0; i < n; ++i) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(x.data() + i * dim)
                         ->Owner(false);
        auto before = index->CalcDistanceById(query, i);
        auto after = restored->CalcDistanceById(query, i);
        REQUIRE(before.has_value());
        REQUIRE(after.has_value());
        REQUIRE(before.value() == after.value());
    }
}
TEST_CASE("Incremental PiPNN retires GDAQ reservations after a failed supplement write",
          "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 32, dim = 64;
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-pipnn-write-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto create = [&](const std::string& suffix) {
        return vsag::Factory::CreateIndex(
                   "hgraph",
                   R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{)"
                   R"("max_degree":16,"ef_construction":64,"build_thread_count":1,)"
                   R"("graph_type":"pipnn","pipnn_incremental_add":true,)"
                   R"("base_quantization_type":"gdaq","base_supplement_io_type":"async_io",)"
                   R"("base_supplement_file_path":")" +
                       path + suffix + "\"}}")
            .value();
    };
    auto index = create("-live");
    std::vector<float> x((n + 3) * dim, 0);
    std::vector<int64_t> labels(n + 3);
    std::iota(labels.begin(), labels.end(), 100);
    for (int i = 0; i < n + 3; ++i) x[i * dim + i] = 1;
    auto rows = [&](int i, int count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data() + i)
            ->Float32Vectors(x.data() + dim * i)
            ->Owner(false);
    };
    REQUIRE(index->Build(rows(0, n)).has_value());
    auto failed = WithGDAQFileLimit((n + 1) * dim / 2, [&] { return index->Add(rows(n, 2)); });
    REQUIRE_FALSE(failed.has_value());
    INFO(failed.error().message);
    REQUIRE(failed.error().message.find("offset=1056") != std::string::npos);
    auto restored = create("-copy");
    std::stringstream snapshot;
    REQUIRE(index->Serialize(snapshot).has_value());
    REQUIRE(restored->Deserialize(snapshot).has_value());
    auto check_export = [&](const auto& target, int count) {
        auto exported = target->ExportIDs();
        REQUIRE(exported.has_value());
        REQUIRE(exported.value()->GetNumElements() == count);
        auto ids = exported.value()->GetIds();
        std::vector<int64_t> actual(ids, ids + count);
        std::sort(actual.begin(), actual.end());
        auto expected = labels;
        if (count == n + 1)
            expected.erase(expected.begin() + n, expected.begin() + n + 2);
        REQUIRE(actual == expected);
    };
    for (auto& target : {index, restored}) {
        REQUIRE(target->GetNumElements() == n);
        for (int i : {0, 1}) {
            REQUIRE_FALSE(target->CheckIdExist(labels[n + i]));
            REQUIRE_FALSE(target->CalcDistanceById(rows(n + i, 1), labels[n + i]).has_value());
        }
        auto later = target->Add(rows(n + 2, 1));
        REQUIRE(later.has_value());
        REQUIRE(later.value().empty());
        REQUIRE(target->GetNumElements() == n + 1);
        check_export(target, n + 1);
        auto retry = target->Add(rows(n, 2));
        REQUIRE(retry.has_value());
        REQUIRE(retry.value().empty());
        REQUIRE(target->GetNumElements() == n + 3);
        for (int i : {0, 1})
            REQUIRE(target->CalcDistanceById(rows(n + i, 1), labels[n + i]).has_value());
        std::stringstream stream;
        REQUIRE(target->Serialize(stream).has_value());
        auto final_index = create("-final");
        REQUIRE(final_index->Deserialize(stream).has_value());
        check_export(final_index, n + 3);
        REQUIRE(final_index->GetNumElements() == n + 3);
        for (int i : {0, 1}) REQUIRE(final_index->CheckIdExist(labels[n + i]));
    }
}

TEST_CASE("GDAQ ODescent retires failed bulk and sparse builds", "[ft][hgraph][gdaq]") {
    bool duplicate = false;
    SECTION("batch write") {
    }
    SECTION("duplicate label selects individual writes") {
        duplicate = true;
    }
    constexpr int64_t n = 32, dim = 64;
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-bulk-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto create = [&](const std::string& suffix) {
        return CreateAsyncGDAQ(R"(,"graph_type":"odescent","base_supplement_file_path":")" + path +
                               suffix + "\"")
            .value();
    };
    auto index = create("-live");
    std::vector<float> x((n + 1) * dim, 0);
    std::vector<int64_t> labels(n + 1);
    std::iota(labels.begin(), labels.end(), 100);
    if (duplicate)
        labels[n - 1] = labels[0];
    for (int i = 0; i < n + 1; ++i) x[i * dim + i] = 1;
    auto rows = [&](int i, int count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data() + i)
            ->Float32Vectors(x.data() + dim * i)
            ->Owner(false);
    };
    auto failed = WithGDAQFileLimit(dim / 2, [&] { return index->Build(rows(0, n)); });
    REQUIRE_FALSE(failed.has_value());
    INFO(failed.error().message);
    REQUIRE(failed.error().message.find("pwrite") != std::string::npos);
    REQUIRE(index->GetNumElements() == 0);
    for (int i = 0; i < n; ++i) REQUIRE_FALSE(index->CheckIdExist(labels[i]));
    auto added = index->Add(rows(n, 1));
    REQUIRE(added.has_value());
    REQUIRE(added.value().empty());
    REQUIRE(index->GetNumElements() == 1);
    auto retry = index->Add(rows(0, 2));
    REQUIRE(retry.has_value());
    REQUIRE(retry.value().empty());
    auto copy = create("-copy");
    std::stringstream snapshot;
    REQUIRE(index->Serialize(snapshot).has_value());
    REQUIRE(copy->Deserialize(snapshot).has_value());
    for (auto& target : {index, copy}) {
        REQUIRE(target->GetNumElements() == 3);
        REQUIRE_FALSE(target->CheckIdExist(labels[2]));
        for (int i : {0, 1, 32})
            REQUIRE(target->CalcDistanceById(rows(i, 1), labels[i]).has_value());
    }
}

TEST_CASE("GDAQ MCI recovers from failed bulk build and incremental writes", "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 64, dim = 64, m = 32;
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-mci-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto create = [&](const std::string& suffix) {
        return CreateAsyncGDAQ(
                   R"(,"graph_type":"odescent","use_mci":true,"mci_mcs":8,"mci_clique_max":4,"mci_incremental_clique_max":4,"base_supplement_file_path":")" +
                   path + suffix + "\"")
            .value();
    };
    auto index = create("-live");
    std::vector<float> x(n * dim);
    std::vector<int64_t> labels(n);
    std::mt19937 rng(333);
    std::normal_distribution<float> normal;
    for (auto& value : x) value = normal(rng);
    std::iota(labels.begin(), labels.end(), 100);
    auto rows = [&](int i, int count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data() + i)
            ->Float32Vectors(x.data() + dim * i)
            ->Owner(false);
    };
    SECTION("build after the first Add retired its reservations") {
        auto failed = WithGDAQFileLimit(dim / 2, [&] { return index->Add(rows(m, 2)); });
        REQUIRE_FALSE(failed.has_value());
        REQUIRE(failed.error().message.find("pwrite") != std::string::npos);
        REQUIRE(index->GetNumElements() == 0);
        auto built = index->Build(rows(0, m));
        if (!built.has_value())
            FAIL(built.error().message);
        REQUIRE(built.value().empty());
    }
    SECTION("retry smaller dense input after a partially written duplicate batch") {
        labels.back() = labels[0];
        auto failed = WithGDAQFileLimit(dim / 2, [&] { return index->Build(rows(0, n)); });
        REQUIRE_FALSE(failed.has_value());
        REQUIRE(failed.error().message.find("pwrite") != std::string::npos);
        REQUIRE(index->GetNumElements() == 0);
        std::vector<float> fresh(x.begin(), x.begin() + m * dim);
        auto retry = rows(0, m)->Float32Vectors(fresh.data());
        auto built = index->Build(retry);
        REQUIRE(built.has_value());
        REQUIRE(built.value().empty());
    }
    SECTION("serialize immediately after a failed Add") {
        REQUIRE(index->Build(rows(0, m)).has_value());
        auto failed = WithGDAQFileLimit((m + 1) * dim / 2, [&] { return index->Add(rows(m, 2)); });
        REQUIRE_FALSE(failed.has_value());
        REQUIRE(failed.error().message.find("pwrite") != std::string::npos);
    }
    REQUIRE(index->GetNumElements() == m);
    auto copy = create("-restored");
    std::stringstream snapshot;
    REQUIRE(index->Serialize(snapshot).has_value());
    auto loaded = copy->Deserialize(snapshot);
    if (!loaded.has_value())
        FAIL(loaded.error().message);
    REQUIRE(copy->GetNumElements() == m);
    for (auto& target : {index, copy}) {
        REQUIRE_FALSE(target->CheckIdExist(labels[m]));
        auto hit =
            target->KnnSearch(rows(0, 1), 1, R"({"hgraph":{"ef_search":64,"use_mci":true}})");
        REQUIRE(hit.has_value());
        REQUIRE(hit.value()->GetDim() == 1);
        REQUIRE(hit.value()->GetIds()[0] == labels[0]);
        auto added = target->Add(rows(m, 2));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        REQUIRE(target->GetNumElements() == m + 2);
    }
}
#endif

TEST_CASE("GDAQ iterator drain returns distinct joint hits after traversal evictions",
          "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 256, dim = 64, k = 8;
    auto created = vsag::Factory::CreateIndex(
        "hgraph",
        R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{"max_degree":16,"ef_construction":64,"build_thread_count":1,"base_quantization_type":"gdaq","store_raw_vector":false}})");
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> x((n + 32) * dim);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    for (auto& v : x) v = normal(rng);
    auto data = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(x.data())
                    ->Owner(false);
    REQUIRE(index->Build(data).has_value());
    for (int i = 0; i < 32; ++i) {
        CAPTURE(i);
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(x.data() + (n + i) * dim)
                         ->Owner(false);
        struct ContextOwner {
            vsag::IteratorContext* ctx{nullptr};
            ~ContextOwner() {
                delete ctx;
            }
        } owner;
        std::vector<bool> seen(n, false);
        // This fixture fills the 16-entry discard heap: after the initial page
        // there are two full drain pages and then an empty terminal page.
        for (int round = 0; round < 4; ++round) {
            CAPTURE(round);
            auto result = index->KnnSearch(query,
                                           k,
                                           R"({"hgraph":{"ef_search":16}})",
                                           vsag::FilterPtr{},
                                           owner.ctx,
                                           round != 0);
            REQUIRE(result.has_value());
            auto hits = result.value();
            REQUIRE(hits->GetDim() == (round < 3 ? k : 0));
            for (int j = 0; j < hits->GetDim(); ++j) {
                auto id = hits->GetIds()[j];
                CAPTURE(round, id);
                REQUIRE(id >= 0);
                REQUIRE(id < n);
                REQUIRE_FALSE(seen[id]);
                seen[id] = true;
                auto joint = index->CalcDistanceById(query, id, true);
                REQUIRE(joint.has_value());
                REQUIRE(hits->GetDistances()[j] == joint.value());
            }
        }
    }
}

#if HAVE_LIBAIO && defined(__linux__)
TEST_CASE("GDAQ ODescent refits after failed implicit build", "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 32, dim = 64;
    const auto path =
        (std::filesystem::temp_directory_path() /
         ("gdaq-bulk-" +
          std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
            .string();
    auto create = [&](const std::string& suffix) {
        return CreateAsyncGDAQ(R"(,"graph_type":"odescent","base_supplement_file_path":")" + path +
                               suffix + "\"")
            .value();
    };
    auto index = create("-live");
    std::vector<float> x((n + 1) * dim, 0);
    std::vector<int64_t> labels(n + 1);
    std::iota(labels.begin(), labels.end(), 100);

    auto rows = [&](int i, int count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data() + i)
            ->Float32Vectors(x.data() + dim * i)
            ->Owner(false);
    };
    auto failed = WithGDAQFileLimit(dim / 2, [&] { return index->Build(rows(0, n)); });
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(failed.error().message.find("pwrite") != std::string::npos);
    REQUIRE(index->GetNumElements() == 0);
    for (int i = 0; i < n; ++i) x[i * dim] = i + 1;
    REQUIRE(index->Build(rows(0, n)).value().empty());
    const auto near = index->CalcDistanceById(rows(0, 1), labels[0]).value();
    const auto far = index->CalcDistanceById(rows(0, 1), labels[n - 1]).value();
    CHECK(far > near + 1.0F);
}
#endif
