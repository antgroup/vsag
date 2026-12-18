// Copyright 2026-present the vsag project authors. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

#include "functest.h"
#include "quantization/gdaq/joint_codec.h"
#include "vsag/engine.h"
#include "vsag/resource.h"
#include "vsag/thread_pool.h"
#include "vsag/vsag.h"

namespace {
std::string
GDAQParameters(const std::string& extra = "", int dim = 64, const std::string& metric = "l2") {
    return R"({"dtype":"float32","metric_type":")" + metric + R"(","dim":)" + std::to_string(dim) +
           R"(,"index_param":{"max_degree":16,"ef_construction":64,"build_thread_count":1,)"
           R"("base_quantization_type":"gdaq")" +
           extra + "}}";
}
}  // namespace

TEST_CASE("HGraph GDAQ rejects incompatible configurations", "[ft][hgraph][gdaq]") {
    for (const auto& config :
         {GDAQParameters(R"(,"use_reorder":false)"),
          GDAQParameters(R"(,"precise_quantization_type":"fp32")"),
          GDAQParameters(R"(,"support_force_remove":true)"),
          GDAQParameters(R"(,"support_duplicate":true,"deduplicate_storage":true)"),
          GDAQParameters(R"(,"store_raw_vector":true,"raw_vector_io_type":"unknown_io")"),
          GDAQParameters("", 17),
          GDAQParameters("", 64, "ip")}) {
        INFO(config);
        const auto result = vsag::Factory::CreateIndex("hgraph", config);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

TEST_CASE("HGraph GDAQ supplementary distances survive reload", "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 1024;
    constexpr int64_t k = 10;
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(41);
    std::normal_distribution<float> normal;
    for (auto& value : vectors) {
        value = normal(rng);
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    const auto create = []() {
        auto index = vsag::Factory::CreateIndex("hgraph", GDAQParameters());
        REQUIRE(index.has_value());
        return index.value();
    };
    auto index = create();
    const auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    const auto check_growth = [&](const vsag::IndexPtr& target) {
        auto distances = [&] {
            return target->CalcDistancesById(vectors.data(), ids.data(), count, false);
        };
        auto reference = distances();
        REQUIRE(reference.has_value());
        std::promise<void> start;
        auto ready = start.get_future();
        auto worker = std::async(std::launch::async, [&] {
            start.set_value();
            for (int i = 0; i < 128; ++i) {
                auto actual = distances();
                if (!actual.has_value() || std::memcmp(actual.value()->GetDistances(),
                                                       reference.value()->GetDistances(),
                                                       count * sizeof(float)) != 0)
                    return false;
            }
            return true;
        });
        ready.wait();
        auto extra_ids = ids;
        auto extra = vsag::Dataset::Make()
                         ->Dim(dim)
                         ->NumElements(count)
                         ->Ids(extra_ids.data())
                         ->Float32Vectors(vectors.data())
                         ->Owner(false);
        for (int batch = 1; batch <= 3; ++batch) {
            std::iota(extra_ids.begin(), extra_ids.end(), batch * count);
            auto added = target->Add(extra);
            REQUIRE(added.has_value());
            REQUIRE(added.value().empty());
        }
        REQUIRE(worker.get());
    };
    SECTION("concurrent memory growth") {
        check_growth(index);
        return;
    }
    // A replacement must change the prefix and supplement without appending a row.
    auto replacement = vsag::Dataset::Make()
                           ->NumElements(1)
                           ->Dim(dim)
                           ->Float32Vectors(vectors.data())
                           ->Owner(false);
    // Updating codes does not rebuild graph edges. Replace an existing neighbor.
    auto neighbors = index->KnnSearch(replacement, k, R"({"hgraph":{"ef_search":100}})");
    REQUIRE(neighbors.has_value());
    REQUIRE(neighbors.value()->GetDim() == k);
    const auto neighbor = neighbors.value()->GetIds()[1];
    REQUIRE(neighbor != 0);
    const auto updated = index->UpdateVector(neighbor, replacement, true);
    REQUIRE(updated.has_value());
    REQUIRE(updated.value());
    REQUIRE(index->GetNumElements() == count);

    auto restored = create();
    std::stringstream stream;
    SECTION("stream") {
        REQUIRE(index->Serialize(stream).has_value());
        REQUIRE(restored->Deserialize(stream).has_value());
    }
    SECTION("reader set") {
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        vsag::ReaderSet readers;
        for (const auto& key : bytes.value().GetKeys()) {
            readers.Set(key, std::make_shared<fixtures::TestReader>(bytes.value().Get(key)));
        }
        REQUIRE(restored->Deserialize(readers).has_value());
    }
    SECTION("binary set") {
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        REQUIRE(restored->Deserialize(bytes.value()).has_value());
    }
#if HAVE_LIBAIO
    SECTION("async copies and replacements cannot corrupt source codes") {
        const auto path =
            std::filesystem::temp_directory_path() /
            ("gdaq-tail-" +
             std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        const std::string component = GENERATE("base_supplement", "raw_vector", "graph");
        CAPTURE(component);
        const auto config = GDAQParameters(R"(,"store_raw_vector":true,")" + component +
                                           R"(_io_type":"async_io",")" + component +
                                           R"(_file_path":")" + path.string() + "\"");
        auto disk = vsag::Factory::CreateIndex("hgraph", config);
        REQUIRE(disk.has_value());
        REQUIRE(disk.value()->Build(base).has_value());
        const auto query = vsag::Dataset::Make()
                               ->NumElements(1)
                               ->Dim(dim)
                               ->Float32Vectors(vectors.data())
                               ->Owner(false);
        const auto search = [&] {
            return disk.value()->KnnSearch(
                query, k, R"({"hgraph":{"ef_search":100,"rabitq_one_bit_search":false}})");
        };
        auto before = search();
        REQUIRE(before.has_value());
        const auto unsupported = [](const auto& result) {
            REQUIRE_FALSE(result.has_value());
            REQUIRE(result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        };
        unsupported(disk.value()->Clone());
        unsupported(disk.value()->ExportModel());
        unsupported(disk.value()->UpdateVector(1, query, true));
        unsupported(disk.value()->UpdateVector(1, query, false));
        auto after = search();
        REQUIRE(after.has_value());
        REQUIRE(before.value()->GetDim() == k);
        REQUIRE(after.value()->GetDim() == k);
        REQUIRE(std::equal(
            before.value()->GetIds(), before.value()->GetIds() + k, after.value()->GetIds()));
        REQUIRE(std::equal(before.value()->GetDistances(),
                           before.value()->GetDistances() + k,
                           after.value()->GetDistances()));
        check_growth(disk.value());
        return;
    }
#endif

    for (int64_t i = 0; i < 16; ++i) {
        if (i == neighbor) {
            continue;
        }
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(vectors.data() + dim * i)
                         ->Owner(false);
        float coarse = 0;
        for (const auto* params : {R"({"hgraph":{"ef_search":100,"enable_reorder":false}})",
                                   R"({"hgraph":{"ef_search":100}})"}) {
            auto before = index->KnnSearch(query, k, params);
            auto after = restored->KnnSearch(query, k, params);
            REQUIRE(before.has_value());
            REQUIRE(after.has_value());
            REQUIRE(before.value()->GetDim() == k);
            REQUIRE(after.value()->GetDim() == k);
            const auto* labels = before.value()->GetIds();
            const auto* distances = before.value()->GetDistances();
            if (i == 0) {
                REQUIRE(std::min(labels[0], labels[1]) == 0);
                REQUIRE(std::max(labels[0], labels[1]) == neighbor);
                REQUIRE(distances[0] == distances[1]);
            } else {
                REQUIRE(labels[0] == i);
            }
            REQUIRE(std::memcmp(labels, after.value()->GetIds(), k * sizeof(int64_t)) == 0);
            REQUIRE(std::memcmp(distances, after.value()->GetDistances(), k * sizeof(float)) == 0);
            if (coarse == 0) {
                REQUIRE(distances[0] > 0);
                coarse = distances[0];
            } else {
                REQUIRE(distances[0] < coarse);
            }
        }
    }
    // Each worker owns its query and scratch buffers, sharing only the index.
    const auto search = [&](int64_t i) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(vectors.data() + dim * i)
                         ->Owner(false);
        auto result = restored->KnnSearch(query, k, R"({"hgraph":{"ef_search":100}})");
        std::vector<std::pair<int64_t, float>> hits;
        if (result.has_value() && result.value()->GetDim() == k) {
            for (int64_t j = 0; j < k; ++j) {
                hits.emplace_back(result.value()->GetIds()[j], result.value()->GetDistances()[j]);
            }
        }
        return hits;
    };
    std::vector<decltype(search(0))> reference;
    for (int64_t i = 0; i < 16; ++i) {
        reference.push_back(search(i));
        REQUIRE(reference.back().size() == k);
    }
    std::vector<std::future<bool>> workers;
    for (int worker = 0; worker < 4; ++worker) {
        workers.emplace_back(std::async(std::launch::async, [&, worker]() {
            for (int step = 0; step < 32; ++step) {
                const auto i = (step + worker) % 16;
                if (search(i) != reference[i]) {
                    return false;
                }
            }
            return true;
        }));
    }
    for (auto& worker : workers) {
        REQUIRE(worker.get());
    }
}

TEST_CASE("HGraph GDAQ held-out recall against exhaustive L2", "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 128, count = 2048, k = 10, queries = 48;
    std::mt19937 rng(175);
    std::normal_distribution<float> normal;
    std::vector<float> data((count + queries) * dim);
    for (auto& x : data) {
        x = normal(rng);
    }
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto index = vsag::Factory::CreateIndex("hgraph", GDAQParameters("", dim));
    REQUIRE(index.has_value());
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    auto built = index.value()->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    const std::vector<std::string> modes = {
        R"({"hgraph":{"ef_search":300,"enable_reorder":false}})",
        R"({"hgraph":{"ef_search":300,"rabitq_one_bit_search":false}})",
        R"({"hgraph":{"ef_search":300}})",
        R"({"hgraph":{"ef_search":300,"rabitq_one_bit_search":true}})"};
    std::vector<int> hits(modes.size());
    for (int64_t q = 0; q < queries; ++q) {
        auto* x = data.data() + (count + q) * dim;
        auto query =
            vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(x)->Owner(false);
        std::vector<std::pair<float, int64_t>> truth;
        for (int64_t i = 0; i < count; ++i) {
            float score = 0;
            for (int64_t j = 0; j < dim; ++j) {
                const float diff = x[j] - data[i * dim + j];
                score += diff * diff;
            }
            truth.emplace_back(score, i);
        }
        std::partial_sort(truth.begin(), truth.begin() + k, truth.end());
        vsag::DatasetPtr default_result;
        for (uint64_t m = 0; m < modes.size(); ++m) {
            auto result = index.value()->KnnSearch(query, k, modes[m]);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == k);
            const auto* found = result.value()->GetIds();
            if (m == 2) {
                default_result = result.value();
            } else if (m == 3) {
                REQUIRE(std::equal(found, found + k, default_result->GetIds()));
                const auto* scores = result.value()->GetDistances();
                REQUIRE(std::equal(scores, scores + k, default_result->GetDistances()));
            }
            for (int64_t i = 0; i < k; ++i) {
                hits[m] += std::find(found, found + k, truth[i].second) != found + k;
            }
        }
    }
    CAPTURE(hits);
    REQUIRE(hits[0] >= 0.35 * k * queries);
    REQUIRE(hits[1] >= 0.85 * k * queries);
    REQUIRE(hits[1] > hits[0]);
    REQUIRE(hits[2] >= 0.35 * k * queries);
}

TEST_CASE("GDAQ dispatched scoring agrees with scalar decoding", "[ft][hgraph][gdaq]") {
    for (const uint64_t dim : {64, 128, 65536}) {
        std::vector<uint8_t> widths(dim / 8);
        for (uint64_t i = 0; i < widths.size(); ++i) {
            widths[i] = 2 + i % 2;
        }
        auto leaf = widths;
        for (auto& width : leaf) {
            width += 4;
        }
        vsag::gdaq::JointCodec codec(std::vector<vsag::gdaq::Axis>(dim, {1, 0, 3}), widths, leaf);
        std::vector<uint8_t> high(codec.BaseSize()), low(codec.TailSize());
        std::vector<float> x(dim), q(dim), coeff(3 * dim);
        std::mt19937 rng(71);
        std::normal_distribution<float> normal;
        for (uint64_t i = 0; i < dim; ++i) {
            x[i] = normal(rng);
            q[i] = normal(rng);
            coeff[i] = 0.3F;
        }
        codec.Encode(x.data(), high.data(), low.data());
        CAPTURE(dim, codec.HasPackedDistance());
        const auto close = [](float a, float b) {
            return std::abs(a - b) <= 2e-5F * std::max(1.0F, b);
        };
        REQUIRE(close(codec.Score<true>(q.data(), high.data(), low.data()),
                      codec.Distance<true>(q.data(), high.data(), low.data())));
        REQUIRE(close(codec.PrefixScore(q.data(), high.data(), coeff.data()),
                      codec.ScalarPrefixScore(q.data(), high.data(), coeff.data())));
    }
}

TEST_CASE("HGraph GDAQ concurrent replacement publishes whole scores", "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 128, count = 256;
    std::vector<float> data(count * dim);
    std::mt19937 rng(987);
    std::normal_distribution<float> normal;
    for (auto& value : data) {
        value = normal(rng);
    }
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    auto created = vsag::Factory::CreateIndex("hgraph", GDAQParameters("", dim));
    REQUIRE(created.has_value());
    auto index = created.value();
    auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    std::vector<float> other(data.begin(), data.begin() + dim);
    for (auto& v : other) {
        v *= 0.55F;
    }
    const auto row = [](float* x) {
        return vsag::Dataset::Make()->NumElements(1)->Dim(128)->Float32Vectors(x)->Owner(false);
    };
    const auto replace = [&](bool alternate) {
        const auto result =
            index->UpdateVector(0, row(alternate ? other.data() : data.data()), true);
        return result.has_value() && result.value();
    };
    const auto score = [&](bool full) {
        auto result =
            index->KnnSearch(row(data.data()),
                             1,
                             full ? R"({"hgraph":{"ef_search":64,"rabitq_one_bit_search":false}})"
                                  : R"({"hgraph":{"ef_search":64,"enable_reorder":false}})");
        if (!result.has_value() || result.value()->GetDim() != 1 ||
            result.value()->GetIds()[0] != 0) {
            return -1.0F;
        }
        return result.value()->GetDistances()[0];
    };
    REQUIRE(replace(false));
    const float before[] = {score(false), score(true)};
    SECTION("invalid replacement cannot change either stream") {
        for (float bad : {std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN(),
                          std::numeric_limits<float>::max()}) {
            other.back() = bad;
            for (bool force : {true, false}) {
                auto result = index->UpdateVector(0, row(other.data()), force);
                REQUIRE_FALSE(result.has_value());
                REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
                REQUIRE(score(false) == before[0]);
                REQUIRE(score(true) == before[1]);
            }
        }
        return;
    }
    SECTION("missing FP32 iterator query") {
        std::vector<uint16_t> half(dim);
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float16Vectors(half.data())
                         ->Owner(false);
        vsag::IteratorContext* ctx = nullptr;
        auto result = index->KnnSearch(
            query, 1, R"({"hgraph":{"ef_search":64}})", vsag::FilterPtr(nullptr), ctx, false);
        std::unique_ptr<vsag::IteratorContext> owner(ctx);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        return;
    }
    SECTION("concurrent replacement") {
        REQUIRE(replace(true));
        const float after[] = {score(false), score(true)};
        for (int mode : {0, 1}) {
            REQUIRE(before[mode] >= 0);
            REQUIRE(after[mode] >= 0);
            REQUIRE(before[mode] != after[mode]);
        }
        std::promise<void> start;
        auto ready = start.get_future().share();
        auto writer = std::async(std::launch::async, [&]() {
            ready.wait();
            for (int i = 0; i < 2048; ++i) {
                if (!replace(i % 2 != 0))
                    return false;
            }
            return true;
        });
        auto reader = std::async(std::launch::async, [&]() {
            ready.wait();
            for (int i = 0; i < 512; ++i) {
                const int mode = i % 2;
                const float d = score(mode != 0);
                if (d != before[mode] && d != after[mode])
                    return false;
            }
            return true;
        });
        start.set_value();
        REQUIRE(writer.get());
        REQUIRE(reader.get());
    }
}

TEST_CASE("HGraph GDAQ filtered scan uses the joint score before thresholding",
          "[ft][hgraph][gdaq]") {
    struct FirstRow final : vsag::Filter {
        using vsag::Filter::CheckValid;
        bool
        CheckValid(int64_t id) const override {
            return id == 0;
        }
        float
        ValidRatio() const override {
            return 1.0F / 512;
        }
    };
    constexpr int64_t n = 512, dim = 64;
    std::vector<float> x(n * dim);
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(911);
    std::normal_distribution<float> normal;
    for (auto& value : x) {
        value = normal(rng);
    }
    auto created =
        vsag::Factory::CreateIndex("hgraph", GDAQParameters(R"(,"store_raw_vector":false)"));
    REQUIRE(created.has_value());
    auto index = created.value();
    auto base = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(x.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(x.data())->Owner(false);
    const auto full =
        index->KnnSearch(query, 1, R"({"hgraph":{"ef_search":128,"rabitq_one_bit_search":false}})");
    REQUIRE(full.has_value());
    REQUIRE(full.value()->GetDim() == 1);
    REQUIRE(full.value()->GetIds()[0] == 0);
    const float fine = full.value()->GetDistances()[0];
    vsag::FilterPtr filter = std::make_shared<FirstRow>();
    const auto prefix = index->KnnSearch(
        query,
        1,
        R"({"hgraph":{"ef_search":128,"brute_force_threshold":1.0,"enable_reorder":false}})",
        filter);
    REQUIRE(prefix.has_value());
    REQUIRE(prefix.value()->GetDim() == 1);
    const float coarse = prefix.value()->GetDistances()[0];
    REQUIRE(coarse > fine);
    for (const auto* mode : {"true", "false"}) {
        const auto params =
            std::string(R"({"threshold":)") + std::to_string((coarse + fine) / 2) +
            R"(,"hgraph":{"ef_search":128,"brute_force_threshold":1.0,"rabitq_one_bit_search":)" +
            mode + "}}";
        const auto hit = index->KnnSearch(query, 1, params, filter);
        REQUIRE(hit.has_value());
        REQUIRE(hit.value()->GetDim() == 1);
        REQUIRE(hit.value()->GetIds()[0] == 0);
        REQUIRE(hit.value()->GetDistances()[0] == fine);
    }
}

TEST_CASE("HGraph GDAQ rejects malformed training data before projection", "[ft][hgraph][gdaq]") {
    auto index = vsag::Factory::CreateIndex("hgraph", GDAQParameters());
    REQUIRE(index.has_value());
    std::vector<float> values(32);
    auto bad =
        vsag::Dataset::Make()->NumElements(2)->Dim(16)->Float32Vectors(values.data())->Owner(false);
    REQUIRE_FALSE(index.value()->Train(bad).has_value());
    bad->Dim(64)->NumElements(-1);
    REQUIRE_FALSE(index.value()->Train(bad).has_value());
    bad->NumElements(std::numeric_limits<int64_t>::max());
    REQUIRE_FALSE(index.value()->Train(bad).has_value());
    bad->NumElements(2)->Float32Vectors(nullptr);
    REQUIRE_FALSE(index.value()->Train(bad).has_value());
}

TEST_CASE("GDAQ rejects nonfinite histogram coordinates before integer conversion",
          "[ft][hgraph][gdaq]") {
    const vsag::gdaq::Axis axis{1, 0, 3};
    REQUIRE_THROWS_AS(axis.Encode(std::numeric_limits<float>::quiet_NaN(), 6),
                      std::invalid_argument);
    REQUIRE_THROWS_AS(axis.Encode(std::numeric_limits<float>::infinity(), 6),
                      std::invalid_argument);
    constexpr int64_t rows = 131080, dim = 16;
    std::vector<float> x(rows * dim, 0.0F);
    x[(rows - 1) * dim] = std::numeric_limits<float>::quiet_NaN();
    auto index = vsag::Factory::CreateIndex("hgraph", GDAQParameters("", dim));
    REQUIRE(index.has_value());
    auto bad =
        vsag::Dataset::Make()->NumElements(rows)->Dim(dim)->Float32Vectors(x.data())->Owner(false);
    REQUIRE_FALSE(index.value()->Train(bad).has_value());
}

TEST_CASE("HGraph GDAQ invalid Add leaves the entire label batch reusable", "[ft][hgraph][gdaq]") {
    constexpr int64_t dim = 64, count = 128;
    std::vector<float> data((count + 2) * dim, 0.0F);
    std::vector<int64_t> ids(count + 2);
    std::iota(ids.begin(), ids.end(), 0);
    for (int64_t i = 0; i < count + 2; ++i) {
        data[i * dim] = static_cast<float>(i);
    }
    auto index = vsag::Factory::CreateIndex("hgraph", GDAQParameters());
    REQUIRE(index.has_value());
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Owner(false);
    REQUIRE(index.value()->Build(base).has_value());
    auto extra = vsag::Dataset::Make()
                     ->NumElements(2)
                     ->Dim(dim)
                     ->Ids(ids.data() + count)
                     ->Float32Vectors(data.data() + count * dim)
                     ->Owner(false);
    for (float invalid :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::max()}) {
        data.back() = invalid;
        auto failed = index.value()->Add(extra);
        REQUIRE_FALSE(failed.has_value());
        REQUIRE(failed.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index.value()->GetNumElements() == count);
    }
    data.back() = 0;
    auto retry = index.value()->Add(extra);
    REQUIRE(retry.has_value());
    REQUIRE(retry.value().empty());
    REQUIRE(index.value()->GetNumElements() == count + 2);
}

TEST_CASE("GDAQ trains with disjoint capped PCA and local samples", "[ft][hgraph][gdaq]") {
    constexpr int64_t rows = 131072 + 32768, dim = 16;
    std::vector<float> x(rows * dim);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    for (auto& v : x) {
        v = normal(rng);
    }
    auto index = vsag::Factory::CreateIndex("hgraph", GDAQParameters("", dim));
    REQUIRE(index.has_value());
    auto data =
        vsag::Dataset::Make()->NumElements(rows)->Dim(dim)->Float32Vectors(x.data())->Owner(false);
    REQUIRE(index.value()->Train(data).has_value());
}

TEST_CASE("GDAQ validates IDs before dispatching batch builds", "[ft][hgraph][gdaq]") {
    std::vector<float> x(2 * 64, 1.0F);
    auto data =
        vsag::Dataset::Make()->NumElements(2)->Dim(64)->Float32Vectors(x.data())->Owner(false);
    for (auto type : {"odescent", "nsw", "pipnn"}) {
        CAPTURE(type);
        auto index = vsag::Factory::CreateIndex(
            "hgraph", GDAQParameters(std::string(R"(,"graph_type":")") + type + "\""));
        REQUIRE(index.has_value());
        auto built = index.value()->Build(data);
        REQUIRE_FALSE(built.has_value());
        REQUIRE(built.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(index.value()->GetNumElements() == 0);
    }
}

TEST_CASE("GDAQ visible labels always have complete persistent codes", "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 512, dim = 64;
    std::vector<float> x(n * dim);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    for (auto& v : x) v = normal(rng);
    std::vector<int64_t> ids(n);
    std::iota(ids.begin(), ids.end(), 0);
    auto data = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(x.data())
                    ->Owner(false);
    auto created =
        vsag::Factory::CreateIndex("hgraph", GDAQParameters(R"(,"base_io_type":"memory_io")"));
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(data).has_value());
    std::iota(ids.begin(), ids.end(), n);
    auto writer = std::async(std::launch::async, [&] { return index->Add(data); });
    for (int64_t i = 0; i < n; ++i) {
        if (!index->CheckIdExist(n + i)) {
            while (!index->CheckIdExist(n + i) &&
                   writer.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready)
                std::this_thread::yield();
        }
        const int64_t pair[] = {i, n + i};
        auto scores = index->CalcDistancesById(x.data(), pair, 2, false);
        REQUIRE(scores.has_value());
        REQUIRE(scores.value()->GetDistances()[0] == scores.value()->GetDistances()[1]);
    }
    auto result = writer.get();
    REQUIRE(result.has_value());
    REQUIRE(result.value().empty());
}

TEST_CASE("GDAQ concurrent scans skip unpublished label holes", "[ft][hgraph][gdaq]") {
    constexpr int64_t n = 128, dim = 64, first = 50000;
    struct Inspect final : vsag::Filter {
        mutable std::atomic<bool> invalid{false};
        using vsag::Filter::CheckValid;
        bool
        CheckValid(int64_t label) const override {
            if (label < first || label >= first + 3 * n)
                invalid.store(true);
            return true;
        }
        float
        ValidRatio() const override {
            return 0.5F;
        }
    };
    std::vector<int64_t> ids(3 * n);
    std::iota(ids.begin(), ids.end(), first);
    std::vector<float> x(3 * n * dim);
    std::mt19937 rng(911);
    std::normal_distribution<float> normal;
    for (auto& v : x) v = normal(rng);
    auto batch = [&](int i) {
        return vsag::Dataset::Make()
            ->NumElements(n)
            ->Dim(dim)
            ->Ids(ids.data() + i * n)
            ->Float32Vectors(x.data() + i * n * dim)
            ->Owner(false);
    };
    auto created = vsag::Factory::CreateIndex("hgraph", GDAQParameters());
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(batch(0)).has_value());
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(x.data())->Owner(false);
    auto inspect = std::make_shared<Inspect>();
    vsag::FilterPtr filter = inspect;
    std::promise<void> start;
    auto gate = start.get_future().share();
    auto add = [&](int i) {
        gate.wait();
        auto result = index->Add(batch(i));
        return result.has_value() && result.value().empty();
    };
    auto a = std::async(std::launch::async, add, 1);
    auto b = std::async(std::launch::async, add, 2);
    start.set_value();
    for (int i = 0; i < 64; ++i) {
        auto result = index->KnnSearch(
            query, 10, R"({"hgraph":{"ef_search":128,"brute_force_threshold":1.0}})", filter);
        REQUIRE(result.has_value());
        REQUIRE_FALSE(inspect->invalid.load());
    }
    REQUIRE(a.get());
    REQUIRE(b.get());
    REQUIRE(index->GetNumElements() == 3 * n);
}

TEST_CASE("GDAQ failed Add reservations remain hidden after reload and later Add",
          "[ft][hgraph][gdaq]") {
    struct Pool final : vsag::ThreadPool {
        bool reject = false;
        void
        WaitUntilEmpty() override {
        }
        void
        SetQueueSizeLimit(uint64_t) override {
        }
        void
        SetPoolSize(uint64_t) override {
        }
        std::future<void>
        Enqueue(std::function<void()> task) override {
            if (reject)
                throw std::bad_alloc();
            task();
            return {};
        }
    };
    auto pool = std::make_shared<Pool>();
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool);
    vsag::Engine engine(&resource);
    const bool mci = GENERATE(false, true);
    CAPTURE(mci);
    const auto config =
        std::string(R"({"dtype":"float32","metric_type":"l2","dim":64,"index_param":{
        "max_degree":16,"ef_construction":64,"build_thread_count":2,"base_quantization_type":"gdaq")") +
        (mci ? R"(,"use_mci":true,"mci_mcs":8,"mci_clique_max":4,"mci_incremental_clique_max":4)"
             : "") +
        "}}";
    auto created = engine.CreateIndex("hgraph", config);
    REQUIRE(created.has_value());
    auto index = created.value();
    constexpr int64_t dim = 64, n = 32;
    std::vector<float> x((n + 2) * dim, 0);
    std::vector<int64_t> labels(n + 2);
    std::iota(labels.begin(), labels.end(), 100);
    for (int i = 0; i < n + 2; ++i) x[i * dim + i] = 1;
    auto rows = [&](int i, int count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(labels.data() + i)
            ->Float32Vectors(x.data() + dim * i)
            ->Owner(false);
    };
    REQUIRE(index->Build(rows(0, n)).has_value());
    pool->reject = true;
    auto failed = index->Add(rows(n, 1));
    pool->reject = false;
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(index->GetNumElements() == n);
    auto restored = engine.CreateIndex("hgraph", config).value();
    SECTION("binary") {
        auto bytes = index->Serialize();
        REQUIRE(bytes.has_value());
        REQUIRE(restored->Deserialize(bytes.value()).has_value());
    }
    SECTION("stream round trip") {
        std::stringstream stream;
        if (mci) {
            // MCI supports the ordinary stream format, not SerializeStreaming.
            REQUIRE(index->Serialize(stream).has_value());
            REQUIRE(restored->Deserialize(stream).has_value());
        } else {
            REQUIRE(index->SerializeStreaming(stream).has_value());
            REQUIRE(restored->DeserializeStreaming(stream).has_value());
        }
    }
    struct All final : vsag::Filter {
        using vsag::Filter::CheckValid;
        bool
        CheckValid(int64_t) const override {
            return true;
        }
        float
        ValidRatio() const override {
            return 0.5F;
        }
    };
    vsag::FilterPtr filter = std::make_shared<All>();
    for (auto& target : {index, restored}) {
        REQUIRE(target->GetNumElements() == n);
        for (int added : {0, 1}) {
            if (added) {
                auto result = target->Add(rows(n + 1, 1));
                REQUIRE(result.has_value());
                REQUIRE(result.value().empty());
            }
            REQUIRE_FALSE(target->CheckIdExist(labels[n]));
            REQUIRE_FALSE(target->CalcDistanceById(rows(n, 1), labels[n]).has_value());
            REQUIRE(target->GetNumElements() == n + added);
            auto result =
                target->KnnSearch(rows(n, 1),
                                  n + 2,
                                  R"({"hgraph":{"ef_search":64,"brute_force_threshold":1.0}})",
                                  filter);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == n + added);
            auto ids = result.value()->GetIds();
            REQUIRE(std::find(ids, ids + n + added, labels[n]) == ids + n + added);
        }
        auto retry = target->Add(rows(n, 1));
        REQUIRE(retry.has_value());
        REQUIRE(retry.value().empty());
        REQUIRE(target->CheckIdExist(labels[n]));
        REQUIRE(target->GetNumElements() == n + 2);
        auto saved = target->Serialize();
        REQUIRE(saved.has_value());
        auto again = engine.CreateIndex("hgraph", config).value();
        REQUIRE(again->Deserialize(saved.value()).has_value());
        REQUIRE(again->GetNumElements() == n + 2);
        REQUIRE(again->CalcDistanceById(rows(n, 1), labels[n]).has_value());
    }
}

TEST_CASE("GDAQ small non-forced replacements must change joint distances", "[ft][hgraph][gdaq]") {
    auto index =
        vsag::Factory::CreateIndex("hgraph", GDAQParameters(R"(,"store_raw_vector":false)", 32))
            .value();
    std::vector<float> x(64, 0);
    x[0] = 0.01F;
    x[32] = -0.01F;
    int64_t ids[] = {10, 20};
    auto data =
        vsag::Dataset::Make()->NumElements(2)->Dim(32)->Ids(ids)->Float32Vectors(x.data())->Owner(
            false);
    REQUIRE(index->Build(data).has_value());
    std::vector<float> y(32, 0);
    y[0] = -0.01F;
    auto q = vsag::Dataset::Make()->NumElements(1)->Dim(32)->Float32Vectors(y.data())->Owner(false);

    const auto before = index->CalcDistanceById(q, 10, true).value();
    REQUIRE_FALSE(index->UpdateVector(10, q, false).value());
    REQUIRE(index->CalcDistanceById(q, 10, true).value() == before);
    y[0] = 0.006F;
    const auto old_distance = index->CalcDistanceById(q, 10, true).value();
    REQUIRE(index->UpdateVector(10, q, false).value());
    REQUIRE(index->CalcDistanceById(q, 10, true).value() < old_distance);
}
