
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
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <thread>
#include <tuple>
#include <vector>

#include "algorithm/hgraph/hgraph.h"
#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "core/test_budget.h"
#include "framework/daily_test_plan.h"
#include "framework/test_budget_context.h"
#include "framework/test_reader.h"
#include "functest.h"
#include "hgraph_scenario_helpers.h"
#include "impl/filter/iterator_filter.h"
#include "index/hgraph/hgraph_test_fixture.h"
#include "inner_string_params.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "typing.h"
#include "vsag/deserialize_reader.h"
#include "vsag/engine.h"
#include "vsag/filter.h"
#include "vsag/options.h"
#include "vsag/resource.h"
#include "vsag/search_request.h"
#include "vsag/serialize_writer.h"

using namespace fixtures::hgraph_scenario;

static void
TestHGraphConcurrentAdd(const fixtures::HGraphTestIndexPtr& test_index,
                        const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                const HGraphBuildBlockLimit block_size;

                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();

                TestIndex::TestConcurrentAdd(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
                    HGraphTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE("HGraph Concurrent Add",
                     "[ft][build][concurrent][hgraph]",
                     TestHGraphConcurrentAdd)

static void
TestHGraphConcurrentAddSearchRemove(const fixtures::HGraphTestIndexPtr& test_index,
                                    const fixtures::HGraphResourcePtr& resource) {
    using namespace fixtures;
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    const HGraphBuildBlockLimit block_size;

    for (auto metric_type : resource->metric_types) {
        for (auto raw_dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                auto dim = raw_dim;
                fixtures::daily::Phase configuration_phase(
                    "Quantizer",
                    {{"metric", metric_type}, {"dim", dim}, {"quantizer", base_quantization_str}});
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                if (HGraphTestIndex::IsRaBitQ(base_quantization_str) &&
                    dim < fixtures::RABITQ_MIN_RACALL_DIM) {
                    dim = fixtures::RABITQ_MIN_RACALL_DIM;
                }

                HGraphBuildInput input{{metric_type, dim, base_quantization_str},
                                       resource->base_count};
                input.build.support_remove = true;
                input.build.graph_type = resource->graph_type;
                auto index = input.Create(test_index->name);
                auto dataset = input.MakeDataset();
                TestIndex::TestConcurrentAddSearchRemove(index, dataset, search_param, true);
            }
        }
    }
}

HGRAPH_PR_DAILY_CASE_WITH_PIPNN("HGraph Concurrent Add Search Remove",
                                "[ft][build][concurrent][hgraph]",
                                TestHGraphConcurrentAddSearchRemove)

TEST_CASE("HGraph Concurrent Read Write", "[ft][concurrent][hgraph]") {
    constexpr uint32_t op_num = 10000;
    constexpr uint32_t dim = 128;
    constexpr uint32_t top_k = 5;
    constexpr float read_ratio = 0.8F;
    constexpr uint32_t thread_num = 5;
    constexpr uint32_t seed = 424242;

    std::vector<std::vector<float>> dataset;
    dataset.reserve(op_num);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-10.0, 10.0);
    for (uint32_t i = 0; i < op_num; ++i) {
        std::vector<float> vector_data;
        vector_data.reserve(dim);
        for (uint32_t j = 0; j < dim; ++j) {
            vector_data.emplace_back(dist(rng));
        }
        dataset.emplace_back(std::move(vector_data));
    }

    std::string search_params = R"({
        "hgraph": {
          "ef_search": 100
        }
    })";

    const auto hgraph_params = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "base_quantization_type": "fp32",
            "base_io_type": "block_memory_io",
            "max_degree": 32,
            "ef_construction": 100,
            "alpha":1.2,
            "use_reorder": false
        }}
    }})",
                                           dim);
    auto build_res = vsag::Factory::CreateIndex("hgraph", hgraph_params);
    REQUIRE(build_res.has_value());
    auto vsag_index = std::move(build_res.value());

    std::atomic<uint32_t> actual_read_num{0};
    std::atomic<uint32_t> actual_write_num{0};
    constexpr uint32_t expect_read_num = op_num * read_ratio;
    constexpr uint32_t expect_write_num = op_num - expect_read_num;
    std::atomic<uint32_t> successful_reads{0};
    std::atomic<uint32_t> successful_writes{0};

    auto test_func = [&](uint32_t worker) {
        // Decide whether each operation is a write or a read.
        std::mt19937 gen(seed + 1 + worker);
        std::uniform_real_distribution<float> dist(0.0, 1.0);

        uint32_t local_read_num{0};
        uint32_t local_write_num{0};

        auto write_func = [&]() {
            uint32_t old_value = actual_write_num.fetch_add(1);
            if (old_value >= expect_write_num) {
                return;
            }

            int64_t vec_id = static_cast<int64_t>(old_value);
            auto base = vsag::Dataset::Make();
            base->NumElements(1)
                ->Dim(dim)
                ->Ids(&vec_id)
                ->Float32Vectors(dataset[old_value].data())
                ->Owner(false);

            // Add one vector to the graph index.
            auto res = vsag_index->Add(base);
            if (!res.has_value()) {
                std::cout << "put error: " << res.error().message << std::endl;
            } else if (res.value().empty()) {
                ++local_write_num;
            }
        };

        auto read_func = [&]() {
            uint32_t old_value = actual_read_num.fetch_add(1);
            if (old_value >= expect_read_num) {
                return;
            }

            auto query = vsag::Dataset::Make();
            query->NumElements(1)
                ->Dim(dim)
                ->Float32Vectors(dataset[old_value].data())
                ->Owner(false);

            // Do knn search.
            auto res = vsag_index->KnnSearch(query, top_k, search_params);
            if (!res.has_value()) {
                std::cout << "query error: " << res.error().message << std::endl;
            } else {
                ++local_read_num;
            }
        };

        while (true) {
            if (actual_read_num >= expect_read_num && actual_write_num >= expect_write_num) {
                break;
            }

            if (actual_read_num >= expect_read_num) {
                write_func();
            } else if (actual_write_num >= expect_write_num) {
                read_func();
            } else if (dist(gen) > read_ratio) {
                write_func();
            } else {
                read_func();
            }
        }
        successful_reads += local_read_num;
        successful_writes += local_write_num;
    };

    std::vector<std::thread> threads;
    threads.reserve(thread_num);
    for (uint32_t i = 0; i < thread_num; ++i) {
        threads.emplace_back(test_func, i);
    }

    for (auto& thread : threads) {
        thread.join();
    }
    // Catch2 assertions run only on the test thread, after all operations finish.
    REQUIRE(successful_reads.load() == expect_read_num);
    REQUIRE(successful_writes.load() == expect_write_num);
    REQUIRE(vsag_index->GetNumElements() == expect_write_num);
}

namespace {

class ConcurrentTuneScenario {
public:
    explicit ConcurrentTuneScenario(const std::string& graph_type)
        : vectors_(num_vectors * dim), ids_(num_vectors) {
        auto seed = std::chrono::high_resolution_clock::now().time_since_epoch().count();
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
        for (uint32_t i = 0; i < num_vectors; ++i) {
            ids_[i] = static_cast<int64_t>(i);
            for (uint32_t j = 0; j < dim; ++j) {
                vectors_[i * dim + j] = dist(rng);
            }
        }
        auto base = vsag::Dataset::Make();
        base->NumElements(num_vectors)
            ->Dim(dim)
            ->Ids(ids_.data())
            ->Float32Vectors(vectors_.data())
            ->Owner(false);
        auto index = vsag::Factory::CreateIndex(
            "hgraph", fixtures::WithHGraphGraphType(Parameters(false, true), graph_type));
        REQUIRE(index.has_value());
        index_ = index.value();
        REQUIRE(index_->Build(base).has_value());
        query_.assign(vectors_.begin(), vectors_.begin() + dim);
    }

    void
    ReadBatch() const {
        (void)index_->CalcDistancesById(query_.data(), batch_ids_.data(), batch_ids_.size());
    }

    void
    ReadSingle() const {
        (void)index_->CalcDistanceById(query_.data(), 0);
    }

    template <typename Read>
    void
    CheckTuneWithReaders(bool disable_future_tuning, Read read) const {
        // Start readers before Tune and let them keep running after it returns.
        constexpr int reader_count = 4;
        std::atomic<bool> stop{false};
        std::atomic<uint64_t> cal_count{0};
        std::vector<std::thread> readers;
        for (int i = 0; i < reader_count; ++i) {
            readers.emplace_back([&]() {
                while (!stop.load(std::memory_order_relaxed)) {
                    read();
                    cal_count.fetch_add(1, std::memory_order_relaxed);
                }
            });
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        // When future tuning is allowed, retain raw vectors for the next Tune.
        auto tune_result =
            index_->Tune(Parameters(true, !disable_future_tuning), disable_future_tuning);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        stop.store(true, std::memory_order_relaxed);
        for (auto& thread : readers) {
            thread.join();
        }
        CHECK(tune_result.has_value());
        REQUIRE(cal_count.load() > 0);
    }

private:
    static std::string
    Parameters(bool tuning, bool store_raw_vector) {
        return fmt::format(R"({{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "{}",
                "max_degree": 32,
                "ef_construction": {},
                "build_thread_count": 0{}
            }}
        }})",
                           dim,
                           tuning ? "sq8" : "fp32",
                           tuning ? 100 : 200,
                           store_raw_vector ? ", \"store_raw_vector\": true" : "");
    }

    static constexpr uint32_t dim = 64;
    static constexpr uint32_t num_vectors = 1000;
    std::vector<float> vectors_;
    std::vector<int64_t> ids_;
    std::vector<float> query_;
    const std::array<int64_t, 3> batch_ids_{0, 1, 2};
    vsag::IndexPtr index_;
};

}  // namespace

TEST_CASE("HGraph Concurrent Tune and CalcDistancesById", "[ft][concurrent][hgraph][pipnn]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const ConcurrentTuneScenario scenario(graph_type);
    scenario.CheckTuneWithReaders(true, [&] { scenario.ReadBatch(); });
}

TEST_CASE("HGraph Concurrent Tune and CalcDistanceById (single id)",
          "[ft][concurrent][hgraph][pipnn]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const ConcurrentTuneScenario scenario(graph_type);
    scenario.CheckTuneWithReaders(true, [&] { scenario.ReadSingle(); });
}

TEST_CASE("HGraph Concurrent Tune(disable_future_tuning=false) and CalcDistancesById",
          "[ft][concurrent][hgraph][pipnn]") {
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    const ConcurrentTuneScenario scenario(graph_type);
    scenario.CheckTuneWithReaders(false, [&] { scenario.ReadBatch(); });
}

namespace {

void
CheckConcurrentAddWithSmallResize(bool force_remove) {
    constexpr int kThreads = 8;
    constexpr int64_t kVectorCount = 2000;
    constexpr int64_t kDim = 32;

    nlohmann::json params = {
        {"dtype", "float32"},
        {"metric_type", "l2"},
        {"dim", kDim},
        {"index_param",
         {{"max_degree", 8},
          {"ef_construction", 20},
          {"build_thread_count", 1},
          {"resize_increase_count_bit", 1}}},
    };
    if (force_remove) {
        params["index_param"]["support_force_remove"] = true;
    }
    auto index = vsag::Factory::CreateIndex("hgraph", params.dump()).value();

    std::vector<float> vectors(static_cast<size_t>(kVectorCount * kDim), 0.5f);
    for (int64_t i = 0; i < kVectorCount; ++i) {
        vectors[static_cast<size_t>(i * kDim)] += static_cast<float>(i) * 1e-6f;
    }

    std::atomic<bool> go{false};
    std::atomic<int> ready{0};
    std::atomic<int> add_failures{0};
    std::vector<std::thread> threads;
    threads.reserve(kThreads);

    for (int t = 0; t < kThreads; ++t) {
        threads.emplace_back([&, t]() {
            ready.fetch_add(1, std::memory_order_release);
            while (not go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            int64_t chunk = kVectorCount / kThreads;
            int64_t start = t * chunk;
            int64_t end = (t == kThreads - 1) ? kVectorCount : start + chunk;
            auto ds = vsag::Dataset::Make();
            ds->Dim(kDim)->NumElements(1)->Owner(false);
            for (int64_t i = start; i < end; ++i) {
                ds->Ids(&i)->Float32Vectors(vectors.data() + i * kDim);
                auto res = index->Add(ds);
                if (not res.has_value()) {
                    add_failures.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    while (ready.load(std::memory_order_acquire) < kThreads) {
        std::this_thread::yield();
    }
    go.store(true, std::memory_order_release);

    for (auto& th : threads) {
        th.join();
    }

    REQUIRE(add_failures.load() == 0);
    REQUIRE(index->GetNumElements() == kVectorCount);
}

}  // namespace

TEST_CASE("HGraph concurrent Add with small resize step does not race",
          "[hgraph][concurrent][tsan]") {
    // End-to-end counterpart of the LabelTable unit test.  Adding
    // concurrently from many threads without a prior Build forces
    // frequent HGraph::resize -> LabelTable::Resize.  With
    // resize_increase_count_bit:1, every insertion batch can trigger
    // a reallocation, maximising overlap between the Insert on one
    // thread and the Resize on another.  TSan must find no data race.
    CheckConcurrentAddWithSmallResize(/*force_remove=*/false);
}

TEST_CASE("HGraph concurrent Add with force-remove flag does not race in codes storage",
          "[hgraph][concurrent][tsan]") {
    // This test targets the flatten-codes storage race that occurs when
    // support_force_remove is true: insert_persistent_codes skips the
    // add_mutex_ shared lock in that mode and only serialises on
    // persistent_codes_mutex_.  resize, in turn, reallocates
    // basic_flatten_codes_ under global_mutex_ (via add_mutex_ exclusive
    // in prepare_add_batch).  Before the fix the two paths had no common
    // lock and a concurrent resize could free storage while InsertVector
    // was writing into it, yielding garbage offset/size in ByteIO::Write.
    CheckConcurrentAddWithSmallResize(/*force_remove=*/true);
}
