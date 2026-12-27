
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

#include <fmt/format.h>

#include <atomic>
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <iostream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "algorithm/simq/simq.h"
#include "allocator/memory_record_allocator.h"
#include "impl/thread_pool/default_thread_pool.h"
#include "index/index_impl.h"
#include "simq_test_fixture.h"
#include "storage/footer.h"
#include "storage/stream_reader.h"
#include "vsag/vsag.h"

using namespace vsag;
using namespace fixtures::simq;

TEST_CASE("SIMQ: incremental Add triggers split and preserves recall", "[simq][add]") {
    // Build with a very small max_cluster_size so Add() triggers splits.
    // Use only half the base docs for Build, then Add the rest.
    static constexpr uint64_t BUILD_DOCS = BASE_DOCS / 2;
    static constexpr uint64_t ADD_DOCS = BASE_DOCS - BUILD_DOCS;

    auto ds = generate_dataset();
    TempFile tmp;

    constexpr int64_t coarse_k = 20;
    constexpr int64_t rerank_k = 1000;
    // Small max_cluster_size (20) with ~5% init ratio → splits happen quickly during Add
    auto build_param = make_build_param(tmp.path,
                                        /*init_cluster_ratio=*/0.05f,
                                        /*max_cluster_size=*/20,
                                        /*split_start_idx=*/10,
                                        coarse_k,
                                        rerank_k);
    auto search_param = make_search_param(coarse_k, rerank_k);

    auto r = vsag::Factory::CreateIndex("simq", build_param);
    REQUIRE(r.has_value());
    auto index = r.value();

    // Build on first half
    auto build_ds = ds.BaseRows(0, BUILD_DOCS);
    REQUIRE(index->Build(build_ds).has_value());
    REQUIRE(index->GetNumElements() == static_cast<int64_t>(BUILD_DOCS));

    // Add second half one doc at a time to maximize split triggers
    for (uint64_t i = BUILD_DOCS; i < BUILD_DOCS + ADD_DOCS; ++i) {
        auto add_ds = ds.BaseRows(i, 1);
        REQUIRE(index->Add(add_ds).has_value());
    }
    REQUIRE(index->GetNumElements() == static_cast<int64_t>(BASE_DOCS));

    // Compute ground truth over full BASE_DOCS then check recall
    float total_recall = 0.0f;
    for (uint64_t q = 0; q < QUERY_DOCS; ++q) {
        auto one_query = ds.QueryRows(q);

        auto sr = index->KnnSearch(one_query, TOP_K, search_param, vsag::FilterPtr(nullptr));
        REQUIRE(sr.has_value());
        REQUIRE(sr.value()->GetDim() == TOP_K);
        auto* ret_ids = sr.value()->GetIds();
        // Returned ids must all be valid (in range [0, BASE_DOCS))
        for (int64_t ki = 0; ki < TOP_K; ++ki) REQUIRE(ret_ids[ki] >= 0);
        total_recall +=
            recall_at_k(ret_ids, TOP_K, ds.gt_ids[q].data(), static_cast<int64_t>(TOP_K));
    }

    float mean_recall = total_recall / static_cast<float>(QUERY_DOCS);
    std::cout << "\n[SIMQ Add] Mean Recall@" << TOP_K << " after incremental Add = " << mean_recall
              << "\n";
    REQUIRE(mean_recall >= 0.3f);
}

TEST_CASE("SIMQ immutable representative release and serving roundtrip", "[simq][immutable]") {
    const auto quantization = GENERATE("fp32", "sq8_uniform");
    const auto load_before_transition = GENERATE(false, true);
    constexpr int64_t dim = 32;
    constexpr int64_t docs = 32;
    constexpr uint32_t tokens = 4;
    std::mt19937 random(424242);
    std::vector<float> values(docs * tokens * dim);
    fill_normalized(values.data(), docs * tokens, dim, random);
    std::vector<MultiVector> mvs(docs);
    std::vector<int64_t> ids(docs);
    for (int64_t i = 0; i < docs; ++i) {
        mvs[i] = MultiVector{tokens, values.data() + i * tokens * dim};
        ids[i] = 1000 + i;
    }
    CAPTURE(quantization, load_before_transition);
    auto data = borrow_multivector_rows(dim, mvs.data(), docs, ids.data());
    auto query = borrow_multivector_rows(dim, mvs.data(), 1);
    auto parameters = fmt::format(
        R"({{"dtype":"float32","metric_type":"ip","dim":{},"index_param":{{"base_io_type":"memory_io","quantization_type":"{}","init_cluster_ratio":0.25,"build_thread_count":2}}}})",
        dim,
        quantization);
    fixtures::MemoryRecordAllocator allocator;
    auto index = Factory::CreateIndex("simq", parameters, &allocator).value();
    REQUIRE(index->Build(data).has_value());
    if (load_before_transition) {
        auto serial = index->Serialize();
        REQUIRE(serial.has_value());
        auto loaded = Factory::CreateIndex("simq", parameters, &allocator).value();
        REQUIRE(loaded->Deserialize(serial.value()).has_value());
        index = loaded;
    }
    const auto search = make_wide_search_param();
    auto before = index->KnnSearch(query, 10, search);
    REQUIRE(before.has_value());
    auto check_result = [&](const std::shared_ptr<Index>& serving, const char* stage) {
        CAPTURE(stage);
        auto after = serving->KnnSearch(query, 10, search);
        REQUIRE(after.has_value());
        REQUIRE(after.value()->GetDim() == before.value()->GetDim());
        for (int64_t i = 0; i < before.value()->GetDim(); ++i) {
            REQUIRE(after.value()->GetIds()[i] == before.value()->GetIds()[i]);
            REQUIRE(after.value()->GetDistances()[i] == before.value()->GetDistances()[i]);
        }
        auto added = serving->Add(data);
        REQUIRE_FALSE(added.has_value());
        REQUIRE(added.error().type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
    };
    const auto memory_before = allocator.GetCurrentMemory();
    const auto stats_before = JsonType::Parse(index->GetStats());
    REQUIRE(index->SetImmutable().has_value());
    // 128 tokens: cluster IDs (4B), offsets (4B), distances (4B),
    // cluster counts (32*8B), plus the previously released representative cache.
    const uint64_t representative_bytes = 32 * dim * (std::string(quantization) == "fp32" ? 4 : 1);
    const uint64_t metadata_bytes =
        docs * tokens * (sizeof(InnerIdType) + sizeof(uint32_t) + sizeof(float)) +
        32 * sizeof(uint64_t);
    std::cout << "SIMQ_IMMUTABLE_MEMORY quantization=" << quantization
              << " reloaded=" << load_before_transition << " before=" << memory_before
              << " after=" << allocator.GetCurrentMemory() << "\n";
    REQUIRE(allocator.GetCurrentMemory() + representative_bytes + metadata_bytes <= memory_before);
    const auto stats_after = JsonType::Parse(index->GetStats());
    REQUIRE(stats_after["empty_cluster_count"].GetUint64() ==
            stats_before["empty_cluster_count"].GetUint64());
    REQUIRE(stats_after["assigned_token_count"].GetUint64() ==
            stats_before["assigned_token_count"].GetUint64());
    const auto memory_after = allocator.GetCurrentMemory();
    REQUIRE(index->SetImmutable().has_value());
    REQUIRE(allocator.GetCurrentMemory() == memory_after);
    check_result(index, "immutable");
    // Published immutable state must allow concurrent serving without the build lock.
    std::atomic<bool> concurrent_ok{true};
    std::vector<std::thread> readers;
    for (int t = 0; t < 4; ++t) {
        readers.emplace_back([&] {
            for (int i = 0; i < 8; ++i) {
                auto result = index->KnnSearch(query, 10, search);
                auto range = index->RangeSearch(query, 10.0F, search);
                auto distance = index->CalcDistanceById(query, ids[0]);
                if (not result.has_value() or not range.has_value() or not distance.has_value() or
                    result.value()->GetDim() != before.value()->GetDim()) {
                    concurrent_ok.store(false);
                    return;
                }
                for (int64_t rank = 0; rank < before.value()->GetDim(); ++rank) {
                    if (result.value()->GetIds()[rank] != before.value()->GetIds()[rank] or
                        result.value()->GetDistances()[rank] !=
                            before.value()->GetDistances()[rank]) {
                        concurrent_ok.store(false);
                        return;
                    }
                }
            }
        });
    }
    for (auto& reader_thread : readers) reader_thread.join();
    REQUIRE(concurrent_ok.load());
    // Model an Add that passed the outer immutable check before SetImmutable:
    // resume directly at the backend entry point after the transition.
    // This deterministically exercises the mutex-protected recheck rather than
    // the wrapper fast rejection, without depending on thread scheduling.
    auto impl = std::dynamic_pointer_cast<IndexImpl<SIMQ>>(index);
    REQUIRE(impl != nullptr);
    auto backend = impl->GetInnerIndex();
    const auto count_before_add = backend->GetNumElements();
    try {
        backend->Add(data);
        FAIL("backend Add must reject after the immutable transition");
    } catch (const VsagException& error) {
        REQUIRE(error.error_.type == ErrorType::UNSUPPORTED_INDEX_OPERATION);
        REQUIRE(std::string(error.what()) == "simq: cannot add to an immutable index");
    }
    REQUIRE(backend->GetNumElements() == count_before_add);
    check_result(index, "after rejected backend Add");
    std::stringstream serialized;
    REQUIRE(index->Serialize(serialized).has_value());
    IOStreamReader reader(serialized);
    auto footer = Footer::Parse(reader);
    REQUIRE(footer != nullptr);
    REQUIRE(footer->GetMetadata()->Get("basic_info")["simq_format_version"].GetInt() == 4);
    serialized.seekg(0);
    auto restored = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(restored->Deserialize(serialized).has_value());
    check_result(restored, "restored immutable");
    auto restored_stats = JsonType::Parse(restored->GetStats());
    REQUIRE(restored_stats["empty_cluster_count"].GetUint64() ==
            stats_before["empty_cluster_count"].GetUint64());
    REQUIRE(restored_stats["assigned_token_count"].GetUint64() ==
            stats_before["assigned_token_count"].GetUint64());
    auto reserialized = restored->Serialize();
    REQUIRE(reserialized.has_value());
    auto second = Factory::CreateIndex("simq", parameters).value();
    REQUIRE(second->Deserialize(reserialized.value()).has_value());
    check_result(second, "reserialized immutable");
    REQUIRE(restored->SetImmutable().has_value());
    check_result(restored, "restored and marked immutable again");
}

TEST_CASE("SIMQ Add completes cluster splitting with a bounded shared pool",
          "[simq][add][nested_pool]") {
    const auto workers = GENERATE(1, 2);
    CAPTURE(workers);
    constexpr int64_t dim = 32;
    constexpr uint32_t tokens = 8;
    auto pool = std::make_shared<DefaultThreadPool>(workers);
    Resource resource(Engine::CreateDefaultAllocator(), pool);
    Engine engine(&resource);
    const auto param = fmt::format(R"({{
        "dtype":"float32", "metric_type":"ip", "dim":{},
        "index_param":{{"base_io_type":"memory_io", "init_cluster_ratio":0.05,
            "max_cluster_size":4, "split_start_idx":2, "build_thread_count":2}}
    }})",
                                   dim);
    auto created = engine.CreateIndex("simq", param);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> vectors(tokens * dim, 0.0F);
    for (uint32_t token = 0; token < tokens; ++token) {
        vectors[token * dim] = 0.1F * static_cast<float>(token);
    }
    MultiVector mv;
    mv.len_ = tokens;
    mv.vectors_ = vectors.data();
    auto make_doc = [&](int64_t& label) { return borrow_multivector_rows(dim, &mv, 1, &label); };
    int64_t first = 0;
    REQUIRE(index->Build(make_doc(first)).has_value());
    for (int64_t label = 1; label <= 5; ++label) {
        CAPTURE(label);
        auto added = index->Add(make_doc(label));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
    }
    REQUIRE(index->GetNumElements() == 6);
    auto query = borrow_multivector_rows(dim, &mv, 1);
    auto result = index->KnnSearch(query, 6, make_wide_search_param());
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 6);
    std::unordered_set<int64_t> labels;
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(labels.insert(result.value()->GetIds()[i]).second);
    }
}
