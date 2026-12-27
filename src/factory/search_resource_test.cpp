// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0
#include "vsag/search_resource.h"

#include <vector>

#include "algorithm/sindi/sindi.h"
#include "impl/searcher/search_execution_context.h"
#include "index/index_impl.h"
#include "unittest.h"
#include "vsag/engine.h"
using namespace vsag;

TEST_CASE("SearchResource composes common resources and shares query admission",
          "[ut][SearchResource]") {
    auto threads = Engine::CreateThreadPool(2);
    REQUIRE(threads.has_value());
    Resource common(Engine::CreateDefaultAllocator(), threads.value());
    SearchResourceOptions options;
    options.max_background_workers = 0;
    SearchResource root(common, options);
    SearchResource overlay(common, root);
    Engine first(&root), second(&overlay), plain(&common);
    const auto json =
        R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"immutable":true,"term_id_limit":4,"window_size":10000}})";
    auto a = first.CreateIndex("sindi", json);
    auto b = second.CreateIndex("sindi", json);
    auto c = plain.CreateIndex("sindi", json);
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    REQUIRE(c.has_value());
    const auto aa = std::dynamic_pointer_cast<IndexImpl<SINDI>>(a.value());
    const auto bb = std::dynamic_pointer_cast<IndexImpl<SINDI>>(b.value());
    const auto cc = std::dynamic_pointer_cast<IndexImpl<SINDI>>(c.value());
    REQUIRE(aa);
    REQUIRE(bb);
    REQUIRE(cc);
    const auto context = aa->GetCommonParam().search_resources_;
    REQUIRE(context);
    REQUIRE(context == bb->GetCommonParam().search_resources_);
    REQUIRE_FALSE(cc->GetCommonParam().search_resources_);
    REQUIRE(aa->GetCommonParam().thread_pool_);
    REQUIRE(context->limit == 0);
    REQUIRE_FALSE(context->pool);
    SearchResourceOptions invalid;
    invalid.max_background_workers = 513;
    REQUIRE_THROWS(SearchResource(common, invalid));
}

TEST_CASE("Index retains query context after the resource wrapper is released",
          "[ut][SearchResource]") {
    std::shared_ptr<Index> retained;
    std::weak_ptr<SearchExecutionContext> context;
    {
        Resource common(Engine::CreateDefaultAllocator(), nullptr);
        SearchResourceOptions options;
        options.max_background_workers = 0;
        SearchResource resource(common, options);
        Engine engine(&resource);
        auto created = engine.CreateIndex(
            "sindi",
            R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"immutable":true,"term_id_limit":4,"window_size":10000}})");
        REQUIRE(created.has_value());
        retained = created.value();
        auto typed = std::dynamic_pointer_cast<IndexImpl<SINDI>>(retained);
        REQUIRE(typed);
        context = typed->GetCommonParam().search_resources_;
        engine.Shutdown();
        REQUIRE_FALSE(context.expired());
    }
    REQUIRE_FALSE(context.expired());
    retained.reset();
    REQUIRE(context.expired());
}

TEST_CASE("Isolated read resources use bounded defaults and survive shared wrappers",
          "[ut][SearchResource][IsolatedReads]") {
    REQUIRE(DefaultSearchReadWorkers(0) == 4);
    REQUIRE(DefaultSearchReadWorkers(1) == 4);
    REQUIRE(DefaultSearchReadWorkers(4) == 8);
    REQUIRE(DefaultSearchReadWorkers(16) == 32);
    REQUIRE(DefaultSearchReadWorkers(UINT32_MAX) == 32);
    Resource common(Engine::CreateDefaultAllocator(), nullptr);
    SearchResourceOptions cpu;
    cpu.max_background_workers = 0;
    SearchIOResourceOptions io;
    const bool automatic = GENERATE(false, true);
    if (not automatic) {
        io.workers = 2;
    }
    SearchExecutionOptions execution;
    execution.io = io;
    SearchResource root(common, cpu, execution);
    SearchResource overlay(common, root);
    const auto query_context = [&](SearchResource& resource) {
        Engine engine(&resource);
        auto index = engine.CreateIndex(
            "sindi",
            R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"immutable":true,"term_id_limit":4,"window_size":10000}})");
        REQUIRE(index.has_value());
        auto typed = std::dynamic_pointer_cast<IndexImpl<SINDI>>(index.value());
        REQUIRE(typed);
        return typed->GetCommonParam().search_resources_;
    };
    const auto first = query_context(root), second = query_context(overlay);
    REQUIRE(first == second);
    REQUIRE(first->reads);
    REQUIRE(first->reads->workers == (automatic ? DefaultSearchReadWorkers(first->slots) : 2));
    REQUIRE(first->reads->pool);
    REQUIRE(first->limit == 0);
    execution.io->workers = 513;
    REQUIRE_THROWS(SearchResource(common, cpu, execution));
    execution.io->workers = 0;
    SearchResource disabled(common, cpu, execution);
    const auto no_helpers = query_context(disabled);
    REQUIRE(no_helpers->reads);
    REQUIRE(no_helpers->reads->workers == 0);
    REQUIRE_FALSE(no_helpers->reads->pool);
}

TEST_CASE("Execution options select independent helper and read policies",
          "[ut][SearchResource][ExecutionPolicy]") {
    const auto policy = GENERATE(SearchHelperPolicy::ONCE, SearchHelperPolicy::ELASTIC);
    const bool isolated = GENERATE(false, true);
    Resource common(Engine::CreateDefaultAllocator(), nullptr);
    SearchResourceOptions cpu;
    cpu.max_background_workers = 0;
    SearchExecutionOptions execution;
    execution.helper_policy = policy;
    if (isolated) {
        execution.io.emplace();
        execution.io->workers = 0;
    }
    SearchResource root(common, cpu, execution);
    SearchResource overlay(common, root);
    const auto get_context = [&](SearchResource& resource) {
        Engine engine(&resource);
        auto index = engine.CreateIndex(
            "sindi",
            R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"immutable":true,"term_id_limit":4,"window_size":10000}})");
        REQUIRE(index.has_value());
        auto typed = std::dynamic_pointer_cast<IndexImpl<SINDI>>(index.value());
        REQUIRE(typed);
        return typed->GetCommonParam().search_resources_;
    };
    auto context = get_context(root);
    REQUIRE(context == get_context(overlay));
    REQUIRE(context->fair_backfill == (policy == SearchHelperPolicy::ELASTIC));
    REQUIRE(context->release == (policy == SearchHelperPolicy::ELASTIC
                                     ? SearchExecutionRelease::TASK
                                     : SearchExecutionRelease::PHASE));
    REQUIRE(static_cast<bool>(context->reads) == isolated);
    execution.helper_policy = static_cast<SearchHelperPolicy>(2);
    REQUIRE_THROWS(SearchResource(common, cpu, execution));
}

TEST_CASE("Public execution options preserve sparse search results for every resource policy",
          "[ut][SearchResource][ExecutionPolicy]") {
    const std::string name = GENERATE("sindi", "sindi_v2");
    const auto policy = GENERATE(SearchHelperPolicy::ONCE, SearchHelperPolicy::ELASTIC);
    const bool isolated = GENERATE(false, true);
    const bool bounded_deadline = GENERATE(false, true);
    Resource common(Engine::CreateDefaultAllocator(), nullptr);
    SearchResourceOptions cpu;
    cpu.max_background_workers = 3;
    SearchExecutionOptions execution;
    execution.helper_policy = policy;
    if (isolated) {
        execution.io.emplace();
        execution.io->workers = 2;
    }
    SearchResource resource(common, cpu, execution);
    Engine engine(&resource);
    CAPTURE(name, isolated, bounded_deadline);
    auto created = engine.CreateIndex(
        name,
        R"({"dtype":"sparse","metric_type":"ip","dim":4,"index_param":{"immutable":true,"doc_prune_ratio":0,"use_quantization":false,"term_id_limit":4,"window_size":10000}})");
    REQUIRE(created.has_value());
    constexpr uint32_t count = 30000;
    uint32_t term = 1;
    std::vector<float> weights(count);
    std::vector<int64_t> ids(count);
    std::vector<SparseVector> vectors(count);
    for (uint32_t i = 0; i < count; ++i) {
        weights[i] = static_cast<float>(i + 1);
        ids[i] = static_cast<int64_t>(i);
        vectors[i] = {1, &term, &weights[i]};
    }
    auto data = Dataset::Make()
                    ->NumElements(count)
                    ->Dim(4)
                    ->Ids(ids.data())
                    ->SparseVectors(vectors.data())
                    ->Owner(false);
    auto built = created.value()->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    auto query =
        Dataset::Make()->NumElements(1)->Dim(4)->SparseVectors(vectors.data())->Owner(false);
    const auto parameters = [&](uint32_t width) {
        return "{\"" + name + "\":{\"window_parallelism\":" + std::to_string(width) +
               ",\"n_candidate\":32,\"query_prune_ratio\":0" +
               (name == "sindi_v2" ? ",\"parallel_rerank_reads\":true" : "") +
               (bounded_deadline ? ",\"timeout_ms\":5000" : "") + "}}";
    };
    auto serial = created.value()->KnnSearch(query, 3, parameters(1));
    auto parallel = created.value()->KnnSearch(query, 3, parameters(4));
    REQUIRE(serial.has_value());
    REQUIRE(parallel.has_value());
    REQUIRE(parallel.value()->GetDim() == 3);
    REQUIRE(serial.value()->GetDim() == 3);
    for (uint32_t i = 0; i < 3; ++i) {
        REQUIRE(parallel.value()->GetIds()[i] == serial.value()->GetIds()[i]);
        REQUIRE(parallel.value()->GetDistances()[i] == serial.value()->GetDistances()[i]);
    }
}
