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

#include "immutable_sindi_term_datacell.h"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <sstream>
#include <vector>

#include "datacell/disk_sindi_term_datacell.h"
#include "impl/allocator/safe_allocator.h"
#include "io/reader_io/reader_io_parameter.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"

using namespace vsag;

TEST_CASE("ImmutableSindiTermDataCell normalizes legacy posting order",
          "[ut][SINDI][ImmutableSindiTermDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization_params = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell mutable_data(
        16, 8, allocator.get(), SparseValueQuantizationType::FP32, quantization_params);
    uint32_t term = 3;
    std::array<float, 2> values = {1.0F, 4.0F};
    for (uint32_t document = 0; document < values.size(); ++document) {
        SparseVector vector{1, &term, values.data() + document};
        mutable_data.InsertVector(vector, document);
    }

    ImmutableSindiTermDataCell source(
        16, 8, false, SparseValueQuantizationType::FP32, quantization_params, allocator.get());
    source.AppendWindow(mutable_data.GetWindow(0));
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source.SerializeWindows(writer);

    ImmutableSindiTermDataCell restored(
        16, 8, false, SparseValueQuantizationType::FP32, quantization_params, allocator.get());
    IOStreamReader reader(stream);
    restored.DeserializeWindows(reader, 1);
    const auto& window = restored.GetWindows().front();
    REQUIRE(window.id_payloads == Vector<uint16_t>({1, 0}, allocator.get()));
}

TEST_CASE("ImmutableSindiTermDataCell trusts versioned posting order",
          "[ut][SINDI][ImmutableSindiTermDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization_params = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell mutable_data(
        16, 8, allocator.get(), SparseValueQuantizationType::FP32, quantization_params);
    uint32_t term = 3;
    std::array<float, 2> values = {1.0F, 4.0F};
    for (uint32_t document = 0; document < values.size(); ++document) {
        SparseVector vector{1, &term, values.data() + document};
        mutable_data.InsertVector(vector, document);
    }

    ImmutableSindiTermDataCell source(
        16, 8, false, SparseValueQuantizationType::FP32, quantization_params, allocator.get());
    source.AppendWindow(mutable_data.GetWindow(0));
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source.SerializeWindows(writer);

    ImmutableSindiTermDataCell restored(
        16, 8, false, SparseValueQuantizationType::FP32, quantization_params, allocator.get());
    IOStreamReader reader(stream);
    restored.DeserializeWindows(reader, 1, true);
    const auto& window = restored.GetWindows().front();
    REQUIRE(window.id_payloads == Vector<uint16_t>({0, 1}, allocator.get()));
}

TEST_CASE("ImmutableSindiTermDataCell appends uncompact staging windows",
          "[ut][SINDI][ImmutableSindiTermDataCell]") {
    constexpr uint32_t term_id_limit = 16;
    constexpr uint32_t window_size = 3;
    const auto remap_term_ids = GENERATE(false, true);
    const auto quantization = GENERATE(SparseValueQuantizationType::FP32,
                                       SparseValueQuantizationType::FP16,
                                       SparseValueQuantizationType::SQ8);

    DYNAMIC_SECTION("remap=" << remap_term_ids
                             << ", quantization=" << static_cast<int>(quantization)) {
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        auto quantization_params = std::make_shared<QuantizationParams>();
        quantization_params->min_val = 0.0F;
        quantization_params->max_val = 2.0F;
        quantization_params->diff = 2.0F;

        MutableSindiTermDataCell staging(
            term_id_limit, window_size, allocator.get(), quantization, quantization_params);
        uint32_t first_term = 1;
        float first_value = 0.25F;
        SparseVector first{1, &first_term, &first_value};
        staging.InsertVector(first, 0);
        uint32_t second_term = 3;
        float second_value = 1.25F;
        SparseVector second{1, &second_term, &second_value};
        staging.InsertVector(second, 1);
        std::array<uint32_t, 2> third_terms = {1, 9};
        std::array<float, 2> third_values = {2.0F, 0.5F};
        SparseVector third{2, third_terms.data(), third_values.data()};
        staging.InsertVector(third, 2);
        staging.SortByValue(0);

        REQUIRE(staging.GetWindow(0).term_capacity_ > 10);
        ImmutableSindiTermDataCell direct(term_id_limit,
                                          window_size,
                                          remap_term_ids,
                                          quantization,
                                          quantization_params,
                                          allocator.get());
        direct.AppendWindow(staging.GetWindow(0));

        staging.Compact();
        REQUIRE(staging.GetWindow(0).term_capacity_ == 10);
        ImmutableSindiTermDataCell compacted(term_id_limit,
                                             window_size,
                                             remap_term_ids,
                                             quantization,
                                             quantization_params,
                                             allocator.get());
        compacted.AppendWindow(staging.GetWindow(0));

        const auto& direct_window = direct.GetWindows().front();
        const auto& compacted_window = compacted.GetWindows().front();
        REQUIRE(direct_window.sorted_global_terms == compacted_window.sorted_global_terms);
        REQUIRE(direct_window.offsets == compacted_window.offsets);
        REQUIRE(direct_window.id_payloads == compacted_window.id_payloads);
        REQUIRE(direct_window.value_payloads == compacted_window.value_payloads);
        REQUIRE(direct_window.sorted_global_terms.capacity() ==
                direct_window.sorted_global_terms.size());
        REQUIRE(direct_window.offsets.capacity() == direct_window.offsets.size());
        REQUIRE(direct_window.id_payloads.capacity() == direct_window.id_payloads.size());
        REQUIRE(direct_window.value_payloads.capacity() == direct_window.value_payloads.size());

        std::stringstream direct_stream;
        IOStreamWriter direct_writer(direct_stream);
        direct.SerializeWindows(direct_writer);
        std::stringstream compacted_stream;
        IOStreamWriter compacted_writer(compacted_stream);
        compacted.SerializeWindows(compacted_writer);
        REQUIRE(direct_stream.str() == compacted_stream.str());
    }
}

TEST_CASE("ImmutableSindiTermDataCell rejects malformed staging windows",
          "[ut][SINDI][ImmutableSindiTermDataCell]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization_params = std::make_shared<QuantizationParams>();
    ImmutableSindiTermDataCell destination(
        1, 1, false, SparseValueQuantizationType::FP32, quantization_params, allocator.get());
    MutableSINDIWindow staging(allocator.get());
    staging.term_capacity_ = 1;
    staging.term_ids_.resize(1);
    staging.term_datas_.resize(1);
    staging.term_sizes_.push_back(1);

    REQUIRE_THROWS(destination.AppendWindow(staging));
    REQUIRE(destination.GetWindowCount() == 0);
}

TEST_CASE("ImmutableSindiTermDataCell term-first memory load uses exact capacity",
          "[ut][SINDIV2][ImmutableSindiTermDataCell]") {
    constexpr uint32_t term_id_limit = 16;
    constexpr uint32_t window_size = 3;

    const auto remap_term_ids = GENERATE(false, true);
    const auto quantization = GENERATE(SparseValueQuantizationType::FP32,
                                       SparseValueQuantizationType::FP16,
                                       SparseValueQuantizationType::SQ8);
    DYNAMIC_SECTION("remap=" << remap_term_ids
                             << ", quantization=" << static_cast<int>(quantization)) {
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        auto quantization_params = std::make_shared<QuantizationParams>();
        quantization_params->min_val = 0.0F;
        quantization_params->max_val = 2.0F;
        quantization_params->diff = 2.0F;

        MutableSindiTermDataCell source(
            term_id_limit, window_size, allocator.get(), quantization, quantization_params);
        std::vector<std::vector<uint32_t>> document_terms = {
            {1, 7}, {3}, {1, 5, 9}, {1, 5}, {7, 9}, {3, 9}, {5}};
        std::vector<std::vector<float>> document_values = {{0.25F, 1.25F},
                                                           {0.5F},
                                                           {0.75F, 1.5F, 0.125F},
                                                           {1.0F, 0.375F},
                                                           {0.625F, 1.75F},
                                                           {1.125F, 0.875F},
                                                           {2.0F}};
        for (uint32_t document = 0; document < document_terms.size(); ++document) {
            SparseVector vector{static_cast<uint32_t>(document_terms[document].size()),
                                document_terms[document].data(),
                                document_values[document].data()};
            source.InsertVector(vector, document);
        }
        source.Finalize();

        const auto term_dict_count = source.GetTermDictCount();
        REQUIRE(term_dict_count == 10);
        std::stringstream stream;
        IOStreamWriter writer(stream);
        source.SerializeTermLayout(writer, term_dict_count);

        ImmutableSindiTermDataCell restored(term_id_limit,
                                            window_size,
                                            remap_term_ids,
                                            quantization,
                                            quantization_params,
                                            allocator.get());
        stream.seekg(0, std::ios::beg);
        IOStreamReader reader(stream);
        restored.DeserializeTermLayout(reader, 3, document_terms.size());
        REQUIRE(reader.GetCursor() == writer.GetCursor());
        REQUIRE(restored.GetWindowCount() == 3);

        for (const auto& window : restored.GetWindows()) {
            REQUIRE(window.sorted_global_terms.capacity() == window.sorted_global_terms.size());
            REQUIRE(window.offsets.capacity() == window.offsets.size());
            REQUIRE(window.id_payloads.capacity() == window.id_payloads.size());
            REQUIRE(window.value_payloads.capacity() == window.value_payloads.size());
        }

        std::stringstream restored_stream;
        IOStreamWriter restored_writer(restored_stream);
        restored.SerializeTermLayout(restored_writer, term_dict_count);
        REQUIRE(restored_stream.str() == stream.str());

        std::vector<uint32_t> query_terms = {1, 3, 5, 7, 9};
        std::vector<float> query_values = {0.5F, 0.75F, 1.0F, 1.25F, 1.5F};
        SparseVector query{
            static_cast<uint32_t>(query_terms.size()), query_terms.data(), query_values.data()};
        SINDISearchParameter search_parameter;
        search_parameter.query_prune_ratio = 0.0F;
        search_parameter.term_prune_ratio = 0.0F;
        auto source_computer =
            std::make_shared<SparseTermComputer>(query, search_parameter, allocator.get());
        auto restored_computer =
            std::make_shared<SparseTermComputer>(query, search_parameter, allocator.get());
        QueryTermBuffers query_buffers(allocator.get());
        SindiQueryContext source_context(allocator.get());
        SindiQueryContext restored_context(allocator.get());
        source_context.mapped_query_terms.reserve(query_terms.size());
        restored_context.mapped_query_terms.reserve(query_terms.size());
        const uint64_t source_mapped_capacity = source_context.mapped_query_terms.capacity();
        const uint64_t restored_mapped_capacity = restored_context.mapped_query_terms.capacity();

        for (uint32_t window_id = 0; window_id < restored.GetWindowCount(); ++window_id) {
            std::vector<float> source_distances(window_size, 0.0F);
            std::vector<float> restored_distances(window_size, 0.0F);
            source.QueryWindow(
                source_distances.data(), window_id, source_computer, false, source_context);
            restored.QueryWindow(
                restored_distances.data(), window_id, restored_computer, false, restored_context);
            REQUIRE(source_context.mapped_query_terms.capacity() == source_mapped_capacity);
            REQUIRE(restored_context.mapped_query_terms.capacity() == restored_mapped_capacity);
            for (uint32_t local_id = 0; local_id < window_size; ++local_id) {
                REQUIRE(std::abs(source_distances[local_id] - restored_distances[local_id]) <=
                        1e-6F);
            }
        }

        for (uint32_t document = 0; document < document_terms.size(); ++document) {
            const auto source_distance =
                source.CalcDistanceByInnerId(source_computer, document, query_buffers);
            const auto restored_distance =
                restored.CalcDistanceByInnerId(restored_computer, document, query_buffers);
            REQUIRE(std::abs(source_distance - restored_distance) <= 1e-6F);

            SparseVector restored_vector;
            restored.GetSparseVector(document, &restored_vector, allocator.get());
            REQUIRE(restored_vector.len_ == document_terms[document].size());
            for (uint32_t position = 0; position < restored_vector.len_; ++position) {
                REQUIRE(restored_vector.ids_[position] == document_terms[document][position]);
            }
            allocator->Deallocate(restored_vector.ids_);
            allocator->Deallocate(restored_vector.vals_);
        }
    }
}

namespace {
class StopAfterCallback final : public Filter {
public:
    StopAfterCallback(bool& stopped, uint32_t& calls) : stopped(stopped), calls(calls) {
    }
    bool
    CheckValid(int64_t) const override {
        ++calls;
        stopped = true;
        return true;
    }
    bool& stopped;
    uint32_t& calls;
};
}  // namespace

TEST_CASE("Immutable SINDI full heap matches cancellable insertion across overlapping terms",
          "[ut][SINDI][ImmutableSindiTermDataCell]") {
    const bool prefilled = GENERATE(false, true);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell staging(
        4, 4, allocator.get(), SparseValueQuantizationType::FP32, quantization);
    uint32_t terms[] = {1, 2};
    float values[][2] = {{4, 1}, {3, 2}, {2, 6}, {1, 1}};
    for (uint32_t id = 0; id < 4; ++id) {
        SparseVector doc{2, terms, values[id]};
        staging.InsertVector(doc, id);
    }
    ImmutableSindiTermDataCell cell(
        4, 4, false, SparseValueQuantizationType::FP32, quantization, allocator.get());
    cell.AppendWindow(staging.GetWindow(0));
    float weights[] = {1, 1};
    SparseVector query{2, terms, weights};
    SINDISearchParameter search;
    search.query_prune_ratio = 0;
    auto computer = std::make_shared<SparseTermComputer>(query, search, allocator.get());
    SindiQueryContext context(allocator.get());
    std::array<float, 4> scores{};
    cell.QueryWindow(scores.data(), 0, computer, true, context);
    auto insert = [&](bool cancellable) {
        auto dists = scores;
        MaxHeap heap(allocator.get());
        if (prefilled) {
            heap.push({-1.0F, 0});
            heap.push({-2.0F, 1});
        }
        InnerSearchParam param;
        param.ef = param.topk = 2;
        if (cancellable) {
            param.scan_cancelled = [] { return false; };
        }
        REQUIRE_FALSE(cell.InsertHeapByWindow(
            dists.data(), 0, computer, heap, param, 4, KNN_SEARCH, false, context));
        for (float dist : dists) {
            REQUIRE(dist == 0.0F);
        }
        REQUIRE(heap.size() == 2);
        auto second = heap.top();
        heap.pop();
        REQUIRE(heap.top().second == 6);
        REQUIRE(heap.top().first == -8.0F);
        REQUIRE(second.first == -5.0F);
        return second.second;
    };
    REQUIRE(insert(false) == insert(true));
}

TEST_CASE("Immutable SINDI insertion cancels candidate loops and keeps the last accepted result",
          "[ut][SINDI][ImmutableSindiTermDataCell][SINDIScanCancellation]") {
    const bool terms = GENERATE(false, true);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell staging(
        4, 32, allocator.get(), SparseValueQuantizationType::FP32, quantization);
    uint32_t term = 1;
    for (uint32_t id = 0; id < 32; ++id) {
        float value = static_cast<float>(32 - id);
        SparseVector vector{1, &term, &value};
        staging.InsertVector(vector, id);
    }
    ImmutableSindiTermDataCell cell(
        4, 32, false, SparseValueQuantizationType::FP32, quantization, allocator.get());
    cell.AppendWindow(staging.GetWindow(0));
    float query_value = 1;
    SparseVector query{1, &term, &query_value};
    SINDISearchParameter search;
    search.query_prune_ratio = 0;
    {
        CAPTURE(terms);
        auto computer = std::make_shared<SparseTermComputer>(query, search, allocator.get());
        SindiQueryContext context(allocator.get());
        std::array<float, 32> dists{};
        cell.QueryWindow(dists.data(), 0, computer, terms, context);
        MaxHeap heap(allocator.get());
        InnerSearchParam param;
        param.ef = param.topk = 1;
        bool cancelled = false;
        uint32_t calls = 0;
        param.is_inner_id_allowed = std::make_shared<StopAfterCallback>(cancelled, calls);
        param.scan_cancelled = [&] { return cancelled; };
        const auto insert = [&] {
            return terms
                       ? cell.InsertHeapByWindow(
                             dists.data(), 0, computer, heap, param, 0, KNN_SEARCH, true, context)
                       : cell.InsertHeapByDists(dists.data(), 32, heap, param, 0, KNN_SEARCH, true);
        };
        REQUIRE(insert());
        REQUIRE(calls == 1);
        REQUIRE(heap.size() == 1);
        REQUIRE(heap.top().second == 0);
        // Internal heap stores -IP; public distances use 1-IP.
        REQUIRE(heap.top().first == -32.0F);

        // Model another worker stopping while remaining scores cannot improve the heap:
        // no filter callback occurs, so cancellation must be polled by the scanner.
        heap.pop();
        heap.push({-1000, 0});
        calls = 0;
        uint32_t polls = 0;
        param.scan_cancelled = [&] { return ++polls >= 6; };
        REQUIRE(insert());
        REQUIRE(polls == 6);
        REQUIRE(calls == 0);
        REQUIRE(heap.size() == 1);
        REQUIRE(heap.top().first == -1000.0F);

        // Already-cancelled work must also stop with no user filter.
        param.is_inner_id_allowed.reset();
        param.scan_cancelled = [] { return true; };
        heap.pop();
        const auto stopped =
            terms ? cell.InsertHeapByWindow(
                        dists.data(), 0, computer, heap, param, 0, KNN_SEARCH, false, context)
                  : cell.InsertHeapByDists(dists.data(), 32, heap, param, 0, KNN_SEARCH, false);
        REQUIRE(stopped);
        REQUIRE(heap.empty());
    }
}

TEST_CASE("SINDI scratch cleanup bounds writes and resets signed residuals",
          "[ut][SINDI][SINDIV2][SindiScratchClear]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SindiQueryContext context(allocator.get());
    std::array<float, 64> dists;
    dists.fill(7.0F);
    const std::array<uint16_t, 4> ids{2, 5, 2, 9};
    context.BeginScratchWindow();
    context.scratch_ranges_available = true;
    context.scratch_ranges.push_back({ids.data(), nullptr, ids.size()});
    dists[2] = -4.0F;
    dists[5] = 3.0F;
    dists[9] = -0.0F;
    context.ClearWindowScratch(dists.data(), dists.size());
    for (uint32_t i = 0; i < dists.size(); ++i) {
        REQUIRE(dists[i] == (i == 2 or i == 5 or i == 9 ? 0.0F : 7.0F));
    }
    SECTION("known empty windows write no scratch positions") {
        context.BeginScratchWindow();
        context.scratch_ranges_available = true;
        context.ClearWindowScratch(dists.data(), dists.size());
        REQUIRE(dists[63] == 7.0F);
    }
    SECTION("untracked DataCells retain a full-clear fallback") {
        context.BeginScratchWindow();
        context.ClearWindowScratch(dists.data(), dists.size());
        REQUIRE(std::all_of(dists.begin(), dists.end(), [](float v) { return v == 0.0F; }));
    }
    SECTION("dense or duplicate-heavy ranges use bounded contiguous clearing") {
        context.scratch_ranges.push_back({ids.data(), nullptr, ids.size()});
        context.scratch_ranges.push_back({ids.data(), nullptr, ids.size()});
        context.scratch_ranges.push_back({ids.data(), nullptr, ids.size()});
        context.ClearWindowScratch(dists.data(), dists.size());
        REQUIRE(std::all_of(dists.begin(), dists.end(), [](float v) { return v == 0.0F; }));
    }
}

TEST_CASE("Immutable SINDI scratch tracking follows actual pruned postings",
          "[ut][SINDI][SINDIV2][SindiScratchClear]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto quantization = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell staging(
        4, 64, allocator.get(), SparseValueQuantizationType::FP32, quantization);
    uint32_t term = 1;
    const std::array<uint32_t, 4> ids{2, 5, 9, 11};
    std::array<float, 4> weights{4, -3, 2, -1};
    for (uint32_t i = 0; i < ids.size(); ++i) {
        SparseVector value{1, &term, weights.data() + i};
        staging.InsertVector(value, ids[i]);
    }
    ImmutableSindiTermDataCell cell(
        4, 64, false, SparseValueQuantizationType::FP32, quantization, allocator.get());
    cell.AppendWindow(staging.GetWindow(0));
    const uint32_t retained = GENERATE(0U, 2U);
    SINDISearchParameter search;
    search.query_prune_ratio = 0;
    search.term_retain_threshold = retained;
    float weight = 1;
    SparseVector query{1, &term, &weight};
    auto computer = std::make_shared<SparseTermComputer>(query, search, allocator.get(), 1);
    SindiQueryContext context(allocator.get());
    std::array<float, 64> dists{};
    dists[63] = 7;
    context.BeginScratchWindow();
    cell.QueryWindow(dists.data(), 0, computer, true, context);
    REQUIRE(context.scratch_ranges_available);
    REQUIRE(context.scratch_ranges.size() == 1);
    REQUIRE(context.scratch_ranges.front().count == (retained == 0 ? 4 : retained));
    context.ClearWindowScratch(dists.data(), dists.size());
    for (uint32_t i = 0; i < 63; ++i) {
        REQUIRE(dists[i] == 0);
    }
    REQUIRE(dists[63] == 7);
    SECTION("a following window with no matching terms has no ranges") {
        uint32_t absent = 3;
        SparseVector empty{1, &absent, &weight};
        auto empty_computer =
            std::make_shared<SparseTermComputer>(empty, search, allocator.get(), 1);
        context.BeginScratchWindow();
        cell.QueryWindow(dists.data(), 0, empty_computer, true, context);
        REQUIRE(context.scratch_ranges_available);
        REQUIRE(context.scratch_ranges.empty());
        context.ClearWindowScratch(dists.data(), dists.size());
        REQUIRE(dists[63] == 7);
    }
    SECTION("tracking remains disabled on the existing serial path") {
        SindiQueryContext serial_context(allocator.get());
        cell.QueryWindow(dists.data(), 0, computer, true, serial_context);
        REQUIRE_FALSE(serial_context.record_scratch_ranges);
        REQUIRE_FALSE(serial_context.scratch_ranges_available);
        REQUIRE(serial_context.scratch_ranges.empty());
    }
}

TEST_CASE("SINDI distance scans preserve heap order and scratch across storage types",
          "[ut][SINDI][SINDIV2][SindiDistanceScan]") {
    const bool stable_ties = GENERATE(false, true);
    const uint32_t prefilled = GENERATE(4U, 8U);
    const uint32_t count =
        GENERATE(0U, 15U, 16U, 63U, 64U, 65U, 67U, 68U, 69U, 79U, 80U, 81U, 129U, 257U);
    CAPTURE(stable_ties, prefilled, count);
    constexpr uint32_t window_size = 512;
    constexpr uint32_t offset = window_size;
    constexpr auto fp32 = SparseValueQuantizationType::FP32;
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto* allocator = common.allocator_.get();
    auto quantization = std::make_shared<QuantizationParams>();
    MutableSindiTermDataCell staging(4, window_size, allocator, fp32, quantization);
    staging.InsertVector(SparseVector{}, offset);
    ImmutableSindiTermDataCell immutable(4, window_size, false, fp32, quantization, allocator);
    auto disk = DiskSindiTermDataCellInterface::MakeInstance(4,
                                                             allocator,
                                                             fp32,
                                                             quantization,
                                                             window_size,
                                                             std::make_shared<ReaderIOParameter>(),
                                                             common);
    const std::array<const SindiSearchTermDataCell*, 3> cells{&staging, &immutable, disk.get()};

    InnerSearchParam param;
    param.ef = param.topk = 8;
    MaxHeap initial(CompareByFirst{stable_ties}, Vector<std::pair<float, InnerIdType>>(allocator));
    for (uint32_t i = 0; i < prefilled; ++i) {
        initial.emplace(-2.0F, i);
    }
    // Four ties finish a half-full heap. Then exercise an entire block of ties, a
    // block of rejects and a cutoff that tightens in the middle of a block.
    std::array<float, window_size + 2> scores;
    scores.fill(37.0F);
    constexpr std::array<float, 8> mixed{-3.0F, -2.0F, -5.0F, 0.0F, -5.0F, 3.0F, -4.0F, -0.0F};
    for (uint32_t i = 0; i < count; ++i) {
        scores[i + 1] = i < 20 ? -2.0F : (i < 36 ? 1.0F : mixed[i % mixed.size()]);
    }
    auto reference = initial;
    auto expected = scores;
    for (uint32_t i = 0; i < count; ++i) {
        auto& dist = expected[i + 1];
        if (reference.size() < param.ef) {
            if (dist >= 0) {
                continue;
            }
            reference.emplace(dist, offset + i);
        } else if (dist <= reference.top().first) {
            reference.emplace(dist, offset + i);
            reference.pop();
        }
        dist = 0;
    }
    for (size_t index = 0; index < cells.size(); ++index) {
        CAPTURE(index);
        auto heap = initial;
        auto target = reference;
        alignas(64) auto scratch = scores;
        REQUIRE_FALSE(cells[index]->InsertHeapByDists(
            scratch.data() + 1, count, heap, param, offset, KNN_SEARCH, false));
        REQUIRE(std::memcmp(scratch.data(), expected.data(), scores.size() * sizeof(float)) == 0);
        REQUIRE(heap.size() == target.size());
        while (not heap.empty()) {
            REQUIRE(heap.top().second == target.top().second);
            REQUIRE(std::memcmp(&heap.top().first, &target.top().first, sizeof(float)) == 0);
            heap.pop();
            target.pop();
        }
    }
}

TEST_CASE("Immutable SINDI term ranks preserve pruned postings and term layout",
          "[ut][SINDIV2][ImmutableSindiTermDataCell]") {
    // The last 40-bit mask in the wide case needs a prefix larger than UINT16_MAX.
    const uint32_t count = GENERATE(64U, 65560U);
    const uint32_t boundary = count == 64 ? 48 : 40;
    CAPTURE(count);
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    auto params = std::make_shared<QuantizationParams>();
    constexpr auto fp32 = SparseValueQuantizationType::FP32;
    MutableSindiTermDataCell source(count + 1, 2, allocator.get(), fp32, params);
    std::vector<uint32_t> ids(count);
    std::vector<float> values(count, 1.0F);
    for (uint32_t i = 0; i < count; ++i) {
        ids[i] = i < 17 ? i : i + 1;
    }
    source.InsertVector({count, ids.data(), values.data()}, 0);
    std::array<uint32_t, 4> hits{0, boundary - 1, boundary, count};
    std::array<float, 4> weights{2, 3, 4, 5};
    source.InsertVector({4, hits.data(), weights.data()}, 1);

    // A second window is either tiny or too sparse to justify a bitmap.
    const uint32_t sparse_count = count == 64 ? 1 : 64;
    for (uint32_t i = 0; i < sparse_count; ++i) {
        ids[i] = 17 + i * 1024;
    }
    source.InsertVector({sparse_count, ids.data(), values.data()}, 2);
    source.Finalize();
    std::stringstream stream;
    IOStreamWriter writer(stream);
    source.SerializeTermLayout(writer, count + 1);
    ImmutableSindiTermDataCell cell(count + 1, 2, true, fp32, params, allocator.get());
    IOStreamReader reader(stream);
    cell.DeserializeTermLayout(reader, 2, 3);
    REQUIRE(cell.GetTermDictCount() == count + 1);
    REQUIRE(cell.GetWindows()[0].sorted_global_terms.empty());
    REQUIRE(cell.GetWindows()[0].term_ranks.size() == count / boundary + 1);
    REQUIRE(cell.GetWindows()[1].term_ranks.empty());
    REQUIRE(cell.GetWindows()[1].sorted_global_terms.size() == sparse_count);

    std::array<uint32_t, 6> terms{0, 17, boundary - 1, boundary, count, count + 64};
    std::array<float, 6> scores{1, 9, 2, 3, 4, 8};
    SparseVector query{6, terms.data(), scores.data()};
    SINDISearchParameter search;
    search.term_prune_ratio = 0.5F;
    auto computer = std::make_shared<SparseTermComputer>(query, search, allocator.get());
    SindiQueryContext context(allocator.get());
    std::array<float, 2> dists{};
    cell.QueryWindow(dists.data(), 0, computer, true, context);
    REQUIRE(dists[0] == 0.0F);
    REQUIRE(dists[1] == -40.0F);
    QueryTermBuffers buffers(allocator.get());
    REQUIRE(cell.CalcDistanceByInnerId(computer, 0, buffers) == -9.0F);
    dists.fill(0.0F);
    cell.QueryWindow(dists.data(), 1, computer, true, context);
    REQUIRE(dists[0] == -9.0F);

    SparseVector restored;
    cell.GetSparseVector(1, &restored, allocator.get());
    REQUIRE(restored.len_ == hits.size());
    REQUIRE(std::memcmp(restored.ids_, hits.data(), sizeof(hits)) == 0);
    REQUIRE(std::memcmp(restored.vals_, weights.data(), sizeof(weights)) == 0);
    allocator->Deallocate(restored.ids_);
    allocator->Deallocate(restored.vals_);
    std::stringstream output;
    IOStreamWriter out(output);
    cell.SerializeTermLayout(out, cell.GetTermDictCount());
    REQUIRE(output.str() == stream.str());
}
