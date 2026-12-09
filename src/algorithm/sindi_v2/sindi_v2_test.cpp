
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

#define VSAG_SINDI_V2_TEST_ACCESS
#include "sindi_v2.h"

#include <fmt/format.h>

#include <algorithm>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>

#include "datacell/extra_info_datacell_parameter.h"
#include "impl/allocator/safe_allocator.h"
#include "index/index_impl.h"
#include "index_common_param.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "io/memory_io/memory_io_parameter.h"
#include "io/reader_io/reader_io_parameter.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "storage/empty_index_binary_set.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/streaming_serialization_test_utils.h"
#include "storage/tlv_section.h"
#include "unittest.h"
#include "vsag/factory.h"

using namespace vsag;

namespace vsag {

class SINDIV2TestAccess {
public:
    static bool
    UseTermListsHeapInsert(const SINDIV2& index, const SINDIV2SearchParameter& search_param) {
        return index.UseTermListsHeapInsert(search_param);
    }

    static float
    TermListsHeapInsertPruneThreshold() {
        return SINDIV2::K_TERM_LISTS_HEAP_INSERT_PRUNE_THRESHOLD;
    }

    static uint32_t
    MapperSize(const SINDIV2& index) {
        return index.term_id_mapper_ == nullptr ? 0 : index.term_id_mapper_->Size();
    }

    static std::optional<uint32_t>
    TryMap(const SINDIV2& index, uint32_t term) {
        return index.term_id_mapper_->TryMap(term);
    }

    static QuantizationParams
    QuantizationParamsValue(const SINDIV2& index) {
        return *index.quantization_params_;
    }

    static bool
    MutableTermIsSorted(const SINDIV2& index, uint32_t window, uint32_t term) {
        const auto data_cell = index.get_mutable_term_datacell();
        const auto& data = data_cell->GetWindow(window);
        const auto& ids = *data.term_ids_[term];
        const auto& values = *data.term_datas_[term];
        const auto code_size = data_cell->GetTermValueCodeSize();
        for (uint32_t i = 1; i < data.term_sizes_[term]; ++i) {
            const auto previous = sindi_datacell_utils::DecodeValue(
                values.data() + static_cast<uint64_t>(i - 1) * code_size,
                data_cell->sparse_value_quant_type_,
                data_cell->quantization_params_.get());
            const auto current = sindi_datacell_utils::DecodeValue(
                values.data() + static_cast<uint64_t>(i) * code_size,
                data_cell->sparse_value_quant_type_,
                data_cell->quantization_params_.get());
            if (previous < current || (previous == current && ids[i - 1] > ids[i])) {
                return false;
            }
        }
        return true;
    }
};

}  // namespace vsag

namespace {

using vsag::test::EraseStreamingBlock;
using vsag::test::SetStreamingBlockVersion;

class FooterReadCountingBuffer : public std::stringbuf {
public:
    FooterReadCountingBuffer(std::string serialized, uint64_t footer_offset)
        : std::stringbuf(std::move(serialized), std::ios::in), footer_offset_(footer_offset) {
    }

    [[nodiscard]] uint64_t
    GetFooterBytesRead() const {
        return footer_bytes_read_;
    }

protected:
    std::streamsize
    xsgetn(char* destination, std::streamsize count) override {
        const auto offset = static_cast<uint64_t>(this->gptr() - this->eback());
        const auto bytes_read = std::stringbuf::xsgetn(destination, count);
        if (bytes_read <= 0) {
            return bytes_read;
        }
        const auto end = offset + static_cast<uint64_t>(bytes_read);
        if (end > footer_offset_) {
            footer_bytes_read_ += end - std::max(offset, footer_offset_);
        }
        return bytes_read;
    }

private:
    uint64_t footer_offset_{0};
    uint64_t footer_bytes_read_{0};
};

SINDIV2ParameterPtr
create_sindi_v2_param(uint32_t term_id_limit,
                      const std::string& term_path,
                      const std::string& term_io_type = "buffer_io",
                      const std::string& rerank_io_type = "memory_io",
                      uint32_t rerank_layout = 0,
                      const std::string& rerank_type = "fp32") {
    auto param_str = fmt::format(R"({{
        "term_id_limit": {},
        "window_size": 10000,
        "doc_prune_ratio": 0.0,
        "use_quantization": false,
        "use_reorder": true,
        "rerank_type": "{}",
        "avg_doc_term_length": 100,
        "rerank_layout": {},
        "term_io": {{ "type": "{}", "file_path": "{}" }},
        "rerank_io": {{ "type": "{}" }}
    }})",
                                 term_id_limit,
                                 rerank_type,
                                 rerank_layout,
                                 term_io_type,
                                 term_path,
                                 rerank_io_type);
    auto param = std::make_shared<SINDIV2Parameter>();
    param->FromJson(JsonType::Parse(param_str));
    return param;
}

class AllowLabelFilter : public Filter {
public:
    explicit AllowLabelFilter(int64_t label) : label_(label) {
    }

    bool
    CheckValid(int64_t label) const override {
        return label == label_;
    }

private:
    int64_t label_;
};

class CountingFilter : public Filter {
public:
    explicit CountingFilter(int64_t only_valid_label) : only_valid_label_(only_valid_label) {
    }

    [[nodiscard]] bool
    CheckValid(int64_t label) const override {
        ++count_;
        return WouldAccept(label);
    }

    [[nodiscard]] bool
    WouldAccept(int64_t label) const {
        return label == only_valid_label_;
    }

    [[nodiscard]] uint64_t
    Count() const {
        return count_;
    }

private:
    int64_t only_valid_label_{-1};
    mutable uint64_t count_{0};
};

}  // namespace

TEST_CASE("SINDIV2 Filter Callback Limit", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 1;

    const bool immutable = GENERATE(false, true);
    const float query_prune_ratio = GENERATE(0.0F, 0.2F);
    const auto search_mode = GENERATE(SearchMode::KNN_SEARCH, SearchMode::RANGE_SEARCH);
    const bool remap_term_ids = GENERATE(false, true);
    CAPTURE(immutable, query_prune_ratio, search_mode, remap_term_ids);

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 4;
    parameter->doc_prune_ratio = 0.0F;
    parameter->avg_doc_term_length = 1;
    parameter->immutable = immutable;
    parameter->remap_term_ids = remap_term_ids;
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();

    constexpr uint64_t count = 8;
    uint32_t term = 3;
    std::vector<float> values(count, 1.0F);
    std::vector<int64_t> labels(count);
    std::vector<SparseVector> vectors(count);
    for (uint64_t i = 0; i < count; ++i) {
        labels[i] = static_cast<int64_t>(i);
        vectors[i] = SparseVector{1, &term, &values[i]};
    }
    auto base = Dataset::Make();
    base->NumElements(count)->SparseVectors(vectors.data())->Ids(labels.data())->Owner(false);

    SINDIV2 index(parameter, common_param);
    REQUIRE(index.Build(base).empty());

    float query_value = 1.0F;
    SparseVector query_vector{1, &term, &query_value};
    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);

    const auto search = [&](const std::string& parameters, const FilterPtr& filter) {
        if (search_mode == SearchMode::RANGE_SEARCH) {
            return index.RangeSearch(query, 0.0F, parameters, filter, 4);
        }
        return index.KnnSearch(query, 4, parameters, filter);
    };

    const auto limited_parameters = fmt::format(
        R"({{"sindi_v2": {{"n_candidate": 4, "query_prune_ratio": {}, "filter_callback_limit": 3}}}})",
        query_prune_ratio);
    auto limited_filter = std::make_shared<CountingFilter>(2);
    auto limited_result = search(limited_parameters, limited_filter);

    REQUIRE(limited_filter->Count() == 3);
    REQUIRE(limited_result->GetDim() == 1);
    REQUIRE(limited_result->GetIds()[0] == 2);
    REQUIRE(limited_filter->WouldAccept(limited_result->GetIds()[0]));

    auto rejecting_filter = std::make_shared<CountingFilter>(-1);
    auto rejected_result = search(limited_parameters, rejecting_filter);
    REQUIRE(rejecting_filter->Count() == 3);
    REQUIRE(rejected_result->GetDim() == 0);

    const auto unlimited_parameters = fmt::format(
        R"({{"sindi_v2": {{"n_candidate": 4, "query_prune_ratio": {}, "filter_callback_limit": 0}}}})",
        query_prune_ratio);
    auto unlimited_filter = std::make_shared<CountingFilter>(2);
    auto unlimited_result = search(unlimited_parameters, unlimited_filter);
    REQUIRE(unlimited_filter->Count() > 3);
    REQUIRE(unlimited_result->GetDim() == 1);
    REQUIRE(unlimited_result->GetIds()[0] == 2);

    auto unfiltered_result = search(limited_parameters, nullptr);
    REQUIRE(unfiltered_result->GetDim() == 4);

    if (remap_term_ids) {
        uint32_t unknown_term = 7;
        query_vector.ids_ = &unknown_term;
        auto empty_query_filter = std::make_shared<CountingFilter>(2);
        auto empty_query_result = search(limited_parameters, empty_query_filter);
        REQUIRE(empty_query_filter->Count() == 3);
        if (search_mode == SearchMode::KNN_SEARCH) {
            REQUIRE(empty_query_result->GetDim() == 1);
            REQUIRE(empty_query_result->GetIds()[0] == 2);
        } else {
            REQUIRE(empty_query_result->GetDim() == 0);
        }
        query_vector.ids_ = &term;
    }
}

TEST_CASE("SINDIV2 immutable host filter routes", "[ut][SINDIV2][host_filter]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    uint32_t term = 1;
    std::array<float, 4> values{4.0F, 0.0F, 2.0F, 3.0F};
    std::array<int64_t, 4> labels{10, 40, 20, 30};
    std::array<std::string, 4> hosts = {"sparse.example", "host-a", "sparse.example", "host-a"};
    std::array<SparseVector, 4> vectors{};
    vectors[0] = SparseVector{1, &term, &values[0]};
    vectors[2] = SparseVector{1, &term, &values[2]};
    vectors[3] = SparseVector{1, &term, &values[3]};
    auto base = Dataset::Make()
                    ->NumElements(vectors.size())
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->StringMetadata("host", hosts.data())
                    ->Owner(false);

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 10000;
    parameter->use_reorder = true;
    parameter->immutable = true;
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    SINDIV2 index(parameter, common_param);
    REQUIRE(index.Build(base) == std::vector<int64_t>{40});

    float query_value = 1.0F;
    SparseVector query_vector{1, &term, &query_value};
    std::string query_host = "host-a";
    auto query = Dataset::Make()
                     ->NumElements(1)
                     ->SparseVectors(&query_vector)
                     ->StringMetadata("host", &query_host)
                     ->Owner(false);
    const std::string search_parameters = R"({"sindi_v2": {"n_candidate": 3}})";

    auto host_result = index.KnnSearch(query, 2, search_parameters, nullptr);
    REQUIRE(host_result->GetDim() == 1);
    REQUIRE(host_result->GetIds()[0] == 30);
    REQUIRE(index.KnnSearch(query, 2, search_parameters, std::make_shared<AllowLabelFilter>(20))
                ->GetDim() == 0);

    query_host = "sparse.example";
    auto window_result = index.KnnSearch(query, 2, search_parameters, nullptr);
    REQUIRE(window_result->GetDim() == 2);
    REQUIRE(window_result->GetIds()[0] == 10);
    REQUIRE(window_result->GetIds()[1] == 20);
    query_host = "";
    REQUIRE(index.KnnSearch(query, 2, search_parameters, nullptr)->GetDim() == 0);
    query_host = "unknown.example";
    REQUIRE(index.KnnSearch(query, 2, search_parameters, nullptr)->GetDim() == 0);
}

TEST_CASE("SINDIV2 rejects numeric host metadata", "[ut][SINDIV2][host_filter]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    uint32_t term = 1;
    float value = 1.0F;
    int64_t label = 10;
    SparseVector vector{1, &term, &value};
    uint32_t host_id = 1;
    auto base = Dataset::Make()
                    ->NumElements(1)
                    ->SparseVectors(&vector)
                    ->Ids(&label)
                    ->UInt32Metadata("host_id", &host_id)
                    ->Owner(false);
    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 10000;
    parameter->immutable = true;
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    SINDIV2 index(parameter, common_param);
    REQUIRE_THROWS_WITH(
        index.Build(base),
        Catch::Matchers::ContainsSubstring("numeric SINDI host_id metadata is unsupported"));
}

TEST_CASE("SINDIV2 host filter supports mutable immutable and reorder modes",
          "[ut][SINDIV2][host_filter]") {
    const bool immutable = GENERATE(false, true);
    const bool use_reorder = GENERATE(false, true);
    DYNAMIC_SECTION("immutable=" << immutable << ", use_reorder=" << use_reorder) {
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.metric_ = MetricType::METRIC_TYPE_IP;

        uint32_t term = 1;
        std::array<float, 4> values{4.0F, 0.0F, 2.0F, 3.0F};
        std::array<int64_t, 4> labels{10, 40, 20, 30};
        std::array<std::string, 4> hosts{"host-b", "", "host-b", ""};
        std::array<SparseVector, 4> vectors{};
        vectors[0] = SparseVector{1, &term, &values[0]};
        vectors[2] = SparseVector{1, &term, &values[2]};
        vectors[3] = SparseVector{1, &term, &values[3]};
        auto base = Dataset::Make()
                        ->NumElements(vectors.size())
                        ->SparseVectors(vectors.data())
                        ->Ids(labels.data())
                        ->StringMetadata("host", hosts.data())
                        ->Owner(false);

        auto parameter = std::make_shared<SINDIV2Parameter>();
        parameter->term_id_limit = 8;
        parameter->window_size = 10000;
        parameter->use_reorder = use_reorder;
        parameter->immutable = immutable;
        parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
        parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
        SINDIV2 index(parameter, common_param);
        REQUIRE(index.Build(base) == std::vector<int64_t>{40});

        float query_value = 1.0F;
        SparseVector query_vector{1, &term, &query_value};
        std::string query_host;
        auto query = Dataset::Make()
                         ->NumElements(1)
                         ->SparseVectors(&query_vector)
                         ->StringMetadata("host", &query_host)
                         ->Owner(false);
        const std::string search_parameters = R"({"sindi_v2": {"n_candidate": 3}})";
        auto result = index.KnnSearch(query, 2, search_parameters, nullptr);
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == 30);
        auto statistics = JsonType::Parse(result->GetStatistics());
        REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() == 0);
        REQUIRE_FALSE(statistics["complete"].GetBool());

        uint32_t unknown_term = 7;
        query_vector.ids_ = &unknown_term;
        result = index.KnnSearch(query, 2, search_parameters, nullptr);
        statistics = JsonType::Parse(result->GetStatistics());
        REQUIRE(statistics["distance_evaluations"].GetUint64() == 0);
        REQUIRE(statistics["complete"].GetBool());
        query_vector.ids_ = &term;

        query_host = "host-b";
        result = index.KnnSearch(query, 2, search_parameters, nullptr);
        REQUIRE(result->GetDim() == 2);
        REQUIRE(result->GetIds()[0] == 10);
        REQUIRE(result->GetIds()[1] == 20);

        if (not immutable) {
            std::array<float, 2> added_values{5.0F, 6.0F};
            std::array<SparseVector, 2> added_vectors{SparseVector{1, &term, &added_values[0]},
                                                      SparseVector{1, &term, &added_values[1]}};
            std::array<int64_t, 2> added_labels{50, 60};
            std::array<std::string, 2> added_hosts{"", "host-b"};
            auto missing_host_metadata = Dataset::Make()
                                             ->NumElements(added_vectors.size())
                                             ->SparseVectors(added_vectors.data())
                                             ->Ids(added_labels.data())
                                             ->Owner(false);
            REQUIRE_THROWS(index.Add(missing_host_metadata));
            auto added = Dataset::Make()
                             ->NumElements(added_vectors.size())
                             ->SparseVectors(added_vectors.data())
                             ->Ids(added_labels.data())
                             ->StringMetadata("host", added_hosts.data())
                             ->Owner(false);
            REQUIRE(index.Add(added).empty());
            query_host = "";
            result = index.KnnSearch(query, 2, search_parameters, nullptr);
            REQUIRE(result->GetDim() == 2);
            REQUIRE(result->GetIds()[0] == 50);
            REQUIRE(result->GetIds()[1] == 30);

            std::array<float, 2> second_added_values{7.0F, 8.0F};
            std::array<SparseVector, 2> second_added_vectors{
                SparseVector{1, &term, &second_added_values[0]},
                SparseVector{1, &term, &second_added_values[1]}};
            std::array<int64_t, 2> second_added_labels{70, 80};
            std::array<std::string, 2> second_added_hosts{"host-b", ""};
            auto second_added = Dataset::Make()
                                    ->NumElements(second_added_vectors.size())
                                    ->SparseVectors(second_added_vectors.data())
                                    ->Ids(second_added_labels.data())
                                    ->StringMetadata("host", second_added_hosts.data())
                                    ->Owner(false);
            REQUIRE(index.Add(second_added).empty());
            result = index.KnnSearch(query, 3, search_parameters, nullptr);
            REQUIRE(result->GetDim() == 3);
            REQUIRE(result->GetIds()[0] == 80);
            REQUIRE(result->GetIds()[1] == 50);
            REQUIRE(result->GetIds()[2] == 30);
        }
    }
}

TEST_CASE("SINDIV2 legacy deserialize clears host metadata",
          "[ut][SINDIV2][host_filter][serialization]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 8;

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 10000;
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();

    uint32_t term = 1;
    std::array<float, 3> values{3.0F, 2.0F, 1.0F};
    std::array<int64_t, 3> labels{10, 20, 30};
    std::array<SparseVector, 3> vectors{};
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = SparseVector{1, &term, &values[i]};
    }
    auto base = Dataset::Make()
                    ->NumElements(vectors.size())
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->Owner(false);

    SINDIV2 legacy_source(parameter, common_param);
    REQUIRE(legacy_source.Build(base).empty());
    std::string query_host = "unknown.example";
    float query_value = 1.0F;
    SparseVector query_vector{1, &term, &query_value};
    auto query = Dataset::Make()
                     ->NumElements(1)
                     ->SparseVectors(&query_vector)
                     ->StringMetadata("host", &query_host)
                     ->Owner(false);
    const std::string search_parameters = R"({"sindi_v2": {"n_candidate": 3}})";
    auto expected = legacy_source.KnnSearch(query, 3, search_parameters, nullptr);
    REQUIRE(expected->GetDim() == 3);

    std::stringstream legacy_stream;
    IOStreamWriter legacy_writer(legacy_stream);
    legacy_source.Serialize(legacy_writer);

    std::array<std::string, 3> hosts{"host-a", "host-b", "host-a"};
    SINDIV2 restored(parameter, common_param);
    REQUIRE(restored.Build(base->StringMetadata("host", hosts.data())).empty());
    REQUIRE(restored.KnnSearch(query, 3, search_parameters, nullptr)->GetDim() == 0);

    legacy_stream.seekg(0, std::ios::beg);
    IOStreamReader legacy_reader(legacy_stream);
    REQUIRE_NOTHROW(restored.Deserialize(legacy_reader));
    auto actual = restored.KnnSearch(query, 3, search_parameters, nullptr);
    REQUIRE(actual->GetDim() == expected->GetDim());
    for (int64_t i = 0; i < expected->GetDim(); ++i) {
        REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
        REQUIRE(actual->GetDistances()[i] == expected->GetDistances()[i]);
    }
}

TEST_CASE("SINDIV2 host serialization supports mutable and immutable",
          "[ut][SINDIV2][host_filter][serialization][streaming]") {
    const bool immutable = GENERATE(false, true);
    DYNAMIC_SECTION("immutable=" << immutable) {
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.metric_ = MetricType::METRIC_TYPE_IP;
        common_param.dim_ = 8;

        uint32_t term = 1;
        std::array<float, 4> values{4.0F, 0.0F, 2.0F, 3.0F};
        std::array<int64_t, 4> labels{10, 40, 20, 30};
        std::array<std::string, 4> hosts{"host-b", "", "host-b", ""};
        std::array<SparseVector, 4> vectors{};
        vectors[0] = SparseVector{1, &term, &values[0]};
        vectors[2] = SparseVector{1, &term, &values[2]};
        vectors[3] = SparseVector{1, &term, &values[3]};
        auto base = Dataset::Make()
                        ->NumElements(vectors.size())
                        ->SparseVectors(vectors.data())
                        ->Ids(labels.data())
                        ->StringMetadata("host", hosts.data())
                        ->Owner(false);

        auto parameter = std::make_shared<SINDIV2Parameter>();
        parameter->term_id_limit = 8;
        parameter->window_size = 10000;
        parameter->immutable = immutable;
        parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
        parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
        SINDIV2 index(parameter, common_param);
        REQUIRE(index.Build(base) == std::vector<int64_t>{40});

        if (!immutable) {
            std::array<float, 2> added_values{5.0F, 6.0F};
            std::array<SparseVector, 2> added_vectors{SparseVector{1, &term, &added_values[0]},
                                                      SparseVector{1, &term, &added_values[1]}};
            std::array<int64_t, 2> added_labels{50, 60};
            std::array<std::string, 2> added_hosts{"host-new", "host-b"};
            auto added = Dataset::Make()
                             ->NumElements(added_vectors.size())
                             ->SparseVectors(added_vectors.data())
                             ->Ids(added_labels.data())
                             ->StringMetadata("host", added_hosts.data())
                             ->Owner(false);
            REQUIRE(index.Add(added).empty());
        }

        float query_value = 1.0F;
        SparseVector query_vector{1, &term, &query_value};
        std::string query_host = immutable ? "host-b" : "host-new";
        auto query = Dataset::Make()
                         ->NumElements(1)
                         ->SparseVectors(&query_vector)
                         ->StringMetadata("host", &query_host)
                         ->Owner(false);
        const std::string search_parameters = R"({"sindi_v2": {"n_candidate": 4}})";
        auto expected = index.KnnSearch(query, 4, search_parameters, nullptr);

        std::stringstream legacy_stream;
        IOStreamWriter legacy_writer(legacy_stream);
        REQUIRE_NOTHROW(index.Serialize(legacy_writer));
        legacy_stream.seekg(0, std::ios::beg);
        SINDIV2 legacy_restored(parameter, common_param);
        IOStreamReader legacy_reader(legacy_stream);
        REQUIRE_NOTHROW(legacy_restored.Deserialize(legacy_reader));
        auto legacy_result = legacy_restored.KnnSearch(query, 4, search_parameters, nullptr);
        REQUIRE(legacy_result->GetDim() == expected->GetDim());
        for (int64_t i = 0; i < expected->GetDim(); ++i) {
            REQUIRE(legacy_result->GetIds()[i] == expected->GetIds()[i]);
            REQUIRE(legacy_result->GetDistances()[i] == expected->GetDistances()[i]);
        }

        std::stringstream stream;
        REQUIRE_NOTHROW(index.SerializeStreaming(stream));
        const auto bytes = stream.str();

        SINDIV2 restored(parameter, common_param);
        std::stringstream deserialize_stream(bytes);
        REQUIRE_NOTHROW(restored.DeserializeStreaming(deserialize_stream));
        auto restored_result = restored.KnnSearch(query, 4, search_parameters, nullptr);
        REQUIRE(restored_result->GetDim() == expected->GetDim());
        for (int64_t i = 0; i < expected->GetDim(); ++i) {
            REQUIRE(restored_result->GetIds()[i] == expected->GetIds()[i]);
            REQUIRE(restored_result->GetDistances()[i] == expected->GetDistances()[i]);
        }

        std::stringstream load_stream(bytes);
        auto loaded = Index::Load(load_stream, "{}");
        REQUIRE(loaded.has_value());
        auto loaded_result = loaded.value()->KnnSearch(query, 4, search_parameters).value();
        REQUIRE(loaded_result->GetDim() == expected->GetDim());
        for (int64_t i = 0; i < expected->GetDim(); ++i) {
            REQUIRE(loaded_result->GetIds()[i] == expected->GetIds()[i]);
            REQUIRE(loaded_result->GetDistances()[i] == expected->GetDistances()[i]);
        }

        if (!immutable) {
            float added_value = 7.0F;
            SparseVector added_vector{1, &term, &added_value};
            int64_t added_label = 70;
            std::string added_host = "host-after-restore";
            auto added = Dataset::Make()
                             ->NumElements(1)
                             ->SparseVectors(&added_vector)
                             ->Ids(&added_label)
                             ->StringMetadata("host", &added_host)
                             ->Owner(false);
            REQUIRE(restored.Add(added).empty());
            query_host = added_host;
            auto added_result = restored.KnnSearch(query, 4, search_parameters, nullptr);
            REQUIRE(added_result->GetDim() == 1);
            REQUIRE(added_result->GetIds()[0] == added_label);
        }

        auto missing_host = EraseStreamingBlock(bytes, StreamSerializationTag::SINDI_HOST_METADATA);
        SINDIV2 missing_restored(parameter, common_param);
        std::stringstream missing_stream(missing_host);
        REQUIRE_THROWS(missing_restored.DeserializeStreaming(missing_stream));

        auto unsupported_layout =
            SetStreamingBlockVersion(bytes, StreamSerializationTag::SINDI_V2_TERM_LAYOUT, 2);
        SINDIV2 unsupported_restored(parameter, common_param);
        std::stringstream unsupported_stream(unsupported_layout);
        REQUIRE_THROWS(unsupported_restored.DeserializeStreaming(unsupported_stream));
    }
}

TEST_CASE("SINDIV2 host filter preserves term prune candidates at window boundaries",
          "[ut][SINDIV2][host_filter]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    uint32_t term_id = 1;
    std::array<float, 4> values{10.0F, 9.0F, 2.0F, 1.0F};
    std::array<int64_t, 4> labels{10, 11, 20, 21};
    std::array<std::string, 4> hosts{"host-a", "host-a", "host-b", "host-b"};
    std::array<SparseVector, 4> vectors;
    for (uint32_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = SparseVector{1, &term_id, &values[i]};
    }
    auto base = Dataset::Make()
                    ->NumElements(vectors.size())
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->StringMetadata("host", hosts.data())
                    ->Owner(false);

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 4;
    parameter->use_reorder = true;
    parameter->immutable = true;
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    SINDIV2 index(parameter, common_param);
    REQUIRE(index.Build(base).empty());

    float query_value = 1.0F;
    SparseVector query_vector{1, &term_id, &query_value};
    std::string query_host = "host-b";
    auto query = Dataset::Make()
                     ->NumElements(1)
                     ->SparseVectors(&query_vector)
                     ->StringMetadata("host", &query_host)
                     ->Owner(false);
    const auto query_prune_ratio = GENERATE(0.0F, 0.2F);
    const auto search_parameters = fmt::format(R"({{
        "sindi_v2": {{
            "query_prune_ratio": {},
            "term_prune_ratio": 0.5,
            "n_candidate": 2
        }}
    }})",
                                               query_prune_ratio);
    auto result = index.KnnSearch(query, 2, search_parameters, nullptr);
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == 20);
    REQUIRE(result->GetIds()[1] == 21);
}

TEST_CASE("SINDIV2 publish time and host filtering routes and serializes",
          "[ut][SINDIV2][time_filter]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    constexpr int64_t day = SINDI_SECONDS_PER_DAY;
    uint32_t term = 1;
    std::array<float, 4> values{4.0F, 0.0F, 2.0F, 3.0F};
    std::array<int64_t, 4> labels{10, 40, 20, 30};
    std::array<std::string, 4> hosts{"host-b", "host-a", "host-b", "host-a"};
    std::array<int64_t, 4> timestamps{0, 5 * day, 10 * day + 1, 20 * day + 2};
    std::array<SparseVector, 4> vectors{};
    vectors[0] = SparseVector{1, &term, values.data()};
    vectors[2] = SparseVector{1, &term, &values[2]};
    vectors[3] = SparseVector{1, &term, &values[3]};
    auto base = Dataset::Make()
                    ->NumElements(vectors.size())
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->StringMetadata(SINDI_HOST_METADATA_NAME, hosts.data())
                    ->Int64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME, timestamps.data())
                    ->Owner(false);

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 10000;
    parameter->use_reorder = GENERATE(false, true);
    parameter->immutable = GENERATE(false, true);
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    SINDIV2 index(parameter, common_param);
    REQUIRE(index.Build(base) == std::vector<int64_t>{40});

    float query_value = 1.0F;
    SparseVector query_vector{1, &term, &query_value};
    int64_t query_timestamp = 10 * day + 100;
    auto query = Dataset::Make()
                     ->NumElements(1)
                     ->SparseVectors(&query_vector)
                     ->Int64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME, &query_timestamp)
                     ->Owner(false);
    const std::string search_parameters = R"({"sindi_v2": {"n_candidate": 3}})";

    auto exact_day = index.KnnSearch(query, 3, search_parameters, nullptr);
    REQUIRE(exact_day->GetDim() == 1);
    REQUIRE(exact_day->GetIds()[0] == 20);

    int64_t query_begin = 10 * day;
    int64_t query_end = 20 * day + day - 1;
    auto range_query = Dataset::Make()
                           ->NumElements(1)
                           ->SparseVectors(&query_vector)
                           ->Int64Metadata(SINDI_PUBLISH_TIME_BEGIN_METADATA_NAME, &query_begin)
                           ->Int64Metadata(SINDI_PUBLISH_TIME_END_METADATA_NAME, &query_end)
                           ->Owner(false);
    auto range = index.KnnSearch(range_query, 3, search_parameters, nullptr);
    REQUIRE(range->GetDim() == 2);
    REQUIRE((std::set<int64_t>(range->GetIds(), range->GetIds() + range->GetDim()) ==
             std::set<int64_t>{20, 30}));

    std::string host = "host-b";
    query->StringMetadata(SINDI_HOST_METADATA_NAME, &host);
    auto combined = index.KnnSearch(query, 3, search_parameters, nullptr);
    REQUIRE(combined->GetDim() == 1);
    REQUIRE(combined->GetIds()[0] == 20);

    auto host_query = Dataset::Make()
                          ->NumElements(1)
                          ->SparseVectors(&query_vector)
                          ->StringMetadata(SINDI_HOST_METADATA_NAME, &host)
                          ->Owner(false);
    auto host_only = index.KnnSearch(host_query, 3, search_parameters, nullptr);
    REQUIRE(host_only->GetDim() == 2);
    REQUIRE((std::set<int64_t>(host_only->GetIds(), host_only->GetIds() + host_only->GetDim()) ==
             std::set<int64_t>{10, 20}));

    std::stringstream stream;
    IOStreamWriter writer(stream);
    index.Serialize(writer);
    stream.seekg(0, std::ios::beg);
    SINDIV2 restored(parameter, common_param);
    restored.Deserialize(stream);
    auto restored_result = restored.KnnSearch(query, 3, search_parameters, nullptr);
    REQUIRE(restored_result->GetDim() == combined->GetDim());
    for (int64_t i = 0; i < combined->GetDim(); ++i) {
        REQUIRE(restored_result->GetIds()[i] == combined->GetIds()[i]);
        REQUIRE(restored_result->GetDistances()[i] == combined->GetDistances()[i]);
    }
    auto restored_host_only = restored.KnnSearch(host_query, 3, search_parameters, nullptr);
    REQUIRE(restored_host_only->GetDim() == host_only->GetDim());
    for (int64_t i = 0; i < host_only->GetDim(); ++i) {
        REQUIRE(restored_host_only->GetIds()[i] == host_only->GetIds()[i]);
        REQUIRE(restored_host_only->GetDistances()[i] == host_only->GetDistances()[i]);
    }

    auto disk_parameter_json = parameter->ToJson();
    disk_parameter_json["term_io"].SetJson(JsonType::Parse(R"({"type":"reader_io"})"));
    auto disk_parameter = std::make_shared<SINDIV2Parameter>();
    disk_parameter->FromJson(disk_parameter_json);
    SINDIV2 disk_restored(disk_parameter, common_param);
    std::stringstream disk_stream(stream.str());
    REQUIRE_NOTHROW(disk_restored.Deserialize(disk_stream));
    auto disk_result = disk_restored.KnnSearch(query, 3, search_parameters, nullptr);
    REQUIRE(disk_result->GetDim() == combined->GetDim());
    REQUIRE(disk_result->GetIds()[0] == combined->GetIds()[0]);

    std::stringstream streaming;
    REQUIRE_NOTHROW(index.SerializeStreaming(streaming));
    const auto streaming_bytes = streaming.str();
    SINDIV2 streaming_restored(parameter, common_param);
    REQUIRE_NOTHROW(streaming_restored.DeserializeStreaming(streaming));
    auto streaming_result = streaming_restored.KnnSearch(query, 3, search_parameters, nullptr);
    REQUIRE(streaming_result->GetDim() == combined->GetDim());
    for (int64_t i = 0; i < combined->GetDim(); ++i) {
        REQUIRE(streaming_result->GetIds()[i] == combined->GetIds()[i]);
        REQUIRE(streaming_result->GetDistances()[i] == combined->GetDistances()[i]);
    }
    auto streaming_host_only =
        streaming_restored.KnnSearch(host_query, 3, search_parameters, nullptr);
    REQUIRE(streaming_host_only->GetDim() == host_only->GetDim());
    for (int64_t i = 0; i < host_only->GetDim(); ++i) {
        REQUIRE(streaming_host_only->GetIds()[i] == host_only->GetIds()[i]);
        REQUIRE(streaming_host_only->GetDistances()[i] == host_only->GetDistances()[i]);
    }

    std::stringstream load_stream(streaming_bytes);
    auto loaded = Index::Load(load_stream, "{}");
    REQUIRE(loaded.has_value());
    auto loaded_result = loaded.value()->KnnSearch(query, 3, search_parameters).value();
    REQUIRE(loaded_result->GetDim() == combined->GetDim());
    REQUIRE(loaded_result->GetIds()[0] == combined->GetIds()[0]);

    auto missing_time =
        EraseStreamingBlock(streaming_bytes, StreamSerializationTag::SINDI_TIME_METADATA);
    SINDIV2 invalid_restored(parameter, common_param);
    std::stringstream invalid_stream(missing_time);
    REQUIRE_THROWS(invalid_restored.DeserializeStreaming(invalid_stream));

    if (not parameter->immutable) {
        int64_t added_label = 50;
        int64_t added_timestamp = day;
        std::string added_host = "host-b";
        SparseVector added_vector{1, &term, values.data()};
        auto timed_add = Dataset::Make()
                             ->NumElements(1)
                             ->SparseVectors(&added_vector)
                             ->Ids(&added_label)
                             ->StringMetadata(SINDI_HOST_METADATA_NAME, &added_host)
                             ->Int64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME, &added_timestamp)
                             ->Owner(false);
        auto untimed_add = Dataset::Make()
                               ->NumElements(1)
                               ->SparseVectors(&added_vector)
                               ->Ids(&added_label)
                               ->StringMetadata(SINDI_HOST_METADATA_NAME, &added_host)
                               ->Owner(false);
        REQUIRE(index.Add(timed_add).empty());
        auto added_query = query->Int64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME, &added_timestamp);
        REQUIRE(index.KnnSearch(added_query, 3, search_parameters, nullptr)->GetIds()[0] ==
                added_label);
        REQUIRE_THROWS_WITH(index.Add(untimed_add),
                            Catch::Matchers::ContainsSubstring(
                                "SINDI time-aware Add requires publish_time_stamp metadata"));
    }
}

TEST_CASE("SINDIV2 Heap Insert Strategy Test", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    auto make_index = [&](float doc_prune_ratio) {
        auto param = std::make_shared<SINDIV2Parameter>();
        param->term_id_limit = 30001;
        param->window_size = 10000;
        param->doc_prune_ratio = doc_prune_ratio;
        param->term_io_parameter = std::make_shared<MemoryIOParameter>();
        param->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
        return SINDIV2(param, common_param);
    };

    auto make_search_param = [](float query_prune_ratio) {
        SINDIV2SearchParameter search_param;
        search_param.query_prune_ratio = query_prune_ratio;
        return search_param;
    };

    SECTION("uses distance insertion when both prune ratios are no greater than threshold") {
        std::array<float, 3> prune_ratios = {
            0.0F, 0.05F, SINDIV2TestAccess::TermListsHeapInsertPruneThreshold()};
        for (auto doc_prune_ratio : prune_ratios) {
            auto index = make_index(doc_prune_ratio);
            for (auto query_prune_ratio : prune_ratios) {
                auto search_param = make_search_param(query_prune_ratio);
                REQUIRE_FALSE(SINDIV2TestAccess::UseTermListsHeapInsert(index, search_param));
            }
        }
    }

    SECTION("matches threshold rule for distance and term-list insertion") {
        auto doc_prune_ratio = GENERATE(0.0F, 0.2F);
        auto query_prune_ratio = GENERATE(0.0F, 0.2F);
        auto index = make_index(doc_prune_ratio);
        auto search_param = make_search_param(query_prune_ratio);
        REQUIRE(SINDIV2TestAccess::UseTermListsHeapInsert(index, search_param) ==
                (doc_prune_ratio > SINDIV2TestAccess::TermListsHeapInsertPruneThreshold() ||
                 query_prune_ratio > SINDIV2TestAccess::TermListsHeapInsertPruneThreshold()));
    }
}

TEST_CASE("SINDIV2 term prune keeps highest stored values after build", "[ut][SINDIV2]") {
    const auto build_prune = GENERATE(0, 1, 2, 3);
    const auto immutable = GENERATE(false, true);
    const auto quantization = GENERATE(SparseValueQuantizationType::FP32,
                                       SparseValueQuantizationType::FP16,
                                       SparseValueQuantizationType::SQ8);
    DYNAMIC_SECTION("immutable=" << immutable
                                 << ", quantization=" << static_cast<int>(quantization)) {
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.metric_ = MetricType::METRIC_TYPE_IP;
        common_param.dim_ = 8;

        auto parameter = std::make_shared<SINDIV2Parameter>();
        parameter->term_id_limit = 8;
        parameter->window_size = 10000;
        parameter->doc_prune_ratio = 0.0F;
        parameter->term_prune_ratio = build_prune == 1 || build_prune == 3 ? 0.5F : 0.0F;
        parameter->term_retain_threshold = build_prune >= 2 ? 2 : 0;
        parameter->use_reorder = false;
        parameter->sparse_value_quant_type = quantization;
        parameter->use_quantization = quantization != SparseValueQuantizationType::FP32;
        parameter->immutable = immutable;
        parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
        parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
        SINDIV2 index(parameter, common_param);

        uint32_t term = 3;
        std::array<float, 4> values = {1.0F, 3.0F, 2.0F, 3.0F};
        std::array<int64_t, 4> labels = {10, 11, 12, 13};
        std::array<SparseVector, 4> vectors;
        for (uint32_t document = 0; document < vectors.size(); ++document) {
            vectors[document] = SparseVector{1, &term, values.data() + document};
        }

        auto base = Dataset::Make();
        base->NumElements(vectors.size())
            ->SparseVectors(vectors.data())
            ->Ids(labels.data())
            ->Owner(false);
        REQUIRE(index.Build(base).empty());

        float query_value = 1.0F;
        SparseVector sparse_query{1, &term, &query_value};
        auto query = Dataset::Make();
        query->NumElements(1)->SparseVectors(&sparse_query)->Owner(false);
        std::string search_parameters = R"({
            "sindi_v2": {
                "query_prune_ratio": 0.0,
                "term_prune_ratio": 0.0,
                "term_retain_threshold": 2,
                "n_candidate": 4
            }
        })";
        if (build_prune != 0) {
            search_parameters = R"({"sindi_v2": {"query_prune_ratio": 0,
                "term_prune_ratio": 0, "term_retain_threshold": 0, "n_candidate": 4}})";
        }
        const auto result = index.KnnSearch(query, 4, search_parameters, nullptr);
        REQUIRE(result->GetDim() == 2);
        std::set<int64_t> result_labels(result->GetIds(),
                                        result->GetIds() + static_cast<uint64_t>(result->GetDim()));
        REQUIRE(result_labels == std::set<int64_t>{11, 13});
        std::stringstream restored_stream;
        IOStreamWriter restored_writer(restored_stream);
        index.Serialize(restored_writer);
        SINDIV2 restored(parameter, common_param);
        IOStreamReader restored_reader(restored_stream);
        restored.Deserialize(restored_reader);
        const auto restored_result = restored.KnnSearch(query, 4, search_parameters, nullptr);
        REQUIRE(restored_result->GetDim() == 2);
        REQUIRE(std::set<int64_t>(restored_result->GetIds(), restored_result->GetIds() + 2) ==
                result_labels);

        for (int64_t position = 0; position < result->GetDim(); ++position) {
            if (quantization == SparseValueQuantizationType::SQ8) {
                REQUIRE(result->GetDistances()[position] < -250.0F);
            } else {
                REQUIRE(std::abs(result->GetDistances()[position] + 2.0F) < 0.02F);
            }
        }
    }
}

TEST_CASE("SINDIV2 sorts incremental partial windows", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 1;

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 4;
    parameter->doc_prune_ratio = 0.0F;
    parameter->use_reorder = false;
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();

    uint32_t term = 3;
    std::array<float, 2> initial_values = {1.0F, 2.0F};
    std::array<int64_t, 2> initial_labels = {10, 11};
    std::array<SparseVector, 2> initial_vectors;
    for (uint64_t i = 0; i < initial_vectors.size(); ++i) {
        initial_vectors[i] = SparseVector{1, &term, initial_values.data() + i};
    }
    auto base = Dataset::Make();
    base->NumElements(initial_vectors.size())
        ->SparseVectors(initial_vectors.data())
        ->Ids(initial_labels.data())
        ->Owner(false);

    SINDIV2 index(parameter, common_param);
    REQUIRE(index.Build(base).empty());
    REQUIRE(SINDIV2TestAccess::MutableTermIsSorted(index, 0, term));

    float appended_value = 4.0F;
    int64_t appended_label = 12;
    SparseVector appended_vector{1, &term, &appended_value};
    auto appended = Dataset::Make();
    appended->NumElements(1)->SparseVectors(&appended_vector)->Ids(&appended_label)->Owner(false);
    REQUIRE(index.Add(appended).empty());
    REQUIRE(SINDIV2TestAccess::MutableTermIsSorted(index, 0, term));

    float query_value = 1.0F;
    SparseVector query_vector{1, &term, &query_value};
    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    const auto search_parameters =
        R"({"sindi_v2": {"n_candidate": 1, "term_retain_threshold": 1}})";
    REQUIRE(index.KnnSearch(query, 1, search_parameters, nullptr)->GetIds()[0] == appended_label);

    appended_value = 3.0F;
    appended_label = 13;
    REQUIRE(index.Add(appended).empty());
    REQUIRE(SINDIV2TestAccess::MutableTermIsSorted(index, 0, term));
}

TEST_CASE("SINDIV2 Batch Rerank End-To-End", "[ut][SINDIV2]") {
    // The rerank path batches distance calculation through SparseVectorDataCell::Query. The
    // returned (id, distance) pairs must remain identical to the single-id path. We verify that by
    // checking that the top-k results are a sane permutation of the brute-force top-k (allowing
    // ties due to identical distances when k is at the boundary).
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    const uint32_t num_base = 500;
    const uint32_t num_query = 20;
    const int64_t max_dim = 128;
    const uint32_t term_id_limit = 5000;
    const int64_t k = 10;
    common_param.dim_ = max_dim;

    std::vector<int64_t> ids(num_base);
    std::iota(ids.begin(), ids.end(), 0);

    auto sv_base = fixtures::GenerateSparseVectors(
        num_base, max_dim, /*max_id=*/term_id_limit - 1, 0.1F, 1.0F);
    auto base = Dataset::Make();
    base->NumElements(num_base)->SparseVectors(sv_base.data())->Ids(ids.data())->Owner(false);

    fixtures::TempDir dir("sindi_v2_batch_rerank");
    const std::string term_path = dir.GenerateRandomFile(false);
    auto param = create_sindi_v2_param(term_id_limit, term_path);
    auto index = std::make_unique<SINDIV2>(param, common_param);
    REQUIRE(index->Build(base).empty());

    const std::string search_param = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 100
        }
    })";

    for (uint32_t q = 0; q < num_query; ++q) {
        auto query = Dataset::Make();
        query->NumElements(1)->SparseVectors(sv_base.data() + q)->Owner(false);

        auto result = index->KnnSearch(query, k, search_param, nullptr);
        REQUIRE(result->GetDim() == k);

        auto range_result = index->RangeSearch(query, 100.0F, search_param, nullptr, k);
        REQUIRE(range_result->GetDim() == k);
        for (int64_t i = 1; i < range_result->GetDim(); ++i) {
            REQUIRE(range_result->GetDistances()[i] >= range_result->GetDistances()[i - 1] - 1e-5F);
        }

        // Distances must be non-decreasing (heap output order).
        for (int64_t i = 1; i < result->GetDim(); ++i) {
            REQUIRE(result->GetDistances()[i] >= result->GetDistances()[i - 1] - 1e-5);
        }

        // The query is itself in the index; the best hit must match it with
        // distance ~0 (1 - <q, q>/<q, q> = 0 when normalized, otherwise the
        // smallest dist of all pairs).
        bool found_self = false;
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            if (result->GetIds()[i] == static_cast<int64_t>(q)) {
                found_self = true;
                break;
            }
        }
        REQUIRE(found_self);
    }

    for (auto& item : sv_base) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
    index.reset();
}

TEST_CASE("SINDIV2 Top Terms Rerank Layout End-To-End", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    const uint32_t num_base = 128;
    const int64_t max_dim = 64;
    const uint32_t term_id_limit = 2048;
    const int64_t k = 10;
    common_param.dim_ = max_dim;

    std::vector<int64_t> ids(num_base);
    std::iota(ids.begin(), ids.end(), 0);

    auto sv_base =
        fixtures::GenerateSparseVectors(num_base, max_dim, term_id_limit - 1, 0.1F, 1.0F);
    auto base = Dataset::Make();
    base->NumElements(num_base)->SparseVectors(sv_base.data())->Ids(ids.data())->Owner(false);

    fixtures::TempDir dir("sindi_v2_top_terms_layout");
    const std::string term_path = dir.GenerateRandomFile(false);
    const std::string rerank_type = GENERATE("fp32", "fp16");
    CAPTURE(rerank_type);
    auto param = create_sindi_v2_param(term_id_limit,
                                       term_path,
                                       "buffer_io",
                                       "memory_io",
                                       /*rerank_layout=*/8,
                                       rerank_type);
    auto index = std::make_unique<SINDIV2>(param, common_param);
    REQUIRE(index->Build(base).empty());

    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(sv_base.data())->Owner(false);
    const std::string search_param = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 64
        }
    })";
    auto result = index->KnnSearch(query, k, search_param, nullptr);
    REQUIRE(result->GetDim() == k);
    REQUIRE(result->GetIds()[0] == 0);
    const auto statistics = JsonType::Parse(result->GetStatistics());
    const auto backend = rerank_type == SPARSE_RERANK_TYPE_FP16 ? "sparse_fp16" : "sparse_fp32";
    REQUIRE(statistics["distance_evaluations_by_backend"][backend].GetUint64() > 0);
    for (int64_t i = 0; i < result->GetDim(); ++i) {
        auto precise_dist = index->CalcDistanceById(query, result->GetIds()[i], true);
        REQUIRE(std::abs(result->GetDistances()[i] - precise_dist) < 1e-5);
    }

    for (auto& item : sv_base) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
    index.reset();
}

TEST_CASE("SINDIV2 Sorted Batch Rerank End-To-End", "[ut][SINDIV2]") {
    // SparseVectorDataCell::Query sorts candidate payloads by physical offset before issuing
    // batched IO. Returned (id, distance) pairs must remain identical to the brute-force truth.
    // Each returned distance is cross-checked against CalcDistanceById to ensure the Query path
    // produces the same distance computation.
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    const uint32_t num_base = 500;
    const uint32_t num_query = 10;
    const int64_t max_dim = 128;
    const uint32_t term_id_limit = 5000;
    const int64_t k = 20;
    common_param.dim_ = max_dim;

    std::vector<int64_t> ids(num_base);
    std::iota(ids.begin(), ids.end(), 0);

    auto sv_base = fixtures::GenerateSparseVectors(
        num_base, max_dim, /*max_id=*/term_id_limit - 1, 0.1F, 1.0F);
    auto base = Dataset::Make();
    base->NumElements(num_base)->SparseVectors(sv_base.data())->Ids(ids.data())->Owner(false);

    fixtures::TempDir dir("sindi_v2_batch_rerank");
    const std::string term_path = dir.GenerateRandomFile(false);
    auto param = create_sindi_v2_param(term_id_limit, term_path);
    auto index = std::make_unique<SINDIV2>(param, common_param);
    REQUIRE(index->Build(base).empty());

    const std::string search_param = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 200
        }
    })";

    for (uint32_t q = 0; q < num_query; ++q) {
        auto query = Dataset::Make();
        query->NumElements(1)->SparseVectors(sv_base.data() + q)->Owner(false);

        auto result = index->KnnSearch(query, k, search_param, nullptr);
        REQUIRE(result->GetDim() == k);

        // Distances must be non-decreasing.
        for (int64_t i = 1; i < result->GetDim(); ++i) {
            REQUIRE(result->GetDistances()[i] >= result->GetDistances()[i - 1] - 1e-5);
        }

        // Cross-check each result distance against CalcDistanceById, which uses the single-id
        // GetCodesById path and therefore bypasses the batched Query path.
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            auto precise_dist =
                index->CalcDistanceById(query, result->GetIds()[i], /*precise=*/true);
            REQUIRE(std::abs(result->GetDistances()[i] - precise_dist) < 1e-5);
        }

        // Self must appear in the results.
        bool found_self = false;
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            if (result->GetIds()[i] == static_cast<int64_t>(q)) {
                found_self = true;
                break;
            }
        }
        REQUIRE(found_self);
    }

    for (auto& item : sv_base) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
    index.reset();
    std::remove(term_path.c_str());
}

TEST_CASE("SINDIV2 ReaderIO Rerank Uses Section Offset", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    const uint32_t num_base = 128;
    const int64_t max_dim = 64;
    const uint32_t term_id_limit = 2048;
    const int64_t k = 10;
    common_param.dim_ = max_dim;

    std::vector<int64_t> ids(num_base);
    std::iota(ids.begin(), ids.end(), 0);

    auto sv_base =
        fixtures::GenerateSparseVectors(num_base, max_dim, term_id_limit - 1, 0.1F, 1.0F);
    auto base = Dataset::Make();
    base->NumElements(num_base)->SparseVectors(sv_base.data())->Ids(ids.data())->Owner(false);

    fixtures::TempDir dir("sindi_v2_readerio_rerank");
    const std::string term_path = dir.GenerateRandomFile(false);
    auto build_param = create_sindi_v2_param(term_id_limit, term_path);
    SINDIV2 built(build_param, common_param);
    REQUIRE(built.Build(base).empty());

    std::stringstream stream;
    const std::string prefix = "outer-container-prefix";
    stream.write(prefix.data(), static_cast<std::streamsize>(prefix.size()));
    IOStreamWriter writer(stream);
    built.Serialize(writer);

    auto load_param =
        create_sindi_v2_param(term_id_limit, term_path, IO_TYPE_VALUE_READER_IO, "reader_io");
    SINDIV2 loaded(load_param, common_param);
    REQUIRE_THROWS_WITH(loaded.Build(base),
                        Catch::Matchers::ContainsSubstring("reader_io is not writable"));
    stream.seekg(static_cast<std::streamoff>(prefix.size()), std::ios::beg);
    loaded.Deserialize(stream);

    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(sv_base.data())->Owner(false);
    const std::string search_param = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 64
        }
    })";
    auto result = loaded.KnnSearch(query, k, search_param, nullptr);
    REQUIRE(result->GetDim() == k);
    REQUIRE(result->GetIds()[0] == 0);
    auto statistics = JsonType::Parse(result->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() == 0);
    REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() > 0);
    REQUIRE_FALSE(statistics["complete"].GetBool());

    for (auto& item : sv_base) {
        delete[] item.vals_;
        delete[] item.ids_;
    }
}

TEST_CASE("SINDIV2 istream deserialize parses footer once", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->FromJson(JsonType::Parse(R"({
        "term_id_limit": 16,
        "window_size": 10000,
        "use_reorder": false,
        "term_io": {"type": "memory_io"}
    })"));
    SINDIV2 source(parameter, common_param);
    std::stringstream serialized_stream;
    IOStreamWriter writer(serialized_stream);
    source.Serialize(writer);
    auto serialized = serialized_stream.str();

    constexpr uint64_t footer_trailer_size = 2 * sizeof(uint64_t);
    REQUIRE(serialized.size() >= footer_trailer_size);
    uint64_t footer_size = 0;
    std::memcpy(&footer_size,
                serialized.data() + serialized.size() - footer_trailer_size,
                sizeof(footer_size));
    REQUIRE(footer_size <= serialized.size());

    FooterReadCountingBuffer buffer(serialized, serialized.size() - footer_size);
    std::istream input(&buffer);
    SINDIV2 loaded(parameter, common_param);
    loaded.Deserialize(input);

    REQUIRE(buffer.GetFooterBytesRead() == footer_size);
}

TEST_CASE("SINDIV2 owns istream data and clone storage", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 8;
    common_param.extra_info_size_ = 2;

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->FromJson(JsonType::Parse(R"({
        "term_id_limit": 8,
        "window_size": 10000,
        "use_reorder": false,
        "term_io": {"type": "memory_io"}
    })"));
    parameter->extra_info_param = std::make_shared<ExtraInfoDataCellParameter>();
    parameter->extra_info_param->io_parameter = std::make_shared<MemoryBlockIOParameter>();

    uint32_t first_ids[]{1, 2};
    uint32_t second_ids[]{2};
    float first_values[]{1.0F, 0.5F};
    float second_values[]{2.0F};
    SparseVector vectors[]{
        {2, first_ids, first_values},
        {1, second_ids, second_values},
    };
    int64_t labels[]{10, 20};
    char extra_infos[]{'a', 'a', 'b', 'b'};
    auto base = Dataset::Make();
    base->NumElements(2)
        ->SparseVectors(vectors)
        ->Ids(labels)
        ->ExtraInfos(extra_infos)
        ->ExtraInfoSize(2)
        ->Owner(false);

    SINDIV2 source(parameter, common_param);
    REQUIRE(source.Build(base).empty());
    std::stringstream output;
    IOStreamWriter writer(output);
    source.Serialize(writer);
    const auto serialized = output.str();

    SINDIV2 loaded(parameter, common_param);
    {
        std::stringstream input(serialized);
        loaded.Deserialize(input);
    }

    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(vectors + 1)->Owner(false);
    const auto search_parameters = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 0
        }
    })";
    auto loaded_result = loaded.KnnSearch(query, 2, search_parameters, nullptr);
    REQUIRE(loaded_result->GetDim() == 2);
    REQUIRE(loaded_result->GetIds()[0] == 20);

    char restored_extra_infos[4]{};
    loaded.GetExtraInfoByIds(labels, 2, restored_extra_infos);
    REQUIRE(std::memcmp(restored_extra_infos, extra_infos, sizeof(extra_infos)) == 0);

    auto clone = loaded.Clone(common_param);
    auto clone_result = clone->KnnSearch(query, 2, search_parameters, FilterPtr{});
    REQUIRE(clone_result->GetDim() == loaded_result->GetDim());
    REQUIRE(clone_result->GetIds()[0] == loaded_result->GetIds()[0]);

    auto multi_term_query = Dataset::Make();
    multi_term_query->NumElements(1)->SparseVectors(vectors)->Owner(false);
    auto range_result =
        loaded.RangeSearch(multi_term_query, 100.0F, search_parameters, nullptr, -1);
    REQUIRE(range_result->GetDim() == 2);
    std::set<int64_t> unique_ids(range_result->GetIds(),
                                 range_result->GetIds() + range_result->GetDim());
    REQUIRE(unique_ids.size() == 2);
}

TEST_CASE("SINDIV2 mutable memory index supports Add after Deserialize", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 8;

    const std::string rerank_type = GENERATE("fp32", "fp16");
    DYNAMIC_SECTION("rerank_type=" << rerank_type) {
        auto parameter = std::make_shared<SINDIV2Parameter>();
        parameter->FromJson(JsonType::Parse(fmt::format(R"({{
        "term_id_limit": 8,
        "window_size": 10000,
        "avg_doc_term_length": 3,
        "use_reorder": true,
        "rerank_type": "{}",
        "term_io": {{"type": "memory_io"}},
        "rerank_io": {{"type": "block_memory_io"}}
    }})",
                                                        rerank_type)));

        uint32_t base_term = 1;
        float base_value = 1.0F;
        int64_t base_label = 10;
        SparseVector base_vector{1, &base_term, &base_value};
        auto base = Dataset::Make();
        base->NumElements(1)->SparseVectors(&base_vector)->Ids(&base_label)->Owner(false);

        SINDIV2 built(parameter, common_param);
        REQUIRE(built.Build(base).empty());

        std::stringstream stream;
        IOStreamWriter writer(stream);
        built.Serialize(writer);

        SINDIV2 loaded(parameter, common_param);
        stream.seekg(0, std::ios::beg);
        loaded.Deserialize(stream);

        uint32_t added_term = 2;
        float added_value = 2.0F;
        int64_t added_label = 20;
        SparseVector added_vector{1, &added_term, &added_value};
        auto added = Dataset::Make();
        added->NumElements(1)->SparseVectors(&added_vector)->Ids(&added_label)->Owner(false);
        REQUIRE(loaded.Add(added).empty());
        REQUIRE(loaded.GetNumElements() == 2);

        auto query = Dataset::Make();
        query->NumElements(1)->SparseVectors(&added_vector)->Owner(false);
        const auto result = loaded.KnnSearch(query,
                                             1,
                                             R"({
            "sindi_v2": {
                "query_prune_ratio": 0.0,
                "term_prune_ratio": 0.0,
                "n_candidate": 2
            }
        })",
                                             nullptr);
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == added_label);
        const auto statistics = JsonType::Parse(result->GetStatistics());
        const auto backend = rerank_type == SPARSE_RERANK_TYPE_FP16 ? "sparse_fp16" : "sparse_fp32";
        REQUIRE(statistics["distance_evaluations_by_backend"][backend].GetUint64() > 0);

        if (rerank_type == SPARSE_RERANK_TYPE_FP16) {
            auto fp32_parameter = std::make_shared<SINDIV2Parameter>();
            auto fp32_json = parameter->ToJson();
            fp32_json[SPARSE_RERANK_TYPE].SetString(SPARSE_RERANK_TYPE_FP32);
            fp32_parameter->FromJson(fp32_json);
            SINDIV2 fp32(fp32_parameter, common_param);
            constexpr uint64_t estimate_count = 10'000'000;
            REQUIRE(loaded.EstimateMemory(estimate_count) < fp32.EstimateMemory(estimate_count));
        }
    }
}

TEST_CASE("SINDIV2 rejects corrupted term layout", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 16;

    std::vector<int64_t> ids{0, 1};
    auto vectors = fixtures::GenerateSparseVectors(2, 16, 127, 0.1F, 1.0F);
    auto base = Dataset::Make();
    base->NumElements(2)->SparseVectors(vectors.data())->Ids(ids.data())->Owner(false);

    fixtures::TempDir dir("sindi_v2_invalid_term_layout");
    auto param = create_sindi_v2_param(128, dir.GenerateRandomFile(false));
    SINDIV2 built(param, common_param);
    REQUIRE(built.Build(base).empty());

    std::stringstream stream;
    IOStreamWriter writer(stream);
    built.Serialize(writer);
    auto bytes = stream.str();
    auto invalid_term_bytes = bytes;
    const auto term_dict_count_offset = sizeof(int64_t);
    uint64_t term_dict_count = 0;
    std::memcpy(&term_dict_count, bytes.data() + term_dict_count_offset, sizeof(term_dict_count));
    const auto term_dict_offset = term_dict_count_offset + sizeof(uint64_t);
    const auto payload_size_offset = term_dict_offset + term_dict_count * sizeof(DiskTermEntry);
    const auto invalid_payload_size = std::numeric_limits<uint64_t>::max();
    std::memcpy(
        bytes.data() + payload_size_offset, &invalid_payload_size, sizeof(invalid_payload_size));

    std::stringstream corrupted(bytes);
    IOStreamReader reader(corrupted);
    SINDIV2 loaded(param, common_param);
    REQUIRE_THROWS_AS(loaded.Deserialize(reader), VsagException);

    uint64_t posting_payload_size = 0;
    std::memcpy(&posting_payload_size,
                invalid_term_bytes.data() + payload_size_offset,
                sizeof(posting_payload_size));
    bool corrupted_term = false;
    for (uint32_t term = 0; term < term_dict_count; ++term) {
        const auto entry_offset =
            term_dict_offset + static_cast<uint64_t>(term) * sizeof(DiskTermEntry);
        DiskTermEntry entry;
        std::memcpy(&entry, invalid_term_bytes.data() + entry_offset, sizeof(entry));
        if (entry.posting_count == 0) {
            continue;
        }
        entry.posting_payload_offset = posting_payload_size;
        std::memcpy(invalid_term_bytes.data() + entry_offset, &entry, sizeof(entry));
        corrupted_term = true;
        break;
    }
    REQUIRE(corrupted_term);
    auto memory_parameter = create_sindi_v2_param(
        128, dir.GenerateRandomFile(false), IO_TYPE_VALUE_MEMORY_IO, IO_TYPE_VALUE_MEMORY_IO);
    std::stringstream invalid_term_stream(invalid_term_bytes);
    IOStreamReader invalid_term_reader(invalid_term_stream);
    SINDIV2 memory_loaded(memory_parameter, common_param);
    REQUIRE_THROWS_WITH(memory_loaded.Deserialize(invalid_term_reader),
                        Catch::Matchers::ContainsSubstring("term dictionary layout"));

    for (auto& vector : vectors) {
        delete[] vector.vals_;
        delete[] vector.ids_;
    }
}

TEST_CASE("SINDIV2 memory term layout mutable and immutable roundtrip", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 8;

    uint32_t vector0_ids[] = {1, 3, 7};
    float vector0_values[] = {0.25F, 0.5F, 0.75F};
    uint32_t vector1_ids[] = {1, 4};
    float vector1_values[] = {0.2F, 0.8F};
    uint32_t vector2_ids[] = {2, 7};
    float vector2_values[] = {0.6F, 0.4F};
    SparseVector vectors[] = {{3, vector0_ids, vector0_values},
                              {2, vector1_ids, vector1_values},
                              {2, vector2_ids, vector2_values}};
    int64_t labels[] = {10, 20, 30};
    auto base = Dataset::Make();
    base->NumElements(3)->SparseVectors(vectors)->Ids(labels)->Owner(false);
    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(vectors)->Owner(false);
    const std::string search_param = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 3
        }
    })";

    struct TestConfig {
        const char* name;
        const char* quantization;
        bool immutable;
        float value_epsilon;
    };
    const TestConfig configs[] = {{"mutable-fp32", "false", false, 1e-6F},
                                  {"immutable-fp16", R"("fp16")", true, 1e-3F},
                                  {"immutable-sq8", "true", true, 3e-3F}};
    for (const auto& config : configs) {
        DYNAMIC_SECTION(config.name) {
            const auto param_json = fmt::format(R"({{
                "term_id_limit": 16,
                "window_size": 10000,
                "doc_prune_ratio": 0.0,
                "use_quantization": {},
                "use_reorder": false,
                "immutable": {},
                "term_io": {{"type": "memory_io"}}
            }})",
                                                config.quantization,
                                                config.immutable);
            auto parameter = std::make_shared<SINDIV2Parameter>();
            parameter->FromJson(JsonType::Parse(param_json));
            SINDIV2 built(parameter, common_param);
            REQUIRE(built.Build(base).empty());

            auto knn = built.KnnSearch(query, 2, search_param, nullptr);
            REQUIRE(knn->GetDim() == 2);
            REQUIRE(knn->GetIds()[0] == labels[0]);
            auto range = built.RangeSearch(query, 100.0F, search_param, nullptr, 2);
            REQUIRE(range->GetDim() == 2);

            SparseVector restored_vector;
            built.GetSparseVectorByInnerId(0, &restored_vector, allocator.get());
            REQUIRE(restored_vector.len_ == vectors[0].len_);
            for (uint32_t i = 0; i < restored_vector.len_; ++i) {
                REQUIRE(restored_vector.ids_[i] == vectors[0].ids_[i]);
                REQUIRE(std::abs(restored_vector.vals_[i] - vectors[0].vals_[i]) <=
                        config.value_epsilon);
            }
            allocator->Deallocate(restored_vector.ids_);
            allocator->Deallocate(restored_vector.vals_);
            const auto expected_distance = built.CalcDistanceById(query, labels[0], false);

            std::stringstream stream;
            IOStreamWriter writer(stream);
            built.Serialize(writer);
            const auto serialized = stream.str();
            SINDIV2 loaded(parameter, common_param);
            stream.seekg(0, std::ios::beg);
            loaded.Deserialize(stream);
            auto loaded_knn = loaded.KnnSearch(query, 2, search_param, nullptr);
            REQUIRE(loaded_knn->GetDim() == 2);
            REQUIRE(loaded_knn->GetIds()[0] == labels[0]);
            REQUIRE(std::abs(loaded.CalcDistanceById(query, labels[0], false) -
                             expected_distance) <= 1e-5F);

            auto disk_parameter_json = parameter->ToJson();
            disk_parameter_json["term_io"].SetJson(JsonType::Parse(R"({"type":"reader_io"})"));
            auto disk_parameter = std::make_shared<SINDIV2Parameter>();
            disk_parameter->FromJson(disk_parameter_json);
            SINDIV2 disk_loaded(disk_parameter, common_param);
            std::stringstream disk_stream(serialized);
            disk_loaded.Deserialize(disk_stream);
            auto disk_knn = disk_loaded.KnnSearch(query, 2, search_param, nullptr);
            REQUIRE(disk_knn->GetDim() == 2);
            REQUIRE(disk_knn->GetIds()[0] == labels[0]);
            REQUIRE(std::abs(disk_loaded.CalcDistanceById(query, labels[0], false) -
                             expected_distance) <= 1e-5F);
            int64_t candidates[] = {-1, labels[0], labels[1]};
            auto batch = disk_loaded.CalcDistancesById(query, candidates, 3, false);
            REQUIRE(std::isnan(batch->GetDistances()[0]));
            REQUIRE_FALSE(batch->GetValids()[0]);
            REQUIRE(batch->GetValids()[1]);
            REQUIRE(std::abs(batch->GetDistances()[1] - expected_distance) <= 1e-5F);
            auto top = disk_loaded.CalcDistancesById(query, candidates, 3, false, 2);
            REQUIRE(top->GetIds()[0] != -1);
            REQUIRE(top->GetIds()[1] != -1);
            REQUIRE(top->GetDistances()[0] <= top->GetDistances()[1]);
            REQUIRE_THROWS(disk_loaded.CalcDistanceById(DatasetPtr{}, labels[0]));

            if (config.immutable) {
                REQUIRE_THROWS_WITH(
                    built.Add(base),
                    Catch::Matchers::ContainsSubstring("immutable SINDIV2 does not support Add"));
            }
        }
    }
}

TEST_CASE("SINDIV2 term dictionary uses the active term range", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    uint32_t vector0_ids[] = {100, 5000};
    float vector0_values[] = {0.4F, 0.6F};
    uint32_t vector1_ids[] = {100};
    float vector1_values[] = {1.0F};
    SparseVector vectors[] = {{2, vector0_ids, vector0_values}, {1, vector1_ids, vector1_values}};
    int64_t labels[] = {1, 2};
    auto base = Dataset::Make();
    base->NumElements(2)->SparseVectors(vectors)->Ids(labels)->Owner(false);

    for (const bool remap_term_ids : {false, true}) {
        DYNAMIC_SECTION("remap=" << remap_term_ids) {
            const auto param_json = fmt::format(R"({{
                "term_id_limit": 10000,
                "window_size": 10000,
                "doc_prune_ratio": 0.0,
                "use_quantization": false,
                "use_reorder": false,
                "remap_term_ids": {},
                "term_io": {{"type": "memory_io"}}
            }})",
                                                remap_term_ids);
            auto parameter = std::make_shared<SINDIV2Parameter>();
            parameter->FromJson(JsonType::Parse(param_json));
            SINDIV2 index(parameter, common_param);
            REQUIRE(index.Build(base).empty());

            std::stringstream stream;
            IOStreamWriter writer(stream);
            index.Serialize(writer);
            const auto bytes = stream.str();
            uint64_t term_dict_count = 0;
            std::memcpy(&term_dict_count, bytes.data() + sizeof(int64_t), sizeof(term_dict_count));
            REQUIRE(term_dict_count == (remap_term_ids ? 2 : 5001));
        }
    }
}

TEST_CASE("SINDIV2 empty index roundtrip", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->FromJson(JsonType::Parse(R"({
        "term_id_limit": 16,
        "window_size": 10000,
        "use_reorder": false,
        "term_io": {"type": "memory_io"}
    })"));
    SINDIV2 empty(parameter, common_param);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    empty.Serialize(writer);

    SINDIV2 loaded(parameter, common_param);
    stream.seekg(0, std::ios::beg);
    loaded.Deserialize(stream);
    uint32_t term = 1;
    float value = 1.0F;
    SparseVector sparse_query{1, &term, &value};
    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(&sparse_query)->Owner(false);
    const std::string search_param = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 1
        }
    })";
    REQUIRE(loaded.KnnSearch(query, 1, search_param, nullptr)->GetDim() == 0);
    REQUIRE(loaded.RangeSearch(query, 1.0F, search_param, nullptr)->GetDim() == 0);
}

TEST_CASE("SINDIV2 immutable memory load keeps pruned remap dictionary consistent",
          "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 2;

    uint32_t term_ids[] = {200, 100};
    float term_values[] = {0.1F, 1.0F};
    SparseVector sparse_vector{2, term_ids, term_values};
    int64_t label = 7;
    auto base = Dataset::Make();
    base->NumElements(1)->SparseVectors(&sparse_vector)->Ids(&label)->Owner(false);

    auto build_parameter = std::make_shared<SINDIV2Parameter>();
    build_parameter->FromJson(JsonType::Parse(R"({
        "term_id_limit": 16,
        "window_size": 10000,
        "doc_prune_ratio": 0.6,
        "use_quantization": true,
        "use_reorder": true,
        "remap_term_ids": true,
        "immutable": true,
        "term_io": {"type": "memory_io"},
        "rerank_io": {"type": "block_memory_io"}
    })"));
    SINDIV2 built(build_parameter, common_param);
    REQUIRE(built.Build(base).empty());
    REQUIRE(SINDIV2TestAccess::MapperSize(built) == 1);
    REQUIRE(SINDIV2TestAccess::TryMap(built, 100).has_value());
    REQUIRE_FALSE(SINDIV2TestAccess::TryMap(built, 200).has_value());
    const auto quantization = SINDIV2TestAccess::QuantizationParamsValue(built);
    REQUIRE(std::abs(quantization.min_val - 1.0F) < 1e-6F);
    REQUIRE(std::abs(quantization.max_val - 1.0F) < 1e-6F);

    std::stringstream stream;
    IOStreamWriter writer(stream);
    built.Serialize(writer);

    fixtures::TempDir dir("sindi_v2_prune_before_remap");
    const auto rerank_path = dir.GenerateRandomFile(false);
    auto load_parameter = std::make_shared<SINDIV2Parameter>();
    load_parameter->FromJson(JsonType::Parse(fmt::format(R"({{
        "term_id_limit": 16,
        "window_size": 10000,
        "doc_prune_ratio": 0.6,
        "use_quantization": true,
        "use_reorder": true,
        "remap_term_ids": true,
        "immutable": true,
        "term_io": {{"type": "memory_io"}},
        "rerank_io": {{"type": "async_io", "file_path": "{}"}}
    }})",
                                                         rerank_path)));
    SINDIV2 loaded(load_parameter, common_param);
    stream.seekg(0, std::ios::beg);
    REQUIRE_NOTHROW(loaded.Deserialize(stream));
    REQUIRE(SINDIV2TestAccess::MapperSize(loaded) == 1);

    float query_value = 1.0F;
    uint32_t missing_term = 200;
    SparseVector sparse_query{1, &missing_term, &query_value};
    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(&sparse_query)->Owner(false);
    REQUIRE(std::abs(loaded.CalcDistanceById(query, label, false) - 1.0F) < 1e-6F);
    const auto search_parameters = R"({
        "sindi_v2": {
            "query_prune_ratio": 0.0,
            "term_prune_ratio": 0.0,
            "n_candidate": 1
        }
    })";
    const auto missing_term_knn = loaded.KnnSearch(query, 1, search_parameters, nullptr);
    REQUIRE(missing_term_knn->GetDim() == 1);
    REQUIRE(missing_term_knn->GetIds()[0] == label);
    REQUIRE(std::abs(missing_term_knn->GetDistances()[0] -
                     loaded.CalcDistanceById(query, label, true)) < 1e-6F);
    const auto missing_term_range = loaded.RangeSearch(query, 1.1F, search_parameters, nullptr, -1);
    REQUIRE(missing_term_range->GetDim() == 1);
    REQUIRE(missing_term_range->GetIds()[0] == label);

    uint32_t retained_term = 100;
    sparse_query.ids_ = &retained_term;
    REQUIRE(std::abs(loaded.CalcDistanceById(query, label, false)) < 1e-6F);
}

TEST_CASE("SINDIV2 validates terms before document pruning", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 2;

    uint32_t term_ids[] = {17, 3};
    float term_values[] = {0.01F, 1.0F};
    SparseVector sparse_vector{2, term_ids, term_values};
    int64_t label = 7;
    auto base = Dataset::Make();
    base->NumElements(1)->SparseVectors(&sparse_vector)->Ids(&label)->Owner(false);

    for (const bool immutable : {false, true}) {
        DYNAMIC_SECTION("immutable=" << immutable) {
            auto parameter = std::make_shared<SINDIV2Parameter>();
            parameter->FromJson(JsonType::Parse(fmt::format(R"({{
                "term_id_limit": 16,
                "window_size": 10000,
                "doc_prune_ratio": 0.6,
                "use_quantization": false,
                "use_reorder": false,
                "remap_term_ids": false,
                "immutable": {},
                "term_io": {{"type": "memory_io"}},
                "rerank_io": {{"type": "block_memory_io"}}
            }})",
                                                            immutable)));
            SINDIV2 index(parameter, common_param);
            const auto failed_ids = index.Build(base);
            REQUIRE(failed_ids.size() == 1);
            REQUIRE(failed_ids[0] == label);
            REQUIRE(index.GetNumElements() == 0);
        }
    }
}

TEST_CASE("SINDIV2 SQ8 build validates labels without a redundant unique-label pass",
          "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 2;

    uint32_t term_ids[] = {0};
    float term_values[] = {1.0F};
    SparseVector vectors[] = {
        {1, term_ids, term_values}, {1, term_ids, term_values}, {1, term_ids, term_values}};

    for (const bool immutable : {false, true}) {
        DYNAMIC_SECTION("immutable=" << immutable) {
            const auto make_index = [&]() {
                auto parameter = std::make_shared<SINDIV2Parameter>();
                parameter->FromJson(JsonType::Parse(fmt::format(R"({{
                    "term_id_limit": 16,
                    "window_size": 10000,
                    "doc_prune_ratio": 0.0,
                    "use_quantization": true,
                    "use_reorder": false,
                    "remap_term_ids": false,
                    "immutable": {},
                    "term_io": {{"type": "memory_io"}},
                    "rerank_io": {{"type": "block_memory_io"}}
                }})",
                                                                immutable)));
                return std::make_unique<SINDIV2>(parameter, common_param);
            };

            int64_t increasing_labels[] = {3, 4, 5};
            auto increasing = Dataset::Make();
            increasing->NumElements(3)
                ->SparseVectors(vectors)
                ->Ids(increasing_labels)
                ->Owner(false);
            auto increasing_index = make_index();
            REQUIRE(increasing_index->Build(increasing).empty());
            REQUIRE(increasing_index->GetNumElements() == 3);

            int64_t unsorted_labels[] = {5, 3, 4};
            auto unsorted = Dataset::Make();
            unsorted->NumElements(3)->SparseVectors(vectors)->Ids(unsorted_labels)->Owner(false);
            auto unsorted_index = make_index();
            REQUIRE(unsorted_index->Build(unsorted).empty());
            REQUIRE(unsorted_index->GetNumElements() == 3);

            int64_t duplicate_labels[] = {7, 7, 8};
            auto duplicates = Dataset::Make();
            duplicates->NumElements(3)->SparseVectors(vectors)->Ids(duplicate_labels)->Owner(false);
            auto duplicate_index = make_index();
            const auto failed_ids = duplicate_index->Build(duplicates);
            REQUIRE(failed_ids == std::vector<int64_t>{7});
            REQUIRE(duplicate_index->GetNumElements() == 2);
        }
    }
}

TEST_CASE("SINDIV2 request threshold and radius validation", "[ut][SINDIV2][review2846]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 2;
    uint32_t terms[] = {0, 1};
    float values[][2] = {{0.5F, 0.25F}, {0.25F, 0.125F}, {0.125F, 0.0625F}};
    SparseVector vectors[] = {{2, terms, values[0]}, {2, terms, values[1]}, {2, terms, values[2]}};
    int64_t labels[] = {10, 20, 30};
    float query_values[] = {1.0F, 1.0F};
    SparseVector query_vector{2, terms, query_values};
    auto base = Dataset::Make()->NumElements(3)->SparseVectors(vectors)->Ids(labels)->Owner(false);
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&query_vector)->Owner(false);
    for (bool reorder : {false, true}) {
        for (bool immutable : {false, true}) {
            for (float prune : {0.0F, 0.4F}) {
                DYNAMIC_SECTION("reorder=" << reorder << " immutable=" << immutable
                                           << " prune=" << prune) {
                    auto parameter = std::make_shared<SINDIV2Parameter>();
                    parameter->FromJson(JsonType::Parse(fmt::format(R"({{
                        "term_id_limit": 16, "window_size": 10000,
                        "doc_prune_ratio": {}, "use_quantization": false,
                        "use_reorder": {}, "immutable": {}, "remap_term_ids": false,
                        "term_io": {{"type": "memory_io"}},
                        "rerank_io": {{"type": "block_memory_io"}}
                    }})",
                                                                    prune,
                                                                    reorder,
                                                                    immutable)));
                    auto inner = std::make_shared<SINDIV2>(parameter, common);
                    IndexImpl<SINDIV2> index(inner, common);
                    REQUIRE(index.Build(base).has_value());
                    SearchRequest request;
                    request.query_ = query;
                    request.topk_ = 3;
                    request.params_str_ = R"({"sindi_v2":{"query_prune_ratio":0.0,
                        "term_prune_ratio":0.0,"n_candidate":3}})";
                    const float boundary = (!reorder && prune > 0) ? 0.5F : 0.25F;
                    request.threshold_ = boundary;
                    auto result = index.SearchWithRequest(request);
                    REQUIRE(result.has_value());
                    CHECK(result.value()->GetDim() == 1);
                    if (result.value()->GetDim() > 0) {
                        CHECK(result.value()->GetIds()[0] == 10);
                        CHECK(result.value()->GetDistances()[0] == boundary);
                    }
                    auto legacy_params = JsonType::Parse(request.params_str_);
                    (*legacy_params.GetInnerJson())["threshold"] = boundary;
                    auto legacy = inner->KnnSearch(query, 3, legacy_params.Dump(), nullptr);
                    CHECK(legacy->GetDim() == 1);
                    request.threshold_ = std::nextafter(boundary, -1.0F);
                    CHECK(inner->SearchWithRequest(request)->GetDim() == 0);
                    request.threshold_ = std::numeric_limits<float>::quiet_NaN();
                    CHECK_THROWS_AS(inner->SearchWithRequest(request), VsagException);
                    auto invalid = index.SearchWithRequest(request);
                    CHECK_FALSE(invalid.has_value());
                    if (!invalid.has_value()) {
                        CHECK(invalid.error().type == ErrorType::INVALID_ARGUMENT);
                    }
                    request.threshold_.reset();
                    request.mode_ = SearchMode::RANGE_SEARCH;
                    for (float radius : {-1.0F, std::numeric_limits<float>::quiet_NaN()}) {
                        request.radius_ = radius;
                        CHECK_THROWS_AS(inner->SearchWithRequest(request), VsagException);
                        CHECK_THROWS_AS(
                            inner->RangeSearch(query, radius, request.params_str_, nullptr, -1),
                            VsagException);
                        auto range = index.SearchWithRequest(request);
                        CHECK_FALSE(range.has_value());
                        if (!range.has_value()) {
                            CHECK(range.error().type == ErrorType::INVALID_ARGUMENT);
                        }
                    }
                }
            }
        }
    }
}

TEST_CASE("SINDIV2 threshold rerank backfills rejected nonfinite candidates",
          "[ut][SINDIV2][review2846]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;
    common.dim_ = 2;
    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->FromJson(JsonType::Parse(R"({
        "term_id_limit":16, "window_size":10000, "doc_prune_ratio":0.0,
        "use_quantization":false, "use_reorder":true, "remap_term_ids":false,
        "term_io":{"type":"memory_io"}, "rerank_io":{"type":"block_memory_io"}
    })"));
    SINDIV2 index(parameter, common);
    uint32_t terms[] = {0, 1};
    float values[][2] = {
        {1.0F, std::numeric_limits<float>::max()}, {0.125F, 0.0F}, {0.0625F, 0.0F}};
    SparseVector vectors[] = {{2, terms, values[0]}, {2, terms, values[1]}, {2, terms, values[2]}};
    int64_t labels[] = {10, 20, 30};
    auto base = Dataset::Make()->NumElements(3)->SparseVectors(vectors)->Ids(labels)->Owner(false);
    REQUIRE(index.Build(base).empty());
    float query_values[] = {4.0F, 2.0F};
    SparseVector vector{2, terms, query_values};
    SearchRequest request;
    request.query_ = Dataset::Make()->NumElements(1)->SparseVectors(&vector)->Owner(false);
    request.params_str_ = R"({"sindi_v2":{"query_prune_ratio":0.4,
        "term_prune_ratio":0.0,"n_candidate":3}})";
    request.topk_ = 2;
    request.threshold_ = 0.75F;
    auto result = index.SearchWithRequest(request);
    REQUIRE(result->GetDim() == 2);
    CHECK(result->GetIds()[0] == 20);
    CHECK(result->GetIds()[1] == 30);
    CHECK(result->GetDistances()[0] == 0.5F);
    CHECK(result->GetDistances()[1] == 0.75F);
}

TEST_CASE("SINDIV2 optimized DMQ and batch distance end-to-end", "[ut][SINDIV2]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.dim_ = 16;

    uint32_t vector0_ids[] = {101, 104, 109};
    float vector0_values[] = {0.1F, 0.5F, 1.0F};
    uint32_t vector1_ids[] = {101, 102, 104};
    float vector1_values[] = {1.0F, 0.25F, 0.5F};
    uint32_t vector2_ids[] = {105, 109};
    float vector2_values[] = {0.25F, 1.0F};
    SparseVector vectors[] = {{3, vector0_ids, vector0_values},
                              {3, vector1_ids, vector1_values},
                              {2, vector2_ids, vector2_values}};
    int64_t labels[] = {10, 20, 30};
    auto base = Dataset::Make();
    base->NumElements(3)->SparseVectors(vectors)->Ids(labels)->Owner(false);
    auto single_query = Dataset::Make();
    single_query->NumElements(1)->SparseVectors(vectors)->Owner(false);
    auto batch_query = Dataset::Make();
    batch_query->NumElements(2)->SparseVectors(vectors)->Owner(false);

    for (const bool immutable : {false, true}) {
        DYNAMIC_SECTION("immutable=" << immutable) {
            auto parameter_json = JsonType::Parse(fmt::format(R"({{
                "term_id_limit": 16,
                "window_size": 10000,
                "doc_prune_ratio": 0.0,
                "use_quantization": false,
                "use_reorder": true,
                "rerank_type": "dmq8",
                "dmq_shared_codebook_threshold": 2,
                "remap_term_ids": true,
                "immutable": {},
                "term_io": {{"type": "memory_io"}},
                "rerank_io": {{"type": "block_memory_io"}}
            }})",
                                                              immutable));
            auto parameter = std::make_shared<SINDIV2Parameter>();
            parameter->FromJson(parameter_json);
            SINDIV2 built(parameter, common_param);
            REQUIRE(built.Build(base).empty());

            const auto memory_detail = built.GetMemoryUsageDetail();
            REQUIRE(memory_detail.count("rerank_backend") == 1);
            REQUIRE(memory_detail.at("rerank_backend") > 0);

            const std::string search_parameters = R"({
                "sindi_v2": {
                    "query_prune_ratio": 0.0,
                    "term_prune_ratio": 0.0,
                    "n_candidate": 3
                }
            })";
            auto search_result = built.KnnSearch(single_query, 2, search_parameters, nullptr);
            REQUIRE(search_result->GetDim() == 2);
            REQUIRE(search_result->GetIds()[0] == 10);

            int64_t distance_ids[] = {30, 999, 10, 10, 999, 20};
            auto all_distances = built.CalcDistancesById(batch_query, distance_ids, 3, true, -1);
            REQUIRE(all_distances->GetNumElements() == 2);
            REQUIRE(all_distances->GetDim() == 3);
            REQUIRE(std::isnan(all_distances->GetDistances()[1]));
            REQUIRE(std::isnan(all_distances->GetDistances()[4]));
            REQUIRE(all_distances->GetValids() != nullptr);
            REQUIRE_FALSE(all_distances->GetValids()[1]);
            REQUIRE_FALSE(all_distances->GetValids()[4]);
            REQUIRE(all_distances->GetValids()[0]);

            auto precise_topk = built.CalcDistancesById(batch_query, distance_ids, 3, true, 2);
            REQUIRE(precise_topk->GetNumElements() == 2);
            REQUIRE(precise_topk->GetDim() == 2);
            REQUIRE(precise_topk->GetIds()[0] == 10);
            REQUIRE(precise_topk->GetIds()[1] == 30);
            REQUIRE(precise_topk->GetIds()[2] == 20);
            REQUIRE(precise_topk->GetIds()[3] == 10);

            auto approximate_topk = built.CalcDistancesById(batch_query, distance_ids, 3, false, 2);
            REQUIRE(approximate_topk->GetNumElements() == 2);
            REQUIRE(approximate_topk->GetDim() == 2);
            REQUIRE(approximate_topk->GetIds()[0] == 10);
            REQUIRE(approximate_topk->GetIds()[1] == 30);
            REQUIRE(approximate_topk->GetIds()[2] == 20);
            REQUIRE(approximate_topk->GetIds()[3] == 10);

            std::stringstream stream;
            IOStreamWriter writer(stream);
            built.Serialize(writer);
            SINDIV2 loaded(parameter, common_param);
            stream.seekg(0, std::ios::beg);
            loaded.Deserialize(stream);
            auto loaded_result = loaded.KnnSearch(single_query, 2, search_parameters, nullptr);
            REQUIRE(loaded_result->GetDim() == search_result->GetDim());
            for (int64_t index = 0; index < search_result->GetDim(); ++index) {
                REQUIRE(loaded_result->GetIds()[index] == search_result->GetIds()[index]);
                REQUIRE(std::abs(loaded_result->GetDistances()[index] -
                                 search_result->GetDistances()[index]) < 1e-6F);
            }

            REQUIRE_THROWS(built.Add(base));
        }
    }
}

TEST_CASE("SINDI V2 timeout triggers is_timeout", "[ut][SINDIV2][timeout]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    uint32_t term = 1;
    std::array<float, 4> values{4.0F, 0.0F, 2.0F, 3.0F};
    std::array<int64_t, 4> labels{10, 40, 20, 30};
    std::array<SparseVector, 4> vectors{};
    vectors[0] = SparseVector{1, &term, &values[0]};
    vectors[2] = SparseVector{1, &term, &values[2]};
    vectors[3] = SparseVector{1, &term, &values[3]};
    auto base = Dataset::Make()
                    ->NumElements(4)
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->Owner(false);

    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 10000;
    parameter->use_reorder = false;
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    SINDIV2 index(parameter, common_param);
    REQUIRE(index.Build(base) == std::vector<int64_t>{40});

    auto query = Dataset::Make();
    query->NumElements(1)->SparseVectors(&vectors[0])->Owner(false);

    // With timeout_ms=0, search should hit timeout
    const std::string timeout_param = R"(
        {
            "sindi_v2":
            {
                "n_candidate": 20,
                "query_prune_ratio": 0.0,
                "term_prune_ratio": 0.0,
                "timeout_ms": 0
            }
        })";
    auto result = index.KnnSearch(query, 2, timeout_param, nullptr);
    auto stats_json = JsonType::Parse(result->GetStatistics());
    REQUIRE(stats_json.Contains("is_timeout"));
    REQUIRE(stats_json["is_timeout"].GetBool() == true);

    // Without timeout, search completes normally
    const std::string normal_param = R"(
        {
            "sindi_v2":
            {
                "n_candidate": 20,
                "query_prune_ratio": 0.0,
                "term_prune_ratio": 0.0
            }
        })";
    result = index.KnnSearch(query, 2, normal_param, nullptr);
    stats_json = JsonType::Parse(result->GetStatistics());
    REQUIRE(stats_json.Contains("is_timeout"));
    REQUIRE(stats_json["is_timeout"].GetBool() == false);

    auto range = index.RangeSearch(query, 100.0F, timeout_param, nullptr, 2);
    stats_json = JsonType::Parse(range->GetStatistics());
    REQUIRE(stats_json.Contains("is_timeout"));
    REQUIRE(stats_json["is_timeout"].GetBool());
    REQUIRE(range->GetDim() <= 2);

    auto normal_range = index.RangeSearch(query, 100.0F, normal_param, nullptr, 2);
    stats_json = JsonType::Parse(normal_range->GetStatistics());
    REQUIRE(stats_json.Contains("is_timeout"));
    REQUIRE_FALSE(stats_json["is_timeout"].GetBool());
    REQUIRE(normal_range->GetDim() == 2);

    const std::string generous_param = R"({"sindi_v2":{"n_candidate":20,
        "query_prune_ratio":0.0,"term_prune_ratio":0.0,"timeout_ms":60000}})";
    range = index.RangeSearch(query, 100.0F, generous_param, nullptr, 2);
    stats_json = JsonType::Parse(range->GetStatistics());
    REQUIRE_FALSE(stats_json["is_timeout"].GetBool());
    REQUIRE(range->GetDim() == normal_range->GetDim());
    for (int64_t i = 0; i < normal_range->GetDim(); ++i) {
        REQUIRE(range->GetIds()[i] == normal_range->GetIds()[i]);
        REQUIRE(range->GetDistances()[i] == normal_range->GetDistances()[i]);
    }
}

TEST_CASE("SINDIV2 FP16 and BF16 build, rerank layout, and search", "[ut][SINDIV2][half]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    for (const auto dtype : {DataTypes::DATA_TYPE_FP16, DataTypes::DATA_TYPE_BF16}) {
        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.metric_ = MetricType::METRIC_TYPE_IP;
        common_param.data_type_ = dtype;

        auto parameter = std::make_shared<SINDIV2Parameter>();
        parameter->term_id_limit = 16;
        parameter->window_size = 8;
        parameter->use_reorder = true;
        parameter->remap_term_ids = true;
        parameter->rerank_layout = 2;
        parameter->doc_prune_ratio = 0.0F;
        parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
        parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();

        const auto encode = [&](float v) -> uint16_t {
            return dtype == DataTypes::DATA_TYPE_FP16 ? generic::FloatToFP16(v)
                                                      : generic::FloatToBF16(v);
        };

        std::vector<std::vector<uint32_t>> doc_terms = {
            {100, 200, 300}, {100, 400}, {200, 300, 400}, {300}};
        std::vector<std::vector<uint16_t>> doc_vals(doc_terms.size());
        std::vector<int64_t> labels = {10, 20, 30, 40};
        std::vector<SparseVector> docs(doc_terms.size());
        for (uint64_t i = 0; i < doc_terms.size(); ++i) {
            for (uint64_t j = 0; j < doc_terms[i].size(); ++j) {
                doc_vals[i].push_back(
                    encode(static_cast<float>(i + 1) + 0.5F * static_cast<float>(j)));
            }
            docs[i].len_ = static_cast<uint32_t>(doc_terms[i].size());
            docs[i].ids_ = doc_terms[i].data();
            docs[i].vals_ = reinterpret_cast<float*>(doc_vals[i].data());
        }
        auto base = Dataset::Make()
                        ->NumElements(static_cast<int64_t>(docs.size()))
                        ->SparseVectors(docs.data())
                        ->Ids(labels.data())
                        ->Owner(false);

        SINDIV2 index(parameter, common_param);
        REQUIRE(index.Build(base).empty());
        REQUIRE(index.GetNumElements() == 4);

        auto query = Dataset::Make()->NumElements(1)->SparseVectors(&docs[0])->Owner(false);
        const std::string search_params = R"({"sindi_v2": {"n_candidate": 4}})";
        auto res = index.KnnSearch(query, 2, search_params, nullptr);
        REQUIRE(res->GetDim() == 2);
        REQUIRE(res->GetIds()[0] == 30);
    }
}

TEST_CASE("SINDIV2 DMQ8 rerank, memory estimation, stats, and utility APIs",
          "[ut][SINDIV2][coverage]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    SECTION("DMQ8 build, memory detail, estimate, search, and incremental Add rejection") {
        for (const bool immutable : {false, true}) {
            auto param = std::make_shared<SINDIV2Parameter>();
            param->term_id_limit = 16;
            param->window_size = 8;
            param->use_reorder = true;
            param->rerank_type = SPARSE_RERANK_TYPE_DMQ8;
            param->dmq_shared_codebook_threshold = immutable ? 0U : 2U;
            param->immutable = immutable;
            param->term_io_parameter = std::make_shared<MemoryIOParameter>();
            param->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();

            SINDIV2 index(param, common_param);
            index.InitFeatures();
            REQUIRE(index.EstimateMemory(100) > 0);
            REQUIRE(index.GetMemoryUsageDetail().count("rerank_backend") == 1);

            std::vector<uint32_t> t0 = {1, 2};
            std::vector<float> v0 = {3.0F, 1.0F};
            std::vector<uint32_t> t1 = {2, 3};
            std::vector<float> v1 = {2.0F, 4.0F};
            std::vector<uint32_t> t2 = {1, 3};
            std::vector<float> v2 = {1.5F, 2.5F};
            std::vector<uint32_t> t3 = {4};
            std::vector<float> v3 = {5.0F};
            std::vector<SparseVector> docs = {
                {2, t0.data(), v0.data()},
                {2, t1.data(), v1.data()},
                {2, t2.data(), v2.data()},
                {1, t3.data(), v3.data()},
            };
            std::vector<int64_t> ids = {11, 22, 33, 44};
            auto base = Dataset::Make()
                            ->NumElements(4)
                            ->SparseVectors(docs.data())
                            ->Ids(ids.data())
                            ->Owner(false);
            REQUIRE(index.Build(base).empty());
            REQUIRE(index.GetMemoryUsageDetail().at("rerank_backend") > 0);

            auto q = Dataset::Make()->NumElements(1)->SparseVectors(&docs[0])->Owner(false);
            auto res = index.KnnSearch(q, 2, R"({"sindi_v2":{"n_candidate":4}})", nullptr);
            REQUIRE(res->GetDim() == 2);

            if (!immutable) {
                int64_t extra_id = 55;
                auto extra =
                    Dataset::Make()->NumElements(1)->SparseVectors(&docs[0])->Ids(&extra_id)->Owner(
                        false);
                REQUIRE_THROWS_AS(index.Add(extra), VsagException);
            }
        }
    }

    SECTION(
        "GetStats, UpdateVector, SetImmutable, GetMinAndMaxId, GetSparseVectorByInnerId, "
        "CalcDistance") {
        // Invalid external param key throws
        REQUIRE_THROWS_AS(SINDIV2::CheckAndMappingExternalParam(
                              JsonType::Parse(R"({"invalid_key_xyz": 1})"), common_param),
                          VsagException);

        // Non-reorder with remap_term_ids=true
        auto param_no_reorder = std::make_shared<SINDIV2Parameter>();
        param_no_reorder->term_id_limit = 16;
        param_no_reorder->window_size = 4;
        param_no_reorder->use_reorder = false;
        param_no_reorder->remap_term_ids = true;
        param_no_reorder->term_io_parameter = std::make_shared<MemoryIOParameter>();
        param_no_reorder->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();

        SINDIV2 index_nr(param_no_reorder, common_param);
        REQUIRE(index_nr.GetMemoryUsageDetail().empty());
        REQUIRE_THROWS_AS(index_nr.GetMinAndMaxId(), VsagException);
        REQUIRE_THROWS_AS(index_nr.UpdateVector(1, nullptr, false), VsagException);
        auto empty_stats = JsonType::Parse(index_nr.GetStats());
        REQUIRE(empty_stats["total_count"].GetInt() == 0);

        // Empty index search returns 0 results
        uint32_t qterm = 100;
        float qval = 1.0F;
        SparseVector qsv{1, &qterm, &qval};
        auto qds = Dataset::Make()->NumElements(1)->SparseVectors(&qsv)->Owner(false);
        REQUIRE(
            index_nr.KnnSearch(qds, 2, R"({"sindi_v2":{"n_candidate":4}})", nullptr)->GetDim() ==
            0);
        REQUIRE(index_nr.RangeSearch(qds, 1.0F, R"({"sindi_v2":{"n_candidate":4}})", nullptr, 2)
                    ->GetDim() == 0);
        {
            SearchRequest empty_req;
            empty_req.query_ = qds;
            empty_req.topk_ = 2;
            empty_req.params_str_ = R"({"sindi_v2":{"n_candidate":4}})";
            empty_req.expected_labels_.assign(1, 10);
            auto empty_res = index_nr.SearchWithRequest(empty_req);
            REQUIRE(empty_res->GetDim() == 0);
            REQUIRE_FALSE(empty_res->GetReasoning().empty());
        }

        std::vector<uint32_t> t0 = {100, 200};
        std::vector<float> v0 = {2.0F, 1.0F};
        std::vector<uint32_t> t1 = {200, 300};
        std::vector<float> v1 = {3.0F, 0.5F};
        std::vector<uint32_t> t2 = {100, 300};
        std::vector<float> v2 = {1.0F, 4.0F};
        std::vector<SparseVector> docs = {
            {2, t0.data(), v0.data()},
            {2, t1.data(), v1.data()},
            {2, t2.data(), v2.data()},
        };
        std::vector<int64_t> ids = {30, 10, 20};
        auto base = Dataset::Make()
                        ->NumElements(3)
                        ->SparseVectors(docs.data())
                        ->Ids(ids.data())
                        ->Owner(false);
        REQUIRE(index_nr.Build(base).empty());

        auto full_stats = JsonType::Parse(index_nr.GetStats());
        REQUIRE(full_stats["total_count"].GetInt() == 3);
        REQUIRE(index_nr.GetMinAndMaxId() == std::pair<int64_t, int64_t>{10, 30});

        // GetSparseVectorByInnerId without reorder exercises ReverseMap
        SparseVector fetched{};
        index_nr.GetSparseVectorByInnerId(0, &fetched, allocator.get());
        REQUIRE(fetched.len_ == 2);
        allocator->Deallocate(fetched.ids_);
        allocator->Deallocate(fetched.vals_);

        // CalcDistanceById & CalcDistancesById on non-reorder remapped index
        REQUIRE(std::isfinite(index_nr.CalcDistanceById(qds, 30, false)));
        REQUIRE_THROWS_AS(index_nr.CalcDistanceById(qds, 999, false), VsagException);
        REQUIRE_THROWS_AS(index_nr.CalcDistanceById(nullptr, 30, false), VsagException);

        std::vector<int64_t> probe_ids = {30, 999, 10};
        auto dists_all = index_nr.CalcDistancesById(qds, probe_ids.data(), 3, false, -1);
        REQUIRE(dists_all->GetDim() == 3);
        REQUIRE(std::isfinite(dists_all->GetDistances()[0]));
        REQUIRE(std::isnan(dists_all->GetDistances()[1]));
        REQUIRE(std::isfinite(dists_all->GetDistances()[2]));

        auto dists_topk = index_nr.CalcDistancesById(qds, probe_ids.data(), 3, false, 1);
        REQUIRE(dists_topk->GetDim() == 1);

        auto dists_zero = index_nr.CalcDistancesById(qds, nullptr, 0, false, -1);
        REQUIRE(dists_zero->GetDim() == 0);

        REQUIRE_THROWS_AS(index_nr.CalcDistancesById(qds, probe_ids.data(), 3, false, 0),
                          VsagException);
        REQUIRE_THROWS_AS(index_nr.CalcDistancesById(qds, nullptr, 2, false, -1), VsagException);

        index_nr.SetImmutable();

        // Reorder with FP16 rerank: EstimateMemory, GetSparseVectorByInnerId, CalcDistancesById
        auto param_reorder = std::make_shared<SINDIV2Parameter>();
        param_reorder->term_id_limit = 16;
        param_reorder->window_size = 4;
        param_reorder->use_reorder = true;
        param_reorder->rerank_type = SPARSE_RERANK_TYPE_FP16;
        param_reorder->remap_term_ids = true;
        param_reorder->term_io_parameter = std::make_shared<MemoryIOParameter>();
        param_reorder->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
        SINDIV2 index_rr(param_reorder, common_param);
        REQUIRE(index_rr.EstimateMemory(100) > 0);
        REQUIRE(index_rr.Build(base).empty());

        SparseVector fetched_rr{};
        index_rr.GetSparseVectorByInnerId(0, &fetched_rr, allocator.get());
        REQUIRE(fetched_rr.len_ == 2);
        allocator->Deallocate(fetched_rr.ids_);
        allocator->Deallocate(fetched_rr.vals_);

        REQUIRE(std::isfinite(index_rr.CalcDistanceById(qds, 30, true)));
        auto rr_dists = index_rr.CalcDistancesById(qds, probe_ids.data(), 3, true, -1);
        REQUIRE(std::isfinite(rr_dists->GetDistances()[0]));
        REQUIRE(std::isnan(rr_dists->GetDistances()[1]));
    }
}

TEST_CASE("SINDIV2 SearchWithRequest covers unmapped terms, reasoning, threshold, and range",
          "[ut][SINDIV2][reasoning]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;

    auto param = std::make_shared<SINDIV2Parameter>();
    param->term_id_limit = 16;
    param->window_size = 10000;
    param->use_reorder = true;
    param->remap_term_ids = true;
    param->term_io_parameter = std::make_shared<MemoryIOParameter>();
    param->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    param->extra_info_param = std::make_shared<ExtraInfoDataCellParameter>();
    param->extra_info_param->io_parameter = std::make_shared<MemoryBlockIOParameter>();

    std::vector<uint32_t> t0 = {10, 20};
    std::vector<float> v0 = {4.0F, 1.0F};
    std::vector<uint32_t> t1 = {10, 30};
    std::vector<float> v1 = {2.0F, 2.0F};
    std::vector<uint32_t> t2 = {20, 30};
    std::vector<float> v2 = {1.0F, 3.0F};
    std::vector<uint32_t> t3 = {10};
    std::vector<float> v3 = {0.5F};
    std::vector<SparseVector> docs = {
        {2, t0.data(), v0.data()},
        {2, t1.data(), v1.data()},
        {2, t2.data(), v2.data()},
        {1, t3.data(), v3.data()},
    };
    std::vector<int64_t> ids = {1, 2, 3, 4};
    auto base =
        Dataset::Make()->NumElements(4)->SparseVectors(docs.data())->Ids(ids.data())->Owner(false);
    SINDIV2 index(param, common_param);
    REQUIRE(index.Build(base).empty());

    // Normal KNN SearchWithRequest with reasoning, reorder eviction, and distance threshold
    {
        auto q = Dataset::Make()->NumElements(1)->SparseVectors(&docs[0])->Owner(false);
        SearchRequest req;
        req.mode_ = SearchMode::KNN_SEARCH;
        req.query_ = q;
        req.topk_ = 1;
        req.threshold_ = 0.0F;
        req.params_str_ = R"({"sindi_v2":{"n_candidate":4}})";
        req.expected_labels_ = {1, 2, 3, 4};
        auto res = index.SearchWithRequest(req);
        REQUIRE(res->GetDim() == 1);
        REQUIRE_FALSE(res->GetReasoning().empty());
    }

    // Range SearchWithRequest with reasoning, radius rejection, and range_search_limit_size eviction
    {
        auto q = Dataset::Make()->NumElements(1)->SparseVectors(&docs[0])->Owner(false);
        SearchRequest req;
        req.mode_ = SearchMode::RANGE_SEARCH;
        req.query_ = q;
        req.radius_ = 0.0F;
        req.limited_size_ = 1;
        req.params_str_ = R"({"sindi_v2":{"n_candidate":4}})";
        req.expected_labels_ = {1, 2, 3, 4};
        auto res = index.SearchWithRequest(req);
        REQUIRE(res->GetDim() == 1);
        REQUIRE_FALSE(res->GetReasoning().empty());
    }

    // All query terms unmapped (!has_effective_query_terms) for both KNN and Range + reasoning
    {
        uint32_t unknown_term = 999;
        float qval = 1.0F;
        SparseVector qsv{1, &unknown_term, &qval};
        auto q = Dataset::Make()->NumElements(1)->SparseVectors(&qsv)->Owner(false);

        SearchRequest knn_req;
        knn_req.mode_ = SearchMode::KNN_SEARCH;
        knn_req.query_ = q;
        knn_req.topk_ = 1;
        knn_req.enable_filter_ = true;
        knn_req.filter_ = std::make_shared<AllowLabelFilter>(2);
        knn_req.params_str_ = R"({"sindi_v2":{"n_candidate":2}})";
        knn_req.expected_labels_ = {1, 2, 3};
        auto knn_res = index.SearchWithRequest(knn_req);
        REQUIRE(knn_res->GetDim() == 1);
        REQUIRE(knn_res->GetIds()[0] == 2);
        REQUIRE_FALSE(knn_res->GetReasoning().empty());

        SearchRequest range_req;
        range_req.mode_ = SearchMode::RANGE_SEARCH;
        range_req.query_ = q;
        range_req.radius_ = 2.0F;
        range_req.limited_size_ = 1;
        range_req.params_str_ = R"({"sindi_v2":{"n_candidate":2}})";
        range_req.expected_labels_ = {1, 2, 3};
        auto range_res = index.SearchWithRequest(range_req);
        REQUIRE(range_res->GetDim() == 1);
        REQUIRE_FALSE(range_res->GetReasoning().empty());
    }

    // ValidateSearchRequest error paths
    {
        SearchRequest bad_req;
        bad_req.query_ = nullptr;
        REQUIRE_THROWS_AS(index.SearchWithRequest(bad_req), VsagException);

        auto q = Dataset::Make()->NumElements(1)->SparseVectors(&docs[0])->Owner(false);
        bad_req.query_ = q;
        bad_req.topk_ = 0;
        REQUIRE_THROWS_AS(index.SearchWithRequest(bad_req), VsagException);

        bad_req.mode_ = SearchMode::RANGE_SEARCH;
        bad_req.radius_ = -1.0F;
        REQUIRE_THROWS_AS(index.SearchWithRequest(bad_req), VsagException);
    }
}

TEST_CASE("SINDIV2 streaming and non-streaming deserialize error checks and SetIO",
          "[ut][SINDIV2][serialization][coverage]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common_param;
    common_param.allocator_ = allocator;
    common_param.metric_ = MetricType::METRIC_TYPE_IP;
    common_param.extra_info_size_ = 4;

    auto param = std::make_shared<SINDIV2Parameter>();
    param->term_id_limit = 16;
    param->window_size = 10000;
    param->use_reorder = true;
    param->remap_term_ids = true;
    param->sparse_value_quant_type = SparseValueQuantizationType::SQ8;
    param->term_io_parameter = std::make_shared<MemoryIOParameter>();
    param->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    param->extra_info_param = std::make_shared<ExtraInfoDataCellParameter>();
    param->extra_info_param->io_parameter = std::make_shared<MemoryBlockIOParameter>();

    std::vector<uint32_t> t0 = {1, 2};
    std::vector<float> v0 = {1.0F, 2.0F};
    std::vector<uint32_t> t1 = {2, 3};
    std::vector<float> v1 = {3.0F, 4.0F};
    std::vector<SparseVector> docs = {{2, t0.data(), v0.data()}, {2, t1.data(), v1.data()}};
    std::vector<int64_t> ids = {10, 20};
    std::vector<char> extras(8, 'x');
    auto base = Dataset::Make()
                    ->NumElements(2)
                    ->SparseVectors(docs.data())
                    ->Ids(ids.data())
                    ->ExtraInfoSize(4)
                    ->ExtraInfos(extras.data())
                    ->Owner(false);

    SINDIV2 source(param, common_param);
    REQUIRE(source.Build(base).empty());

    SECTION("BinarySet EmptyIndex / BLANK_INDEX and non-streaming Deserialize errors") {
        SINDIV2 empty_target(param, common_param);
        BinarySet bs_blank;
        Binary empty_bin{};
        bs_blank.Set(BLANK_INDEX, empty_bin);
        REQUIRE_NOTHROW(empty_target.Deserialize(bs_blank));

        auto empty_bs = EmptyIndexBinarySet::Make("EMPTY_SINDI_V2");
        REQUIRE_NOTHROW(empty_target.Deserialize(empty_bs));

        // EmptyIndex footer in StreamReader
        {
            std::stringstream ss;
            IOStreamWriter w(ss);
            auto meta = std::make_shared<Metadata>();
            meta->SetEmptyIndex(true);
            Footer footer(meta);
            footer.Write(w);
            ss.seekg(0, std::ios::beg);
            IOStreamReader r(ss);
            REQUIRE_NOTHROW(empty_target.Deserialize(r));
        }

        // Missing footer throws
        {
            std::stringstream ss("not_a_valid_footer");
            IOStreamReader r(ss);
            REQUIRE_THROWS_AS(empty_target.Deserialize(r), VsagException);
        }

        // Incompatible INDEX_PARAM in non-streaming Deserialize
        std::stringstream legacy_ss;
        IOStreamWriter legacy_w(legacy_ss);
        source.Serialize(legacy_w);
        const std::string legacy_bytes = legacy_ss.str();

        auto incompat_param = std::make_shared<SINDIV2Parameter>(*param);
        incompat_param->use_reorder = false;
        SINDIV2 incompat_target(incompat_param, common_param);
        std::istringstream incompat_iss(legacy_bytes, std::ios::binary);
        IOStreamReader incompat_r(incompat_iss);
        REQUIRE_THROWS_AS(incompat_target.Deserialize(incompat_r), VsagException);

        // Corrupt SQ8 diff <= 0 in non-streaming Deserialize (right after cur_element_count_ + min + max)
        {
            std::string bad_sq8 = legacy_bytes;
            float bad_diff = -1.0F;
            std::memcpy(
                bad_sq8.data() + sizeof(int64_t) + 2 * sizeof(float), &bad_diff, sizeof(float));
            SINDIV2 target(param, common_param);
            std::istringstream iss(bad_sq8, std::ios::binary);
            IOStreamReader r(iss);
            REQUIRE_THROWS_AS(target.Deserialize(r), VsagException);
        }
    }

    SECTION("Streaming deserialize SQ8 calibration, duplicate, unexpected, and missing blocks") {
        std::ostringstream oss(std::ios::binary);
        REQUIRE_NOTHROW(source.SerializeStreaming(oss));
        const std::string bytes = oss.str();

        // Valid SQ8 streaming roundtrip
        {
            SINDIV2 ok(param, common_param);
            std::istringstream iss(bytes, std::ios::binary);
            REQUIRE_NOTHROW(ok.DeserializeStreaming(iss));
            REQUIRE(ok.GetNumElements() == 2);
        }

        // Incompatible INDEX_PARAM in streaming deserialize
        {
            auto incompat_param = std::make_shared<SINDIV2Parameter>(*param);
            incompat_param->term_id_limit = 32;
            SINDIV2 incompat(incompat_param, common_param);
            std::istringstream iss(bytes, std::ios::binary);
            REQUIRE_THROWS_AS(incompat.DeserializeStreaming(iss), VsagException);
        }

        // Missing required/optional configured blocks
        for (const auto tag : {StreamSerializationTag::LABEL_TABLE,
                               StreamSerializationTag::SINDI_RERANK_INDEX,
                               StreamSerializationTag::EXTRA_INFO,
                               StreamSerializationTag::SINDI_TERM_ID_MAPPER}) {
            auto erased = EraseStreamingBlock(bytes, tag);
            SINDIV2 target(param, common_param);
            std::istringstream iss(erased, std::ios::binary);
            REQUIRE_THROWS_AS(target.DeserializeStreaming(iss), VsagException);
        }

        // Duplicate block (duplicate LABEL_TABLE right before SECTION_END)
        {
            const auto lbl =
                vsag::test::FindStreamingBlock(bytes, StreamSerializationTag::LABEL_TABLE);
            const auto end_blk =
                vsag::test::FindStreamingBlock(bytes, StreamSerializationTag::SECTION_END);
            std::string dup =
                bytes.substr(0, end_blk.header_offset) +
                bytes.substr(lbl.header_offset, lbl.end_offset() - lbl.header_offset) +
                bytes.substr(end_blk.header_offset);
            SINDIV2 target(param, common_param);
            std::istringstream iss(dup, std::ios::binary);
            REQUIRE_THROWS_AS(target.DeserializeStreaming(iss), VsagException);
        }

        // Unknown critical block rejected; unknown non-critical block skipped
        {
            const auto end_blk =
                vsag::test::FindStreamingBlock(bytes, StreamSerializationTag::SECTION_END);
            std::ostringstream blk_oss(std::ios::binary);
            IOStreamWriter bw(blk_oss);
            WriteStreamingBlock(bw, 9999U, true, [](StreamWriter& w) { w.Write("1234", 4); });
            std::string with_crit = bytes.substr(0, end_blk.header_offset) + blk_oss.str() +
                                    bytes.substr(end_blk.header_offset);
            SINDIV2 target(param, common_param);
            std::istringstream iss(with_crit, std::ios::binary);
            REQUIRE_THROWS_AS(target.DeserializeStreaming(iss), VsagException);

            std::ostringstream nc_oss(std::ios::binary);
            IOStreamWriter ncw(nc_oss);
            WriteStreamingBlock(ncw, 9998U, false, [](StreamWriter& w) { w.Write("1234", 4); });
            std::string with_nc = bytes.substr(0, end_blk.header_offset) + nc_oss.str() +
                                  bytes.substr(end_blk.header_offset);
            SINDIV2 target_ok(param, common_param);
            std::istringstream iss_ok(with_nc, std::ios::binary);
            REQUIRE_NOTHROW(target_ok.DeserializeStreaming(iss_ok));
        }

        // Unexpected EXTRA_INFO block when extra_info_size == 0
        {
            IndexCommonParam no_extra_common = common_param;
            no_extra_common.extra_info_size_ = 0;
            SINDIV2 target(param, no_extra_common);
            std::istringstream iss(bytes, std::ios::binary);
            REQUIRE_THROWS_AS(target.DeserializeStreaming(iss), VsagException);
        }

        // SetIO with reader_io rerank
        {
            auto reader_param = std::make_shared<SINDIV2Parameter>(*param);
            reader_param->rerank_io_parameter = std::make_shared<ReaderIOParameter>();
            SINDIV2 reader_idx(reader_param, common_param);
            auto dummy_reader = Factory::CreateReadFuncReader([](uint64_t, uint64_t, void*) {}, 64);
            REQUIRE_NOTHROW(reader_idx.SetIO(dummy_reader));
        }
    }
}

TEST_CASE("SINDIV2 multi host queries", "[ut][SINDIV2][multi_host]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    common.metric_ = MetricType::METRIC_TYPE_IP;
    const bool timed = GENERATE(false, true);
    auto parameter = std::make_shared<SINDIV2Parameter>();
    parameter->term_id_limit = 8;
    parameter->window_size = 10000;
    parameter->immutable = GENERATE(false, true);
    parameter->use_reorder = GENERATE(false, true);
    parameter->term_io_parameter = std::make_shared<MemoryIOParameter>();
    parameter->rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    uint32_t term = 1;
    std::array<float, 4> values{4.0F, 3.0F, 2.0F, 1.0F};
    std::array<int64_t, 4> labels{10, 20, 30, 40};
    std::array<std::string, 4> hosts{"a", "b", "c", "a"};
    constexpr int64_t day = SINDI_SECONDS_PER_DAY;
    std::array<int64_t, 4> times{day, 2 * day, 2 * day, 0};
    std::array<SparseVector, 4> vectors{};
    for (uint64_t i = 0; i < vectors.size(); ++i) {
        vectors[i] = SparseVector{1, &term, &values[i]};
    }
    auto base = Dataset::Make()
                    ->NumElements(4)
                    ->SparseVectors(vectors.data())
                    ->Ids(labels.data())
                    ->StringMetadata("host", hosts.data())
                    ->Owner(false);
    if (timed) {
        base->Int64Metadata("publish_time_stamp", times.data());
    }
    SINDIV2 index(parameter, common);

    REQUIRE(index.Build(base).empty());
    float weight = 1.0F;
    SparseVector vector{1, &term, &weight};
    std::string selection = "a|c|a|unknown";
    auto query = Dataset::Make()
                     ->NumElements(1)
                     ->SparseVectors(&vector)
                     ->StringMetadata("host", &selection)
                     ->Owner(false);
    const auto check = [&](SINDIV2& target, const std::set<int64_t>& expected) {
        auto result = target.KnnSearch(query, 4, R"({"sindi_v2":{}})", nullptr);
        std::set<int64_t> actual;
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            actual.insert(result->GetIds()[i]);
        }
        REQUIRE(actual == expected);
        REQUIRE(result->GetDim() == static_cast<int64_t>(expected.size()));
    };
    check(index, {10, 30, 40});
    auto filtered =
        index.KnnSearch(query, 4, R"({"sindi_v2":{}})", std::make_shared<AllowLabelFilter>(30));
    REQUIRE(filtered->GetDim() == 1);
    REQUIRE(filtered->GetIds()[0] == 30);
    int64_t begin = 2 * day;
    int64_t end = 3 * day;
    if (timed) {
        query->Int64Metadata("publish_time_stamp_begin", &begin)
            ->Int64Metadata("publish_time_stamp_end", &end);
        check(index, {30});
    }
    std::stringstream stream;
    IOStreamWriter writer(stream);
    index.Serialize(writer);
    stream.seekg(0);
    SINDIV2 restored(parameter, common);
    restored.Deserialize(stream);
    check(restored, timed ? std::set<int64_t>{30} : std::set<int64_t>{10, 30, 40});
    auto disk_json = parameter->ToJson();
    disk_json["term_io"].SetJson(JsonType::Parse(R"({"type":"reader_io"})"));
    auto disk_parameter = std::make_shared<SINDIV2Parameter>();
    disk_parameter->FromJson(disk_json);
    SINDIV2 disk(disk_parameter, common);
    std::stringstream disk_stream(stream.str());
    disk.Deserialize(disk_stream);
    check(disk, timed ? std::set<int64_t>{30} : std::set<int64_t>{10, 30, 40});
    std::stringstream streaming;
    index.SerializeStreaming(streaming);
    SINDIV2 streaming_restored(parameter, common);
    streaming_restored.DeserializeStreaming(streaming);
    check(streaming_restored, timed ? std::set<int64_t>{30} : std::set<int64_t>{10, 30, 40});
    selection = "|";
    check(index, {});
    selection = "unknown|missing";
    check(index, {});
    selection = "a";
    check(index, timed ? std::set<int64_t>{} : std::set<int64_t>{10, 40});
    selection = "a|a";
    check(index, timed ? std::set<int64_t>{} : std::set<int64_t>{10, 40});
    selection = "|a||c|";
    check(index, timed ? std::set<int64_t>{30} : std::set<int64_t>{10, 30, 40});
    selection = R"(["a","c"])";
    check(index, {});  // The host selector is not a JSON parser.
    selection = "a/path";
    check(index, {});  // Slash does not enable parent-prefix matching.
    query->StringMetadata("host", nullptr);
    check(index, timed ? std::set<int64_t>{20, 30} : std::set<int64_t>{10, 20, 30, 40});
}

TEST_CASE("SINDI multi host routes merge intervals across Add batches",
          "[ut][SINDIV2][multi_host]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    SindiMetadataFilter metadata(allocator.get());
    const bool timed = GENERATE(false, true);
    std::array<std::string, 6> hosts{"a", "a", "b", "b", "c", "c"};
    std::array<int64_t, 6> times{};
    times.fill(10 * SINDI_SECONDS_PER_DAY);
    auto base = Dataset::Make()->NumElements(6)->StringMetadata("host", hosts.data())->Owner(false);
    if (timed) {
        base->Int64Metadata("publish_time_stamp", times.data());
    }
    for (uint32_t batch = 0; batch < 2; ++batch) {
        auto plan = metadata.PrepareBuild(base, batch * 6, 2);
        for (uint32_t i = 0; i < 6; ++i) {
            plan.RecordSuccess(i);
        }
        metadata.CommitBuild(std::move(plan), batch * 6, batch * 6 + 6);
    }
    std::string selection = "c|a|a";
    auto query = Dataset::Make()->NumElements(1)->StringMetadata("host", &selection)->Owner(false);
    const auto route = metadata.Classify(query, 2);
    REQUIRE(route.kind == SindiHostRouteKind::WINDOW);
    FilterPtr filter;
    metadata.ApplyFilter(route, filter);
    REQUIRE(filter != nullptr);
    REQUIRE_FALSE(filter->CheckValid(-1));
    REQUIRE_FALSE(filter->CheckValid(12));
    REQUIRE_FALSE(filter->CheckValid(std::numeric_limits<int64_t>::max()));

    for (int64_t id = 0; id < 12; ++id) {
        REQUIRE(filter->CheckValid(id) == (id % 6 < 2 or id % 6 >= 4));
    }
    REQUIRE(metadata.NextMatchingWindow(route, 2, 1, 5) == 2);
    REQUIRE(metadata.NextMatchingWindow(route, 2, 4, 5) == 5);
    REQUIRE_FALSE(metadata.RequiresFullTermScan(route, 0, 2));
    REQUIRE(metadata.RequiresFullTermScan(route, 0, 4));
    selection = "a|b|c";
    const auto all = metadata.Classify(query, 2);
    REQUIRE_FALSE(metadata.RequiresFullTermScan(all, 0, 4));
}
