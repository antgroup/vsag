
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
#include "hgraph_persistence_test_helpers.h"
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

using fixtures::hgraph_persistence::RequireHGraphSearchMatches;
using namespace fixtures::hgraph_scenario;

namespace {

using vsag::test::EraseStreamingBlock;
using vsag::test::InsertUnknownStreamingBlock;
using vsag::test::SetStreamingBlockVersion;
using vsag::test::SetStreamingMajorVersion;
using vsag::test::SetStreamingMinorVersion;

struct HGraphStreamingFixture {
    std::string param;
    fixtures::TestDatasetPtr dataset;
    fixtures::TestIndex::IndexPtr index;
    std::string bytes;
};

enum class StreamingCodes { Flat, Reordered, Deduplicated };

HGraphStreamingFixture
MakeHGraphStreamingFixture(StreamingCodes codes = StreamingCodes::Flat) {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    constexpr uint64_t base_count = 100;
    constexpr auto metric = "l2";
    const bool deduplicate_storage = codes == StreamingCodes::Deduplicated;
    const auto quantization = codes == StreamingCodes::Reordered ? "sq8,fp32" : "fp32";
    HGraphTestIndex::HGraphBuildParam build_param(metric, dim, quantization);
    build_param.support_duplicate = deduplicate_storage;
    auto param = HGraphTestIndex::GenerateHGraphBuildParametersString(build_param);
    if (deduplicate_storage) {
        auto param_json = vsag::JsonType::Parse(param);
        param_json[vsag::INDEX_PARAM]["deduplicate_storage"].SetBool(true);
        param = param_json.Dump();
    }
    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    auto dataset = HGraphTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);
    auto blocks = vsag::test::ParseStreamingBlocks(bytes);
    auto has_code_slot_map = std::any_of(blocks.begin(), blocks.end(), [](const auto& block) {
        return block.tag == static_cast<uint32_t>(vsag::StreamSerializationTag::CODE_SLOT_MAP);
    });
    REQUIRE(has_code_slot_map == deduplicate_storage);
    return HGraphStreamingFixture{param, dataset, index, bytes};
}

TEST_CASE("HGraph deduplicated storage streaming serialization",
          "[ft][serialize][hgraph][streaming][duplicate]") {
    using namespace fixtures;
    constexpr int64_t dim = 16;
    HGraphTestIndex::HGraphBuildParam build_param("l2", dim, "fp32");
    build_param.support_duplicate = true;
    build_param.thread_count = 1;
    auto param_json =
        vsag::JsonType::Parse(HGraphTestIndex::GenerateHGraphBuildParametersString(build_param));
    param_json[vsag::INDEX_PARAM]["deduplicate_storage"].SetBool(true);
    auto param = param_json.Dump();

    const std::vector<int64_t> base_ids = {10, 20, 30};
    const auto base_count = static_cast<int64_t>(base_ids.size());
    const auto borrow_rows = [dim](const float* vectors, const int64_t* ids, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids)
            ->Float32Vectors(vectors)
            ->Owner(false);
    };
    // Labels 20 and 30 share the same vector; label 10 is distinct.
    std::vector<float> base_vectors(base_count * dim, 1.0F);
    std::fill_n(base_vectors.begin(), dim, 0.0F);
    auto base = borrow_rows(base_vectors.data(), base_ids.data(), base_count);

    auto index = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->GetNumElements() == base_count);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto bytes = stream.str();
    auto code_slot_map =
        vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
    REQUIRE(code_slot_map.payload_size > 0);

    auto verify_restored_index = [&](const TestIndex::IndexPtr& restored) {
        REQUIRE(restored->GetNumElements() == base_count);
        REQUIRE(restored->CheckIdExist(20));
        REQUIRE(restored->CheckIdExist(30));

        // Add one new code, then a second label borrowing the same vector.
        std::vector<float> unique_vector(dim, 2.0F);
        const int64_t unique_id = 40;
        const int64_t duplicate_id = 50;
        auto unique = borrow_rows(unique_vector.data(), &unique_id, 1);
        REQUIRE(restored->Add(unique).has_value());
        auto duplicate = borrow_rows(unique_vector.data(), &duplicate_id, 1);
        REQUIRE(restored->Add(duplicate).has_value());
        REQUIRE(restored->GetNumElements() == base_count + 2);

        auto distance = restored->CalcDistanceById(unique_vector.data(), duplicate_id);
        REQUIRE(distance.has_value());
        REQUIRE(distance.value() == 0.0F);

        auto search_param = fmt::format(fixtures::search_param_tmp, 32, false);
        auto result = restored->KnnSearch(unique, 5, search_param);
        REQUIRE(result.has_value());
        auto* result_ids = result.value()->GetIds();
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), unique_id) !=
                result_ids + result.value()->GetDim());
        REQUIRE(std::find(result_ids, result_ids + result.value()->GetDim(), duplicate_id) !=
                result_ids + result.value()->GetDim());
    };

    auto restored = TestIndex::TestFactory(HGraphTestIndex::name, param, true);
    std::stringstream deserialize_stream(bytes);
    REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
    verify_restored_index(restored);

    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, "{}");
    REQUIRE(loaded.has_value());
    verify_restored_index(loaded.value());
}

fixtures::TestIndex::IndexPtr
DeserializeHGraphStreamingBytes(const std::string& param, const std::string& bytes) {
    auto index = fixtures::TestIndex::TestFactory(fixtures::HGraphTestIndex::name, param, true);
    std::stringstream stream(bytes);
    auto result = index->DeserializeStreaming(stream);
    REQUIRE(result.has_value());
    return index;
}

void
RequireHGraphStreamingDeserializeFails(const std::string& param, const std::string& bytes) {
    auto index = fixtures::TestIndex::TestFactory(fixtures::HGraphTestIndex::name, param, true);
    std::stringstream stream(bytes);
    REQUIRE_FALSE(index->DeserializeStreaming(stream).has_value());
}

TEST_CASE("HGraph Serialize Streaming", "[ft][serialize][hgraph][streaming][pipnn]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    CAPTURE(graph_type);
    HGraphBuildInput input{{"l2", 16, "fp32"}, 100};
    input.build.graph_type = graph_type;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    auto serialize_result = index->SerializeStreaming(stream);
    REQUIRE(serialize_result.has_value());
    auto bytes = stream.str();
    REQUIRE(bytes.substr(0, 8) == vsag::SERIAL_STREAM_MAGIC);

    auto index2 = input.Create(HGraphTestIndex::name);
    std::stringstream deserialize_stream(bytes);
    auto deserialize_result = index2->DeserializeStreaming(deserialize_stream);
    REQUIRE(deserialize_result.has_value());
    REQUIRE(index2->GetNumElements() == index->GetNumElements());

    std::stringstream load_stream(bytes);
    auto load_result = vsag::Index::Load(load_stream, "{}");
    REQUIRE(load_result.has_value());
    auto index3 = load_result.value();
    REQUIRE(index3->GetNumElements() == index->GetNumElements());

    auto query = get_one_query(dataset->query_, 0);
    auto search_param = fmt::format(fixtures::search_param_tmp, 200, false);
    constexpr int64_t topk = 10;
    auto result = index->KnnSearch(query, topk, search_param);
    auto result2 = index2->KnnSearch(query, topk, search_param);
    auto result3 = index3->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result2.has_value());
    REQUIRE(result3.has_value());
    REQUIRE(result.value()->GetDim() == result2.value()->GetDim());
    REQUIRE(result.value()->GetDim() == result3.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == result2.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result2.value()->GetDistances()[i]);
        REQUIRE(result.value()->GetIds()[i] == result3.value()->GetIds()[i]);
        REQUIRE(result.value()->GetDistances()[i] == result3.value()->GetDistances()[i]);
    }
}

TEST_CASE("HGraph streaming Load applies IO parameters",
          "[ft][serialize][hgraph][streaming][pipnn]") {
    using namespace fixtures;
    const auto graph_type = GENERATE(std::string("nsw"), std::string("pipnn"));
    HGraphBuildInput input{{"l2", 128, "rabitq,sq8,block_memory_io,32,3"}, 200};
    input.build.graph_type = graph_type;
    input.build.graph_storage = "compressed";
    input.build.thread_count = 1;
    auto index = input.Create(HGraphTestIndex::name);
    auto dataset = input.MakeDataset();
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto bytes = stream.str();

    auto precise_path = HGraphTestIndex::dir.GenerateRandomFile(false);
    auto load_param =
        fmt::format(R"({{"precise_io_type":"buffer_io","precise_file_path":"{}"}})", precise_path);
    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, load_param);
    REQUIRE(loaded.has_value());
    REQUIRE(loaded.value()->GetNumElements() == index->GetNumElements());

    std::stringstream invalid_load_stream(bytes);
    REQUIRE_FALSE(
        vsag::Index::Load(invalid_load_stream, R"({"precise_io_type":"invalid_io"})").has_value());
}

TEST_CASE("HGraph streaming serialization compatibility",
          "[ft][serialize][hgraph][streaming][compatibility]") {
    SECTION("accepts newer minor version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = SetStreamingMinorVersion(fixture.bytes, 7);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("rejects unsupported major version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = SetStreamingMajorVersion(fixture.bytes, 2);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("skips unknown non-critical block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, false);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("skips unknown non-critical block with unsupported version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, false, 99);
        auto restored = DeserializeHGraphStreamingBytes(fixture.param, bytes);
        RequireHGraphSearchMatches(fixture.index, restored, fixture.dataset);
    }

    SECTION("rejects unknown critical block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = InsertUnknownStreamingBlock(fixture.bytes, true);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects unsupported critical block version") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes =
            SetStreamingBlockVersion(fixture.bytes, vsag::StreamSerializationTag::BASE_CODES, 99);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing required block") {
        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::BOTTOM_GRAPH);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing conditional high precision block") {
        auto fixture = MakeHGraphStreamingFixture(StreamingCodes::Reordered);
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::HIGH_PRECISION_CODES);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects missing deduplicated code slot map") {
        auto fixture = MakeHGraphStreamingFixture(StreamingCodes::Deduplicated);
        auto bytes =
            EraseStreamingBlock(fixture.bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }

    SECTION("rejects a code slot map in a non-deduplicated stream") {
        auto deduplicated = MakeHGraphStreamingFixture(StreamingCodes::Deduplicated);
        const auto map_block = vsag::test::FindStreamingBlock(
            deduplicated.bytes, vsag::StreamSerializationTag::CODE_SLOT_MAP);
        const auto map_bytes = deduplicated.bytes.substr(
            static_cast<uint64_t>(map_block.header_offset),
            static_cast<uint64_t>(vsag::test::STREAM_BLOCK_HEADER_SIZE + map_block.payload_size));

        auto fixture = MakeHGraphStreamingFixture();
        auto bytes = fixture.bytes;
        const auto section_end =
            vsag::test::FindStreamingBlock(bytes, vsag::StreamSerializationTag::SECTION_END);
        bytes.insert(static_cast<uint64_t>(section_end.header_offset), map_bytes);
        RequireHGraphStreamingDeserializeFails(fixture.param, bytes);
    }
}

}  // namespace
