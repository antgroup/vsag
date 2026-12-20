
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

#include <atomic>
#include <cstring>
#include <filesystem>
#include <sstream>

#include "borrow_dense_base_rows.h"
#include "index/ivf/ivf_test_fixture.h"

namespace fixtures {

namespace {

using vsag::test::EraseStreamingBlock;
using vsag::test::FindStreamingBlock;
using vsag::test::InsertUnknownStreamingBlock;

class CountingMemoryReader : public vsag::Reader, public vsag::ReaderPrefetcher {
public:
    explicit CountingMemoryReader(std::string bytes, bool fail_reads = false)
        : bytes_(std::move(bytes)), fail_reads_(fail_reads) {
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        read_calls_.fetch_add(1, std::memory_order_relaxed);
        read_bytes_.fetch_add(len, std::memory_order_relaxed);
        this->CheckRead(offset, len);
        std::memcpy(dest, bytes_.data() + offset, len);
    }

    void
    AsyncRead(uint64_t offset, uint64_t len, void* dest, const vsag::CallBack callback) override {
        try {
            this->Read(offset, len, dest);
            callback(vsag::IOErrorCode::IO_SUCCESS, "success");
        } catch (const std::exception& error) {
            callback(vsag::IOErrorCode::IO_ERROR, error.what());
        }
    }

    bool
    MultiRead(uint8_t* dests,
              const uint64_t* lens,
              const uint64_t* offsets,
              uint64_t count) override {
        multi_read_calls_.fetch_add(1, std::memory_order_relaxed);
        auto* dest = dests;
        for (uint64_t i = 0; i < count; ++i) {
            read_bytes_.fetch_add(lens[i], std::memory_order_relaxed);
            this->CheckRead(offsets[i], lens[i]);
            std::memcpy(dest, bytes_.data() + offsets[i], lens[i]);
            dest += lens[i];
        }
        return true;
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return bytes_.size();
    }

    void
    Prefetch(uint64_t offset, uint64_t len) override {
        prefetch_calls_.fetch_add(1, std::memory_order_relaxed);
        prefetch_bytes_.fetch_add(len, std::memory_order_relaxed);
        this->CheckRead(offset, len);
    }

    void
    ResetCounters() {
        read_calls_.store(0, std::memory_order_relaxed);
        multi_read_calls_.store(0, std::memory_order_relaxed);
        read_bytes_.store(0, std::memory_order_relaxed);
        prefetch_calls_.store(0, std::memory_order_relaxed);
        prefetch_bytes_.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t
    PrefetchCalls() const {
        return prefetch_calls_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t
    ReadCalls() const {
        return read_calls_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t
    MultiReadCalls() const {
        return multi_read_calls_.load(std::memory_order_relaxed);
    }

    [[nodiscard]] uint64_t
    ReadBytes() const {
        return read_bytes_.load(std::memory_order_relaxed);
    }

private:
    void
    CheckRead(uint64_t offset, uint64_t len) const {
        if (fail_reads_) {
            throw std::runtime_error("injected remote reader failure");
        }
        if (offset > bytes_.size() || len > bytes_.size() - offset) {
            throw std::out_of_range("remote reader range is out of bounds");
        }
    }

    const std::string bytes_;
    const bool fail_reads_;
    std::atomic<uint64_t> read_calls_{0};
    std::atomic<uint64_t> multi_read_calls_{0};
    std::atomic<uint64_t> read_bytes_{0};
    std::atomic<uint64_t> prefetch_calls_{0};
    std::atomic<uint64_t> prefetch_bytes_{0};
};

std::string
ExtractPreciseCodesPayload(const std::string& bytes, const std::string& precise_codes_layout) {
    const auto tag = precise_codes_layout == "bucket"
                         ? vsag::StreamSerializationTag::IVF_PRECISE_BUCKET
                         : vsag::StreamSerializationTag::HIGH_PRECISION_CODES;
    const auto block = FindStreamingBlock(bytes, tag);
    REQUIRE(block.payload_size > 0);
    return bytes.substr(block.payload_offset, block.payload_size);
}

struct IVFPreciseInput {
    static constexpr int64_t dim = 16;
    static constexpr uint64_t base_count = 128;
    static constexpr int bucket_count = 16;
    static constexpr auto metric = "l2";
    // One 128-KiB cache page per bucket.
    static constexpr uint64_t cache_size = bucket_count * 128ULL * 1024;

    static TestDatasetPtr
    MakeDataset() {
        return IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    }

    static std::string
    SearchParameters() {
        return fmt::format(fixtures::ivf_search_param_tmp, bucket_count);
    }
};

std::string
GenerateBucketPreciseParameters(const std::string& precise_io_type = "block_memory_io",
                                const std::string& precise_file_path = "",
                                int thread_count = 1,
                                bool enable_read_cache = false) {
    auto params = nlohmann::json::parse(
        IVFTestIndex::GenerateIVFBuildParametersString(IVFPreciseInput::metric,
                                                       IVFPreciseInput::dim,
                                                       "sq8,fp32",
                                                       IVFPreciseInput::bucket_count,
                                                       "random",
                                                       false,
                                                       1,
                                                       false,
                                                       thread_count));
    params["index_param"]["precise_codes_layout"] = "bucket";
    params["index_param"]["precise_io_type"] = precise_io_type;
    params["index_param"]["precise_file_path"] = precise_file_path;
    if (enable_read_cache) {
        params["index_param"]["precise_enable_read_cache"] = true;
        // BucketDataCell divides the cache budget across the buckets. Allocate
        // one 128-KiB cache page per bucket so this case exercises the read-cache
        // path.
        params["index_param"]["precise_cache_total_size"] = IVFPreciseInput::cache_size;
    }
    return params.dump();
}

std::string
GeneratePreciseParameters(const std::string& precise_codes_layout) {
    if (precise_codes_layout == "bucket") {
        return GenerateBucketPreciseParameters();
    }
    return IVFTestIndex::GenerateIVFBuildParametersString(IVFPreciseInput::metric,
                                                          IVFPreciseInput::dim,
                                                          "sq8,fp32",
                                                          IVFPreciseInput::bucket_count,
                                                          "random",
                                                          false,
                                                          1,
                                                          false,
                                                          1);
}

void
CheckBucketPreciseIndex(const TestIndex::IndexPtr& index,
                        const TestDatasetPtr& dataset,
                        const std::string& search_param) {
    constexpr int64_t query_id = 3;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dataset->base_->GetDim())
        ->Float32Vectors(dataset->base_->GetFloat32Vectors() + query_id * dataset->base_->GetDim())
        ->Owner(false);

    auto result = index->KnnSearch(query, 1, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == dataset->base_->GetIds()[query_id]);
    REQUIRE(std::abs(result.value()->GetDistances()[0]) < 2e-6F);

    auto threshold_search_param = nlohmann::json::parse(search_param);
    threshold_search_param["threshold"] = -1.0F;
    auto threshold_result = index->KnnSearch(query, 1, threshold_search_param.dump());
    REQUIRE(threshold_result.has_value());
    REQUIRE(threshold_result.value()->GetDim() == 0);

    auto distance =
        index->CalcDistanceById(query->GetFloat32Vectors(), dataset->base_->GetIds()[query_id]);
    REQUIRE(distance.has_value());
    REQUIRE(std::abs(distance.value()) < 2e-6F);
}

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF streaming compatibility",
                             "[ft][serialize][streaming][ivf]") {
    const BlockSizeLimitGuard block_size(2ULL * 1024 * 1024);
    constexpr int64_t dim = 16;
    constexpr uint64_t base_count = 200;
    constexpr int bucket_count = 32;
    constexpr auto metric = "l2";
    constexpr float min_recall = 0.70F;
    const auto param = IVFTestIndex::GenerateIVFBuildParametersString(
        metric, dim, "sq8,fp32", bucket_count, "random");
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();
    const auto search_param = fmt::format(ivf_search_param_tmp, bucket_count);

    SECTION("skips unknown non-critical block") {
        auto mutated = InsertUnknownStreamingBlock(bytes, false);
        auto restored = TestIndex::TestFactory(IVFTestIndex::name, param, true);
        std::stringstream deserialize_stream(mutated);
        REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
        IVFTestIndex::TestGeneral(restored, dataset, search_param, min_recall);

        std::stringstream load_stream(mutated);
        auto loaded = vsag::Index::Load(load_stream, "{}");
        REQUIRE(loaded.has_value());
        IVFTestIndex::TestGeneral(loaded.value(), dataset, search_param, min_recall);
    }

    SECTION("rejects unknown critical block") {
        auto mutated = InsertUnknownStreamingBlock(bytes, true);
        auto restored = TestIndex::TestFactory(IVFTestIndex::name, param, true);
        std::stringstream deserialize_stream(mutated);
        REQUIRE_FALSE(restored->DeserializeStreaming(deserialize_stream).has_value());

        std::stringstream load_stream(mutated);
        REQUIRE_FALSE(vsag::Index::Load(load_stream, "{}").has_value());
    }

    SECTION("rejects missing required block") {
        auto mutated = EraseStreamingBlock(bytes, vsag::StreamSerializationTag::IVF_BUCKET);
        auto restored = TestIndex::TestFactory(IVFTestIndex::name, param, true);
        std::stringstream deserialize_stream(mutated);
        REQUIRE_FALSE(restored->DeserializeStreaming(deserialize_stream).has_value());

        std::stringstream load_stream(mutated);
        REQUIRE_FALSE(vsag::Index::Load(load_stream, "{}").has_value());
    }
}

TEST_CASE("IVF bucket precise rejects multiple postings per data", "[ft][ivf][reorder][pr]") {
    auto params = nlohmann::json::parse(GenerateBucketPreciseParameters());
    params["index_param"]["buckets_per_data"] = 2;

    auto result = vsag::Factory::CreateIndex(IVFTestIndex::name, params.dump());

    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(result.error().message.find(
                "precise_codes_layout=bucket requires buckets_per_data=1") != std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF bucket precise mirrors basic postings",
                             "[ft][ivf][reorder][serialize][pr]") {
    BlockSizeLimitGuard block_size_limit_guard(2ULL * 1024 * 1024);
    const auto precise_io_type = GENERATE("block_memory_io", "buffer_io");
    const bool enable_read_cache = precise_io_type == std::string("buffer_io");
    INFO(fmt::format("precise_io_type: {}", precise_io_type));
    INFO(fmt::format("enable_read_cache: {}", enable_read_cache));

    const auto precise_file_path =
        precise_io_type == std::string("buffer_io") ? dir.GenerateRandomFile(false) : std::string();
    const auto params =
        GenerateBucketPreciseParameters(precise_io_type, precise_file_path, 1, enable_read_cache);
    const auto search_param = IVFPreciseInput::SearchParameters();
    auto dataset = IVFPreciseInput::MakeDataset();
    auto index = TestFactory(name, params, true);

    constexpr auto base_count = IVFPreciseInput::base_count;
    constexpr auto first_batch_count = base_count / 2;
    auto first_batch = BorrowDenseBaseRows(dataset->base_, 0, first_batch_count);
    auto second_batch =
        BorrowDenseBaseRows(dataset->base_, first_batch_count, base_count - first_batch_count);
    REQUIRE(index->Build(first_batch).has_value());
    REQUIRE(index->Add(second_batch).has_value());
    REQUIRE(index->GetNumElements() == base_count);
    CheckBucketPreciseIndex(index, dataset, search_param);
    TestCalcDistanceById(index, dataset, 2e-6F, true);
    TestBatchCalcDistanceById(index, dataset, 2e-6F, true);
    TestMultiQueryBatchCalcDistanceById(index, dataset, 2e-6F, true);

    const auto restored_file_path =
        precise_io_type == std::string("buffer_io") ? dir.GenerateRandomFile(false) : std::string();
    const auto restored_params =
        GenerateBucketPreciseParameters(precise_io_type, restored_file_path, 1, enable_read_cache);
    auto restored = TestFactory(name, restored_params, true);
    TestSerializeBinarySet(index, restored, dataset, search_param, true);
    CheckBucketPreciseIndex(restored, dataset, search_param);
    TestCalcDistanceById(restored, dataset, 2e-6F, true);
    TestBatchCalcDistanceById(restored, dataset, 2e-6F, true);
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF bucket precise streaming",
                             "[ft][ivf][reorder][serialize][streaming][pr]") {
    BlockSizeLimitGuard block_size_limit_guard(2ULL * 1024 * 1024);
    const auto params = GenerateBucketPreciseParameters("block_memory_io", "", 4);
    const auto search_param = IVFPreciseInput::SearchParameters();
    auto dataset = IVFPreciseInput::MakeDataset();
    auto index = TestFactory(name, params, true);
    TestBuildIndex(index, dataset, true);
    REQUIRE(index->ExportModel().has_value());

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();

    auto restored = TestFactory(name, params, true);
    std::stringstream deserialize_stream(bytes);
    REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
    CheckBucketPreciseIndex(restored, dataset, search_param);
    TestBatchCalcDistanceById(restored, dataset, 2e-6F, true);

    std::stringstream load_stream(bytes);
    auto loaded = vsag::Index::Load(load_stream, "{}");
    REQUIRE(loaded.has_value());
    CheckBucketPreciseIndex(loaded.value(), dataset, search_param);
    TestBatchCalcDistanceById(loaded.value(), dataset, 2e-6F, true);

    auto missing_precise =
        EraseStreamingBlock(bytes, vsag::StreamSerializationTag::IVF_PRECISE_BUCKET);
    auto invalid_restored = TestFactory(name, params, true);
    std::stringstream missing_deserialize_stream(missing_precise);
    REQUIRE_FALSE(invalid_restored->DeserializeStreaming(missing_deserialize_stream).has_value());
    std::stringstream missing_load_stream(missing_precise);
    REQUIRE_FALSE(vsag::Index::Load(missing_load_stream, "{}").has_value());
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF precise codes load from an external reader",
                             "[ft][ivf][reorder][serialize][streaming][reader_io][pr]") {
    BlockSizeLimitGuard block_size_limit_guard(2ULL * 1024 * 1024);
    constexpr int64_t query_id = 3;
    constexpr int64_t batch_count = 8;
    constexpr uint64_t precise_cache_total_size = IVFPreciseInput::cache_size;
    const auto precise_codes_layout = GENERATE(std::string("flat"), std::string("bucket"));
    const bool enable_read_cache = GENERATE(false, true);
    CAPTURE(precise_codes_layout);
    CAPTURE(enable_read_cache);

    const auto params = GeneratePreciseParameters(precise_codes_layout);
    const auto search_param = IVFPreciseInput::SearchParameters();
    auto dataset = IVFPreciseInput::MakeDataset();
    auto index = TestFactory(name, params, true);
    TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();
    const auto precise_payload = ExtractPreciseCodesPayload(bytes, precise_codes_layout);
    auto load_with_reader = [&](const std::shared_ptr<CountingMemoryReader>& reader) {
        vsag::LoadParameters load_parameters;
        load_parameters.Set("precise_io_type", "reader_io")
            .Set("precise_enable_read_cache", enable_read_cache)
            .Set("precise_enable_prefetch_hint", true)
            .Set("precise_cache_total_size", precise_cache_total_size)
            .SetReader("precise_reader", reader);
        std::stringstream load_stream(bytes);
        return vsag::Index::Load(load_stream, load_parameters);
    };
    auto precise_reader = std::make_shared<CountingMemoryReader>(precise_payload);
    auto loaded = load_with_reader(precise_reader);
    REQUIRE(loaded.has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(IVFPreciseInput::dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors() + query_id * IVFPreciseInput::dim)
        ->Owner(false);
    auto expected_search = index->KnnSearch(query, 1, search_param);
    REQUIRE(expected_search.has_value());

    // Loading validates the external block checksum through the Reader. Clear
    // those accesses so the following count proves that querying, rather than
    // loading, reads remote precise codes.
    precise_reader->ResetCounters();
    auto actual_search = loaded.value()->KnnSearch(query, 1, search_param);
    REQUIRE(actual_search.has_value());
    REQUIRE(actual_search.value()->GetDim() == expected_search.value()->GetDim());
    REQUIRE(actual_search.value()->GetIds()[0] == expected_search.value()->GetIds()[0]);
    REQUIRE(std::abs(actual_search.value()->GetDistances()[0] -
                     expected_search.value()->GetDistances()[0]) < 2e-6F);
    REQUIRE(precise_reader->ReadBytes() > 0);
    if (precise_codes_layout == "flat") {
        REQUIRE(precise_reader->PrefetchCalls() > 0);
    }
    if (enable_read_cache) {
        REQUIRE(precise_reader->ReadCalls() + precise_reader->MultiReadCalls() > 0);
        precise_reader->ResetCounters();
        auto cached_search = loaded.value()->KnnSearch(query, 1, search_param);
        REQUIRE(cached_search.has_value());
        REQUIRE(precise_reader->ReadCalls() == 0);
        REQUIRE(precise_reader->MultiReadCalls() == 0);
        REQUIRE(precise_reader->ReadBytes() == 0);
    } else {
        REQUIRE(precise_reader->MultiReadCalls() > 0);
    }

    const auto* query_vector = query->GetFloat32Vectors();
    const auto* ids = dataset->base_->GetIds();
    auto expected_distances = index->CalcDistancesById(query_vector, ids, batch_count);
    auto actual_distances = loaded.value()->CalcDistancesById(query_vector, ids, batch_count);
    REQUIRE(expected_distances.has_value());
    REQUIRE(actual_distances.has_value());
    REQUIRE(actual_distances.value()->GetDim() == expected_distances.value()->GetDim());
    for (int64_t i = 0; i < batch_count; ++i) {
        REQUIRE(std::abs(actual_distances.value()->GetDistances()[i] -
                         expected_distances.value()->GetDistances()[i]) < 2e-6F);
    }

    if (precise_codes_layout == "bucket" && enable_read_cache) {
        auto fresh_reader = std::make_shared<CountingMemoryReader>(precise_payload);
        auto fresh_loaded = load_with_reader(fresh_reader);
        REQUIRE(fresh_loaded.has_value());

        fresh_reader->ResetCounters();
        auto first_distances =
            fresh_loaded.value()->CalcDistancesById(query_vector, ids, batch_count);
        REQUIRE(first_distances.has_value());
        REQUIRE(fresh_reader->ReadCalls() + fresh_reader->MultiReadCalls() > 0);
        REQUIRE(fresh_reader->ReadBytes() > 0);
        for (int64_t i = 0; i < batch_count; ++i) {
            REQUIRE(std::abs(first_distances.value()->GetDistances()[i] -
                             expected_distances.value()->GetDistances()[i]) < 2e-6F);
        }

        fresh_reader->ResetCounters();
        auto cached_distances =
            fresh_loaded.value()->CalcDistancesById(query_vector, ids, batch_count);
        REQUIRE(cached_distances.has_value());
        REQUIRE(fresh_reader->ReadCalls() == 0);
        REQUIRE(fresh_reader->MultiReadCalls() == 0);
        REQUIRE(fresh_reader->ReadBytes() == 0);
        for (int64_t i = 0; i < batch_count; ++i) {
            REQUIRE(std::abs(cached_distances.value()->GetDistances()[i] -
                             expected_distances.value()->GetDistances()[i]) < 2e-6F);
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF precise codes validate their external reader",
                             "[ft][ivf][reorder][serialize][streaming][reader_io][pr]") {
    BlockSizeLimitGuard block_size_limit_guard(2ULL * 1024 * 1024);
    const auto precise_codes_layout = GENERATE(std::string("flat"), std::string("bucket"));
    CAPTURE(precise_codes_layout);
    const auto params = GeneratePreciseParameters(precise_codes_layout);
    auto dataset = IVFPreciseInput::MakeDataset();
    auto index = TestFactory(name, params, true);
    TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();
    const auto precise_payload = ExtractPreciseCodesPayload(bytes, precise_codes_layout);

    auto load_with_reader = [&bytes](const vsag::ReaderPtr& reader,
                                     const std::string& precise_io_type = "reader_io") {
        vsag::LoadParameters load_parameters;
        if (not precise_io_type.empty()) {
            load_parameters.Set("precise_io_type", precise_io_type);
        }
        load_parameters.SetReader("precise_reader", reader);
        std::stringstream load_stream(bytes);
        return vsag::Index::Load(load_stream, load_parameters);
    };

    SECTION("rejects a precise reader without an explicit reader io type") {
        auto reader = std::make_shared<CountingMemoryReader>(precise_payload);
        auto result = load_with_reader(reader, "");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("rejects a precise reader combined with another io type") {
        auto reader = std::make_shared<CountingMemoryReader>(precise_payload);
        auto result = load_with_reader(reader, "memory_io");
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("rejects reader io without a precise reader") {
        vsag::LoadParameters load_parameters;
        load_parameters.Set("precise_io_type", "reader_io");
        std::stringstream load_stream(bytes);
        auto result = vsag::Index::Load(load_stream, load_parameters);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("validates precise reader load parameter types") {
        const std::vector<std::string> invalid_parameters{
            R"({"precise_io_type": 1})",
            R"({"precise_io_type": "unknown_io"})",
            R"({"precise_io_type": "reader_io", "precise_enable_read_cache": "true"})",
            R"({"precise_io_type": "reader_io", "precise_enable_prefetch_hint": "true"})",
            R"({"precise_io_type": "reader_io", "precise_cache_total_size": -1})",
        };
        for (const auto& parameters : invalid_parameters) {
            vsag::LoadParameters load_parameters(parameters);
            load_parameters.SetReader("precise_reader",
                                      std::make_shared<CountingMemoryReader>(precise_payload));
            std::stringstream load_stream(bytes);
            auto result = vsag::Index::Load(load_stream, load_parameters);
            REQUIRE_FALSE(result.has_value());
            REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }
    }

    SECTION("rejects an invalid precise IO override without a reader") {
        for (const auto& parameters :
             {R"({"precise_io_type": 1})", R"({"precise_io_type": "unknown_io"})"}) {
            std::stringstream load_stream(bytes);
            auto result = vsag::Index::Load(load_stream, parameters);
            REQUIRE_FALSE(result.has_value());
            REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        }
    }

    SECTION("rejects a null precise reader") {
        auto result = load_with_reader(nullptr);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("rejects a precise reader with the wrong payload size") {
        REQUIRE(precise_payload.size() > 1);
        auto reader = std::make_shared<CountingMemoryReader>(
            precise_payload.substr(0, precise_payload.size() - 1));
        auto result = load_with_reader(reader);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }

    SECTION("rejects a precise reader with a corrupted payload") {
        REQUIRE_FALSE(precise_payload.empty());
        auto corrupted_payload = precise_payload;
        corrupted_payload[corrupted_payload.size() / 2] ^= 1;
        auto reader = std::make_shared<CountingMemoryReader>(std::move(corrupted_payload));
        auto result = load_with_reader(reader);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_BINARY);
    }

    SECTION("propagates a precise reader failure") {
        auto reader = std::make_shared<CountingMemoryReader>(precise_payload, true);
        auto result = load_with_reader(reader);
        REQUIRE_FALSE(result.has_value());
    }
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF rejects a precise reader without precise codes",
                             "[ft][ivf][reader_io][pr]") {
    const auto params = GenerateIVFBuildParametersString(IVFPreciseInput::metric,
                                                         IVFPreciseInput::dim,
                                                         "sq8",
                                                         IVFPreciseInput::bucket_count,
                                                         "random");
    auto dataset = IVFPreciseInput::MakeDataset();
    auto index = TestFactory(name, params, true);
    TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    vsag::LoadParameters load_parameters;
    load_parameters.Set("precise_io_type", "reader_io")
        .SetReader("precise_reader", std::make_shared<CountingMemoryReader>(""));
    std::stringstream load_stream(stream.str());
    auto result = vsag::Index::Load(load_stream, load_parameters);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF disk bucket precise",
                             "[ft][ivf][reorder][serialize][streaming][pr]") {
    BlockSizeLimitGuard block_size_limit_guard(2ULL * 1024 * 1024);
    const auto precise_file_path = dir.GenerateRandomFile(false);
    const auto params = GenerateBucketPreciseParameters("buffer_io", precise_file_path);
    auto dataset = IVFPreciseInput::MakeDataset();
    auto index = TestFactory(name, params, true);
    TestBuildIndex(index, dataset, true);

    SECTION("rejects mmap before creating the precise file") {
        const auto mmap_file_path = dir.GenerateRandomFile(false);
        const auto mmap_params = GenerateBucketPreciseParameters("mmap_io", mmap_file_path);
        auto result = vsag::Factory::CreateIndex(name, mmap_params);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE_FALSE(std::filesystem::exists(mmap_file_path));
    }

    SECTION("allows streaming deserialize into an independent precise file") {
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        const auto restored_file_path = dir.GenerateRandomFile(false);
        const auto restored_params =
            GenerateBucketPreciseParameters("buffer_io", restored_file_path);
        auto restored = TestFactory(name, restored_params, true);
        std::stringstream deserialize_stream(stream.str());
        REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
        const auto search_param = IVFPreciseInput::SearchParameters();
        CheckBucketPreciseIndex(restored, dataset, search_param);
        TestBatchCalcDistanceById(restored, dataset, 2e-6F, true);
    }

    const auto search_param = IVFPreciseInput::SearchParameters();
    CheckBucketPreciseIndex(index, dataset, search_param);
    TestBatchCalcDistanceById(index, dataset, 2e-6F, true);
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF bucket precise merge",
                             "[ft][ivf][reorder][merge][pr]") {
    BlockSizeLimitGuard block_size_limit_guard(2ULL * 1024 * 1024);
    const auto params = GenerateBucketPreciseParameters();
    const auto search_param = IVFPreciseInput::SearchParameters();
    auto dataset = IVFPreciseInput::MakeDataset();
    auto model = TestFactory(name, params, true);
    REQUIRE(model->Train(dataset->base_).has_value());

    auto merged = TestMergeIndexWithSameModel(model, dataset, 3, true);
    CheckBucketPreciseIndex(merged, dataset, search_param);
    TestCalcDistanceById(merged, dataset, 2e-6F, true);
    TestBatchCalcDistanceById(merged, dataset, 2e-6F, true);
}
}  // namespace fixtures

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF ReadCache With Async Backend",
                             "[ft][ivf][cacheio][pr]") {
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 512;
    constexpr int bucket_count = 32;
    auto precise_file_path = fixtures::IVFTestIndex::dir.GenerateRandomFile(false);
    std::string param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "random",
            "train_sample_count": {},
            "use_reorder": true,
            "precise_quantization_type": "fp32",
            "base_io_type": "memory_io",
             "precise_io_type": "async_io",
             "precise_enable_read_cache": true,
            "precise_file_path": "{}",
            "precise_cache_total_size": 131072
        }}
    }}
    )",
                                    dim,
                                    bucket_count,
                                    base_count,
                                    precise_file_path);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    fixtures::TestIndex::TestBuildIndex(index, dataset, true);

    auto serialize_result = index->Serialize();
    REQUIRE(serialize_result.has_value());

    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(restored->Deserialize(serialize_result.value()).has_value());

    auto search_param = fmt::format(fixtures::ivf_search_param_tmp, bucket_count);
    fixtures::IVFTestIndex::TestGeneral(restored, dataset, search_param, 0.90F);
}
