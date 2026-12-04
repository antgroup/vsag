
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
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <future>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "allocator/memory_record_allocator.h"
#include "build_and_search.h"
#include "framework/test_budget_context.h"
#include "functest.h"
#include "index/ivf/ivf_test_fixture.h"
#include "simd/fp32_simd.h"
#include "storage/serialization_tags.h"
#include "storage/serialization_template_test.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/engine.h"

namespace fixtures {

TestDatasetPool IVFTestIndex::pool{};
fixtures::TempDir IVFTestIndex::dir{"ivf_test"};
const std::string IVFTestIndex::name = "ivf";

// DON'T WORRY! IVF just can't achieve high recall on random datasets. so we set
// the expected recall with a small number in test cases
const std::vector<std::pair<std::string, float>> IVFTestIndex::all_test_cases = {
    {"fp32", 0.90},
    {"bf16", 0.88},
    {"fp16", 0.88},
    {"sq8", 0.84},
    {"sq8_uniform,fp32", 0.89},
    {"pq,fp32", 0.82},
    {"pqfs,fp16", 0.82},
};

static uint64_t
IVFBudgetTrainingIterations(const std::string& name,
                            const std::string& train_type,
                            const std::string& quantizer) {
    // GNO-IMI always trains four 20-centroid partitions with 30 iterations, even
    // when the sampled train_type is random. The caller's 300-centroid envelope
    // bounds their combined 80 centroids. Single-level IVF defaults to 25.
    uint64_t iterations = name.find("GNO-IMI") != std::string::npos ? 30
                          : train_type == "kmeans"                  ? 25
                                                                    : 1;
    // PQ and PQFS independently train their codebooks with the default 25
    // iterations, including when the IVF partition uses random training.
    if (quantizer.rfind("pq", 0) == 0) {
        iterations += 25;
    }
    return iterations;
}

IVFResourcePtr
IVFTestIndex::GetResource(bool sample) {
    const auto identity = budget::CurrentCaseIdentity(__FILE__);
    auto policy = budget::CurrentPolicy(!sample);
    const auto seed = budget::CaseSeed(identity.name, policy.seed);
    auto resource = std::make_shared<IVFTestResource>();
    const auto selected = budget::ShuffledIndices(all_test_cases.size(), seed);
    for (uint64_t i = 0; i < (sample ? 3 : all_test_cases.size()); ++i) {
        resource->test_cases.push_back(all_test_cases[selected[i]]);
    }
    const std::vector<std::string> metrics{"ip", "l2", "cosine"};
    const auto selected_metrics = budget::ShuffledIndices(metrics.size(), seed + 1);
    for (uint64_t i = 0; i < (sample ? 1 : 2); ++i) {
        resource->metric_types.push_back(metrics[selected_metrics[i]]);
    }
    resource->train_types = {budget::SampleInclusive(seed + 2, 0, 1) ? "kmeans" : "random"};
    resource->base_count = base_count * (sample ? 1 : 3);

    // Select coverage before choosing its legal scale. These helpers override the common
    // quantizer matrix; budget the matrix they actually execute, rather than unused draws.
    auto quantizers = resource->test_cases;
    const auto& name = identity.name;
    if (name == "IVF GetStatus") {
        resource->train_types = {"kmeans"};
    }
    if (name.find("IVF Build with Residual") != std::string::npos) {
        quantizers = {{"fp32", 0.90F},
                      {"bf16", 0.88F},
                      {"fp16", 0.88F},
                      {"sq8", 0.84F},
                      {"pq,fp32", 0.82F},
                      {"pqfs,fp32", 0.82F}};
    } else if (name.find("Search Disable Reorder") != std::string::npos) {
        quantizers = {{"sq4_uniform,fp32", 0.89F}};
    } else if (name.find("Large K") != std::string::npos ||
               name.find("With Attribute") != std::string::npos) {
        quantizers = {{"fp32", 0.75F}};
    }
    if (name.find("GNO-IMI Build with Residual") != std::string::npos) {
        quantizers.erase(
            std::remove_if(quantizers.begin(),
                           quantizers.end(),
                           [](const auto& item) { return item.first == "sq8_uniform,fp32"; }),
            quantizers.end());
    }
    const uint64_t num = name.find("Large K") != std::string::npos           ? 3000
                         : name.find("Estimate Memory") != std::string::npos ? 1000
                                                                             : resource->base_count;
    const auto desired_dims =
        sample ? fixtures::get_common_used_dims(1, static_cast<int>(seed % 1000), 257)
               : fixtures::get_index_test_dims(3, static_cast<int>(seed % 1000));
    std::vector<std::vector<budget::RunSpec>> candidates;
    for (const uint64_t dimension_limit : {8, 32, 64, 128, 256, 1536}) {
        std::vector<budget::RunSpec> runs;
        for (const auto& metric : resource->metric_types) {
            for (uint64_t d = 0; d < desired_dims.size(); ++d) {
                for (const auto& [quantizer, recall] : quantizers) {
                    budget::Workload work;
                    work.dim = std::min<uint64_t>(desired_dims[d], dimension_limit);
                    work.num = num;
                    work.query_num = 100;
                    work.train_num = num;
                    work.metric = metric;
                    work.quantizer = quantizer;
                    work.min_num = num;  // Keep cluster/training and large-k boundary sizes.
                    work.train_runs = name.find("Estimate Memory") != std::string::npos ? 2 : 1;
                    work.train_iterations =
                        IVFBudgetTrainingIterations(name, resource->train_types.front(), quantizer);
                    work.train_centroids = name.find("Large K") != std::string::npos ? 1000 : 300;
                    work.build_runs = 2;
                    work.build_candidates = work.train_centroids;
                    // A conservative complete-helper envelope, including TestGeneral,
                    // serialized copies, search parallelism and generator re-entry.
                    work.search_runs = 48;
                    work.search_candidates = num;
                    work.oracle_runs = 1;
                    work.serialize_runs = 6;
                    work.update_num = num;
                    work.repetitions = name.find("With Attribute") != std::string::npos ||
                                               name.find("Search Overtime") != std::string::npos
                                           ? 2
                                           : 1;
                    runs.push_back({metric + "/" + std::to_string(d) + "/" + quantizer, work});
                }
            }
        }
        candidates.push_back(std::move(runs));
    }
    // Fixed whole-matrix ceilings also fit the smallest legal dimension for every
    // required quantizer/metric combination, including independent PQ training.
    if (!sample) {
        policy.cap_points = 400000000000ULL;
    } else if (name.find("Search Overtime") != std::string::npos) {
        policy.cap_points = 8400000000ULL;
    } else if (name.find("Estimate Memory") != std::string::npos) {
        policy.cap_points = 7600000000ULL;
    } else if (name.find("IVF Build with Residual") != std::string::npos) {
        policy.cap_points = 4500000000ULL;
    } else if (name.find("GNO-IMI") != std::string::npos) {
        policy.cap_points = 4400000000ULL;
    } else if (name.find("Search Disable Reorder") != std::string::npos ||
               name.find("Large K") != std::string::npos ||
               name.find("With Attribute") != std::string::npos) {
        policy.cap_points = 4000000000ULL;
    } else {
        policy.cap_points = 4200000000ULL;
    }
    const auto plan = budget::PlanCase(identity, policy, candidates);
    plan.Log(std::cout);
    for (uint64_t d = 0; d < desired_dims.size(); ++d) {
        resource->dims.push_back(static_cast<int>(plan.Runs()[d * quantizers.size()].workload.dim));
    }
    return resource;
}

constexpr static const char* search_param_tmp = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "first_order_scan_ratio": 1.0
            }}
        }})";

std::string
IVFTestIndex::GenerateIVFBuildParametersString(const std::string& metric_type,
                                               int64_t dim,
                                               const std::string& quantization_str,
                                               int buckets_count,
                                               const std::string& train_type,
                                               bool use_residual,
                                               int buckets_per_data,
                                               bool use_attr_filter,
                                               int thread_count,
                                               int64_t sample_count) {
    std::string build_parameters_str;
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "{}",
            "ivf_train_type": "{}",
            "use_reorder": {},
            "base_pq_dim": {},
            "precise_quantization_type": "{}",
            "use_residual": {},
            "buckets_per_data": {},
            "use_attribute_filter": {},
            "thread_count": {},
            "train_sample_count": {}
        }}
    }}
    )";

    auto strs = fixtures::SplitString(quantization_str, ',');
    std::string basic_quantizer_str = strs[0];
    bool use_reorder = false;
    std::string precise_quantizer_str = "fp32";
    auto pq_dim = dim;
    if (dim % 2 == 0 && basic_quantizer_str == "pq") {
        pq_dim = dim / 2;
    }
    if (strs.size() == 2) {
        use_reorder = true;
        precise_quantizer_str = strs[1];
    }
    build_parameters_str = fmt::format(parameter_temp,
                                       metric_type,
                                       dim,
                                       buckets_count,
                                       basic_quantizer_str,
                                       train_type,
                                       use_reorder,
                                       pq_dim,
                                       precise_quantizer_str,
                                       use_residual,
                                       buckets_per_data,
                                       use_attr_filter,
                                       thread_count,
                                       sample_count);
    INFO(build_parameters_str);
    return build_parameters_str;
}

namespace {

using vsag::test::EraseStreamingBlock;
using vsag::test::FindStreamingBlock;
using vsag::test::InsertUnknownStreamingBlock;

class BlockSizeLimitGuard {
public:
    explicit BlockSizeLimitGuard(uint64_t block_size_limit)
        : origin_size_(vsag::Options::Instance().block_size_limit()) {
        vsag::Options::Instance().set_block_size_limit(block_size_limit);
    }

    ~BlockSizeLimitGuard() {
        vsag::Options::Instance().set_block_size_limit(origin_size_);
    }

private:
    uint64_t origin_size_;
};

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
        return fmt::format(fixtures::search_param_tmp, bucket_count);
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

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex, "IVF GetStatus", "[ft][ivf]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(true);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto& [base_quantization_str, recall] : resource->test_cases) {
                INFO(fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, recall: {}",
                                 metric_type,
                                 dim,
                                 base_quantization_str,
                                 recall));
                auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                    metric_type, dim, base_quantization_str, 300);
                auto index = TestIndex::TestFactory(test_index->name, param, true);
                auto dataset =
                    IVFTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
                TestIndex::TestBuildIndex(index, dataset, true);
                INFO(index->GetStats());
                vsag::SearchRequest request;
                request.topk_ = 100;
                request.params_str_ = fmt::format(fixtures::search_param_tmp, 200);
                constexpr int64_t sample_count = 10;
                REQUIRE(dataset->query_->GetNumElements() >= sample_count);
                // Borrow the first rows without mutating the pooled query descriptor.
                request.query_ = vsag::Dataset::Make()
                                     ->NumElements(sample_count)
                                     ->Dim(dataset->query_->GetDim())
                                     ->Float32Vectors(dataset->query_->GetFloat32Vectors())
                                     ->Owner(false);
                INFO(index->AnalyzeIndexBySearch(request));
                request.params_str_ = "default";
                const auto default_analysis =
                    vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
                REQUIRE(default_analysis["_analysis"]["analysis_type"].GetString() == "search");
                REQUIRE(default_analysis["_analysis"]["sample_count"].GetInt() == sample_count);
            }
        }
    }
}

std::string
IVFTestIndex::GenerateGNOIMIBuildParametersString(const std::string& metric_type,
                                                  int64_t dim,
                                                  const std::string& quantization_str,
                                                  int first_order_buckets_count,
                                                  int second_order_buckets_count,
                                                  const std::string& train_type,
                                                  bool use_residual,
                                                  int buckets_per_data,
                                                  int thread_count) {
    std::string build_parameters_str;

    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "first_order_buckets_count": {},
            "second_order_buckets_count": {},
            "base_quantization_type": "{}",
            "ivf_train_type": "{}",
            "use_reorder": {},
            "base_pq_dim": {},
            "precise_quantization_type": "{}",
            "use_residual": {},
            "buckets_per_data": {},
            "thread_count": {},
            "partition_strategy_type": "gno_imi"
        }}
    }}
    )";

    auto strs = fixtures::SplitString(quantization_str, ',');
    std::string basic_quantizer_str = strs[0];
    bool use_reorder = false;
    std::string precise_quantizer_str = "fp32";
    auto pq_dim = dim;
    if (dim % 2 == 0 && basic_quantizer_str == "pq") {
        pq_dim = dim / 2;
    }
    if (strs.size() == 2) {
        use_reorder = true;
        precise_quantizer_str = strs[1];
    }
    build_parameters_str = fmt::format(parameter_temp,
                                       metric_type,
                                       dim,
                                       first_order_buckets_count,
                                       second_order_buckets_count,
                                       basic_quantizer_str,
                                       train_type,
                                       use_reorder,
                                       pq_dim,
                                       precise_quantizer_str,
                                       use_residual,
                                       buckets_per_data,
                                       thread_count);

    INFO(build_parameters_str);
    return build_parameters_str;
}

void
IVFTestIndex::TestGeneral(const TestIndex::IndexPtr& index,
                          const TestDatasetPtr& dataset,
                          const std::string& search_param,
                          float recall) {
    REQUIRE(index->GetIndexType() == vsag::IndexType::IVF);
    TestKnnSearch(index, dataset, search_param, recall, true);
    TestConcurrentKnnSearch(index, dataset, search_param, recall, true);
    TestRangeSearch(index, dataset, search_param, recall, 10, true);
    TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, true);
    TestFilterSearch(index, dataset, search_param, recall, true);
    TestStoredDistanceConsistency(index, dataset);
    TestMultiQueryBatchCalcDistanceById(
        index, dataset, 2e-6, index->CheckFeature(vsag::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
    TestCheckIdExist(index, dataset);
}

TEST_CASE("IVF builds and searches dense configurations", "[ft][ivf][pr][build_search]") {
    const uint64_t dim = GENERATE(32, 64);
    fixtures::TestBuildAndSearch(
        {IVFTestIndex::name,
         IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", 8),
         R"({"ivf":{"scan_buckets_count":8}})",
         dim,
         320,
         "l2",
         0.99F});
}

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
    const auto search_param = fmt::format(search_param_tmp, bucket_count);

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
    auto first_batch = vsag::Dataset::Make()
                           ->NumElements(first_batch_count)
                           ->Dim(IVFPreciseInput::dim)
                           ->Ids(dataset->base_->GetIds())
                           ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                           ->Owner(false);
    auto second_batch = vsag::Dataset::Make()
                            ->NumElements(base_count - first_batch_count)
                            ->Dim(IVFPreciseInput::dim)
                            ->Ids(dataset->base_->GetIds() + first_batch_count)
                            ->Float32Vectors(dataset->base_->GetFloat32Vectors() +
                                             first_batch_count * IVFPreciseInput::dim)
                            ->Owner(false);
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

static void
RequireRangeSearchDisableReorderChangesResult(const fixtures::TestIndex::IndexPtr& index,
                                              const fixtures::TestDatasetPtr& dataset,
                                              const std::string& search_param_with_reorder,
                                              const std::string& search_param_without_reorder,
                                              int64_t limited_size = 10) {
    const auto queries = dataset->query_;
    const auto query_count = queries->GetNumElements();
    const auto dim = queries->GetDim();
    bool found_difference = false;
    for (int64_t i = 0; i < query_count; ++i) {
        auto query = vsag::Dataset::Make();
        query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(queries->GetFloat32Vectors() + i * dim)
            ->Owner(false);
        auto with_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_with_reorder, limited_size);
        auto without_reorder = index->RangeSearch(
            query, std::numeric_limits<float>::max(), search_param_without_reorder, limited_size);
        REQUIRE(with_reorder.has_value());
        REQUIRE(without_reorder.has_value());
        if (with_reorder.value()->GetDim() != without_reorder.value()->GetDim()) {
            found_difference = true;
            break;
        }
        const auto result_dim = with_reorder.value()->GetDim();
        for (int64_t j = 0; j < result_dim; ++j) {
            if (with_reorder.value()->GetIds()[j] != without_reorder.value()->GetIds()[j] ||
                std::abs(with_reorder.value()->GetDistances()[j] -
                         without_reorder.value()->GetDistances()[j]) > 1e-6F) {
                found_difference = true;
                break;
            }
        }
        if (found_difference) {
            break;
        }
    }
    REQUIRE(found_difference);
}

template <typename Fn>
void
RunWithGeneratedBlockSizeLimit(Fn&& fn) {
    const auto origin_size = vsag::Options::Instance().block_size_limit();
    constexpr auto size = 1024 * 1024 * 2;
    vsag::Options::Instance().set_block_size_limit(size);
    fn();
    vsag::Options::Instance().set_block_size_limit(origin_size);
}

inline float
AdjustIVFRecall(float recall,
                const std::string& train_type,
                const std::string& base_quantization_str,
                int64_t dim) {
    if (train_type == "kmeans") {
        recall *= 0.8F;
    }
    if (base_quantization_str == "fp16") {
        recall *= (dim < 8192 ? (1.0F - static_cast<float>(dim) / 8192.0F) : 0.0F);
    }
    return recall;
}

template <typename Cases, typename RecallFn, typename Fn>
void
ForEachIVFCase(const fixtures::IVFResourcePtr& resource,
               const Cases& test_cases,
               RecallFn&& recall_fn,
               Fn&& fn) {
    for (const auto& metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (const auto& train_type : resource->train_types) {
                for (const auto& [base_quantization_str, base_recall] : test_cases) {
                    const auto recall =
                        recall_fn(base_recall, train_type, base_quantization_str, dim);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    fn(metric_type, dim, train_type, base_quantization_str, recall);
                }
            }
        }
    }
}

template <typename Cases, typename Fn>
void
ForEachIVFCase(const fixtures::IVFResourcePtr& resource, const Cases& test_cases, Fn&& fn) {
    ForEachIVFCase(resource, test_cases, AdjustIVFRecall, std::forward<Fn>(fn));
}

#define IVF_PR_DAILY_CASE(title, tags, helper)                      \
    TEST_CASE("(PR) " title, tags "[pr]") {                         \
        auto resource = fixtures::IVFTestIndex::GetResource(true);  \
        helper(resource);                                           \
    }                                                               \
    TEST_CASE("(Daily) " title, tags "[daily]") {                   \
        auto resource = fixtures::IVFTestIndex::GetResource(false); \
        helper(resource);                                           \
    }

TEST_CASE("IVF budget includes partition and independent PQ training iterations",
          "[ft][ivf][test_budget][pr]") {
    using fixtures::IVFBudgetTrainingIterations;
    REQUIRE(IVFBudgetTrainingIterations("IVF Build", "kmeans", "fp32") == 25);
    REQUIRE(IVFBudgetTrainingIterations("IVF Build", "random", "fp32") == 1);
    for (const auto* quantizer : {"pq,fp32", "pqfs,fp16"}) {
        REQUIRE(IVFBudgetTrainingIterations("IVF Build", "kmeans", quantizer) == 50);
        REQUIRE(IVFBudgetTrainingIterations("IVF Build", "random", quantizer) == 26);
        REQUIRE(IVFBudgetTrainingIterations("IVF GNO-IMI Build", "random", quantizer) == 55);
    }
    REQUIRE(IVFBudgetTrainingIterations("IVF GNO-IMI Build", "random", "fp32") == 30);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Factory Test With Exceptions",
                             "[ft][ivf]") {
    auto name = "ivf";
    SECTION("Empty parameters") {
        auto param = "{}";
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("No dim param") {
        auto param = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid param") {
        auto metric = GENERATE("", "l4", "inner_product", "cosin", "hamming");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "{}",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, metric);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid datatype param") {
        auto datatype = GENERATE("fp32", "uint8_t", "binary", "", "float", "int8");
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "{}",
            "metric_type": "l2",
            "dim": 23,
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, datatype);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid dim param") {
        int dim = GENERATE(-12, -1, 0);
        constexpr const char* param_tmp = R"(
        {{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "base_quantization_type": "sq8"
            }}
        }})";
        auto param = fmt::format(param_tmp, dim);
        REQUIRE_THROWS(TestFactory(name, param, false));
        auto float_param = R"(
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 3.51,
            "index_param": {
                "base_quantization_type": "sq8"
            }
        })";
        REQUIRE_THROWS(TestFactory(name, float_param, false));
    }

    SECTION("Miss ivf param") {
        auto param = GENERATE(
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                }}
            }})",
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35
            }})");
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid ivf param base_quantization_type") {
        auto base_quantization_types = GENERATE("fsa", "aq");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "base_quantization_type": "{}"
                }}
            }})";
        auto param = fmt::format(param_temp, base_quantization_types);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }

    SECTION("Invalid ivf param key") {
        auto param_keys = GENERATE("base_quantization_types", "base_quantization");
        constexpr const char* param_temp =
            R"({{
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 35,
                "index_param": {{
                    "{}": "sq8"
                }}
            }})";
        auto param = fmt::format(param_temp, param_keys);
        REQUIRE_THROWS(TestFactory(name, param, false));
    }
}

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

    auto search_param = fmt::format(fixtures::search_param_tmp, bucket_count);
    fixtures::IVFTestIndex::TestGeneral(restored, dataset, search_param, 0.90F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RabitQ base quantization",
                             "[ft][ivf][rabitq]") {
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 512;
    constexpr int bucket_count = 32;
    constexpr const char* params_template = R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 8,
            "fast_encode_rabitq": {},
            "fast_encode_rabitq_rounds": 6,
            "use_reorder": {},
            "precise_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "random",
            "train_sample_count": {}
        }}
    }}
    )";

    auto fast_encode = GENERATE(false, true);
    auto use_reorder = GENERATE(false, true);
    auto params =
        fmt::format(params_template, dim, bucket_count, fast_encode, use_reorder, base_count);
    CAPTURE(fast_encode, use_reorder);

    SECTION(use_reorder ? "with fp32 reorder" : "without reorder") {
        auto index = vsag::Factory::CreateIndex("ivf", params);
        REQUIRE(index.has_value());
        REQUIRE(index.value()->GetIndexType() == vsag::IndexType::IVF);

        auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
        auto build_result = index.value()->Build(dataset->base_);
        REQUIRE(build_result.has_value());

        constexpr int64_t topk = 10;
        auto query = fixtures::get_one_query(dataset->query_, 0);
        auto search_result = index.value()->KnnSearch(
            query, topk, fmt::format(fixtures::search_param_tmp, bucket_count));
        REQUIRE(search_result.has_value());
        REQUIRE(search_result.value()->GetDim() == topk);
        REQUIRE(search_result.value()->GetNumElements() == query->GetNumElements());
    }
}

namespace {

struct IVFDenseBuildInput {
    static constexpr int32_t default_bucket_count = 300;
    const std::string& metric;
    int64_t dim;
    const std::string& training;
    const std::string& quantizer;
    uint64_t base_count;
    int32_t bucket_count = default_bucket_count;

    vsag::IndexPtr
    Create(bool residual = false, int build_threads = 1, int buckets_per_data = 1) const {
        return fixtures::IVFTestIndex::TestFactory(
            fixtures::IVFTestIndex::name,
            BuildParameters(residual, build_threads, buckets_per_data),
            true);
    }

    std::string
    BuildParameters(bool residual = false, int build_threads = 1, int buckets_per_data = 1) const {
        using namespace fixtures;
        return IVFTestIndex::GenerateIVFBuildParametersString(metric,
                                                              dim,
                                                              quantizer,
                                                              bucket_count,
                                                              training,
                                                              residual,
                                                              buckets_per_data,
                                                              false,
                                                              build_threads);
    }

    fixtures::TestDatasetPtr
    MakeDataset() const {
        return fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    }

    int32_t
    ScanBuckets(int32_t minimum) const {
        return std::max(minimum, std::min(bucket_count, static_cast<int32_t>(dim / 4)));
    }
};

}  // namespace

static void
TestIVFBuildAndContinueAdd(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(250));
                auto index = input.Create();
                auto dataset = input.MakeDataset();
                TestIndex::TestContinueAdd(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_AFTER_BUILD)) {
                    IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    TestIndex::TestExportIDs(index, dataset);
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Build & ContinueAdd Test",
                  "[ft][build][concurrent][ivf]",
                  TestIVFBuildAndContinueAdd)

static void
TestIVFBuildWithResidual(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.90},
        {"bf16", 0.88},
        {"fp16", 0.88},
        {"sq8", 0.84},
        {"pq,fp32", 0.82},
        {"pqfs,fp32", 0.82},
    };
    ForEachIVFCase(
        resource,
        tmp_test_cases,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(250));
                auto index = input.Create(/*residual=*/true);
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestContinueAdd(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_AFTER_BUILD)) {
                    IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Build with Residual", "[ft][build][ivf]", TestIVFBuildWithResidual)

static void
TestIVFBuild(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    std::vector<int32_t> search_threads_counts{1, 3};
    constexpr static const char* search_param_tmp2 = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "first_order_scan_ratio": 1.0,
                "parallelism": {}
            }}
        }})";
    ForEachIVFCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                auto index = input.Create(/*residual=*/false, /*build_threads=*/3);
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestBuildIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    for (auto search_thread_count : search_threads_counts) {
                        auto search_param = fmt::format(
                            search_param_tmp2, input.ScanBuckets(200), search_thread_count);
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Build", "[ft][build][ivf]", TestIVFBuild)

static void
TestIVFCalcDistanceByIdMissingId(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    const auto base_count = resource->base_count;
    ForEachIVFCase(resource,
                   resource->test_cases,
                   [base_count](const auto& metric_type,
                                auto dim,
                                const auto& train_type,
                                const auto& base_quantization_str,
                                auto recall) {
                       const IVFDenseBuildInput input{metric_type,
                                                      dim,
                                                      train_type,
                                                      base_quantization_str,
                                                      base_count,
                                                      /*bucket_count=*/210};
                       auto index = input.Create();
                       auto dataset = input.MakeDataset();
                       TestIndex::TestBuildIndex(index, dataset, true);

                       auto query = get_one_query(dataset->query_, 0);
                       const auto missing_id = fixtures::get_missing_id(dataset->base_);
                       auto distance =
                           index->CalcDistanceById(query->GetFloat32Vectors(), missing_id);

                       REQUIRE_FALSE(distance.has_value());
                       REQUIRE(distance.error().type == vsag::ErrorType::INVALID_ARGUMENT);
                   });
}
IVF_PR_DAILY_CASE("IVF CalcDistanceById missing id fails",
                  "[ft][distance][ivf]",
                  TestIVFCalcDistanceByIdMissingId)

static void
TestIVFSearchOvertime(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr static const char* search_param_tmp2 = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "first_order_scan_ratio": 1.0,
                "parallelism": {},
                "timeout_ms": 20.0
            }}
        }})";
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    auto search_thread_count = GENERATE(1, 3);
                    auto search_param =
                        fmt::format(search_param_tmp2, input.ScanBuckets(200), search_thread_count);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto index = input.Create(/*residual=*/false, /*build_threads=*/3);
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestSearchOvertime(index, dataset, search_param);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Search Overtime", "[ft][search][ivf]", TestIVFSearchOvertime)

static void
TestIVFSearchDisableReorder(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr static const char* search_param_tmp_disable_reorder = R"(
        {{
            "ivf": {{
                "scan_buckets_count": {},
                "factor": 4.0,
                "enable_reorder": {}
            }}
        }})";
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                const std::string base_quantization_str = "sq4_uniform,fp32";
                float recall_with_reorder = 0.89F;
                float recall_without_reorder = 0.55F;
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                if (train_type == "kmeans") {
                    recall_with_reorder *= 0.8F;
                    recall_without_reorder *= 0.8F;
                }
                INFO(
                    fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                "train_type: {}, recall_with_reorder: {}, "
                                "recall_without_reorder: {}",
                                metric_type,
                                dim,
                                base_quantization_str,
                                train_type,
                                recall_with_reorder,
                                recall_without_reorder));
                const BlockSizeLimitGuard block_size(size);
                auto index = input.Create(/*residual=*/false, /*build_threads=*/3);
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestBuildIndex(index, dataset, true);
                auto search_param_with_reorder =
                    fmt::format(search_param_tmp_disable_reorder, input.ScanBuckets(200), true);
                auto search_param_without_reorder =
                    fmt::format(search_param_tmp_disable_reorder, input.ScanBuckets(200), false);
                auto recall_result_with_reorder = TestIndex::TestKnnSearch(
                    index, dataset, search_param_with_reorder, recall_with_reorder, true);
                auto recall_result_without_reorder = TestIndex::TestKnnSearch(
                    index, dataset, search_param_without_reorder, recall_without_reorder, true);
                REQUIRE(recall_result_with_reorder > recall_result_without_reorder);
                RequireRangeSearchDisableReorderChangesResult(
                    index, dataset, search_param_with_reorder, search_param_without_reorder);
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Search Disable Reorder", "[ft][search][ivf]", TestIVFSearchDisableReorder)

static void
TestIVFBuildWithLargeK(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.75},
    };
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : tmp_test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    const IVFDenseBuildInput input{metric_type,
                                                   dim,
                                                   train_type,
                                                   base_quantization_str,
                                                   /*base_count=*/3000,
                                                   /*bucket_count=*/1000};
                    auto search_param = fmt::format(fixtures::search_param_tmp, 400);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));

                    const BlockSizeLimitGuard block_size(size);
                    auto index = input.Create();
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build With Large K", "[ft][build][ivf]", TestIVFBuildWithLargeK)

static void
TestIVFMarkRemove(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(250));
                auto index = input.Create();
                auto dataset = input.MakeDataset();
                TestIndex::TestMarkRemoveIndex(index, dataset, search_param, true);
                IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

IVF_PR_DAILY_CASE("IVF Mark Remove", "[ft][remove][ivf]", TestIVFMarkRemove)

static void
TestIVFWithAttr(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr bool use_attribute_filter = true;
    std::vector<std::pair<std::string, float>> tmp_test_cases = {
        {"fp32", 0.75},
    };
    auto thread_count = GENERATE(1, 3);
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : tmp_test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    const auto search_param =
                        fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    const auto param =
                        IVFTestIndex::GenerateIVFBuildParametersString(input.metric,
                                                                       input.dim,
                                                                       input.quantizer,
                                                                       input.bucket_count,
                                                                       input.training,
                                                                       /*use_residual=*/false,
                                                                       /*buckets_per_data=*/1,
                                                                       use_attribute_filter,
                                                                       thread_count);
                    auto index1 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = input.MakeDataset();
                    if (not index1->CheckFeature(vsag::SUPPORT_BUILD)) {
                        continue;
                    }
                    auto build_result = index1->Build(dataset->base_);
                    REQUIRE(build_result.has_value());
                    IVFTestIndex::TestWithAttr(index1, dataset, search_param, false);
                    TestIndex::TestGetDataById(index1, dataset);
                    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);

                    REQUIRE_NOTHROW(test_serializion_file(*index1, *index, "serialize"));

                    IVFTestIndex::TestWithAttr(index, dataset, search_param);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build With Attribute", "[ft][filter_search][ivf][build]", TestIVFWithAttr)

static void
TestIVFExportModel(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    const auto search_param =
                        fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto index = input.Create();
                    auto index2 = input.Create();
                    auto dataset = input.MakeDataset();

                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestExportModel(index, index2, dataset, search_param);
                }
            }
        }
    }
}

TEST_CASE("(PR) IVF Export Model", "[ft][export][ivf][pr]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(true);
    TestIVFExportModel(resource);
}

TEST_CASE("(Daily) IVF IVF Export Model", "[ft][export][ivf][daily]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(false);
    TestIVFExportModel(resource);
}

static void
TestIVFAdd(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                auto index = input.Create();
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestAddIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Add", "[ft][build][ivf]", TestIVFAdd)

static void
TestIVFMerge(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                auto model = input.Create();
                auto dataset = input.MakeDataset();
                auto ret = model->Train(dataset->base_);
                REQUIRE(ret.has_value() == true);
                auto merge_index =
                    IVFTestIndex::TestMergeIndexWithSameModel(model, dataset, 5, true);
                if (model->CheckFeature(vsag::SUPPORT_MERGE_INDEX)) {
                    IVFTestIndex::TestGeneral(merge_index, dataset, search_param, recall);
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Merge", "[ft][merge][ivf]", TestIVFMerge)

static void
TestIVFMergeMultiBucketsPerData(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource,
        resource->test_cases,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                auto model =
                    input.Create(/*residual=*/false, /*build_threads=*/1, /*buckets_per_data=*/2);
                auto dataset = input.MakeDataset();
                auto ret = model->Train(dataset->base_);
                REQUIRE(ret.has_value());
                auto merge_index =
                    IVFTestIndex::TestMergeIndexWithSameModel(model, dataset, 5, true);
                if (model->CheckFeature(vsag::SUPPORT_MERGE_INDEX)) {
                    IVFTestIndex::TestGeneral(merge_index, dataset, search_param, recall);
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Merge Multi Buckets Per Data",
                  "[ft][merge][ivf]",
                  TestIVFMergeMultiBucketsPerData)

static void
TestIVFConcurrentAdd(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource,
        resource->test_cases,
        AdjustIVFRecall,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            if (base_quantization_str == "pqfs,fp16") {
                return;
            }
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                auto index = input.Create();
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestConcurrentAdd(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
                    IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Concurrent Add", "[ft][build][concurrent][ivf]", TestIVFConcurrentAdd)

static void
TestIVFSerialize(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    auto adjust_serialize_recall =
        [](float recall, const std::string& train_type, const std::string&, int64_t) {
            if (train_type == "kmeans") {
                recall *= 0.8F;
            }
            return recall;
        };
    ForEachIVFCase(
        resource,
        resource->test_cases,
        adjust_serialize_recall,
        [&](const auto& metric_type,
            int64_t dim,
            const auto& train_type,
            const auto& base_quantization_str,
            float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const IVFDenseBuildInput input{
                    metric_type, dim, train_type, base_quantization_str, resource->base_count};
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                auto index = input.Create();

                if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_FILE) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_FILE)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_BINARY_SET) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_BINARY_SET)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeBinarySet(
                            index, index2, dataset, search_param, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_FILE) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_READER_SET)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeReaderSet(
                            index, index2, dataset, search_param, IVFTestIndex::name, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_WRITE_FUNC)) {
                        auto index2 = input.Create();
                        IVFTestIndex::TestSerializeWriteFunc(
                            index, index2, dataset, search_param, true);
                    }
                    {
                        auto index2 = input.Create();
                        std::stringstream stream;
                        REQUIRE(index->SerializeStreaming(stream).has_value());
                        const auto bytes = stream.str();

                        std::stringstream deserialize_stream(bytes);
                        REQUIRE(index2->DeserializeStreaming(deserialize_stream).has_value());
                        IVFTestIndex::TestGeneral(index2, dataset, search_param, recall);

                        std::stringstream load_stream(bytes);
                        auto loaded = vsag::Index::Load(load_stream, "{}");
                        REQUIRE(loaded.has_value());
                        IVFTestIndex::TestGeneral(loaded.value(), dataset, search_param, recall);
                    }
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Serialize File", "[ft][serialize][ivf]", TestIVFSerialize)

static void
TestIVFClone(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto index = input.Create();

                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestClone(index, dataset, search_param);
                    vsag::Options::Instance().set_block_size_limit(origin_size);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Clone", "[ft][clone][ivf]", TestIVFClone)

static void
TestIVFRandomAllocator(const fixtures::IVFResourcePtr& resource) {
    constexpr uint32_t allocator_seed = 1544291908U;
    constexpr int bucket_count = 1;
    constexpr uint64_t block_size_bytes = 2ULL * 1024 * 1024;
    fixtures::RandomAllocator allocator(allocator_seed);
    CAPTURE(allocator_seed);
    for (const auto& metric : resource->metric_types) {
        for (const auto dim : resource->dims) {
            // Keep one attempt per original matrix lane; this case uses the default trainer.
            for (const auto& training_lane : resource->train_types) {
                for (const auto& [quantizer, recall] : resource->test_cases) {
                    CAPTURE(metric, dim, training_lane, quantizer);
                    const fixtures::BlockSizeLimitGuard block_size(block_size_bytes);
                    const auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
                        metric, dim, quantizer, bucket_count);
                    auto created = vsag::Factory::CreateIndex(
                        fixtures::IVFTestIndex::name, params, &allocator);
                    if (not created.has_value()) {
                        REQUIRE(created.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                        continue;
                    }
                    const auto& index = created.value();
                    const auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric);
                    const auto& base = dataset->base_;
                    const auto rows = [&](int64_t first, int64_t count) {
                        return vsag::Dataset::Make()
                            ->Dim(dim)
                            ->NumElements(count)
                            ->Ids(base->GetIds() + first)
                            ->Paths(base->GetPaths() + first)
                            ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
                            ->Owner(false);
                    };
                    const auto count = base->GetNumElements();
                    const auto halfway = count / 2;
                    const auto built = index->Build(rows(0, halfway));
                    if (not built.has_value()) {
                        REQUIRE(built.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                        continue;
                    }
                    REQUIRE(index->GetNumElements() == halfway);
                    for (int64_t row = halfway; row < count; ++row) {
                        const auto added = index->Add(rows(row, 1));
                        if (not added.has_value()) {
                            REQUIRE(added.error().type == vsag::ErrorType::NO_ENOUGH_MEMORY);
                            break;
                        }
                        REQUIRE(added.value().empty());
                        REQUIRE(index->GetNumElements() == row + 1);
                    }
                }
            }
        }
    }

    // The seeded fault run may never reach Add. Exercise it with a recording
    // allocator that does not inject failures, independently of that sequence.
    constexpr int64_t dim = 16;
    constexpr int64_t count = 64;
    constexpr int64_t halfway = count / 2;
    constexpr auto metric = "l2";
    const fixtures::BlockSizeLimitGuard block_size(block_size_bytes);
    fixtures::MemoryRecordAllocator recording;
    const auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, count, metric);
    const auto& base = dataset->base_;
    const auto rows = [&](int64_t first, int64_t size) {
        return vsag::Dataset::Make()
            ->Dim(dim)
            ->NumElements(size)
            ->Ids(base->GetIds() + first)
            ->Paths(base->GetPaths() + first)
            ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
            ->Owner(false);
    };
    {
        const auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
            metric, dim, "fp32", bucket_count);
        auto control = vsag::Factory::CreateIndex(fixtures::IVFTestIndex::name, params, &recording);
        REQUIRE(control.has_value());
        REQUIRE(control.value()->Build(rows(0, halfway)).has_value());
        REQUIRE(control.value()->GetNumElements() == halfway);
        const auto added = control.value()->Add(rows(halfway, count - halfway));
        REQUIRE(added.has_value());
        REQUIRE(added.value().empty());
        REQUIRE(control.value()->GetNumElements() == count);
        REQUIRE(control.value()->CheckIdExist(base->GetIds()[count - 1]));
        REQUIRE(recording.GetCurrentMemory() > 0);
    }
    REQUIRE(recording.GetCurrentMemory() == 0);
}

IVF_PR_DAILY_CASE("IVF Build & ContinueAdd Test With Random Allocator",
                  "[ft][build][concurrent][ivf]",
                  TestIVFRandomAllocator)

static void
TestIVFEstimateMemoryAndGetMemoryUsage(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    constexpr uint64_t estimate_count = 1000;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, estimate_count};
                    const auto param = input.BuildParameters();
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestEstimateMemory(IVFTestIndex::name, param, dataset);
                    IVFTestIndex::TestGetMemoryUsage(IVFTestIndex::name, param, dataset);
                }
            }
        }
    }
}

TEST_CASE("(PR) IVF Estimate Memory And Get Memory Usage", "[ft][memory][ivf][pr]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(true);
    TestIVFEstimateMemoryAndGetMemoryUsage(resource);
}

TEST_CASE("(Daily) IVF Estimate Memory", "[ft][memory][ivf][daily]") {
    auto test_index = std::make_shared<fixtures::IVFTestIndex>();
    auto resource = test_index->GetResource(false);
    TestIVFEstimateMemoryAndGetMemoryUsage(resource);
}

static void
TestIVFBuildMultiBucketsPerData(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    const IVFDenseBuildInput input{
                        metric_type, dim, train_type, base_quantization_str, resource->base_count};
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, input.ScanBuckets(200));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto index = input.Create(
                        /*residual=*/false, /*build_threads=*/1, /*buckets_per_data=*/2);
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build Multi Buckets Per Data",
                  "[ft][build][ivf]",
                  TestIVFBuildMultiBucketsPerData)

static void
TestIVFGNOIMIBuild(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    constexpr int partition_count = 20;
                    const IVFDenseBuildInput input{metric_type,
                                                   dim,
                                                   train_type,
                                                   base_quantization_str,
                                                   resource->base_count,
                                                   partition_count * partition_count};
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, input.ScanBuckets(350));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto param =
                        IVFTestIndex::GenerateGNOIMIBuildParametersString(metric_type,
                                                                          dim,
                                                                          base_quantization_str,
                                                                          partition_count,
                                                                          partition_count,
                                                                          train_type,
                                                                          false,
                                                                          1);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF GNO-IMI Build", "[ft][build][ivf]", TestIVFGNOIMIBuild)

static void
TestIVFGNOIMIBuildWithResidual(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    constexpr auto size = 1024 * 1024 * 2;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    if (base_quantization_str == "sq8_uniform,fp32") {
                        continue;  // sq8_uniform reduce recall when using residual in
                                   // GNO-IMI
                    }
                    constexpr int partition_count = 20;
                    const IVFDenseBuildInput input{metric_type,
                                                   dim,
                                                   train_type,
                                                   base_quantization_str,
                                                   resource->base_count,
                                                   partition_count * partition_count};
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, input.ScanBuckets(400));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    const BlockSizeLimitGuard block_size(size);
                    auto param =
                        IVFTestIndex::GenerateGNOIMIBuildParametersString(metric_type,
                                                                          dim,
                                                                          base_quantization_str,
                                                                          partition_count,
                                                                          partition_count,
                                                                          train_type,
                                                                          true,
                                                                          1);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = input.MakeDataset();
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF GNO-IMI Build with Residual",
                  "[ft][build][ivf]",
                  TestIVFGNOIMIBuildWithResidual)

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Search Disable Bucket Scan",
                             "[ft][search][ivf][pr]") {
    constexpr auto dim = 32;
    constexpr auto buckets_count = 10;
    constexpr auto scan_buckets_count = 3;
    constexpr int64_t topk = 1;
    const auto routing_parameters = [](int count, bool disable_bucket_scan) {
        nlohmann::json params{{"ivf", {{"scan_buckets_count", count}}}};
        if (disable_bucket_scan) {
            params["ivf"]["disable_bucket_scan"] = true;
        }
        return params.dump();
    };
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, "l2");
    std::vector<float> query_vector(dataset->base_->GetFloat32Vectors(),
                                    dataset->base_->GetFloat32Vectors() + dim);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);

    auto check_bucket_result = [](const vsag::DatasetPtr& result,
                                  int64_t num_queries,
                                  int64_t buckets_per_query,
                                  int64_t max_bucket_id) {
        REQUIRE(result->GetNumElements() == num_queries);
        REQUIRE(result->GetDim() == buckets_per_query);
        REQUIRE(result->GetDistances() != nullptr);
        for (int64_t q = 0; q < num_queries; ++q) {
            int valid = 0;
            for (int64_t b = 0; b < buckets_per_query; ++b) {
                auto idx = q * buckets_per_query + b;
                auto id = result->GetIds()[idx];
                if (id >= 0) {
                    REQUIRE(id < max_bucket_id);
                    REQUIRE(std::isfinite(result->GetDistances()[idx]));
                    ++valid;
                }
            }
            REQUIRE(valid > 0);
        }
    };

    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", buckets_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto normal_result =
        index->KnnSearch(query, topk, routing_parameters(scan_buckets_count, false));
    REQUIRE(normal_result.has_value());
    REQUIRE(normal_result.value()->GetDistances() != nullptr);

    const auto route_params = routing_parameters(scan_buckets_count, true);
    auto knn_result = index->KnnSearch(query, topk, route_params);
    REQUIRE(knn_result.has_value());
    check_bucket_result(knn_result.value(), 1, scan_buckets_count, buckets_count);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    request.params_str_ = route_params;
    auto request_result = index->SearchWithRequest(request);
    REQUIRE(request_result.has_value());
    check_bucket_result(request_result.value(), 1, scan_buckets_count, buckets_count);

    constexpr auto gno_imi_first_order_bucket_count = 4;
    constexpr auto gno_imi_second_order_bucket_count = 4;
    auto gno_imi_param = IVFTestIndex::GenerateGNOIMIBuildParametersString(
        "l2", dim, "fp32", gno_imi_first_order_bucket_count, gno_imi_second_order_bucket_count);
    auto gno_imi_index = TestIndex::TestFactory(IVFTestIndex::name, gno_imi_param, true);
    TestIndex::TestBuildIndex(gno_imi_index, dataset, true);

    constexpr auto gno_scan = 20;
    auto gno_request = request;
    gno_request.params_str_ = routing_parameters(gno_scan, true);
    auto gno_imi_result = gno_imi_index->SearchWithRequest(gno_request);
    REQUIRE(gno_imi_result.has_value());
    check_bucket_result(gno_imi_result.value(),
                        1,
                        gno_scan,
                        gno_imi_first_order_bucket_count * gno_imi_second_order_bucket_count);

    SECTION("batch queries") {
        constexpr int64_t query_count = 3;
        std::vector<float> batch(dim * query_count);
        for (int64_t row = 0; row < query_count; ++row) {
            std::copy(query_vector.begin(), query_vector.end(), batch.data() + row * dim);
        }
        auto batch_query = vsag::Dataset::Make();
        batch_query->NumElements(query_count)->Dim(dim)->Float32Vectors(batch.data())->Owner(false);
        auto batch_req = request;
        batch_req.query_ = batch_query;
        auto batch_result = index->SearchWithRequest(batch_req);
        REQUIRE(batch_result.has_value());
        check_bucket_result(batch_result.value(), query_count, scan_buckets_count, buckets_count);
    }

    SECTION("reject zero queries") {
        auto zero_query = vsag::Dataset::Make();
        zero_query->NumElements(0)->Dim(dim)->Owner(false);
        auto bad_request = request;
        bad_request.query_ = zero_query;
        auto bad_result = index->SearchWithRequest(bad_request);
        REQUIRE_FALSE(bad_result.has_value());
    }

    SECTION("reject null float32 vectors") {
        auto null_query = vsag::Dataset::Make();
        null_query->NumElements(1)->Dim(dim)->Owner(false);
        auto null_request = request;
        null_request.query_ = null_query;
        auto null_result = index->SearchWithRequest(null_request);
        REQUIRE_FALSE(null_result.has_value());
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Custom Batch Distance",
                             "[ft][search][ivf][pr]") {
    constexpr int64_t dim = 16;
    constexpr int64_t count = 200;
    constexpr uint64_t batch_size = 7;
    constexpr int bucket_count = 4;
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", bucket_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    TestIndex::TestBuildIndex(index, dataset, true);

    std::atomic<uint64_t> largest_batch{0};
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    const auto all_buckets = nlohmann::json{{"ivf", {{"scan_buckets_count", bucket_count}}}};
    request.params_str_ = all_buckets.dump();
    request.distance_batch_size_ = batch_size;
    request.distance_batch_func_ = [&largest_batch](
                                       const int64_t* ids, uint64_t size, float* distances) {
        auto previous = largest_batch.load();
        while (previous < size and not largest_batch.compare_exchange_weak(previous, size)) {
        }
        for (uint64_t i = 0; i < size; ++i) {
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == request.topk_);
    REQUIRE(largest_batch.load() > 0);
    REQUIRE(largest_batch.load() <= batch_size);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["routing"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["unknown"].GetUint64() > 0);
    REQUIRE_FALSE(statistics["complete"].GetBool());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] ==
                static_cast<float>(result.value()->GetIds()[i]));
    }

    auto threshold_request = request;
    threshold_request.threshold_ = -1.0F;
    auto threshold_result = index->SearchWithRequest(threshold_request);
    REQUIRE(threshold_result.has_value());
    REQUIRE(threshold_result.value()->GetDim() == 0);

    auto range_request = request;
    range_request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    auto range_result = index->SearchWithRequest(range_request);
    REQUIRE_FALSE(range_result.has_value());
    REQUIRE(range_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto invalid_batch_request = request;
    invalid_batch_request.distance_batch_size_ = 0;
    auto invalid_batch_result = index->SearchWithRequest(invalid_batch_request);
    REQUIRE_FALSE(invalid_batch_result.has_value());
    REQUIRE(invalid_batch_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto route_params = all_buckets;
    route_params["ivf"]["disable_bucket_scan"] = true;
    auto route_only_request = request;
    route_only_request.params_str_ = route_params.dump();
    auto route_only_result = index->SearchWithRequest(route_only_request);
    REQUIRE_FALSE(route_only_result.has_value());
    REQUIRE(route_only_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    auto parallel_params = all_buckets;
    parallel_params["ivf"]["parallelism"] = 2;
    auto parallel_request = request;
    parallel_request.params_str_ = parallel_params.dump();
    auto parallel_result = index->SearchWithRequest(parallel_request);
    REQUIRE(parallel_result.has_value());
    REQUIRE(parallel_result.value()->GetDim() == result.value()->GetDim());
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(parallel_result.value()->GetIds()[i] == result.value()->GetIds()[i]);
        REQUIRE(parallel_result.value()->GetDistances()[i] == result.value()->GetDistances()[i]);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder applies threshold to exact distances",
                             "[ft][search][ivf][threshold][pr]") {
    constexpr int64_t dim = 16;
    constexpr int bucket_count = 10;
    constexpr int64_t topk = 2;
    constexpr float exact_threshold = 0.0F;
    constexpr float permissive_threshold = 1e9F;
    auto param =
        IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "sq8,fp32", bucket_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    const auto search_params =
        nlohmann::json{{"ivf", {{"scan_buckets_count", bucket_count}, {"factor", 4.0}}}};
    const auto with_threshold = [&](float threshold) {
        auto params = search_params;
        params["threshold"] = threshold;
        return params.dump();
    };
    auto result = index->KnnSearch(query, topk, with_threshold(exact_threshold));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() >= 1);
    REQUIRE(result.value()->GetDim() <= topk);
    REQUIRE(result.value()->GetIds()[0] == dataset->base_->GetIds()[0]);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] <= exact_threshold);
        if (i > 0) {
            REQUIRE(result.value()->GetDistances()[i - 1] <= result.value()->GetDistances()[i]);
        }
    }

    vsag::SearchRequest reasoning_request;
    reasoning_request.query_ = query;
    reasoning_request.topk_ = topk;
    reasoning_request.params_str_ = search_params.dump();
    reasoning_request.threshold_ = -1.0F;
    reasoning_request.expected_labels_ = {dataset->base_->GetIds()[0]};
    auto reasoning_result = index->SearchWithRequest(reasoning_request);
    REQUIRE(reasoning_result.has_value());
    REQUIRE(reasoning_result.value()->GetDim() == 0);
    REQUIRE(reasoning_result.value()->GetReasoning().find("0/1 expected labels found") !=
            std::string::npos);

    auto post_filter_baseline = index->KnnSearch(query, topk, with_threshold(permissive_threshold));
    REQUIRE(post_filter_baseline.has_value());
    REQUIRE(post_filter_baseline.value()->GetDim() == topk);
    reasoning_request.threshold_ = permissive_threshold;
    reasoning_request.expected_labels_ = {post_filter_baseline.value()->GetIds()[1]};
    auto post_filter_reasoning = index->SearchWithRequest(reasoning_request);
    REQUIRE(post_filter_reasoning.has_value());
    REQUIRE(post_filter_reasoning.value()->GetReasoning().find("1/1 expected labels found") !=
            std::string::npos);
}

namespace {

struct IVFNonFiniteThresholdInput {
    static constexpr int64_t dim = 1;
    static constexpr int bucket_count = 1;

    vsag::IndexPtr
    Build(const std::string& quantizer) const {
        const auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
            "ip", dim, quantizer, bucket_count, "random");
        auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
        auto base = vsag::Dataset::Make()
                        ->NumElements(ids.size())
                        ->Dim(dim)
                        ->Ids(ids.data())
                        ->Float32Vectors(vectors.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).has_value());
        return index;
    }

    vsag::DatasetPtr
    Query() const {
        return vsag::Dataset::Make()
            ->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(vectors.data())
            ->Owner(false);
    }

    std::string
    SearchParameters(std::optional<float> factor = std::nullopt) const {
        nlohmann::json params{{"ivf", {{"scan_buckets_count", bucket_count}}}, {"threshold", 1.0F}};
        if (factor.has_value()) {
            params["ivf"]["factor"] = *factor;
        }
        return params.dump();
    }

    const std::array<float, 2> vectors{std::numeric_limits<float>::max(), 0.0F};
    const std::array<int64_t, 2> ids{10, 20};
};

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF threshold filters before top-k selection",
                             "[ft][search][ivf][threshold][nonfinite][pr]") {
    const IVFNonFiniteThresholdInput input;
    auto index = input.Build("fp32");
    auto result = index->KnnSearch(input.Query(), 1, input.SearchParameters());
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder filters non-finite exact distances before selection",
                             "[ft][search][ivf][reorder][threshold][nonfinite][pr]") {
    const IVFNonFiniteThresholdInput input;
    auto index = input.Build("sq8,fp32");
    auto result = index->KnnSearch(input.Query(), 1, input.SearchParameters(2.0F));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder filters non-finite approximate distances before capping",
                             "[ft][search][ivf][reorder][threshold][nonfinite][pr]") {
    const IVFNonFiniteThresholdInput input;
    auto index = input.Build("fp32,fp32");
    auto result = index->KnnSearch(input.Query(), 1, input.SearchParameters(1.0F));
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

// RejectAllFilter for testing empty results
class RejectAllFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t) const override {
        return false;
    }
    bool
    CheckValid(const char*) const override {
        return false;
    }
};

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF request filter flag contract",
                             "[ft][ivf][reasoning][filter_contract][pr]") {
    auto param = GenerateIVFBuildParametersString("l2", 1, "fp32", 1, "random");
    auto index = TestFactory(IVFTestIndex::name, param, true);
    std::vector<float> vectors = {0.0F, 1.0F};
    std::vector<int64_t> labels = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(labels.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);

    const auto mode = GENERATE(vsag::SearchMode::KNN_SEARCH, vsag::SearchMode::RANGE_SEARCH);
    const bool has_filter = GENERATE(false, true);
    const bool enable_filter = GENERATE(false, true);
    CAPTURE(mode, has_filter, enable_filter);
    vsag::FilterPtr filter = has_filter ? std::make_shared<RejectAllFilter>() : nullptr;
    vsag::SearchRequest request;
    request.query_ = query;
    request.mode_ = mode;
    request.topk_ = 2;
    request.radius_ = 2.0F;
    request.limited_size_ = 2;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";
    request.filter_ = filter;
    request.enable_filter_ = enable_filter;
    request.expected_labels_ = labels;
    const bool filter_active = has_filter && enable_filter;
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    const auto report = vsag::JsonType::Parse(result.value()->GetReasoning());
    CHECK(report["meta"]["filter_active"].GetBool() == filter_active);
    CHECK(report["meta"]["search_mode"].GetString() ==
          (mode == vsag::SearchMode::KNN_SEARCH ? "knn" : "range"));
    CHECK(report["expected_analysis"]["summary"].GetString() ==
          (filter_active ? "0/2 expected labels found, 2 missed"
                         : "2/2 expected labels found, 0 missed"));
    REQUIRE(result.value()->GetDim() == (filter_active ? 0 : 2));
    if (not filter_active) {
        REQUIRE(result.value()->GetIds()[0] == labels[0]);
        REQUIRE(result.value()->GetIds()[1] == labels[1]);
    }

    // Legacy APIs accept a filter without a separate enable flag.
    auto legacy = mode == vsag::SearchMode::KNN_SEARCH
                      ? index->KnnSearch(query, 2, request.params_str_, filter)
                      : index->RangeSearch(query, 2.0F, request.params_str_, filter, 2);
    REQUIRE(legacy.has_value());
    REQUIRE(legacy.value()->GetDim() == (has_filter ? 0 : 2));
    if (not has_filter) {
        REQUIRE(legacy.value()->GetIds()[0] == labels[0]);
        REQUIRE(legacy.value()->GetIds()[1] == labels[1]);
    }
}

namespace {
struct IVFReasoningInput {
    static constexpr int64_t dim = 32;
    static constexpr uint64_t base_count = 200;
    static constexpr int bucket_count = 10;
    static constexpr int64_t topk = 5;
    static constexpr auto metric = "l2";

    std::string
    BuildParameters(const std::string& quantizer = "fp32") const {
        return fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
            metric, dim, quantizer, bucket_count);
    }

    vsag::SearchRequest
    Request() const {
        vsag::SearchRequest request;
        request.topk_ = topk;
        request.params_str_ = fmt::format(fixtures::search_param_tmp, bucket_count);
        request.query_ = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(dim)
                             ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                             ->Owner(false);
        return request;
    }

    const fixtures::TestDatasetPtr dataset =
        fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
};
}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Basic",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    auto req = input.Request();
    req.expected_labels_ = {input.dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(result.value()->GetReasoning().find("bucket_selection") != std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Found Target",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    // First search to find a result.
    auto req_no_reasoning = input.Request();

    auto result_no_reasoning = index->SearchWithRequest(req_no_reasoning);
    REQUIRE(result_no_reasoning.has_value());
    REQUIRE(result_no_reasoning.value()->GetDim() > 0);

    auto found_label = result_no_reasoning.value()->GetIds()[0];

    // Now search with reasoning for that label
    auto req = req_no_reasoning;
    req.expected_labels_ = {found_label};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") != std::string::npos);
    SECTION("Range reasoning metadata matches request") {
        req.mode_ = vsag::SearchMode::RANGE_SEARCH;
        req.radius_ = 100.0F;
        req.limited_size_ = 10;
        auto range_result = index->SearchWithRequest(req);
        REQUIRE(range_result.has_value());
        REQUIRE(range_result.value()->GetDim() > 0);
        auto report = vsag::JsonType::Parse(range_result.value()->GetReasoning());
        REQUIRE(report["meta"]["search_mode"].GetString() == "range");
        REQUIRE(report["meta"]["topk"].GetInt() == -1);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Request Allocator",
                             "[ft][ivf][reasoning][allocator][pr]") {
    class CountingAllocator : public fixtures::MemoryRecordAllocator {
    public:
        void*
        Allocate(uint64_t size) override {
            ++allocation_calls;
            return MemoryRecordAllocator::Allocate(size);
        }
        void*
        Reallocate(void* ptr, uint64_t size) override {
            ++allocation_calls;
            return MemoryRecordAllocator::Reallocate(ptr, size);
        }
        std::atomic<uint64_t> allocation_calls{0};
    } index_allocator;

    const auto quantization = GENERATE("fp32", "sq8,fp32");
    const IVFReasoningInput input;
    constexpr auto count = IVFReasoningInput::base_count;
    auto param = input.BuildParameters(quantization);
    auto created = vsag::Factory::CreateIndex("ivf", param, &index_allocator);
    REQUIRE(created.has_value());
    auto index = created.value();
    TestBuildIndex(index, input.dataset, true);

    auto request = input.Request();
    request.mode_ = GENERATE(vsag::SearchMode::KNN_SEARCH, vsag::SearchMode::RANGE_SEARCH);
    request.radius_ = 100.0F;
    request.limited_size_ = 5;
    auto baseline = index->SearchWithRequest(request);
    REQUIRE(baseline.has_value());
    REQUIRE(baseline.value()->GetDim() == 5);

    uint64_t single_label_index_calls = 0;
    uint64_t single_label_request_peak = 0;
    for (bool all_labels : {false, true}) {
        CAPTURE(all_labels, quantization, request.mode_);
        request.expected_labels_ = {baseline.value()->GetIds()[0]};
        if (all_labels) {
            request.expected_labels_.assign(input.dataset->base_->GetIds(),
                                            input.dataset->base_->GetIds() + count);
        }
        fixtures::MemoryRecordAllocator request_allocator;
        request.search_allocator_ = &request_allocator;
        const auto index_calls_before = index_allocator.allocation_calls.load();
        const auto index_memory_before = index_allocator.GetCurrentMemory();
        {
            auto result = index->SearchWithRequest(request);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == baseline.value()->GetDim());
            REQUIRE(result.value()->GetNumElements() == baseline.value()->GetNumElements());
            for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
                REQUIRE(result.value()->GetIds()[i] == baseline.value()->GetIds()[i]);
                REQUIRE(result.value()->GetDistances()[i] == baseline.value()->GetDistances()[i]);
            }
            auto report = vsag::JsonType::Parse(result.value()->GetReasoning());
            const auto found = all_labels ? 5 : 1;
            const auto expected = all_labels ? count : 1;
            REQUIRE(
                report["expected_analysis"]["summary"].GetString() ==
                fmt::format(
                    "{}/{} expected labels found, {} missed", found, expected, expected - found));
            // Dataset destruction, not manual buffer frees, must return request memory.
            REQUIRE(request_allocator.GetCurrentMemory() >=
                    result.value()->GetDim() * (sizeof(int64_t) + sizeof(float)));
        }
        REQUIRE(request_allocator.GetCurrentMemory() == 0);
        REQUIRE(index_allocator.GetCurrentMemory() == index_memory_before);
        const auto index_calls = index_allocator.allocation_calls - index_calls_before;
        if (all_labels) {
            REQUIRE(request_allocator.GetMemoryPeak() > single_label_request_peak);
            // IVF still uses index-allocated search/computer scratch. Its allocation count
            // must not grow with expected labels on an otherwise identical search path.
            REQUIRE(index_calls == single_label_index_calls);
        } else {
            single_label_index_calls = index_calls;
            single_label_request_peak = request_allocator.GetMemoryPeak();
        }
        request.search_allocator_ = nullptr;
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Empty Labels No Overhead",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    auto req = input.Request();
    req.expected_labels_ = {};  // empty

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    // Empty expected_labels means no reasoning report
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning With Filter All",
                             "[ft][ivf][reasoning][pr]") {
    const IVFReasoningInput input;
    auto index = TestIndex::TestFactory(IVFTestIndex::name, input.BuildParameters(), true);
    TestIndex::TestBuildIndex(index, input.dataset, true);

    auto req = input.Request();
    req.expected_labels_ = {input.dataset->base_->GetIds()[0]};
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<RejectAllFilter>();

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
}

namespace {

std::string
QuantizedScanAllBuckets(int bucket_count, int rerank_factor = 0, int parallelism = 0) {
    nlohmann::json settings{{"scan_buckets_count", bucket_count}};
    if (rerank_factor != 0) {
        settings["factor"] = rerank_factor;
    }
    if (parallelism != 0) {
        settings["parallelism"] = parallelism;
    }
    return nlohmann::json{{"ivf", settings}}.dump();
}

vsag::DatasetPtr
BorrowQuantizedRows(const vsag::DatasetPtr& base, int64_t first, int64_t count) {
    const auto dim = base->GetDim();
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(dim)
        ->Ids(base->GetIds() + first)
        ->Float32Vectors(base->GetFloat32Vectors() + first * dim)
        ->Owner(false);
}

}  // namespace

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ split storage build search and serialization",
                             "[ft][ivf][rabitq_split]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    constexpr int bucket_count = 16;
    constexpr int rerank_factor = 2;
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const int64_t filter_bits = GENERATE(1, 2, 3);
    const int64_t supplement_bits = 8 - filter_bits;
    auto params = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "block_memory_io",
            "base_supplement_io_type": "async_io",
            "base_file_path": "{}",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": {},
            "rabitq_bits_per_dim_precise": {},
            "use_reorder": true,
            "use_residual": true,
            "ivf_train_type": "random",
            "train_sample_count": {},
            "thread_count": 4
        }}
    }})",
                              metric,
                              dim,
                              bucket_count,
                              fixtures::IVFTestIndex::dir.GenerateRandomFile(),
                              filter_bits,
                              supplement_bits,
                              base_count);
    CAPTURE(metric, filter_bits, supplement_bits);

    auto index = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(index.has_value());
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    REQUIRE(index.value()->Build(dataset->base_).has_value());
    REQUIRE(index.value()->GetMemoryUsage() > 0);

    auto query = fixtures::get_one_query(dataset->query_, 0);
    const auto existing_id = dataset->base_->GetIds()[0];
    auto approximate_distance =
        index.value()->CalcDistanceById(query->GetFloat32Vectors(), existing_id, false);
    auto precise_distance =
        index.value()->CalcDistanceById(query->GetFloat32Vectors(), existing_id, true);
    REQUIRE(approximate_distance.has_value());
    REQUIRE(precise_distance.has_value());
    REQUIRE(std::isfinite(approximate_distance.value()));
    REQUIRE(std::isfinite(precise_distance.value()));
    if (metric == "l2") {
        const float exact_distance = vsag::FP32ComputeL2Sqr(
            query->GetFloat32Vectors(), dataset->base_->GetFloat32Vectors(), dim);
        REQUIRE(std::abs(precise_distance.value() - exact_distance) <
                std::max(1.0F, exact_distance) * 0.2F);
    }
    std::array<int64_t, 2> distance_ids{existing_id, -1};
    auto batch_distances = index.value()->CalcDistancesById(
        query->GetFloat32Vectors(), distance_ids.data(), distance_ids.size(), true);
    REQUIRE(batch_distances.has_value());
    REQUIRE(std::abs(batch_distances.value()->GetDistances()[0] - precise_distance.value()) <
            1e-6F);
    REQUIRE(std::isnan(batch_distances.value()->GetDistances()[1]));
    REQUIRE(batch_distances.value()->GetValids() != nullptr);
    REQUIRE(batch_distances.value()->GetValids()[0]);
    REQUIRE_FALSE(batch_distances.value()->GetValids()[1]);

    constexpr int64_t topk = 10;
    const auto search_param = QuantizedScanAllBuckets(bucket_count, rerank_factor, 2);
    auto result = index.value()->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetNumElements() == 1);
    REQUIRE(result.value()->GetDim() == topk);
    for (int64_t i = 0; i < topk; ++i) {
        REQUIRE(std::isfinite(result.value()->GetDistances()[i]));
    }
    if (metric == "l2") {
        const float recall =
            fixtures::TestIndex::TestKnnSearch(index.value(), dataset, search_param, 0.15F, true);
        REQUIRE(recall > 0.15F);
    }

    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    const auto filter_count = statistics["rabitq_filter_count"].GetUint64();
    const auto full_count = statistics["rabitq_full_count"].GetUint64();
    const auto reorder_count = statistics["reorder_distance_count"].GetUint64();
    const auto inner_product_count = statistics["rabitq_reorder_hint_full_count"].GetUint64();
    REQUIRE(filter_count > 0);
    REQUIRE(full_count >= reorder_count);
    REQUIRE(reorder_count == rerank_factor * topk);
    REQUIRE(statistics["reorder_candidate_count"].GetUint64() == reorder_count);
    REQUIRE(inner_product_count == reorder_count);
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() == filter_count);
    REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() == reorder_count);
    REQUIRE(statistics["distance_evaluations_by_backend"]["rabitq"].GetUint64() > 0);

    auto serialized = index.value()->Serialize();
    REQUIRE(serialized.has_value());
    auto restored = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(restored.has_value());
    REQUIRE(restored.value()->Deserialize(serialized.value()).has_value());
    auto restored_result = restored.value()->KnnSearch(query, topk, search_param);
    REQUIRE(restored_result.has_value());
    REQUIRE(restored_result.value()->GetDim() == topk);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ split storage concurrent add",
                             "[ft][ivf][rabitq_split][concurrent]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    constexpr int bucket_count = 16;
    constexpr int64_t topk = 10;
    constexpr auto metric = "l2";
    auto build_config = nlohmann::json::parse(R"({
        "dtype": "float32",
        "index_param": {
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "memory_io",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 1,
            "rabitq_bits_per_dim_precise": 5,
            "use_reorder": true,
            "use_residual": false,
            "ivf_train_type": "random"
        }
    })");
    build_config["metric_type"] = metric;
    build_config["dim"] = dim;
    build_config["index_param"]["buckets_count"] = bucket_count;
    build_config["index_param"]["train_sample_count"] = base_count;
    const auto params = build_config.dump();

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    fixtures::TestIndex::TestConcurrentAdd(index, dataset, true);
    REQUIRE(index->GetNumElements() == base_count);

    const auto search_param = QuantizedScanAllBuckets(bucket_count, 2);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ optimized Build supports following Add",
                             "[ft][ivf][rabitq_split][optimized_build]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    constexpr int bucket_count = 16;
    constexpr int64_t topk = 10;
    constexpr auto metric = "l2";
    constexpr int64_t initial_count = base_count / 2;
    auto build_config = nlohmann::json::parse(R"({
        "dtype": "float32",
        "index_param": {
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "memory_io",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 2,
            "rabitq_bits_per_dim_precise": 6,
            "fast_encode_rabitq": true,
            "fast_encode_rabitq_rounds": 12,
            "use_reorder": true,
            "use_residual": true,
            "ivf_train_type": "random",
            "thread_count": 4
        }
    })");
    build_config["metric_type"] = metric;
    build_config["dim"] = dim;
    build_config["index_param"]["buckets_count"] = bucket_count;
    build_config["index_param"]["train_sample_count"] = base_count;
    const auto params = build_config.dump();

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto initial = BorrowQuantizedRows(dataset->base_, 0, initial_count);
    auto added = BorrowQuantizedRows(dataset->base_, initial_count, base_count - initial_count);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    REQUIRE(index->Build(initial).has_value());
    REQUIRE(index->Add(added).has_value());
    REQUIRE(index->GetNumElements() == base_count);

    const auto search_param = QuantizedScanAllBuckets(bucket_count, 2, 2);
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, topk, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);

    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    fixtures::TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

TEST_CASE("IVF SAQ build add and serialization preserve search results", "[ft][ivf][SAQ]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 640;
    constexpr int64_t initial_count = 512;
    constexpr int bucket_count = 4;
    constexpr int64_t k = 8;
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const bool use_residual = GENERATE(false, true);
    INFO("metric=" << metric << ", use_residual=" << use_residual);
    auto params = nlohmann::json::parse(R"({
        "dtype": "float32",
        "index_param": {
            "base_quantization_type": "saq",
            "saq_avg_bits": 4,
            "saq_random_rotation": true,
            "ivf_train_type": "random",
            "use_reorder": false,
            "thread_count": 1
        }
    })");
    params["metric_type"] = metric;
    params["dim"] = dim;
    params["index_param"]["buckets_count"] = bucket_count;
    params["index_param"]["train_sample_count"] = initial_count;
    params["index_param"]["use_residual"] = use_residual;
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto initial = BorrowQuantizedRows(dataset->base_, 0, initial_count);
    auto added = BorrowQuantizedRows(dataset->base_, initial_count, base_count - initial_count);
    auto created = vsag::Factory::CreateIndex("ivf", params.dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    auto built = index->Build(initial);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    auto inserted = index->Add(added);
    REQUIRE(inserted.has_value());
    REQUIRE(inserted.value().empty());
    REQUIRE(index->GetNumElements() == base_count);

    auto binary = index->Serialize();
    REQUIRE(binary.has_value());
    auto restored_result = vsag::Factory::CreateIndex("ivf", params.dump());
    REQUIRE(restored_result.has_value());
    auto restored = restored_result.value();
    REQUIRE(restored->Deserialize(binary.value()).has_value());
    REQUIRE(restored->GetNumElements() == base_count);

    const auto search_param = QuantizedScanAllBuckets(bucket_count);
    for (int64_t query_id = 0; query_id < 3; ++query_id) {
        auto query = fixtures::get_one_query(dataset->query_, query_id);
        auto before = index->KnnSearch(query, k, search_param);
        auto after = restored->KnnSearch(query, k, search_param);
        REQUIRE(before.has_value());
        REQUIRE(after.has_value());
        REQUIRE(before.value()->GetDim() == k);
        REQUIRE(after.value()->GetDim() == k);
        for (int64_t i = 0; i < k; ++i) {
            REQUIRE(after.value()->GetIds()[i] == before.value()->GetIds()[i]);
            REQUIRE(std::isfinite(before.value()->GetDistances()[i]));
            REQUIRE(std::isfinite(after.value()->GetDistances()[i]));
            REQUIRE(std::abs(after.value()->GetDistances()[i] -
                             before.value()->GetDistances()[i]) <= 1e-6F);
        }
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Build With E-Means Training",
                             "[ft][ivf][pr]") {
    constexpr int64_t dim = 64;
    constexpr uint64_t base_count = 2048;
    constexpr int bucket_count = 32;
    std::string param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "e_means",
            "e_means_epochs": 3,
            "train_sample_count": {}
        }}
    }}
    )",
                                    dim,
                                    bucket_count,
                                    base_count);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    fixtures::TestIndex::TestBuildIndex(index, dataset, true);

    auto serialize_result = index->Serialize();
    REQUIRE(serialize_result.has_value());
    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(restored->Deserialize(serialize_result.value()).has_value());

    auto search_param = fmt::format(fixtures::search_param_tmp, bucket_count);
    fixtures::IVFTestIndex::TestGeneral(restored, dataset, search_param, 0.90F);
}

TEST_CASE("IVF kmedoids rejects unsupported index configurations", "[ft][ivf][kmedoids][pr]") {
    const bool gno_imi = GENERATE(false, true);
    auto build = nlohmann::json::parse(
        fixtures::IVFTestIndex::GenerateIVFBuildParametersString("l2", 4, "fp32", 4, "kmedoids"));
    if (gno_imi) {
        build["index_param"]["partition_strategy_type"] = "gno_imi";
    } else {
        build["dtype"] = "float16";
    }
    const auto index = vsag::Factory::CreateIndex("ivf", build.dump());
    REQUIRE_FALSE(index.has_value());
    REQUIRE(index.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    REQUIRE(index.error().message.find(
                gno_imi ? "kmedoids is only supported with partition_strategy_type ivf"
                        : "kmedoids requires float32 data") != std::string::npos);
}

TEST_CASE("IVF medoid callback routes on real document IDs", "[ft][search][ivf][kmedoids][pr]") {
    const bool kmedoids = GENERATE(false, true);
    const bool route_graph = GENERATE(false, true);
    CAPTURE(kmedoids, route_graph);
    // Four duplicated, well-separated vectors. Sampling 512 of 516 rows must retain all groups.
    constexpr int64_t dim = 4;
    constexpr int64_t count = 516;
    constexpr int64_t per_bucket = count / 4;
    constexpr uint64_t candidate_batches = (per_bucket + 2) / 3;
    std::array<float, count * dim> vectors{};
    std::array<int64_t, count> labels{};
    for (int64_t i = 0; i < count; ++i) {
        vectors[i * dim] = static_cast<float>(i / per_bucket * 100);
        labels[i] = 1103 + i * 17;
    }
    auto group = [&](int64_t label) { return (label - labels.front()) / (17 * per_bucket); };
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Ids(labels.data())
        ->Owner(false);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    auto build = nlohmann::json::parse(fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", 4, kmedoids ? "kmedoids" : "kmeans", false, 1, false, 1, 512));
    build["index_param"]["use_route_graph"] = route_graph;
    auto create = [&] { return fixtures::TestIndex::TestFactory("ivf", build.dump(), true); };
    auto index = create();
    REQUIRE(index->Build(base).has_value());

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 4;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";
    request.distance_batch_size_ = 3;
    auto vector_result = index->SearchWithRequest(request);
    REQUIRE(vector_result.has_value());
    REQUIRE(vector_result.value()->GetDim() == 4);
    REQUIRE(group(vector_result.value()->GetIds()[0]) == 0);
    std::vector<std::vector<int64_t>> batches;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        batches.emplace_back(ids, ids + n);
        for (uint64_t i = 0; i < n; ++i) {
            scores[i] = -static_cast<float>(ids[i]);
        }
    };
    auto check = [&](const vsag::IndexPtr& candidate) {
        batches.clear();
        const auto result = candidate->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 4);
        REQUIRE(group(result.value()->GetIds()[0]) == (kmedoids ? 3 : 0));
        REQUIRE(result.value()->GetDistances()[0] ==
                -static_cast<float>(result.value()->GetIds()[0]));
        REQUIRE(batches.size() == candidate_batches + (kmedoids ? 2 : 0));
        for (const auto& batch : batches) {
            REQUIRE(batch.size() <= 3);
            for (auto id : batch) {
                REQUIRE(std::find(labels.begin(), labels.end(), id) != labels.end());
            }
        }
    };
    check(index);
    if (kmedoids) {
        REQUIRE(batches[0].size() == 3);
        REQUIRE(batches[1].size() == 1);
        auto medoids = batches[0];
        medoids.push_back(batches[1][0]);
        std::array<int, 4> num_per_group{};
        for (auto id : medoids) {
            ++num_per_group.at(group(id));
        }
        REQUIRE(
            std::all_of(num_per_group.begin(), num_per_group.end(), [](int n) { return n == 1; }));
        const auto binary = index->Serialize();
        REQUIRE(binary.has_value());
        auto loaded = create();
        REQUIRE(loaded->Deserialize(binary.value()).has_value());
        check(loaded);
        REQUIRE(batches[0] == std::vector<int64_t>(medoids.begin(), medoids.begin() + 3));
        REQUIRE(batches[1][0] == medoids.back());

        std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
        REQUIRE(index->SerializeStreaming(stream).has_value());
        stream.seekg(0);
        auto streamed = create();
        REQUIRE(streamed->DeserializeStreaming(stream).has_value());
        check(streamed);

        const auto anchor = medoids.front();
        REQUIRE_FALSE(loaded->UpdateId(anchor, -42).has_value());
        REQUIRE_FALSE(loaded->Remove(anchor).has_value());
        REQUIRE(loaded->GetNumElements() == count);

        batches.clear();
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            batches.emplace_back(ids, ids + n);
            std::fill_n(scores, n, 0.0F);
        };
        auto tied = loaded->SearchWithRequest(request);
        REQUIRE(tied.has_value());
        REQUIRE(tied.value()->GetDim() == 4);
        REQUIRE(group(tied.value()->GetIds()[0]) == group(anchor));
        request.distance_batch_func_ = [](const int64_t*, uint64_t n, float* scores) {
            std::fill_n(scores, n, std::numeric_limits<float>::infinity());
        };
        REQUIRE_FALSE(loaded->SearchWithRequest(request).has_value());

        batches.clear();
        request.params_str_ = R"({"ivf":{"scan_buckets_count":1,"timeout_ms":30}})";
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            batches.emplace_back(ids, ids + n);
            std::fill_n(scores, n, 0.0F);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        };
        const auto timed_out = loaded->SearchWithRequest(request);
        REQUIRE(timed_out.has_value());
        REQUIRE(timed_out.value()->GetDim() == 0);
        // Either the first callback consumed the budget or it elapsed before routing started.
        REQUIRE(batches.size() <= 1);
        request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";

        const auto non_medoid = std::find_if(labels.begin(), labels.end(), [&](int64_t id) {
            return std::find(medoids.begin(), medoids.end(), id) == medoids.end();
        });
        REQUIRE(non_medoid != labels.end());
        constexpr int64_t renamed_id = -42;
        const auto renamed = loaded->UpdateId(*non_medoid, renamed_id);
        REQUIRE(renamed.has_value());
        REQUIRE(renamed.value());
        REQUIRE_FALSE(loaded->CheckIdExist(*non_medoid));
        REQUIRE(loaded->CheckIdExist(renamed_id));
        const auto removed = loaded->Remove(renamed_id);
        REQUIRE(removed.has_value());
        REQUIRE(removed.value() == 1);
        REQUIRE_FALSE(loaded->CheckIdExist(renamed_id));
        REQUIRE(loaded->GetNumElements() == count - 1);
    }

    batches.clear();
    request.bucket_ids_ = {{0}};
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        batches.emplace_back(ids, ids + n);
        std::fill_n(scores, n, 0.0F);
    };
    auto explicit_result = index->SearchWithRequest(request);
    REQUIRE(explicit_result.has_value());
    REQUIRE(explicit_result.value()->GetDim() == 4);
    REQUIRE(batches.size() == candidate_batches);
}
