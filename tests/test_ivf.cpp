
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
#include <sstream>
#include <stdexcept>
#include <thread>

#include "allocator/memory_record_allocator.h"
#include "framework/test_budget_context.h"
#include "functest.h"
#include "simd/fp32_simd.h"
#include "storage/serialization_tags.h"
#include "storage/serialization_template_test.h"
#include "storage/streaming_serialization_test_utils.h"
#include "test_index.h"
#include "vsag/engine.h"
namespace fixtures {

class IVFTestResource {
public:
    std::vector<int> dims;
    std::vector<std::pair<std::string, float>> test_cases;
    std::vector<std::string> metric_types;
    std::vector<std::string> train_types;
    uint64_t base_count;
};
using IVFResourcePtr = std::shared_ptr<IVFTestResource>;

class IVFTestIndex : public fixtures::TestIndex {
public:
    static std::string
    GenerateIVFBuildParametersString(const std::string& metric_type,
                                     int64_t dim,
                                     const std::string& quantization_str = "sq8",
                                     int buckets_count = 210,
                                     const std::string& train_type = "kmeans",
                                     bool use_residual = false,
                                     int buckets_per_data = 1,
                                     bool use_attr_filter = false,
                                     int thread_count = 1,
                                     int64_t sample_count = 10000L);

    static IVFResourcePtr
    GetResource(bool sample = true);

    static std::string
    GenerateGNOIMIBuildParametersString(const std::string& metric_type,
                                        int64_t dim,
                                        const std::string& quantization_str = "sq8",
                                        int first_order_buckets_count = 15,
                                        int second_order_buckets_count = 15,
                                        const std::string& train_type = "kmeans",
                                        bool use_residual = false,
                                        int buckets_per_data = 1,
                                        int thread_count = 1);
    static void
    TestGeneral(const IndexPtr& index,
                const TestDatasetPtr& dataset,
                const std::string& search_param,
                float recall);

    static TestDatasetPool pool;

    static fixtures::TempDir dir;

    static const std::string name;

    constexpr static uint64_t base_count = 800;

    static const std::vector<std::pair<std::string, float>> all_test_cases;
};

using IVFTestIndexPtr = std::shared_ptr<IVFTestIndex>;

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

std::string
GenerateBucketPreciseParameters(const std::string& precise_io_type = "block_memory_io",
                                const std::string& precise_file_path = "",
                                int thread_count = 1,
                                bool enable_read_cache = false) {
    auto params = nlohmann::json::parse(IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 16, "sq8,fp32", 16, "random", false, 1, false, thread_count));
    params["index_param"]["precise_codes_layout"] = "bucket";
    params["index_param"]["precise_io_type"] = precise_io_type;
    params["index_param"]["precise_file_path"] = precise_file_path;
    if (enable_read_cache) {
        params["index_param"]["precise_enable_read_cache"] = true;
        // BucketDataCell divides the cache budget across the 16 buckets. Allocate
        // one 128-KiB cache page per bucket so this case exercises the read-cache
        // path.
        params["index_param"]["precise_cache_total_size"] = 16 * 128 * 1024;
    }
    return params.dump();
}

std::string
GeneratePreciseParameters(const std::string& precise_codes_layout) {
    if (precise_codes_layout == "bucket") {
        return GenerateBucketPreciseParameters();
    }
    return IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 16, "sq8,fp32", 16, "random", false, 1, false, 1);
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
                request.query_ = dataset->query_;
                auto raw_num = dataset->query_->GetNumElements();
                dataset->query_->NumElements(10);
                INFO(index->AnalyzeIndexBySearch(request));
                request.params_str_ = "default";
                const auto default_analysis =
                    vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
                REQUIRE(default_analysis["_analysis"]["analysis_type"].GetString() == "search");
                REQUIRE(default_analysis["_analysis"]["sample_count"].GetInt() == 10);
                dataset->query_->NumElements(raw_num);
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

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF streaming compatibility",
                             "[ft][serialize][streaming][ivf]") {
    auto origin_size = vsag::Options::Instance().block_size_limit();
    vsag::Options::Instance().set_block_size_limit(1024 * 1024 * 2);

    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", 16, "sq8,fp32", 32, "random");
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(16, 200, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();
    const auto search_param = fmt::format(search_param_tmp, 32);

    SECTION("skips unknown non-critical block") {
        auto mutated = InsertUnknownStreamingBlock(bytes, false);
        auto restored = TestIndex::TestFactory(IVFTestIndex::name, param, true);
        std::stringstream deserialize_stream(mutated);
        REQUIRE(restored->DeserializeStreaming(deserialize_stream).has_value());
        IVFTestIndex::TestGeneral(restored, dataset, search_param, 0.70F);

        std::stringstream load_stream(mutated);
        auto loaded = vsag::Index::Load(load_stream, "{}");
        REQUIRE(loaded.has_value());
        IVFTestIndex::TestGeneral(loaded.value(), dataset, search_param, 0.70F);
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

    vsag::Options::Instance().set_block_size_limit(origin_size);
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
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 128;
    constexpr int64_t buckets_count = 16;
    const auto precise_io_type = GENERATE("block_memory_io", "buffer_io");
    const bool enable_read_cache = precise_io_type == std::string("buffer_io");
    INFO(fmt::format("precise_io_type: {}", precise_io_type));
    INFO(fmt::format("enable_read_cache: {}", enable_read_cache));

    const auto precise_file_path =
        precise_io_type == std::string("buffer_io") ? dir.GenerateRandomFile(false) : std::string();
    const auto params =
        GenerateBucketPreciseParameters(precise_io_type, precise_file_path, 1, enable_read_cache);
    const auto search_param = fmt::format(search_param_tmp, buckets_count);
    auto dataset = pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto index = TestFactory(name, params, true);

    constexpr int64_t first_batch_count = base_count / 2;
    auto first_batch = vsag::Dataset::Make()
                           ->NumElements(first_batch_count)
                           ->Dim(dim)
                           ->Ids(dataset->base_->GetIds())
                           ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                           ->Owner(false);
    auto second_batch =
        vsag::Dataset::Make()
            ->NumElements(base_count - first_batch_count)
            ->Dim(dim)
            ->Ids(dataset->base_->GetIds() + first_batch_count)
            ->Float32Vectors(dataset->base_->GetFloat32Vectors() + first_batch_count * dim)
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
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 128;
    constexpr int64_t buckets_count = 16;
    const auto params = GenerateBucketPreciseParameters("block_memory_io", "", 4);
    const auto search_param = fmt::format(search_param_tmp, buckets_count);
    auto dataset = pool.GetDatasetAndCreate(dim, base_count, "l2");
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
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 128;
    constexpr int64_t buckets_count = 16;
    constexpr int64_t query_id = 3;
    constexpr int64_t batch_count = 8;
    constexpr uint64_t precise_cache_total_size = 16ULL * 128 * 1024;
    const auto precise_codes_layout = GENERATE(std::string("flat"), std::string("bucket"));
    const bool enable_read_cache = GENERATE(false, true);
    CAPTURE(precise_codes_layout);
    CAPTURE(enable_read_cache);

    const auto params = GeneratePreciseParameters(precise_codes_layout);
    const auto search_param = fmt::format(search_param_tmp, buckets_count);
    auto dataset = pool.GetDatasetAndCreate(dim, base_count, "l2");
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
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors() + query_id * dim)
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
    auto dataset = pool.GetDatasetAndCreate(16, 128, "l2");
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
    const auto params = GenerateIVFBuildParametersString("l2", 16, "sq8", 16, "random");
    auto dataset = pool.GetDatasetAndCreate(16, 128, "l2");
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
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 128;
    const auto precise_file_path = dir.GenerateRandomFile(false);
    const auto params = GenerateBucketPreciseParameters("buffer_io", precise_file_path);
    auto dataset = pool.GetDatasetAndCreate(dim, base_count, "l2");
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
        const auto search_param = fmt::format(search_param_tmp, 16);
        CheckBucketPreciseIndex(restored, dataset, search_param);
        TestBatchCalcDistanceById(restored, dataset, 2e-6F, true);
    }

    const auto search_param = fmt::format(search_param_tmp, 16);
    CheckBucketPreciseIndex(index, dataset, search_param);
    TestBatchCalcDistanceById(index, dataset, 2e-6F, true);
}

TEST_CASE_PERSISTENT_FIXTURE(IVFTestIndex,
                             "IVF bucket precise merge",
                             "[ft][ivf][reorder][merge][pr]") {
    BlockSizeLimitGuard block_size_limit_guard(2ULL * 1024 * 1024);
    constexpr int64_t dim = 16;
    constexpr int64_t base_count = 128;
    constexpr int64_t buckets_count = 16;
    const auto params = GenerateBucketPreciseParameters();
    const auto search_param = fmt::format(search_param_tmp, buckets_count);
    auto dataset = pool.GetDatasetAndCreate(dim, base_count, "l2");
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
    auto dim = 64;
    auto precise_file_path = fixtures::IVFTestIndex::dir.GenerateRandomFile(false);
    std::string param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "buckets_count": 32,
            "base_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "random",
            "train_sample_count": 512,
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
                                    precise_file_path);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, 512, "l2");
    fixtures::TestIndex::TestBuildIndex(index, dataset, true);

    auto serialize_result = index->Serialize();
    REQUIRE(serialize_result.has_value());

    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(restored->Deserialize(serialize_result.value()).has_value());

    auto search_param = fmt::format(fixtures::search_param_tmp, 32);
    fixtures::IVFTestIndex::TestGeneral(restored, dataset, search_param, 0.90F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RabitQ base quantization",
                             "[ft][ivf][rabitq]") {
    constexpr const char* params_template = R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {{
            "buckets_count": 32,
            "base_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 8,
            "fast_encode_rabitq": {},
            "fast_encode_rabitq_rounds": 6,
            "use_reorder": {},
            "precise_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "random",
            "train_sample_count": 512
        }}
    }}
    )";

    auto fast_encode = GENERATE(false, true);
    auto use_reorder = GENERATE(false, true);
    auto params = fmt::format(params_template, fast_encode, use_reorder);
    CAPTURE(fast_encode, use_reorder);

    SECTION(use_reorder ? "with fp32 reorder" : "without reorder") {
        auto index = vsag::Factory::CreateIndex("ivf", params);
        REQUIRE(index.has_value());
        REQUIRE(index.value()->GetIndexType() == vsag::IndexType::IVF);

        auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(64, 512, "l2");
        auto build_result = index.value()->Build(dataset->base_);
        REQUIRE(build_result.has_value());

        constexpr int64_t topk = 10;
        auto query = fixtures::get_one_query(dataset->query_, 0);
        auto search_result =
            index.value()->KnnSearch(query, topk, R"({"ivf":{"scan_buckets_count":32}})");
        REQUIRE(search_result.has_value());
        REQUIRE(search_result.value()->GetDim() == topk);
        REQUIRE(search_result.value()->GetNumElements() == query->GetNumElements());
    }
}

static void
TestIVFBuildAndContinueAdd(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(resource,
                   resource->test_cases,
                   [&](const auto& metric_type,
                       int64_t dim,
                       const auto& train_type,
                       const auto& base_quantization_str,
                       float recall) {
                       RunWithGeneratedBlockSizeLimit([&] {
                           const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                           const auto search_param =
                               fmt::format(fixtures::search_param_tmp, std::max(250, count));
                           auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                               metric_type, dim, base_quantization_str, 300, train_type);
                           auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
                           auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                               dim, resource->base_count, metric_type);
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
    ForEachIVFCase(resource,
                   tmp_test_cases,
                   [&](const auto& metric_type,
                       int64_t dim,
                       const auto& train_type,
                       const auto& base_quantization_str,
                       float recall) {
                       RunWithGeneratedBlockSizeLimit([&] {
                           const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                           const auto search_param =
                               fmt::format(fixtures::search_param_tmp, std::max(250, count));
                           auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                               metric_type, dim, base_quantization_str, 300, train_type, true);
                           auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                           auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                               dim, resource->base_count, metric_type);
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
                const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                    metric_type, dim, base_quantization_str, 300, train_type, false, 1, false, 3);
                auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                auto dataset =
                    IVFTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
                IVFTestIndex::TestBuildIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    for (auto search_thread_count : search_threads_counts) {
                        auto search_param = fmt::format(
                            search_param_tmp2, std::max(200, count), search_thread_count);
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
    ForEachIVFCase(
        resource,
        resource->test_cases,
        [base_count](const auto& metric_type,
                     auto dim,
                     const auto& train_type,
                     const auto& base_quantization_str,
                     auto recall) {
            const auto build_param = IVFTestIndex::GenerateIVFBuildParametersString(
                metric_type, dim, base_quantization_str, 210, train_type);
            auto index = TestIndex::TestFactory(IVFTestIndex::name, build_param, true);
            auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric_type);
            TestIndex::TestBuildIndex(index, dataset, true);

            auto query = get_one_query(dataset->query_, 0);
            const auto missing_id = fixtures::get_missing_id(dataset->base_);
            auto distance = index->CalcDistanceById(query->GetFloat32Vectors(), missing_id);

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
    auto origin_size = vsag::Options::Instance().block_size_limit();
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
                    auto count = std::min(300, static_cast<int32_t>(dim / 4));
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    auto search_thread_count = GENERATE(1, 3);
                    auto search_param =
                        fmt::format(search_param_tmp2, std::max(200, count), search_thread_count);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param =
                        IVFTestIndex::GenerateIVFBuildParametersString(metric_type,
                                                                       dim,
                                                                       base_quantization_str,
                                                                       300,
                                                                       train_type,
                                                                       false,
                                                                       1,
                                                                       false,
                                                                       3);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestSearchOvertime(index, dataset, search_param);
                    vsag::Options::Instance().set_block_size_limit(origin_size);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Search Overtime", "[ft][search][ivf]", TestIVFSearchOvertime)

static void
TestIVFSearchDisableReorder(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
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
                auto base_quantization_str = "sq4_uniform,fp32";
                float recall_with_reorder = 0.89F;
                float recall_without_reorder = 0.55F;
                auto count = std::min(300, static_cast<int32_t>(dim / 4));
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
                vsag::Options::Instance().set_block_size_limit(size);
                auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                    metric_type, dim, base_quantization_str, 300, train_type, false, 1, false, 3);
                auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                auto dataset =
                    IVFTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
                IVFTestIndex::TestBuildIndex(index, dataset, true);
                auto recall_result_with_reorder = TestIndex::TestKnnSearch(
                    index,
                    dataset,
                    fmt::format(search_param_tmp_disable_reorder, std::max(200, count), true),
                    recall_with_reorder,
                    true);
                auto recall_result_without_reorder = TestIndex::TestKnnSearch(
                    index,
                    dataset,
                    fmt::format(search_param_tmp_disable_reorder, std::max(200, count), false),
                    recall_without_reorder,
                    true);
                auto search_param_with_reorder =
                    fmt::format(search_param_tmp_disable_reorder, std::max(200, count), true);
                auto search_param_without_reorder =
                    fmt::format(search_param_tmp_disable_reorder, std::max(200, count), false);
                REQUIRE(recall_result_with_reorder > recall_result_without_reorder);
                RequireRangeSearchDisableReorderChangesResult(
                    index, dataset, search_param_with_reorder, search_param_without_reorder);
                vsag::Options::Instance().set_block_size_limit(origin_size);
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Search Disable Reorder", "[ft][search][ivf]", TestIVFSearchDisableReorder)

static void
TestIVFBuildWithLargeK(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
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
                    auto search_param = fmt::format(fixtures::search_param_tmp, 400);
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));

                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                        metric_type, dim, base_quantization_str, 1000, train_type);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 3000, metric_type);
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                    vsag::Options::Instance().set_block_size_limit(origin_size);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build With Large K", "[ft][build][ivf]", TestIVFBuildWithLargeK)

static void
TestIVFMarkRemove(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(resource,
                   resource->test_cases,
                   [&](const auto& metric_type,
                       int64_t dim,
                       const auto& train_type,
                       const auto& base_quantization_str,
                       float recall) {
                       RunWithGeneratedBlockSizeLimit([&] {
                           const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                           const auto search_param =
                               fmt::format(fixtures::search_param_tmp, std::max(250, count));
                           auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                               metric_type, dim, base_quantization_str, 300, train_type);
                           auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
                           auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                               dim, resource->base_count, metric_type);
                           TestIndex::TestMarkRemoveIndex(index, dataset, search_param, true);
                           IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                       });
                   });
}

IVF_PR_DAILY_CASE("IVF Mark Remove", "[ft][remove][ivf]", TestIVFMarkRemove)

static void
TestIVFWithAttr(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    constexpr auto size = 1024 * 1024 * 2;
    bool use_attribute_filter = true;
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
                    auto count = std::min(300, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(200, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param =
                        IVFTestIndex::GenerateIVFBuildParametersString(metric_type,
                                                                       dim,
                                                                       base_quantization_str,
                                                                       300,
                                                                       train_type,
                                                                       false,
                                                                       1,
                                                                       use_attribute_filter,
                                                                       thread_count);
                    auto index1 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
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
                    vsag::Options::Instance().set_block_size_limit(origin_size);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build With Attribute", "[ft][filter_search][ivf][build]", TestIVFWithAttr)

static void
TestIVFExportModel(const fixtures::IVFResourcePtr& resource) {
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
                    auto count = std::min(300, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(200, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                        metric_type, dim, base_quantization_str, 300, train_type);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto index2 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);

                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    IVFTestIndex::TestExportModel(index, index2, dataset, search_param);

                    vsag::Options::Instance().set_block_size_limit(origin_size);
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
    ForEachIVFCase(resource,
                   resource->test_cases,
                   [&](const auto& metric_type,
                       int64_t dim,
                       const auto& train_type,
                       const auto& base_quantization_str,
                       float recall) {
                       RunWithGeneratedBlockSizeLimit([&] {
                           const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                           const auto search_param =
                               fmt::format(fixtures::search_param_tmp, std::max(200, count));
                           auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                               metric_type, dim, base_quantization_str, 300, train_type);
                           auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                           auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                               dim, resource->base_count, metric_type);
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
                const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, std::max(200, count));
                auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                    metric_type, dim, base_quantization_str, 300, train_type);
                auto model = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                auto dataset =
                    IVFTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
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
                const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, std::max(200, count));
                auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                    metric_type, dim, base_quantization_str, 300, train_type, false, 2);
                auto model = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                auto dataset =
                    IVFTestIndex::pool.GetDatasetAndCreate(dim, resource->base_count, metric_type);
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
    ForEachIVFCase(resource,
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
                           const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                           const auto search_param =
                               fmt::format(fixtures::search_param_tmp, std::max(200, count));
                           auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                               metric_type, dim, base_quantization_str, 300, train_type);
                           auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                           auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                               dim, resource->base_count, metric_type);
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
                const auto count = std::min(300, static_cast<int32_t>(dim / 4));
                const auto search_param =
                    fmt::format(fixtures::search_param_tmp, std::max(200, count));
                auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                    metric_type, dim, base_quantization_str, 300, train_type);
                auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);

                if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_FILE) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_FILE)) {
                        auto index2 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                        IVFTestIndex::TestSerializeFile(index, index2, dataset, search_param, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_BINARY_SET) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_BINARY_SET)) {
                        auto index2 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                        IVFTestIndex::TestSerializeBinarySet(
                            index, index2, dataset, search_param, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_FILE) and
                        index->CheckFeature(vsag::SUPPORT_DESERIALIZE_READER_SET)) {
                        auto index2 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                        IVFTestIndex::TestSerializeReaderSet(
                            index, index2, dataset, search_param, IVFTestIndex::name, true);
                    }
                    if (index->CheckFeature(vsag::SUPPORT_SERIALIZE_WRITE_FUNC)) {
                        auto index2 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                        IVFTestIndex::TestSerializeWriteFunc(
                            index, index2, dataset, search_param, true);
                    }
                    {
                        auto index2 = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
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
                    auto count = std::min(300, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(200, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                        metric_type, dim, base_quantization_str, 300, train_type);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);

                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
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
    auto allocator = std::make_shared<fixtures::RandomAllocator>(allocator_seed);
    INFO(fmt::format("allocator_seed: {}", allocator_seed));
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
                    auto count = std::min(300, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(200, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                        metric_type, dim, base_quantization_str, 1);
                    auto index =
                        vsag::Factory::CreateIndex(IVFTestIndex::name, param, allocator.get());
                    if (not index.has_value()) {
                        continue;
                    }
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
                    IVFTestIndex::TestContinueAddIgnoreRequire(index.value(), dataset);
                    vsag::Options::Instance().set_block_size_limit(origin_size);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF Build & ContinueAdd Test With Random Allocator",
                  "[ft][build][concurrent][ivf]",
                  TestIVFRandomAllocator)

static void
TestIVFEstimateMemoryAndGetMemoryUsage(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    auto origin_size = vsag::Options::Instance().block_size_limit();
    constexpr auto size = 1024 * 1024 * 2;
    uint64_t estimate_count = 1000;

    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (train_type == "kmeans") {
                        recall *= 0.8F;  // Kmeans may not achieve high recall in random datasets
                    }
                    auto count = std::min(300, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(200, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                        metric_type, dim, base_quantization_str, 300, train_type);
                    auto dataset =
                        IVFTestIndex::pool.GetDatasetAndCreate(dim, estimate_count, metric_type);
                    IVFTestIndex::TestEstimateMemory(IVFTestIndex::name, param, dataset);
                    IVFTestIndex::TestGetMemoryUsage(IVFTestIndex::name, param, dataset);
                    vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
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
                    auto count = std::min(300, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(200, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateIVFBuildParametersString(
                        metric_type, dim, base_quantization_str, 300, train_type, false, 2);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                    vsag::Options::Instance().set_block_size_limit(origin_size);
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
    auto origin_size = vsag::Options::Instance().block_size_limit();
    constexpr auto size = 1024 * 1024 * 2;
    for (auto metric_type : resource->metric_types) {
        for (auto dim : resource->dims) {
            for (auto train_type : resource->train_types) {
                for (auto [base_quantization_str, recall] : resource->test_cases) {
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    auto count = std::min(400, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(350, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateGNOIMIBuildParametersString(
                        metric_type, dim, base_quantization_str, 20, 20, train_type, false, 1);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                    vsag::Options::Instance().set_block_size_limit(origin_size);
                }
            }
        }
    }
}

IVF_PR_DAILY_CASE("IVF GNO-IMI Build", "[ft][build][ivf]", TestIVFGNOIMIBuild)

static void
TestIVFGNOIMIBuildWithResidual(const fixtures::IVFResourcePtr& resource) {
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
                    if (base_quantization_str == "fp16") {
                        recall *= (1 - dim / 8192.0F);
                    }
                    if (base_quantization_str == "sq8_uniform,fp32") {
                        continue;  // sq8_uniform reduce recall when using residual in
                                   // GNO-IMI
                    }
                    auto count = std::min(400, static_cast<int32_t>(dim / 4));
                    auto search_param =
                        fmt::format(fixtures::search_param_tmp, std::max(400, count));
                    INFO(
                        fmt::format("metric_type: {}, dim: {}, base_quantization_str: {}, "
                                    "train_type: {}, recall: {}",
                                    metric_type,
                                    dim,
                                    base_quantization_str,
                                    train_type,
                                    recall));
                    vsag::Options::Instance().set_block_size_limit(size);
                    auto param = IVFTestIndex::GenerateGNOIMIBuildParametersString(
                        metric_type, dim, base_quantization_str, 20, 20, train_type, true, 1);
                    auto index = IVFTestIndex::TestFactory(IVFTestIndex::name, param, true);
                    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(
                        dim, resource->base_count, metric_type);
                    IVFTestIndex::TestBuildIndex(index, dataset, true);
                    if (index->CheckFeature(vsag::SUPPORT_BUILD)) {
                        IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                    }
                    vsag::Options::Instance().set_block_size_limit(origin_size);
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

    auto normal_result = index->KnnSearch(query, 1, R"({"ivf":{"scan_buckets_count":3}})");
    REQUIRE(normal_result.has_value());
    REQUIRE(normal_result.value()->GetDistances() != nullptr);

    const auto route_params = R"({"ivf":{"scan_buckets_count":3,"disable_bucket_scan":true}})";
    auto knn_result = index->KnnSearch(query, 1, route_params);
    REQUIRE(knn_result.has_value());
    check_bucket_result(knn_result.value(), 1, scan_buckets_count, buckets_count);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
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
    request.params_str_ = R"({"ivf":{"scan_buckets_count":20,"disable_bucket_scan":true}})";
    auto gno_imi_result = gno_imi_index->SearchWithRequest(request);
    REQUIRE(gno_imi_result.has_value());
    check_bucket_result(gno_imi_result.value(),
                        1,
                        gno_scan,
                        gno_imi_first_order_bucket_count * gno_imi_second_order_bucket_count);

    SECTION("batch queries") {
        std::vector<float> batch(dim * 3);
        std::memcpy(batch.data(), query_vector.data(), dim * sizeof(float));
        std::memcpy(batch.data() + dim, query_vector.data(), dim * sizeof(float));
        std::memcpy(batch.data() + 2 * dim, query_vector.data(), dim * sizeof(float));
        auto batch_query = vsag::Dataset::Make();
        batch_query->NumElements(3)->Dim(dim)->Float32Vectors(batch.data())->Owner(false);
        vsag::SearchRequest batch_req;
        batch_req.query_ = batch_query;
        batch_req.topk_ = 1;
        batch_req.params_str_ = route_params;
        auto batch_result = index->SearchWithRequest(batch_req);
        REQUIRE(batch_result.has_value());
        check_bucket_result(batch_result.value(), 3, scan_buckets_count, buckets_count);
    }

    SECTION("reject zero queries") {
        auto zero_query = vsag::Dataset::Make();
        zero_query->NumElements(0)->Dim(dim)->Owner(false);
        vsag::SearchRequest bad_request;
        bad_request.query_ = zero_query;
        bad_request.topk_ = 1;
        bad_request.params_str_ = route_params;
        auto bad_result = index->SearchWithRequest(bad_request);
        REQUIRE_FALSE(bad_result.has_value());
    }

    SECTION("reject null float32 vectors") {
        auto null_query = vsag::Dataset::Make();
        null_query->NumElements(1)->Dim(dim)->Owner(false);
        vsag::SearchRequest null_request;
        null_request.query_ = null_query;
        null_request.topk_ = 1;
        null_request.params_str_ = route_params;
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
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, count, "l2");
    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", 4);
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
    request.params_str_ = R"({"ivf":{"scan_buckets_count":4}})";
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

    request.threshold_ = -1.0F;
    auto threshold_result = index->SearchWithRequest(request);
    REQUIRE(threshold_result.has_value());
    REQUIRE(threshold_result.value()->GetDim() == 0);
    request.threshold_.reset();

    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    auto range_result = index->SearchWithRequest(request);
    REQUIRE_FALSE(range_result.has_value());
    REQUIRE(range_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.distance_batch_size_ = 0;
    auto invalid_batch_result = index->SearchWithRequest(request);
    REQUIRE_FALSE(invalid_batch_result.has_value());
    REQUIRE(invalid_batch_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.distance_batch_size_ = batch_size;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":4,"disable_bucket_scan":true}})";
    auto route_only_result = index->SearchWithRequest(request);
    REQUIRE_FALSE(route_only_result.has_value());
    REQUIRE(route_only_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);

    request.params_str_ = R"({"ivf":{"scan_buckets_count":4,"parallelism":2}})";
    auto parallel_result = index->SearchWithRequest(request);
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
    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "sq8,fp32", 10);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, "l2");
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    auto result = index->KnnSearch(
        query, 2, R"({"ivf":{"scan_buckets_count":10,"factor":4.0},"threshold":0.0})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() >= 1);
    REQUIRE(result.value()->GetDim() <= 2);
    REQUIRE(result.value()->GetIds()[0] == dataset->base_->GetIds()[0]);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetDistances()[i] <= 0.0F);
        if (i > 0) {
            REQUIRE(result.value()->GetDistances()[i - 1] <= result.value()->GetDistances()[i]);
        }
    }

    vsag::SearchRequest reasoning_request;
    reasoning_request.query_ = query;
    reasoning_request.topk_ = 2;
    reasoning_request.params_str_ = R"({"ivf":{"scan_buckets_count":10,"factor":4.0}})";
    reasoning_request.threshold_ = -1.0F;
    reasoning_request.expected_labels_ = {dataset->base_->GetIds()[0]};
    auto reasoning_result = index->SearchWithRequest(reasoning_request);
    REQUIRE(reasoning_result.has_value());
    REQUIRE(reasoning_result.value()->GetDim() == 0);
    REQUIRE(reasoning_result.value()->GetReasoning().find("0/1 expected labels found") !=
            std::string::npos);

    auto post_filter_baseline = index->KnnSearch(
        query, 2, R"({"ivf":{"scan_buckets_count":10,"factor":4.0},"threshold":1e9})");
    REQUIRE(post_filter_baseline.has_value());
    REQUIRE(post_filter_baseline.value()->GetDim() == 2);
    reasoning_request.threshold_ = 1e9F;
    reasoning_request.expected_labels_ = {post_filter_baseline.value()->GetIds()[1]};
    auto post_filter_reasoning = index->SearchWithRequest(reasoning_request);
    REQUIRE(post_filter_reasoning.has_value());
    REQUIRE(post_filter_reasoning.value()->GetReasoning().find("1/1 expected labels found") !=
            std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF threshold filters before top-k selection",
                             "[ft][search][ivf][threshold][nonfinite][pr]") {
    auto param = IVFTestIndex::GenerateIVFBuildParametersString("ip", 1, "fp32", 1, "random");
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(query, 1, R"({"ivf":{"scan_buckets_count":1},"threshold":1.0})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder filters non-finite exact distances before selection",
                             "[ft][search][ivf][reorder][threshold][nonfinite][pr]") {
    auto param = IVFTestIndex::GenerateIVFBuildParametersString("ip", 1, "sq8,fp32", 1, "random");
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, 1, R"({"ivf":{"scan_buckets_count":1,"factor":2.0},"threshold":1.0})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF reorder filters non-finite approximate distances before capping",
                             "[ft][search][ivf][reorder][threshold][nonfinite][pr]") {
    auto param = IVFTestIndex::GenerateIVFBuildParametersString("ip", 1, "fp32,fp32", 1, "random");
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, 1, R"({"ivf":{"scan_buckets_count":1,"factor":1.0},"threshold":1.0})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

class AllowEveryFourthLabelFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t label) const override {
        return (label >> 16) % 4 == 0;
    }
};

TEST_CASE("IVF custom distance applies general filtering after attribute callback",
          "[ft][search][ivf][attribute][pr]") {
    constexpr int64_t dim = 4;
    constexpr int64_t count = 12;
    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count * dim]{};
    auto* labels = new int64_t[count];
    auto* attribute_sets = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i << 16;
        auto* attribute = new vsag::AttributeValue<std::string>();
        attribute->name_ = "group";
        attribute->GetValue() = {i % 2 == 0 ? "callback" : "excluded"};
        attribute_sets[i].attrs_.push_back(attribute);
    }
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attribute_sets)
        ->Owner(true);

    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", 1, "kmeans", false, 1, true);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(index->Build(base).has_value());

    std::vector<int64_t> callback_labels;
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors)->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<AllowEveryFourthLabelFilter>();
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.distance_batch_size_ = 2;
    request.distance_batch_func_ = [&callback_labels](
                                       const int64_t* ids, uint64_t size, float* distances) {
        callback_labels.insert(callback_labels.end(), ids, ids + size);
        for (uint64_t i = 0; i < size; ++i) {
            distances[i] = static_cast<float>(ids[i]);
        }
    };

    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(callback_labels.size() == 6);
    for (int64_t i = 0; i < count; ++i) {
        const auto found = std::find(callback_labels.begin(), callback_labels.end(), labels[i]);
        REQUIRE((found != callback_labels.end()) == (i % 2 == 0));
    }
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < result.value()->GetDim(); ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[i * 4]);
        REQUIRE(result.value()->GetDistances()[i] == static_cast<float>(labels[i * 4]));
    }
}

namespace {
class CountingCustomDistanceFilter : public vsag::Filter {
public:
    bool
    CheckValid(int64_t label) const override {
        calls.fetch_add(1);
        return (label >> 16) % 4 == 0;
    }
    mutable std::atomic<uint64_t> calls{0};
};
}  // namespace

TEST_CASE("IVF custom distance parallel attribute and post filtering",
          "[ft][search][ivf][attribute][custom_parallel][pr]") {
    const auto buckets_per_data = GENERATE(1, 2);
    constexpr int64_t count = 256;
    constexpr int64_t dim = 4;
    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count * dim];
    auto* labels = new int64_t[count];
    auto* attrs = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i << 16;
        for (int64_t j = 0; j < dim; ++j) {
            vectors[i * dim + j] = static_cast<float>((i * (j + 1)) % 37);
        }
        auto* attr = new vsag::AttributeValue<std::string>();
        attr->name_ = "group";
        attr->GetValue() = {i % 2 == 0 ? "callback" : "excluded"};
        attrs[i].attrs_.push_back(attr);
    }
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attrs)
        ->Owner(true);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", 8, "random", false, buckets_per_data, true, 4);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors)->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    request.distance_batch_size_ = 7;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    auto filter = std::make_shared<CountingCustomDistanceFilter>();
    request.filter_ = filter;
    request.enable_filter_ = true;
    for (const auto parallelism : {1, 4}) {
        CAPTURE(buckets_per_data, parallelism);
        std::mutex mutex;
        std::condition_variable cv;
        uint64_t entered = 0;
        bool overlapped = false;
        std::vector<int64_t> seen;
        filter->calls.store(0);
        request.params_str_ =
            fmt::format(R"({{"ivf":{{"scan_buckets_count":8,"parallelism":{}}}}})", parallelism);
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
            std::unique_lock<std::mutex> lock(mutex);
            ++entered;
            cv.notify_all();
            if (parallelism > 1 and entered == 1) {
                overlapped =
                    cv.wait_for(lock, std::chrono::seconds(5), [&] { return entered > 1; });
            }
            seen.insert(seen.end(), ids, ids + size);
            for (uint64_t i = 0; i < size; ++i) {
                scores[i] = static_cast<float>(ids[i] >> 16);
            }
        };
        auto result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        for (int64_t i = 0; i < 3; ++i) {
            REQUIRE(result.value()->GetIds()[i] == labels[i * 4]);
            REQUIRE(result.value()->GetDistances()[i] == static_cast<float>(i * 4));
        }
        REQUIRE(seen.size() == count / 2 * buckets_per_data);
        REQUIRE(request.profile_->complete);
        REQUIRE(request.profile_->workers.size() == parallelism);
        uint64_t scored = 0;
        for (const auto& worker : request.profile_->workers) scored += worker.distance_candidates;
        REQUIRE(scored == seen.size());
        for (auto label : seen) {
            REQUIRE((label >> 16) % 2 == 0);
        }
        REQUIRE(filter->calls.load() < seen.size());
        if (parallelism > 1) {
            REQUIRE(overlapped);
        }
    }
}

namespace {
class OrderedCallbackFilter : public vsag::Filter {
public:
    std::function<bool(int64_t)> callback;

    bool
    CheckValid(int64_t label) const override {
        return callback(label);
    }
};
}  // namespace

TEST_CASE("IVF custom distance globally orders combined filtering by score",
          "[ft][search][ivf][attribute][custom_parallel][ordered_filter][pr]") {
    constexpr int64_t count = 128;
    constexpr int64_t dim = 4;
    constexpr int64_t topk = 3;
    const auto bucket_count = GENERATE(2, 12);
    const auto buckets_per_data = GENERATE(1, 2);
    CAPTURE(bucket_count, buckets_per_data);

    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count * dim];
    auto* labels = new int64_t[count];
    auto* attrs = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = (i + 1) << 16;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * (d + 1)) % 37);
        }
        auto* attr = new vsag::AttributeValue<std::string>();
        attr->name_ = "group";
        attr->GetValue() = {i % 2 == 0 ? "callback" : "excluded"};
        attrs[i].attrs_.push_back(attr);
    }
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attrs)
        ->Owner(true);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", bucket_count, "random", false, buckets_per_data, true, 8);
    auto pool = vsag::Engine::CreateThreadPool(8);
    REQUIRE(pool.has_value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool.value());
    vsag::Engine engine(&resource);
    auto created = engine.CreateIndex("ivf", params);
    REQUIRE(created.has_value());
    const auto index = created.value();
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors)->Owner(false);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = topk;
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.enable_filter_ = true;
    auto filter = std::make_shared<OrderedCallbackFilter>();
    request.filter_ = filter;
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    request.bucket_ids_.resize(1);
    for (int64_t b = bucket_count - 1; b >= 0; --b) {
        request.bucket_ids_[0].push_back(b);
    }

    // GCC 11 TSan cannot intercept pthread_cond_clockwait (used by wait_for).
    // Use system-clock wait_until for timed waits so synchronization remains visible.
    std::mutex mutex;
    std::condition_variable cv;
    const auto row = [](int64_t label) { return (label >> 16) - 1; };
    const auto allowed = [&](int64_t label) { return row(label) % 4 == 2; };
    for (const bool reverse : {true, false}) {
        // An odd multiplier modulo 128 gives a reproducible, unique permutation of scores.
        const auto score = [&](int64_t label) {
            return static_cast<float>(reverse ? count - 1 - row(label) : (73 * row(label)) % count);
        };
        std::vector<int64_t> ranked;
        for (int64_t i = 0; i < count; i += 2) {
            ranked.push_back(labels[i]);
        }
        std::sort(
            ranked.begin(), ranked.end(), [&](auto a, auto b) { return score(a) < score(b); });
        std::vector<int64_t> accepted;
        std::copy_if(ranked.begin(), ranked.end(), std::back_inserter(accepted), allowed);
        REQUIRE(accepted.size() > topk);
        // Exercise no threshold, an inclusive threshold leaving fewer than K, and no eligible score.
        for (const auto threshold : {std::optional<float>{},
                                     std::optional<float>{score(accepted[1])},
                                     std::optional<float>{-1.0F}}) {
            for (const auto parallelism : {1, 8}) {
                CAPTURE(reverse, threshold.has_value(), parallelism);
                request.distance_batch_size_ = parallelism == 1 ? 1 : 7;
                request.threshold_ = threshold;
                request.params_str_ =
                    fmt::format(R"({{"ivf":{{"scan_buckets_count":{},"parallelism":{}}}}})",
                                bucket_count,
                                parallelism);
                std::vector<int64_t> expected;
                size_t prefix = 0, eligible = 0;
                for (auto label : ranked) {
                    if (threshold.has_value() && score(label) > *threshold) {
                        break;
                    }
                    ++eligible;
                    if (expected.size() < topk) {
                        ++prefix;
                        if (allowed(label)) {
                            expected.push_back(label);
                        }
                    }
                }

                std::vector<int64_t> scored, checked, completed;
                bool invalid_batch = false;
                bool filtered_before_scoring_finished = false;
                bool delayed_best_completed_after_worse = false;
                const bool delay_best = reverse && !threshold.has_value() && parallelism == 8 &&
                                        bucket_count > parallelism && buckets_per_data == 1;
                request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
                    std::lock_guard<std::mutex> lock(mutex);
                    invalid_batch |= n == 0 || n > request.distance_batch_size_;
                    scored.insert(scored.end(), ids, ids + n);
                    for (uint64_t i = 0; i < n; ++i) {
                        scores[i] = score(ids[i]);
                    }
                };
                filter->callback = [&](int64_t label) {
                    std::unique_lock<std::mutex> lock(mutex);
                    filtered_before_scoring_finished |=
                        scored.size() != ranked.size() * buckets_per_data;
                    checked.push_back(label);
                    if (delay_best && label == ranked.front()) {
                        // A later successful candidate must finish while the best is still in flight.
                        // A rank-unaware implementation could otherwise return the first K passes.
                        delayed_best_completed_after_worse = cv.wait_until(
                            lock, std::chrono::system_clock::now() + std::chrono::seconds(5), [&] {
                                return std::find(completed.begin(), completed.end(), accepted[3]) !=
                                       completed.end();
                            });
                    }
                    completed.push_back(label);
                    cv.notify_all();
                    return allowed(label);
                };
                const auto result = index->SearchWithRequest(request);
                REQUIRE(result.has_value());
                REQUIRE(result.value()->GetDim() == expected.size());
                for (size_t i = 0; i < expected.size(); ++i) {
                    REQUIRE(result.value()->GetIds()[i] == expected[i]);
                    REQUIRE(result.value()->GetDistances()[i] == score(expected[i]));
                }
                REQUIRE_FALSE(invalid_batch);
                REQUIRE_FALSE(filtered_before_scoring_finished);
                REQUIRE(scored.size() == ranked.size() * buckets_per_data);
                REQUIRE(request.profile_->complete);
                REQUIRE(request.profile_->workers.size() == parallelism);
                const auto* stages = request.profile_->GetRankedStages();
                REQUIRE(stages != nullptr);
                REQUIRE(stages->sort_candidates == eligible * buckets_per_data);
                REQUIRE(stages->dedup_ns == 0);
                REQUIRE(stages->score_ns + stages->merge_ns + stages->sort_ns + stages->filter_ns <=
                        request.profile_->wall.scan_ns);
                if (eligible == 0) {
                    REQUIRE(stages->filter_ns == 0);
                }
                const auto report = request.profile_->ToString();
                for (const auto* key : {"score_wall_ms=",
                                        "merge_wall_ms=",
                                        "sort_wall_ms=",
                                        "dedup_wall_ms=0",
                                        "filter_wall_ms=",
                                        "sort_candidates="}) {
                    REQUIRE(report.find(key) != std::string::npos);
                }
                std::sort(scored.begin(), scored.end());
                for (int64_t i = 0; i < count; ++i) {
                    REQUIRE(std::count(scored.begin(), scored.end(), labels[i]) ==
                            (i % 2 == 0 ? buckets_per_data : 0));
                }
                // No duplicate callback for multi-bucket copies; no work above the threshold.
                const auto max_calls = std::min(eligible, prefix + parallelism - 1);
                REQUIRE(checked.size() >= prefix);
                REQUIRE(checked.size() <= max_calls);
                REQUIRE(completed.size() == checked.size());
                if (parallelism == 1) {
                    REQUIRE(checked ==
                            std::vector<int64_t>(ranked.begin(), ranked.begin() + prefix));
                } else {
                    // Submission order need not equal callback-entry order. The set of checked
                    // candidates, however, must be a prefix of the global rank order.
                    std::sort(checked.begin(), checked.end(), [&](auto a, auto b) {
                        return score(a) < score(b);
                    });
                    REQUIRE(checked ==
                            std::vector<int64_t>(ranked.begin(), ranked.begin() + checked.size()));
                }
                if (delay_best) {
                    REQUIRE(delayed_best_completed_after_worse);
                }
            }
        }
    }

    if (bucket_count == 12 && buckets_per_data == 1) {
        request.threshold_.reset();
        request.distance_batch_size_ = 1;
        request.params_str_ =
            R"({"ivf":{"scan_buckets_count":12,"parallelism":1,"timeout_ms":10000}})";
        uint64_t scored = 0;
        bool filtered_during_scoring = false;
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            scored += n;
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(row(ids[i]));
            }
        };
        filter->callback = [&](int64_t label) {
            filtered_during_scoring |= scored < count / 2;
            return allowed(label);
        };
        auto result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(filtered_during_scoring);
        REQUIRE(request.profile_->GetRankedStages() == nullptr);
        REQUIRE(request.profile_->ToString().find("sort_wall_ms=") == std::string::npos);
        REQUIRE(result.value()->GetDim() == topk);
        for (int64_t i = 0; i < topk; ++i) {
            REQUIRE(result.value()->GetIds()[i] == labels[2 + 4 * i]);
        }

        // Explicit deadlines retain streaming partial results even when scoring a batch
        // consumes the remaining time. Avoid requiring a callback on a heavily loaded host
        // where the budget might expire before the scan starts.
        scored = 0;
        request.params_str_ =
            R"({"ivf":{"scan_buckets_count":12,"parallelism":1,"timeout_ms":30}})";
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            scored += n;
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(row(ids[i]));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        };
        filter->callback = [](int64_t) { return true; };
        result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        REQUIRE(scored <= 1);
        REQUIRE(result.value()->GetDim() == scored);

        // A non-finite score in the combined path is still invalid even if it is not
        // needed for the top K, and the external filter must not have started.
        request.params_str_ = R"({"ivf":{"scan_buckets_count":12,"parallelism":8}})";
        std::atomic<uint64_t> checked{0};
        filter->callback = [&](int64_t) {
            ++checked;
            return true;
        };
        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = ids[i] == labels[count - 2] ? std::numeric_limits<float>::infinity()
                                                        : static_cast<float>(row(ids[i]));
            }
        };
        result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
        REQUIRE(checked.load() == 0);

        request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
            for (uint64_t i = 0; i < n; ++i) {
                scores[i] = static_cast<float>(row(ids[i]));
            }
        };
        std::atomic<uint64_t> active{0};
        bool second_entered = false;
        bool second_finished = false;
        bool overlapped = false;
        filter->callback = [&](int64_t label) {
            active.fetch_add(1);
            struct ActiveGuard {
                std::atomic<uint64_t>& active;
                ~ActiveGuard() {
                    active.fetch_sub(1);
                }
            } guard{active};
            if (label == labels[0]) {
                std::unique_lock<std::mutex> lock(mutex);
                overlapped = cv.wait_until(
                    lock, std::chrono::system_clock::now() + std::chrono::seconds(5), [&] {
                        return second_entered;
                    });
                throw std::runtime_error("ordered post-filter error");
            }
            if (label == labels[2]) {
                {
                    std::lock_guard<std::mutex> lock(mutex);
                    second_entered = true;
                }
                cv.notify_all();
                std::this_thread::sleep_for(std::chrono::milliseconds(50));
                second_finished = true;
            }
            return true;
        };
        result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(overlapped);
        REQUIRE(second_finished);
        REQUIRE(active.load() == 0);
    }

    // Deleted IDs must not occupy one of the K accepted slots, even with duplicate copies.
    const auto removed = index->Remove(labels[count - 2]);
    REQUIRE(removed.has_value());
    REQUIRE(removed.value() == 1);
    request.threshold_.reset();
    request.params_str_ =
        fmt::format(R"({{"ivf":{{"scan_buckets_count":{},"parallelism":8}}}})", bucket_count);
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        for (uint64_t i = 0; i < n; ++i) {
            scores[i] = static_cast<float>(count - 1 - row(ids[i]));
        }
    };
    filter->callback = allowed;
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == topk);
    for (int64_t i = 0; i < topk; ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[count - 6 - 4 * i]);
    }
    filter->callback = [](int64_t) { return false; };
    result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
}

TEST_CASE("IVF custom distance refills ranked windows with tied replicas on a shared small pool",
          "[ft][search][ivf][attribute][custom_parallel][ordered_filter][concurrent][pr]") {
    // Force refills after the first 4096 and the next 8192 unique candidates. Both
    // copies have the same score, so the last replica in a run may straddle a refill.
    constexpr int64_t count = 12288 + 33;
    constexpr int64_t replicas = 2;
    auto base = vsag::Dataset::Make();
    auto* vectors = new float[count];
    auto* labels = new int64_t[count];
    auto* attrs = new vsag::AttributeSet[count];
    for (int64_t i = 0; i < count; ++i) {
        vectors[i] = static_cast<float>(i);
        labels[i] = (count - i) << 16;  // Reverse label order to test the inner-ID tie break.
        auto* attr = new vsag::AttributeValue<std::string>();
        attr->name_ = "group";
        attr->GetValue() = {"callback"};
        attrs[i].attrs_.push_back(attr);
    }
    base->NumElements(count)
        ->Dim(1)
        ->Float32Vectors(vectors)
        ->Ids(labels)
        ->AttributeSets(attrs)
        ->Owner(true);
    auto pool = vsag::Engine::CreateThreadPool(2);
    REQUIRE(pool.has_value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool.value());
    vsag::Engine engine(&resource);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 1, "fp32", 4, "random", false, replicas, true, 2);
    auto created = engine.CreateIndex("ivf", params);
    REQUIRE(created.has_value());
    const auto index = created.value();
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors)->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.bucket_ids_ = {{3, 2, 1, 0}};
    request.params_str_ = R"({"ivf":{"scan_buckets_count":4,"parallelism":8}})";
    request.enable_attribute_filter_ = true;
    request.attribute_filter_str_ = R"(multi_in(group, "callback", "|"))";
    request.enable_filter_ = true;
    request.distance_batch_size_ = 600;
    request.distance_batch_func_ = [](const int64_t*, uint64_t n, float* scores) {
        std::fill_n(scores, n, 1.0F);
    };

    // A throw at the first rank of a refill must not poison the next search.
    auto throwing = std::make_shared<OrderedCallbackFilter>();
    throwing->callback = [&](int64_t label) {
        if (label == labels[4096]) {
            throw std::runtime_error("ranked refill filter error");
        }
        return false;
    };
    request.filter_ = throwing;
    const auto failed = index->SearchWithRequest(request);
    REQUIRE_FALSE(failed.has_value());
    REQUIRE(failed.error().message.find("ranked refill filter error") != std::string::npos);

    // Each query gets its own oracle and trace. No worker waits for another query's
    // callback: the shared pool has fewer threads than one request's parallelism.
    std::array<std::vector<int64_t>, 2> checked;
    auto search = [&](int offset) {
        auto req = request;
        std::mutex mutex;
        auto filter = std::make_shared<OrderedCallbackFilter>();
        filter->callback = [&](int64_t label) {
            std::lock_guard<std::mutex> guard(mutex);
            checked[offset].push_back(label);
            return label == labels[4095 + offset] || label == labels[12287 + offset] ||
                   label == labels[12288 + offset] || label == labels[12289 + offset];
        };
        req.filter_ = filter;
        return index->SearchWithRequest(req);
    };
    auto first = std::async(std::launch::async, search, 0);
    auto second = std::async(std::launch::async, search, 1);
    for (int offset : {0, 1}) {
        const auto result = offset == 0 ? first.get() : second.get();
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 3);
        const auto* ids = result.value()->GetIds();
        std::vector<int64_t> actual(ids, ids + 3);
        std::sort(actual.begin(), actual.end());
        const std::vector<int64_t> expected{
            labels[12288 + offset], labels[12287 + offset], labels[4095 + offset]};
        REQUIRE(actual == expected);
        auto& calls = checked[offset];
        const uint64_t prefix = 12289 + offset;
        REQUIRE(calls.size() >= prefix);
        REQUIRE(calls.size() <= prefix + 7);
        std::sort(calls.begin(), calls.end(), std::greater<int64_t>());
        REQUIRE(std::equal(calls.begin(), calls.end(), labels));
    }
}

TEST_CASE("IVF custom distance prunes before expensive filter and records visits",
          "[ft][search][ivf][custom_parallel][pr]") {
    auto params =
        fixtures::IVFTestIndex::GenerateIVFBuildParametersString("l2", 1, "fp32", 1, "random");
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    std::vector<float> vectors(12, 0.0F);
    std::vector<int64_t> labels;
    for (int64_t i = 0; i < 12; ++i) {
        labels.push_back(i << 16);
    }
    auto base = vsag::Dataset::Make();
    base->NumElements(12)->Dim(1)->Float32Vectors(vectors.data())->Ids(labels.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":1}})";
    request.distance_batch_size_ = 5;
    auto filter = std::make_shared<CountingCustomDistanceFilter>();
    request.filter_ = filter;
    request.enable_filter_ = true;
    request.expected_labels_ = {labels.back()};
    uint64_t scored = 0;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        scored += size;
        for (uint64_t i = 0; i < size; ++i) {
            scores[i] = static_cast<float>(ids[i] >> 16);
        }
    };
    auto result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == labels[0]);
    REQUIRE(scored == 12);
    REQUIRE(filter->calls.load() == 1);
    const auto report = nlohmann::json::parse(result.value()->GetReasoning());
    const auto& missed = report["expected_analysis"]["missed_targets"];
    REQUIRE(missed.size() == 1);
    REQUIRE(missed[0]["was_visited"].get<bool>());
    REQUIRE_FALSE(missed[0]["filter_rejected"].get<bool>());

    // Rejected excellent scores must not tighten the gate or fill the heap.
    filter->calls.store(0);
    request.expected_labels_.clear();
    request.topk_ = 3;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        for (uint64_t i = 0; i < size; ++i) {
            const auto id = ids[i] >> 16;
            scores[i] = id % 4 == 0 ? static_cast<float>(id) : -1000.0F;
        }
    };
    result = index->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[i * 4]);
    }
    REQUIRE(filter->calls.load() == 12);

    // Even a score that would fail a full heap's gate must satisfy the contract.
    request.topk_ = 1;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        for (uint64_t i = 0; i < size; ++i) {
            scores[i] = ids[i] == labels[0] ? 0.0F : std::numeric_limits<float>::infinity();
        }
    };
    result = index->SearchWithRequest(request);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("IVF custom distance drains workers on callback errors",
          "[ft][search][ivf][custom_parallel][pr]") {
    const auto error_kind = GENERATE(0, 1, 2);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 4, "fp32", 8, "random", false, 1, false, 4);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(4, 256, "l2");
    REQUIRE(index->Build(dataset->base_).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(4)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":8,"parallelism":4}})";
    request.distance_batch_size_ = 1;
    std::mutex mutex;
    std::condition_variable cv;
    std::atomic<uint64_t> entered{0};
    std::atomic<uint64_t> active{0};
    std::atomic<bool> slow_finished{false};
    std::atomic<bool> overlapped{false};
    request.distance_batch_func_ = [&](const int64_t*, uint64_t size, float* scores) {
        active.fetch_add(1);
        struct ActiveGuard {
            std::atomic<uint64_t>& value;
            ~ActiveGuard() {
                value.fetch_sub(1);
            }
        } guard{active};
        const auto call = entered.fetch_add(1);
        cv.notify_all();
        if (call == 0) {
            std::unique_lock<std::mutex> lock(mutex);
            overlapped.store(
                cv.wait_for(lock, std::chrono::seconds(5), [&] { return entered.load() > 1; }));
            if (error_kind == 0) {
                throw std::runtime_error("custom distance regression error");
            }
            scores[0] = error_kind == 1 ? std::numeric_limits<float>::quiet_NaN()
                                        : std::numeric_limits<float>::infinity();
            return;
        }
        if (call == 1) {
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            slow_finished.store(true);
        }
        std::fill(scores, scores + size, 1.0F);
    };
    auto result = index->SearchWithRequest(request);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(overlapped.load());
    REQUIRE(slow_finished.load());
    REQUIRE(active.load() == 0);
    if (error_kind != 0) {
        REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
    }
}

namespace {
class RejectSecondSearchSubmissionPool : public vsag::ThreadPool {
public:
    explicit RejectSecondSearchSubmissionPool(std::shared_ptr<vsag::ThreadPool> pool)
        : pool_(std::move(pool)) {
    }
    std::future<void>
    Enqueue(std::function<void()> task) override {
        if (armed and submissions.fetch_add(1) == 1) {
            throw std::runtime_error("injected search submission failure");
        }
        return pool_->Enqueue(std::move(task));
    }
    void
    WaitUntilEmpty() override {
        pool_->WaitUntilEmpty();
    }
    void
    SetQueueSizeLimit(uint64_t limit) override {
        pool_->SetQueueSizeLimit(limit);
    }
    void
    SetPoolSize(uint64_t limit) override {
        pool_->SetPoolSize(limit);
    }
    bool armed{false};
    std::atomic<uint64_t> submissions{0};

private:
    std::shared_ptr<vsag::ThreadPool> pool_;
};
}  // namespace

TEST_CASE("IVF custom distance submission failure drains accepted worker",
          "[ft][search][ivf][custom_parallel][pr]") {
    auto default_pool = vsag::Engine::CreateThreadPool(2);
    REQUIRE(default_pool.has_value());
    auto pool = std::make_shared<RejectSecondSearchSubmissionPool>(default_pool.value());
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(), pool);
    vsag::Engine engine(&resource);
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 4, "fp32", 4, "random", false, 1, false, 2);
    auto created = engine.CreateIndex(fixtures::IVFTestIndex::name, params);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(4, 64, "l2");
    REQUIRE(index->Build(dataset->base_).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(4)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":4,"parallelism":2}})";
    std::atomic<uint64_t> scored{0};
    request.distance_batch_func_ = [&](const int64_t*, uint64_t size, float* scores) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        std::fill(scores, scores + size, 1.0F);
        scored.fetch_add(size);
    };
    pool->armed = true;
    auto result = index->SearchWithRequest(request);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(pool->submissions.load() == 2);
    REQUIRE(scored.load() == 64);
}

TEST_CASE("IVF custom distance parallel request without pool falls back",
          "[ft][search][ivf][custom_parallel][pr]") {
    vsag::Resource resource(vsag::Engine::CreateDefaultAllocator(),
                            std::shared_ptr<vsag::ThreadPool>{});
    vsag::Engine engine(&resource);
    auto params =
        fixtures::IVFTestIndex::GenerateIVFBuildParametersString("l2", 1, "fp32", 1, "random");
    auto created = engine.CreateIndex(fixtures::IVFTestIndex::name, params);
    REQUIRE(created.has_value());
    std::vector<float> vectors(3, 0.0F);
    std::vector<int64_t> labels{10, 20, 30};
    auto base = vsag::Dataset::Make();
    base->NumElements(3)->Dim(1)->Float32Vectors(vectors.data())->Ids(labels.data())->Owner(false);
    REQUIRE(created.value()->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 10;
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    request.params_str_ = R"({"ivf":{"scan_buckets_count":1,"parallelism":4}})";
    request.distance_batch_size_ = 2;
    const auto caller = std::this_thread::get_id();
    bool on_caller = true;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t size, float* scores) {
        on_caller = on_caller and std::this_thread::get_id() == caller;
        for (uint64_t i = 0; i < size; ++i) {
            scores[i] = static_cast<float>(ids[i]);
        }
    };
    auto result = created.value()->SearchWithRequest(request);
    REQUIRE(result.has_value());
    REQUIRE(on_caller);
    REQUIRE(request.profile_->complete);
    REQUIRE(request.profile_->workers.size() == 1);
    REQUIRE(request.profile_->workers[0].start_ns <= request.profile_->wall.scan_ns);
    REQUIRE(request.profile_->workers[0].distance_candidates == 3);
    REQUIRE(result.value()->GetDim() == 3);
    for (int64_t i = 0; i < 3; ++i) {
        REQUIRE(result.value()->GetIds()[i] == labels[i]);
    }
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

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Basic",
                             "[ft][ivf][reasoning][pr]") {
    auto dim = 32;
    auto metric = "l2";
    auto param = IVFTestIndex::GenerateIVFBuildParametersString(metric, dim, "fp32", 10);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 10);
    req.query_ = query;
    req.expected_labels_ = {dataset->base_->GetIds()[0]};

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
    REQUIRE(result.value()->GetReasoning().find("bucket_selection") != std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning Found Target",
                             "[ft][ivf][reasoning][pr]") {
    auto dim = 32;
    auto metric = "l2";
    auto param = IVFTestIndex::GenerateIVFBuildParametersString(metric, dim, "fp32", 10);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    // First search to find a result
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req_no_reasoning;
    req_no_reasoning.topk_ = 5;
    req_no_reasoning.params_str_ = fmt::format(fixtures::search_param_tmp, 10);
    req_no_reasoning.query_ = query;

    auto result_no_reasoning = index->SearchWithRequest(req_no_reasoning);
    REQUIRE(result_no_reasoning.has_value());
    REQUIRE(result_no_reasoning.value()->GetDim() > 0);

    auto found_label = result_no_reasoning.value()->GetIds()[0];

    // Now search with reasoning for that label
    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 10);
    req.query_ = query;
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

    constexpr int64_t dim = 32;
    constexpr uint64_t count = 200;
    const auto quantization = GENERATE("fp32", "sq8,fp32");
    auto param = GenerateIVFBuildParametersString("l2", dim, quantization, 10);
    auto created = vsag::Factory::CreateIndex("ivf", param, &index_allocator);
    REQUIRE(created.has_value());
    auto index = created.value();
    auto dataset = pool.GetDatasetAndCreate(dim, count, "l2");
    TestBuildIndex(index, dataset, true);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 5;
    request.params_str_ = fmt::format(fixtures::search_param_tmp, 10);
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
            request.expected_labels_.assign(dataset->base_->GetIds(),
                                            dataset->base_->GetIds() + count);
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
    auto dim = 32;
    auto metric = "l2";
    auto param = IVFTestIndex::GenerateIVFBuildParametersString(metric, dim, "fp32", 10);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 10);
    req.query_ = query;
    req.expected_labels_ = {};  // empty

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    // Empty expected_labels means no reasoning report
    REQUIRE(result.value()->GetReasoning().find("expected_analysis") == std::string::npos);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Reasoning With Filter All",
                             "[ft][ivf][reasoning][pr]") {
    auto dim = 32;
    auto metric = "l2";
    auto param = IVFTestIndex::GenerateIVFBuildParametersString(metric, dim, "fp32", 10);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, metric);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto query = vsag::Dataset::Make();
    query->NumElements(1)
        ->Dim(dim)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);

    vsag::SearchRequest req;
    req.topk_ = 5;
    req.params_str_ = fmt::format(fixtures::search_param_tmp, 10);
    req.query_ = query;
    req.expected_labels_ = {dataset->base_->GetIds()[0]};
    req.enable_filter_ = true;
    req.filter_ = std::make_shared<RejectAllFilter>();

    auto result = index->SearchWithRequest(req);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 0);
    REQUIRE_FALSE(result.value()->GetReasoning().empty());
    REQUIRE(result.value()->GetReasoning().find("missed_targets") != std::string::npos);
}

// ============ Graph Bucket Searcher Tests ============

static std::string
GenerateIVFGraphBuildParametersString(const std::string& metric_type,
                                      int64_t dim,
                                      int buckets_count,
                                      int64_t graph_build_threshold) {
    constexpr auto parameter_temp = R"(
    {{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "buckets_count": {},
            "base_quantization_type": "fp32",
            "ivf_train_type": "random",
            "graph_build_threshold": {}
        }}
    }}
    )";
    return fmt::format(parameter_temp, metric_type, dim, buckets_count, graph_build_threshold);
}

static std::string
GenerateIVFGraphSearchParametersString(int scan_buckets_count, int ef_search) {
    constexpr auto search_param_template = R"(
    {{
        "ivf": {{
            "scan_buckets_count": {},
            "factor": 4.0,
            "first_order_scan_ratio": 1.0,
            "ef_search": {}
        }}
    }})";
    return fmt::format(search_param_template, scan_buckets_count, ef_search);
}

TEST_CASE("IVF GraphBucketSearcher Basic", "[ft][ivf][graph]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 2000;
    auto buckets_count = 10;
    auto threshold = 50;

    auto build_param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto result = index.value()->KnnSearch(query, 10, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations_by_backend"]["fp32"].GetUint64() >=
            statistics["distance_evaluations_by_phase"]["approximate"].GetUint64());
}

TEST_CASE("IVF GraphBucketSearcher excludes non-finite threshold results",
          "[ft][ivf][graph][threshold][nonfinite]") {
    auto build_param = GenerateIVFGraphBuildParametersString("ip", 1, 1, 1);
    auto index = vsag::Factory::CreateIndex("ivf", build_param).value();
    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<int64_t> ids = {10, 20};
    auto base = vsag::Dataset::Make();
    base->NumElements(2)->Dim(1)->Ids(ids.data())->Float32Vectors(vectors.data())->Owner(false);
    REQUIRE(index->Build(base).has_value());

    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(1)->Float32Vectors(vectors.data())->Owner(false);
    auto result = index->KnnSearch(
        query, 1, R"({"ivf":{"scan_buckets_count":1,"ef_search":2},"threshold":1.0})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 1);
    REQUIRE(result.value()->GetIds()[0] == 20);
    REQUIRE(result.value()->GetDistances()[0] == 1.0F);
}

TEST_CASE("IVF GraphBucketSearcher Flat Fallback", "[ft][ivf][graph]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 500;
    auto buckets_count = 20;
    auto threshold = 10000;  // higher than any bucket -> all flat fallback

    auto build_param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto result = index.value()->KnnSearch(query, 10, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
}

TEST_CASE("IVF GraphBucketSearcher Add After Build Falls Back To Flat", "[ft][ivf][graph]") {
    constexpr int64_t dim = 32;
    constexpr int64_t base_count = 100;
    constexpr int64_t buckets_count = 1;
    constexpr int64_t threshold = 30;

    auto build_param = GenerateIVFGraphBuildParametersString("l2", dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto initial = vsag::Dataset::Make();
    initial->Dim(dim)
        ->Ids(dataset->base_->GetIds())
        ->NumElements(base_count - 1)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors())
        ->Owner(false);
    REQUIRE(index.value()->Build(initial).has_value());

    auto added = vsag::Dataset::Make();
    added->Dim(dim)
        ->Ids(dataset->base_->GetIds() + base_count - 1)
        ->NumElements(1)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors() + (base_count - 1) * dim)
        ->Owner(false);
    REQUIRE(index.value()->Add(added).has_value());

    auto query = vsag::Dataset::Make();
    query->Dim(dim)
        ->NumElements(1)
        ->Float32Vectors(dataset->base_->GetFloat32Vectors() + (base_count - 1) * dim)
        ->Owner(false);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto result = index.value()->KnnSearch(query, 1, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetIds()[0] == dataset->base_->GetIds()[base_count - 1]);
}

TEST_CASE("IVF RebuildBucketGraphs Restores Graph After Add", "[ft][ivf][graph]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 1000;
    auto buckets_count = 10;
    auto threshold = 30;
    auto param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);

    auto index = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(dataset->base_).has_value());

    auto add_count = 100;
    auto added_dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, add_count, metric);
    REQUIRE(index.value()->Add(added_dataset->base_).has_value());

    auto rebuild_result = index.value()->RebuildIVFBucketGraphs();
    REQUIRE(rebuild_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto result = index.value()->KnnSearch(query, 10, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);

    // Verify graph search was actually used (check statistics)
    auto statistics = vsag::JsonType::Parse(result.value()->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
}

TEST_CASE("IVF RebuildBucketGraphs Disabled Threshold Rejected", "[ft][ivf][graph]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 100;
    auto buckets_count = 10;
    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        metric, dim, "fp32", buckets_count);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);

    auto index = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE(index.has_value());
    REQUIRE(index.value()->Build(dataset->base_).has_value());

    auto rebuild_result = index.value()->RebuildIVFBucketGraphs();
    REQUIRE_FALSE(rebuild_result.has_value());
    REQUIRE(rebuild_result.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
}

TEST_CASE("IVF GraphBucketSearcher Serialization", "[ft][ivf][graph][serialize]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 1000;
    auto buckets_count = 10;
    auto threshold = 30;

    auto build_param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto before = index.value()->KnnSearch(query, 10, search_param);
    REQUIRE(before.has_value());

    // Serialize
    auto serial_result = index.value()->Serialize();
    REQUIRE(serial_result.has_value());

    // Deserialize
    auto restored = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(restored.has_value());
    auto load_result = restored.value()->Deserialize(serial_result.value());
    REQUIRE(load_result.has_value());

    auto after = restored.value()->KnnSearch(query, 10, search_param);
    REQUIRE(after.has_value());
    REQUIRE(after.value()->GetDim() == before.value()->GetDim());
    for (int64_t i = 0; i < before.value()->GetDim(); ++i) {
        REQUIRE(before.value()->GetIds()[i] == after.value()->GetIds()[i]);
    }
}

TEST_CASE("IVF GraphBucketSearcher Streaming Serialization", "[ft][ivf][graph][streaming]") {
    struct BlockSizeLimitRestore {
        uint64_t origin_size;
        ~BlockSizeLimitRestore() {
            vsag::Options::Instance().set_block_size_limit(origin_size);
        }
    };
    BlockSizeLimitRestore block_size_limit_restore{vsag::Options::Instance().block_size_limit()};
    vsag::Options::Instance().set_block_size_limit(1024 * 1024 * 2);

    auto dim = 32;
    auto metric = "l2";
    auto base_count = 1000;
    auto buckets_count = 10;
    auto threshold = 30;

    auto build_param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto before = index.value()->KnnSearch(query, 10, search_param);
    REQUIRE(before.has_value());

    // Streaming serialize
    std::stringstream stream;
    REQUIRE(index.value()->SerializeStreaming(stream).has_value());
    const auto bytes = stream.str();

    // Streaming deserialize
    auto restored = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(restored.has_value());
    std::stringstream load_stream(bytes);
    REQUIRE(restored.value()->DeserializeStreaming(load_stream).has_value());

    auto after = restored.value()->KnnSearch(query, 10, search_param);
    REQUIRE(after.has_value());
    REQUIRE(after.value()->GetDim() == before.value()->GetDim());
}

TEST_CASE("IVF GraphBucketSearcher Range Search", "[ft][ivf][graph][range]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 1000;
    auto buckets_count = 10;
    auto threshold = 30;

    auto build_param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto result = index.value()->RangeSearch(query, 100.0f, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
}

TEST_CASE("IVF GraphBucketSearcher Memory Usage", "[ft][ivf][graph][memory]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 1000;
    auto buckets_count = 10;
    auto threshold = 30;

    auto build_param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto memory_usage = index.value()->GetMemoryUsage();
    REQUIRE(memory_usage > 0);
}

TEST_CASE("IVF GraphBucketSearcher Without Graph", "[ft][ivf][graph]") {
    auto dim = 32;
    auto metric = "l2";
    auto base_count = 500;
    auto buckets_count = 10;
    auto threshold = 0;  // disabled

    auto build_param = GenerateIVFGraphBuildParametersString(metric, dim, buckets_count, threshold);
    auto index = vsag::Factory::CreateIndex("ivf", build_param);
    REQUIRE(index.has_value());

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto search_param = GenerateIVFGraphSearchParametersString(buckets_count, 100);
    auto result = index.value()->KnnSearch(query, 10, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() > 0);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF SearchWithRequest Bucket IDs Bypass",
                             "[ft][ivf][pr]") {
    constexpr auto dim = 32;
    constexpr auto buckets_count = 10;
    auto dataset = IVFTestIndex::pool.GetDatasetAndCreate(dim, 200, "l2");
    std::vector<float> query_vector(dataset->base_->GetFloat32Vectors(),
                                    dataset->base_->GetFloat32Vectors() + dim);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(query_vector.data())->Owner(false);
    std::vector<float> batch_query_vectors(query_vector.begin(), query_vector.end());
    batch_query_vectors.insert(batch_query_vectors.end(),
                               dataset->base_->GetFloat32Vectors() + dim,
                               dataset->base_->GetFloat32Vectors() + 2 * dim);
    auto batch_query = vsag::Dataset::Make();
    batch_query->NumElements(2)->Dim(dim)->Float32Vectors(batch_query_vectors.data())->Owner(false);

    auto param = IVFTestIndex::GenerateIVFBuildParametersString("l2", dim, "fp32", buckets_count);
    auto index = TestIndex::TestFactory(IVFTestIndex::name, param, true);
    TestIndex::TestBuildIndex(index, dataset, true);

    auto search_param = fmt::format(R"({{"ivf":{{"scan_buckets_count":3}}}})");
    auto search_param_all = fmt::format(R"({{"ivf":{{"scan_buckets_count":{}}}}})", buckets_count);

    SECTION("bucket_ids bypass returns results from specified buckets") {
        // Verify bypass with ALL buckets produces identical results to default
        // routing scanning all buckets, proving the bypass path actually works
        std::vector<int64_t> all_bucket_ids;
        for (int64_t i = 0; i < buckets_count; ++i) {
            all_bucket_ids.push_back(i);
        }
        vsag::SearchRequest request_bypass_all;
        request_bypass_all.query_ = query;
        request_bypass_all.topk_ = 10;
        request_bypass_all.params_str_ = search_param_all;
        request_bypass_all.bucket_ids_ = {all_bucket_ids};
        auto result_bypass_all = index->SearchWithRequest(request_bypass_all);
        REQUIRE(result_bypass_all.has_value());

        vsag::SearchRequest request_default_all;
        request_default_all.query_ = query;
        request_default_all.topk_ = 10;
        request_default_all.params_str_ = search_param_all;
        auto result_default_all = index->SearchWithRequest(request_default_all);
        REQUIRE(result_default_all.has_value());

        REQUIRE(result_bypass_all.value()->GetDim() == result_default_all.value()->GetDim());
        const auto* bypass_ids = result_bypass_all.value()->GetIds();
        const auto* default_ids = result_default_all.value()->GetIds();
        const auto* bypass_dists = result_bypass_all.value()->GetDistances();
        const auto* default_dists = result_default_all.value()->GetDistances();
        for (int64_t i = 0; i < result_bypass_all.value()->GetDim(); ++i) {
            REQUIRE(bypass_ids[i] == default_ids[i]);
            REQUIRE(bypass_dists[i] == default_dists[i]);
        }
    }

    SECTION("empty bucket_ids behaves as default routing") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 10;
        request.params_str_ = search_param;
        auto result_default = index->SearchWithRequest(request);
        REQUIRE(result_default.has_value());

        request.bucket_ids_ = {};
        auto result_empty = index->SearchWithRequest(request);
        REQUIRE(result_empty.has_value());
        REQUIRE(result_default.value()->GetDim() == result_empty.value()->GetDim());
        const auto* default_ids = result_default.value()->GetIds();
        const auto* empty_ids = result_empty.value()->GetIds();
        const auto* default_dists = result_default.value()->GetDistances();
        const auto* empty_dists = result_empty.value()->GetDistances();
        for (int64_t i = 0; i < result_default.value()->GetDim(); ++i) {
            REQUIRE(default_ids[i] == empty_ids[i]);
            REQUIRE(default_dists[i] == empty_dists[i]);
        }
    }

    SECTION("single bucket returns subset of results") {
        vsag::SearchRequest request_all;
        request_all.query_ = query;
        request_all.topk_ = 10;
        request_all.params_str_ = search_param_all;
        auto result_all = index->SearchWithRequest(request_all);
        REQUIRE(result_all.has_value());

        vsag::SearchRequest request_one;
        request_one.query_ = query;
        request_one.topk_ = 10;
        request_one.params_str_ = search_param;
        request_one.bucket_ids_ = {{0}};
        auto result_one = index->SearchWithRequest(request_one);
        REQUIRE(result_one.has_value());
        REQUIRE(result_one.value()->GetDim() <= result_all.value()->GetDim());
    }

    SECTION("reject invalid bucket id") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 10;
        request.params_str_ = search_param;
        request.bucket_ids_ = {{static_cast<int64_t>(buckets_count + 100)}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("reject negative bucket id") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 10;
        request.params_str_ = search_param;
        request.bucket_ids_ = {{-1}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("reject empty inner vector") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 10;
        request.params_str_ = search_param;
        request.bucket_ids_ = {{}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("batch queries use corresponding bucket ID lists") {
        std::vector<int64_t> all_bucket_ids;
        for (int64_t i = 0; i < buckets_count; ++i) {
            all_bucket_ids.push_back(i);
        }
        vsag::SearchRequest request;
        request.query_ = batch_query;
        request.topk_ = 10;
        request.params_str_ = search_param_all;
        request.bucket_ids_ = {all_bucket_ids, all_bucket_ids};
        auto batch_result = index->SearchWithRequest(request);
        REQUIRE(batch_result.has_value());
        REQUIRE(batch_result.value()->GetNumElements() == 2);
        REQUIRE(batch_result.value()->GetDim() == request.topk_);

        vsag::SearchRequest first_request = request;
        first_request.query_ = query;
        first_request.bucket_ids_ = {all_bucket_ids};
        auto first_result = index->SearchWithRequest(first_request);
        REQUIRE(first_result.has_value());

        auto second_query = vsag::Dataset::Make();
        second_query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(batch_query_vectors.data() + dim)
            ->Owner(false);
        vsag::SearchRequest second_request = first_request;
        second_request.query_ = second_query;
        auto second_result = index->SearchWithRequest(second_request);
        REQUIRE(second_result.has_value());

        const auto* batch_ids = batch_result.value()->GetIds();
        const auto* batch_dists = batch_result.value()->GetDistances();
        for (int64_t i = 0; i < request.topk_; ++i) {
            REQUIRE(batch_ids[i] == first_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[i] == first_result.value()->GetDistances()[i]);
            REQUIRE(batch_ids[request.topk_ + i] == second_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[request.topk_ + i] == second_result.value()->GetDistances()[i]);
        }
    }

    SECTION("batch queries with default routing (no bucket_ids)") {
        vsag::SearchRequest request;
        request.query_ = batch_query;
        request.topk_ = 10;
        request.params_str_ = search_param_all;
        auto batch_result = index->SearchWithRequest(request);
        REQUIRE(batch_result.has_value());
        REQUIRE(batch_result.value()->GetNumElements() == 2);
        REQUIRE(batch_result.value()->GetDim() == request.topk_);

        vsag::SearchRequest single_req;
        single_req.query_ = query;
        single_req.topk_ = 10;
        single_req.params_str_ = search_param_all;
        auto first_result = index->SearchWithRequest(single_req);
        REQUIRE(first_result.has_value());

        auto second_query = vsag::Dataset::Make();
        second_query->NumElements(1)
            ->Dim(dim)
            ->Float32Vectors(batch_query_vectors.data() + dim)
            ->Owner(false);
        vsag::SearchRequest second_req;
        second_req.query_ = second_query;
        second_req.topk_ = 10;
        second_req.params_str_ = search_param_all;
        auto second_result = index->SearchWithRequest(second_req);
        REQUIRE(second_result.has_value());

        const auto* batch_ids = batch_result.value()->GetIds();
        const auto* batch_dists = batch_result.value()->GetDistances();
        for (int64_t i = 0; i < request.topk_; ++i) {
            REQUIRE(batch_ids[i] == first_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[i] == first_result.value()->GetDistances()[i]);
            REQUIRE(batch_ids[request.topk_ + i] == second_result.value()->GetIds()[i]);
            REQUIRE(batch_dists[request.topk_ + i] == second_result.value()->GetDistances()[i]);
        }
    }

    SECTION("reject bucket ID lists that do not match query count") {
        vsag::SearchRequest request;
        request.query_ = batch_query;
        request.topk_ = 10;
        request.params_str_ = search_param;
        request.bucket_ids_ = {{0}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }

    SECTION("reject duplicate bucket ids") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 10;
        request.params_str_ = search_param;
        request.bucket_ids_ = {{0, 0}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }
    SECTION("reject bucket_ids with disable_bucket_scan") {
        vsag::SearchRequest request;
        request.query_ = query;
        request.topk_ = 10;
        request.params_str_ = R"({"ivf":{"scan_buckets_count":3,"disable_bucket_scan":true}})";
        request.bucket_ids_ = {{0}};
        auto result = index->SearchWithRequest(request);
        REQUIRE_FALSE(result.has_value());
    }
}

TEST_CASE("IVF Batch Search Statistics", "[ft][ivf][search_statistics][pr]") {
    constexpr int64_t dim = 32;
    constexpr int64_t base_count = 200;
    constexpr int64_t num_queries = 2;
    constexpr int64_t topk = 10;
    const auto parallelism = GENERATE(1, 2);
    CAPTURE(parallelism);

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", 10, "kmeans", false, 1, false, 2);
    auto created = vsag::Factory::CreateIndex("ivf", params);
    REQUIRE(created.has_value());
    auto index = created.value();
    REQUIRE(index->Build(dataset->base_).has_value());

    vsag::SearchRequest request;
    request.topk_ = topk;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":5,"parallelism":1}})";
    std::vector<vsag::DatasetPtr> single_results;
    nlohmann::json expected = {{"is_timeout", false}, {"complete", true}};
    for (int64_t i = 0; i < num_queries; ++i) {
        request.query_ = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(dim)
                             ->Float32Vectors(dataset->base_->GetFloat32Vectors() + i * dim)
                             ->Owner(false);
        auto result = index->SearchWithRequest(request);
        REQUIRE(result.has_value());
        single_results.push_back(result.value());
        auto statistics = nlohmann::json::parse(result.value()->GetStatistics());
        REQUIRE(statistics["distance_evaluations"].get<uint64_t>() > 0);
        for (const auto& field : statistics.items()) {
            if (field.key() == "is_timeout") {
                expected[field.key()] =
                    expected[field.key()].get<bool>() or field.value().get<bool>();
            } else if (field.key() == "complete") {
                expected[field.key()] =
                    expected[field.key()].get<bool>() and field.value().get<bool>();
            } else if (field.value().is_object()) {
                for (const auto& counter : field.value().items()) {
                    auto& sum = expected[field.key()][counter.key()];
                    sum =
                        (sum.is_null() ? 0 : sum.get<uint64_t>()) + counter.value().get<uint64_t>();
                }
            } else {
                auto& sum = expected[field.key()];
                sum = (sum.is_null() ? 0 : sum.get<uint64_t>()) + field.value().get<uint64_t>();
            }
        }
    }

    request.query_ = vsag::Dataset::Make()
                         ->NumElements(num_queries)
                         ->Dim(dim)
                         ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                         ->Owner(false);
    request.params_str_ =
        fmt::format(R"({{"ivf":{{"scan_buckets_count":5,"parallelism":{}}}}})", parallelism);
    auto batch = index->SearchWithRequest(request);
    REQUIRE(batch.has_value());
    REQUIRE(batch.value()->GetNumElements() == num_queries);
    REQUIRE(batch.value()->GetDim() == topk);
    for (int64_t i = 0; i < num_queries; ++i) {
        REQUIRE(single_results[i]->GetDim() == topk);
        for (int64_t j = 0; j < topk; ++j) {
            CHECK(batch.value()->GetIds()[i * topk + j] == single_results[i]->GetIds()[j]);
            CHECK(batch.value()->GetDistances()[i * topk + j] ==
                  single_results[i]->GetDistances()[j]);
        }
    }
    auto actual = nlohmann::json::parse(batch.value()->GetStatistics());
    for (const auto& field : expected.items()) {
        CAPTURE(field.key());
        CHECK(actual.at(field.key()) == field.value());
    }
}

TEST_CASE("IVF Batch Search Parallel", "[ft][ivf][pr]") {
    constexpr auto dim = 32;
    constexpr auto buckets_count = 10;
    constexpr auto base_count = 200;
    constexpr auto num_queries = 4;

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");

    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", buckets_count, "kmeans", false, 1, false, 2);
    auto index = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE(index.has_value());
    auto build_result = index.value()->Build(dataset->base_);
    REQUIRE(build_result.has_value());

    // Batched queries are a public capability and must be discoverable by callers.
    REQUIRE(index.value()->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));

    std::vector<float> batch_query_vectors;
    for (int64_t i = 0; i < num_queries; ++i) {
        batch_query_vectors.insert(batch_query_vectors.end(),
                                   dataset->base_->GetFloat32Vectors() + i * dim,
                                   dataset->base_->GetFloat32Vectors() + (i + 1) * dim);
    }
    auto batch_query = vsag::Dataset::Make();
    batch_query->NumElements(num_queries)
        ->Dim(dim)
        ->Float32Vectors(batch_query_vectors.data())
        ->Owner(false);

    auto search_param_serial = R"({"ivf":{"scan_buckets_count":5,"parallelism":1}})";
    auto search_param_parallel = R"({"ivf":{"scan_buckets_count":5,"parallelism":2}})";

    vsag::SearchRequest serial_request;
    serial_request.query_ = batch_query;
    serial_request.topk_ = 10;
    serial_request.params_str_ = search_param_serial;
    auto serial_result = index.value()->SearchWithRequest(serial_request);
    REQUIRE(serial_result.has_value());

    vsag::SearchRequest parallel_request;
    parallel_request.query_ = batch_query;
    parallel_request.topk_ = 10;
    parallel_request.params_str_ = search_param_parallel;
    auto parallel_result = index.value()->SearchWithRequest(parallel_request);
    REQUIRE(parallel_result.has_value());

    REQUIRE(serial_result.value()->GetNumElements() == num_queries);
    REQUIRE(parallel_result.value()->GetNumElements() == num_queries);
    REQUIRE(serial_result.value()->GetDim() == 10);
    REQUIRE(parallel_result.value()->GetDim() == 10);

    const auto* serial_ids = serial_result.value()->GetIds();
    const auto* serial_dists = serial_result.value()->GetDistances();
    const auto* parallel_ids = parallel_result.value()->GetIds();
    const auto* parallel_dists = parallel_result.value()->GetDistances();

    for (int64_t i = 0; i < num_queries * 10; ++i) {
        REQUIRE(serial_ids[i] == parallel_ids[i]);
        REQUIRE(serial_dists[i] == parallel_dists[i]);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ split storage build search and serialization",
                             "[ft][ivf][rabitq_split]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const int64_t filter_bits = GENERATE(1, 2, 3);
    const int64_t supplement_bits = 8 - filter_bits;
    auto params = fmt::format(R"({{
        "dtype": "float32",
        "metric_type": "{}",
        "dim": {},
        "index_param": {{
            "buckets_count": 16,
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
            "train_sample_count": 512,
            "thread_count": 4
        }}
    }})",
                              metric,
                              dim,
                              fixtures::IVFTestIndex::dir.GenerateRandomFile(),
                              filter_bits,
                              supplement_bits);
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
    constexpr auto search_param =
        R"({"ivf":{"scan_buckets_count":16,"factor":2.0,"parallelism":2}})";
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
    REQUIRE(reorder_count == 2 * topk);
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
    constexpr auto params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "buckets_count": 16,
            "base_quantization_type": "rabitq",
            "precise_quantization_type": "rabitq",
            "base_io_type": "memory_io",
            "rabitq_bits_per_dim_query": 32,
            "rabitq_bits_per_dim_base": 1,
            "rabitq_bits_per_dim_precise": 5,
            "use_reorder": true,
            "use_residual": false,
            "ivf_train_type": "random",
            "train_sample_count": 512
        }
    })";

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    fixtures::TestIndex::TestConcurrentAdd(index, dataset, true);
    REQUIRE(index->GetNumElements() == base_count);

    constexpr auto search_param = R"({"ivf":{"scan_buckets_count":16,"factor":2.0}})";
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, 10, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF RaBitQ optimized Build supports following Add",
                             "[ft][ivf][rabitq_split][optimized_build]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 512;
    constexpr int64_t initial_count = base_count / 2;
    constexpr auto params = R"({
        "dtype": "float32",
        "metric_type": "l2",
        "dim": 64,
        "index_param": {
            "buckets_count": 16,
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
            "train_sample_count": 512,
            "thread_count": 4
        }
    })";

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    auto initial = vsag::Dataset::Make()
                       ->NumElements(initial_count)
                       ->Dim(dim)
                       ->Ids(dataset->base_->GetIds())
                       ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                       ->Owner(false);
    auto added = vsag::Dataset::Make()
                     ->NumElements(base_count - initial_count)
                     ->Dim(dim)
                     ->Ids(dataset->base_->GetIds() + initial_count)
                     ->Float32Vectors(dataset->base_->GetFloat32Vectors() + initial_count * dim)
                     ->Owner(false);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    REQUIRE(index->Build(initial).has_value());
    REQUIRE(index->Add(added).has_value());
    REQUIRE(index->GetNumElements() == base_count);

    constexpr auto search_param =
        R"({"ivf":{"scan_buckets_count":16,"factor":2.0,"parallelism":2}})";
    auto query = fixtures::get_one_query(dataset->query_, 0);
    auto result = index->KnnSearch(query, 10, search_param);
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);

    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    fixtures::TestIndex::TestSerializeBinarySet(index, restored, dataset, search_param, true);
}

TEST_CASE("IVF SAQ build add and serialization preserve search results", "[ft][ivf][SAQ]") {
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 640;
    constexpr int64_t initial_count = 512;
    constexpr int64_t k = 8;
    const std::string metric = GENERATE("l2", "ip", "cosine");
    const bool use_residual = GENERATE(false, true);
    INFO("metric=" << metric << ", use_residual=" << use_residual);
    auto params = nlohmann::json::parse(R"({
        "dtype": "float32",
        "dim": 64,
        "index_param": {
            "base_quantization_type": "saq",
            "saq_avg_bits": 4,
            "saq_random_rotation": true,
            "buckets_count": 4,
            "ivf_train_type": "random",
            "train_sample_count": 512,
            "use_reorder": false,
            "thread_count": 1
        }
    })");
    params["metric_type"] = metric;
    params["index_param"]["use_residual"] = use_residual;
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, metric);
    auto initial = vsag::Dataset::Make()
                       ->NumElements(initial_count)
                       ->Dim(dim)
                       ->Ids(dataset->base_->GetIds())
                       ->Float32Vectors(dataset->base_->GetFloat32Vectors())
                       ->Owner(false);
    auto added = vsag::Dataset::Make()
                     ->NumElements(base_count - initial_count)
                     ->Dim(dim)
                     ->Ids(dataset->base_->GetIds() + initial_count)
                     ->Float32Vectors(dataset->base_->GetFloat32Vectors() + initial_count * dim)
                     ->Owner(false);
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

    constexpr auto search_param = R"({"ivf":{"scan_buckets_count":4}})";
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

TEST_CASE("IVF dense native distance contract", "[distance_contract]") {
    using namespace fixtures;
    for (const auto* quantizer : {"fp32", "sq8", "pqfs"}) {
        auto param =
            IVFTestIndex::GenerateIVFBuildParametersString("l2", 16, quantizer, 8, "random");
        auto created = vsag::Factory::CreateIndex("ivf", param);
        REQUIRE(created.has_value());
        auto index = created.value();
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID));
        REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID));
        std::vector<float> values(64 * 16);
        std::vector<int64_t> labels(64);
        std::vector<std::string> paths(64, "a/b");
        for (int64_t i = 0; i < 64; ++i) {
            labels[i] = 100 + i;
            for (int64_t j = 0; j < 16; ++j) {
                values[i * 16 + j] = static_cast<float>((i + j) % 23) / 23.0F;
            }
        }
        auto base = vsag::Dataset::Make()
                        ->NumElements(64)
                        ->Dim(16)
                        ->Ids(labels.data())
                        ->Float32Vectors(values.data())
                        ->Paths(paths.data())
                        ->Owner(false);
        REQUIRE(index->Build(base).has_value());
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(16)
                         ->Float32Vectors(values.data())
                         ->Owner(false);
        for (bool precise : {false, true}) {
            auto raw = index->CalcDistanceById(values.data(), labels[1], precise);
            auto native = index->CalcDistanceById(query, labels[1], precise);
            REQUIRE(raw.has_value());
            REQUIRE(native.has_value());
            REQUIRE(std::abs(raw.value() - native.value()) < 1e-5F);
            int64_t candidates[] = {labels[1], -999, labels[0], labels[1], labels[0], -999};
            query->NumElements(2);
            auto batch = index->CalcDistancesById(query, candidates, 3, precise);
            REQUIRE(batch.has_value());
            REQUIRE(batch.value()->GetNumElements() == 2);
            REQUIRE(batch.value()->GetDim() == 3);
            REQUIRE(std::abs(batch.value()->GetDistances()[0] - raw.value()) < 1e-5F);
            REQUIRE(std::isnan(batch.value()->GetDistances()[1]));
            REQUIRE(batch.value()->GetValids() != nullptr);
            REQUIRE_FALSE(batch.value()->GetValids()[1]);
            auto top = index->CalcDistancesById(query, candidates, 3, precise, 2);
            REQUIRE(top.has_value());
            REQUIRE(top.value()->GetDim() == 2);
            for (int i = 0; i < 4; ++i) {
                REQUIRE(top.value()->GetIds()[i] != -999);
            }
            query->NumElements(1);
        }
    }
}

TEST_CASE("IVF CalcDistancesById rejects overflowing distance buffer",
          "[ft][ivf][distance_contract]") {
    auto param =
        fixtures::IVFTestIndex::GenerateIVFBuildParametersString("l2", 16, "fp32", 8, "random");
    auto created = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE(created.has_value());
    auto index = created.value();
    std::vector<float> values(64 * 16);
    std::vector<int64_t> labels(64);
    for (int64_t i = 0; i < 64; ++i) {
        labels[i] = 100 + i;
        for (int64_t j = 0; j < 16; ++j) {
            values[i * 16 + j] = static_cast<float>((i + j) % 23) / 23.0F;
        }
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(64)
                    ->Dim(16)
                    ->Ids(labels.data())
                    ->Float32Vectors(values.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    const int64_t candidate = labels[1];
    const int64_t overflowing_count = (int64_t{1} << 62) + 1;
    auto public_result =
        index->CalcDistancesById(values.data(), &candidate, overflowing_count, true, -1);
    REQUIRE_FALSE(public_result.has_value());
    REQUIRE(public_result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("IVF rejects unpackaged PQFS flat reorder", "[distance_contract]") {
    auto param = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", 16, "fp32,pqfs", 8, "random");
    auto created = vsag::Factory::CreateIndex("ivf", param);
    REQUIRE_FALSE(created.has_value());
    REQUIRE(created.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}

TEST_CASE("IVF builds with the documented GPU configuration", "[ft][ivf][pr]") {
    // The JSON the IVF page tells users to write, through the public API. Every
    // other test of this feature reaches the partition or the clustering
    // directly; this one checks that the four keys survive the whole path from
    // an index_param string to a built, searchable index whose answers do not
    // depend on the flag.
    //
    // What this catches is the plumbing: a key that fails to reach the partition
    // fails the build or the search here, which is what it is for. Deleting the
    // mapping for enable_gpu_build in ivf.cpp makes it fail.
    //
    // The id comparison is a weaker guard than it looks. scan_buckets_count
    // equals buckets_count, so every bucket is scanned and the neighbours do not
    // depend on where training put the centroids; that is what makes the
    // comparison deterministic across two independently trained indexes, and it
    // is also why a change in the clustering alone will not show up here. The
    // clustering itself is compared against the host path in
    // ivf_nearest_partition_test.cpp.
    //
    // gpu_min_work_threshold is left at its default, so the problem stays below
    // the offload floor and the run is the host's whether or not a device is
    // present. What is under test is the plumbing, not the kernels.
    constexpr int64_t dim = 64;
    constexpr int64_t base_count = 1000;
    auto build_param = [dim](bool gpu) {
        return fmt::format(R"({{
            "dtype": "float32",
            "metric_type": "l2",
            "dim": {},
            "index_param": {{
                "buckets_count": 32,
                "base_quantization_type": "fp32",
                "partition_strategy_type": "ivf",
                "ivf_train_type": "kmeans",
                "enable_gpu_build": {},
                "gpu_device_id": 0
            }}
        }})",
                           dim,
                           gpu ? "true" : "false");
    };

    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, base_count, "l2");
    constexpr int64_t topk = 10;
    auto query = fixtures::get_one_query(dataset->query_, 0);

    const std::string search_param = R"({"ivf":{"scan_buckets_count":32}})";
    auto ids_of = [](const vsag::DatasetPtr& result, int64_t count) {
        return std::vector<int64_t>(result->GetIds(), result->GetIds() + count);
    };

    std::vector<int64_t> without_backend;
    for (const bool gpu : {false, true}) {
        CAPTURE(gpu);
        auto index = vsag::Factory::CreateIndex("ivf", build_param(gpu));
        REQUIRE(index.has_value());
        REQUIRE(index.value()->Build(dataset->base_).has_value());

        auto search_result = index.value()->KnnSearch(query, topk, search_param);
        REQUIRE(search_result.has_value());
        REQUIRE(search_result.value()->GetDim() == topk);
        const auto ids = ids_of(search_result.value(), topk);

        if (not gpu) {
            without_backend = ids;
        } else {
            REQUIRE(ids == without_backend);
        }

        // Serializing and loading it back must work with no GPU setting in the
        // reader's parameters at all, and answer the same way.
        std::stringstream stream;
        REQUIRE(index.value()->Serialize(stream).has_value());
        auto reloaded = vsag::Factory::CreateIndex("ivf", build_param(false));
        REQUIRE(reloaded.has_value());
        REQUIRE(reloaded.value()->Deserialize(stream).has_value());
        auto reloaded_result = reloaded.value()->KnnSearch(query, topk, search_param);
        REQUIRE(reloaded_result.has_value());
        REQUIRE(ids_of(reloaded_result.value(), topk) == ids);
    }
}

TEST_CASE_PERSISTENT_FIXTURE(fixtures::IVFTestIndex,
                             "IVF Build With E-Means Training",
                             "[ft][ivf][pr]") {
    auto dim = 64;
    std::string param = fmt::format(R"(
    {{
        "dtype": "float32",
        "metric_type": "l2",
        "dim": {},
        "index_param": {{
            "buckets_count": 32,
            "base_quantization_type": "fp32",
            "partition_strategy_type": "ivf",
            "ivf_train_type": "e_means",
            "e_means_epochs": 3,
            "train_sample_count": 2048
        }}
    }}
    )",
                                    dim);

    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    auto dataset = fixtures::IVFTestIndex::pool.GetDatasetAndCreate(dim, 2048, "l2");
    fixtures::TestIndex::TestBuildIndex(index, dataset, true);

    auto serialize_result = index->Serialize();
    REQUIRE(serialize_result.has_value());
    auto restored = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, param, true);
    REQUIRE(restored->Deserialize(serialize_result.value()).has_value());

    auto search_param = fmt::format(fixtures::search_param_tmp, 32);
    fixtures::IVFTestIndex::TestGeneral(restored, dataset, search_param, 0.90F);
}

TEST_CASE("IVF custom distance profiling isolates concurrent requests",
          "[ft][search][ivf][custom_parallel][profile][pr]") {
    constexpr int64_t count = 256;
    constexpr int64_t dim = 4;
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> labels(count);
    for (int64_t i = 0; i < count; ++i) {
        labels[i] = i << 16;
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] = static_cast<float>((i * (d + 1)) % 37);
        }
    }
    auto params = fixtures::IVFTestIndex::GenerateIVFBuildParametersString(
        "l2", dim, "fp32", 8, "random", false, 1, false, 4);
    auto index = fixtures::TestIndex::TestFactory(fixtures::IVFTestIndex::name, params, true);
    auto base = vsag::Dataset::Make();
    base->NumElements(count)
        ->Dim(dim)
        ->Float32Vectors(vectors.data())
        ->Ids(labels.data())
        ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(dim)->Float32Vectors(vectors.data())->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 3;
    request.params_str_ = R"({"ivf":{"scan_buckets_count":8,"parallelism":4}})";
    request.distance_batch_size_ = 7;
    request.enable_filter_ = true;
    request.filter_ = std::make_shared<AllowEveryFourthLabelFilter>();
    request.distance_batch_func_ = [](const int64_t* ids, uint64_t n, float* scores) {
        for (uint64_t i = 0; i < n; ++i) {
            scores[i] = static_cast<float>(ids[i] >> 16);
        }
    };
    auto plain = index->SearchWithRequest(request);
    REQUIRE(plain.has_value());
    {
        auto first = request;
        auto second = request;
        first.profile_ = std::make_shared<vsag::SearchProfile>();
        second.profile_ = std::make_shared<vsag::SearchProfile>();
        // Callers are independent of the index's own worker pool.
        auto a = std::async(std::launch::async, [&] { return index->SearchWithRequest(first); });
        auto b = std::async(std::launch::async, [&] { return index->SearchWithRequest(second); });
        auto result_a = a.get();
        auto result_b = b.get();
        REQUIRE(result_a.has_value());
        REQUIRE(result_b.has_value());
        for (const auto& result : {result_a.value(), result_b.value()}) {
            REQUIRE(result->GetDim() == 3);
            for (int64_t k = 0; k < 3; ++k) {
                REQUIRE(result->GetIds()[k] == plain.value()->GetIds()[k]);
                REQUIRE(result->GetDistances()[k] == plain.value()->GetDistances()[k]);
            }
        }
        for (const auto& profile : {first.profile_, second.profile_}) {
            REQUIRE(profile->complete);
            REQUIRE(profile->wall.total_ns > 0);
            REQUIRE(profile->wall.scan_ns > 0);
            REQUIRE(profile->wall.total_ns >= profile->wall.scan_ns);
            REQUIRE(profile->workers.size() == 4);
            uint64_t scored = 0, buckets = 0;
            for (const auto& worker : profile->workers) {
                scored += worker.distance_candidates;
                buckets += worker.buckets;
#if defined(__linux__)
                REQUIRE(worker.cpu_available);
#endif
                REQUIRE(worker.end_ns >= worker.start_ns);
                REQUIRE(worker.end_ns <= profile->wall.scan_ns);
                REQUIRE(worker.execution_ns >= worker.distance_callback_ns);
            }
            REQUIRE(scored == count);
            REQUIRE(buckets == 8);
            const auto report = profile->ToString(42);
            REQUIRE(report.find("[IVF_PROFILE] query=42") != std::string::npos);
            REQUIRE(report.find("[IVF_WORKER] query=42 worker=3") != std::string::npos);
            REQUIRE(report.find("scan_avg_cores=") != std::string::npos);
            profile->workers[0].cpu_available = false;
            const auto unavailable = profile->ToString(42);
            REQUIRE(unavailable.find("worker_cpu_ms=NA") != std::string::npos);
            REQUIRE(unavailable.find("scan_avg_cores=NA") != std::string::npos);
        }
        // Sequential reuse resets the output instead of accumulating a previous query.
        REQUIRE(index->SearchWithRequest(first).has_value());
        REQUIRE(first.profile_->complete);
        uint64_t reused_count = 0;
        for (const auto& worker : first.profile_->workers)
            reused_count += worker.distance_candidates;
        REQUIRE(reused_count == count);
        first.distance_batch_func_ = [](const int64_t*, uint64_t, float*) {
            throw std::runtime_error("profile callback failure");
        };
        REQUIRE_FALSE(index->SearchWithRequest(first).has_value());
        REQUIRE_FALSE(first.profile_->complete);
        REQUIRE(first.profile_->wall.total_ns > 0);
        first.distance_batch_func_ = request.distance_batch_func_;
        REQUIRE(index->SearchWithRequest(first).has_value());
        REQUIRE(first.profile_->complete);
    }
    request.profile_ = std::make_shared<vsag::SearchProfile>();
    auto original_callback = request.distance_batch_func_;
    std::mutex gate;
    std::condition_variable condition;
    bool entered = false, release = false;
    request.distance_batch_func_ = [&](const int64_t* ids, uint64_t n, float* scores) {
        {
            std::unique_lock<std::mutex> lock(gate);
            entered = true;
            condition.notify_all();
            condition.wait(lock, [&] { return release; });
        }
        original_callback(ids, n, scores);
    };
    auto active = std::async(std::launch::async, [&] { return index->SearchWithRequest(request); });
    bool started;
    {
        std::unique_lock<std::mutex> lock(gate);
        started = condition.wait_for(lock, std::chrono::seconds(10), [&] { return entered; });
    }
    // Do not assert before releasing the waiting callback: an assertion unwinds futures.
    bool rejected = false;
    if (started) {
        rejected = not index->SearchWithRequest(request).has_value();
    }
    {
        std::lock_guard<std::mutex> lock(gate);
        release = true;
    }
    condition.notify_all();
    auto finished = active.get();
    REQUIRE(started);
    REQUIRE(rejected);
    REQUIRE(finished.has_value());
    REQUIRE(request.profile_->complete);
    request.distance_batch_func_ = nullptr;
    REQUIRE_FALSE(index->SearchWithRequest(request).has_value());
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
