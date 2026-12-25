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

#include "ivf.h"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <exception>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <unordered_map>

#include "algorithm/inner_index_interface.h"
#include "analyzer/analyze_options.h"
#include "analyzer/analyzer.h"
#include "datacell/bucket_datacell_parameter.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/flatten_interface.h"
#include "flat_bucket_searcher.h"
#include "gno_imi_partition.h"
#include "graph_bucket_searcher.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/reorder/bucket_reorder.h"
#include "impl/reorder/flatten_reorder.h"
#include "index/index_impl.h"
#include "inner_string_params.h"
#include "ivf_input.h"
#include "ivf_nearest_partition.h"
#include "quantization/rabitq_quantization/rabitq_quantizer_parameter.h"
#include "query_context.h"
#include "rabitq_split_bucket_searcher.h"
#include "storage/stream_writer.h"
#include "utils/float_utils.h"
#include "utils/merge_rollback.h"
#include "utils/util_functions.h"
#include "vsag_exception.h"

namespace vsag {

namespace {

void
check_ivf_data_type(DataTypes data_type) {
    if (data_type == DataTypes::DATA_TYPE_INT8) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            fmt::format("IVF not support {} datatype", DATATYPE_INT8));
    }
    if (data_type != DataTypes::DATA_TYPE_FLOAT && data_type != DataTypes::DATA_TYPE_FP16 &&
        data_type != DataTypes::DATA_TYPE_BF16) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            fmt::format("IVF requires float32, float16 or bfloat16 datatype, got {}",
                        ToString(data_type)));
    }
}

BucketDataCellParamPtr
make_precise_bucket_param(const IVFParameterPtr& param) {
    auto precise_bucket_param = std::make_shared<BucketDataCellParameter>();
    precise_bucket_param->io_parameter = param->precise_codes_param->io_parameter;
    precise_bucket_param->quantizer_parameter = param->precise_codes_param->quantizer_parameter;
    precise_bucket_param->buckets_count = param->bucket_param->buckets_count;
    precise_bucket_param->use_residual_ = false;
    return precise_bucket_param;
}

class SplitBucketReorder final : public ReorderInterface {
public:
    SplitBucketReorder(BucketInterfacePtr bucket, Allocator* allocator)
        : bucket_(std::move(bucket)), allocator_(allocator) {
    }

    DistHeapPtr
    Reorder(const DistHeapPtr& input,
            const void* query,
            int64_t topk,
            QueryContext& ctx,
            IteratorFilterContext* /*iter_ctx*/,
            const DistanceRecordVector* /*records*/,
            const std::optional<float>& distance_threshold,
            const ComputerInterfacePtr& preset_computer) override {
        const uint64_t candidate_count = input == nullptr ? 0 : input->Size();
        topk = std::min(topk, static_cast<int64_t>(candidate_count));
        auto result = DistanceHeap::MakeInstanceBySize<true, false>(this->allocator_, topk);
        if (candidate_count == 0 or topk == 0) {
            return result;
        }

        Allocator* query_allocator = select_query_allocator(ctx.alloc, this->allocator_);
        Vector<InnerIdType> ids(candidate_count, query_allocator);
        Vector<float> hints(candidate_count, query_allocator);
        Vector<float> distances(candidate_count, query_allocator);
        const auto* candidates_with_auxiliary = input->GetDataWithAuxiliary();
        const auto* candidates = candidates_with_auxiliary == nullptr ? input->GetData() : nullptr;
        Vector<float> candidate_filter_inner_products(
            candidates_with_auxiliary == nullptr ? 0 : candidate_count, query_allocator);
        Vector<BucketIdType> candidate_source_bucket_ids(
            candidates_with_auxiliary == nullptr ? 0 : candidate_count, query_allocator);
        Vector<InnerIdType> candidate_source_offset_ids(
            candidates_with_auxiliary == nullptr ? 0 : candidate_count, query_allocator);
        Vector<uint64_t> candidate_source_versions(
            candidates_with_auxiliary == nullptr ? 0 : candidate_count, query_allocator);
        for (uint64_t i = 0; i < candidate_count; ++i) {
            const auto& record = candidates_with_auxiliary == nullptr
                                     ? candidates[i]
                                     : candidates_with_auxiliary[i].record;
            hints[i] = record.first;
            ids[i] = record.second;
            if (candidates_with_auxiliary != nullptr) {
                candidate_filter_inner_products[i] = candidates_with_auxiliary[i].auxiliary;
                candidate_source_bucket_ids[i] = candidates_with_auxiliary[i].source_bucket_id;
                candidate_source_offset_ids[i] = candidates_with_auxiliary[i].source_offset_id;
                candidate_source_versions[i] = candidates_with_auxiliary[i].source_version;
            }
        }
        if (ctx.stats != nullptr) {
            ctx.stats->reorder_candidate_count.fetch_add(static_cast<uint32_t>(candidate_count),
                                                         std::memory_order_relaxed);
            ctx.stats->reorder_distance_count.fetch_add(static_cast<uint32_t>(candidate_count),
                                                        std::memory_order_relaxed);
        }
        auto computer =
            preset_computer == nullptr ? this->bucket_->FactoryComputer(query) : preset_computer;
        {
            ScopedDistancePhase scoped(ctx, DistanceEvaluationPhase::RERANK);
            if (candidates_with_auxiliary != nullptr) {
                this->bucket_->QueryWithCandidateFilterInnerProductBySource(
                    distances.data(),
                    hints.data(),
                    candidate_filter_inner_products.data(),
                    candidate_source_bucket_ids.data(),
                    candidate_source_offset_ids.data(),
                    candidate_source_versions.data(),
                    computer,
                    ids.data(),
                    static_cast<InnerIdType>(candidate_count),
                    &ctx);
            } else {
                this->bucket_->QueryWithDistanceHintByInnerId(
                    distances.data(),
                    hints.data(),
                    computer,
                    ids.data(),
                    static_cast<InnerIdType>(candidate_count),
                    &ctx);
            }
        }
        for (uint64_t i = 0; i < candidate_count; ++i) {
            if (ctx.reasoning_ctx != nullptr) {
                ctx.reasoning_ctx->RecordReorder(ids[i], hints[i], distances[i]);
            }
            if (distance_threshold.has_value() and
                (not IsFiniteFloatBits(distances[i]) or distances[i] > *distance_threshold)) {
                continue;
            }
            if (result->Size() < static_cast<uint64_t>(topk) or
                distances[i] < result->Top().first) {
                result->Push(distances[i], ids[i]);
                if (result->Size() > static_cast<uint64_t>(topk)) {
                    result->Pop();
                }
            }
        }
        return result;
    }

private:
    BucketInterfacePtr bucket_{nullptr};
    Allocator* allocator_{nullptr};
};

}  // namespace

JsonType
build_default_ivf_param(const JsonType& external_param) {
    const auto base_quantization_type = external_param.Contains(IVF_BASE_QUANTIZATION_TYPE)
                                            ? external_param[IVF_BASE_QUANTIZATION_TYPE].GetString()
                                            : QUANTIZATION_TYPE_VALUE_FP32;
    const auto base_io_type = external_param.Contains(IVF_BASE_IO_TYPE)
                                  ? external_param[IVF_BASE_IO_TYPE].GetString()
                                  : IO_TYPE_VALUE_MEMORY_IO;
    const auto precise_quantization_type =
        external_param.Contains(IVF_PRECISE_QUANTIZATION_TYPE)
            ? external_param[IVF_PRECISE_QUANTIZATION_TYPE].GetString()
            : QUANTIZATION_TYPE_VALUE_FP32;
    const auto precise_io_type = external_param.Contains(IVF_PRECISE_IO_TYPE)
                                     ? external_param[IVF_PRECISE_IO_TYPE].GetString()
                                     : IO_TYPE_VALUE_BLOCK_MEMORY_IO;
    JsonType json;
    json[TYPE_KEY].SetString(INDEX_TYPE_IVF);
    json[IVF_TRAIN_TYPE_KEY].SetString(IVF_TRAIN_TYPE_KMEANS);
    json[USE_ATTRIBUTE_FILTER_KEY].SetBool(false);
    json[USE_REORDER_KEY].SetBool(false);
    json[BUILD_THREAD_COUNT_KEY].SetInt(1);

    auto bucket =
        BucketDataCellParameter::CreateDefault(base_quantization_type, base_io_type)->ToJson();
    bucket[BUCKETS_COUNT_KEY].SetInt(10);
    bucket[BUCKET_USE_RESIDUAL_KEY].SetBool(false);
    json[BUCKET_PARAMS_KEY].SetJson(bucket);

    JsonType partition;
    partition[IVF_PARTITION_STRATEGY_TYPE_KEY].SetString(IVF_PARTITION_STRATEGY_TYPE_NEAREST);
    partition[IVF_TRAIN_TYPE_KEY].SetString(IVF_TRAIN_TYPE_KMEANS);
    partition[IVF_USE_ROUTE_GRAPH_KEY].SetBool(true);
    partition[IVF_PARTITION_STRATEGY_TYPE_GNO_IMI][GNO_IMI_FIRST_ORDER_BUCKETS_COUNT_KEY].SetInt(
        10);
    partition[IVF_PARTITION_STRATEGY_TYPE_GNO_IMI][GNO_IMI_SECOND_ORDER_BUCKETS_COUNT_KEY].SetInt(
        10);
    json[IVF_PARTITION_STRATEGY_PARAMS_KEY].SetJson(partition);
    json[BUCKET_PER_DATA_KEY].SetInt(1);
    json[PRECISE_CODES_LAYOUT_KEY].SetString(PRECISE_CODES_LAYOUT_VALUE_FLAT);

    auto precise =
        FlattenDataCellParameter::CreateDefault(precise_quantization_type, precise_io_type)
            ->ToJson();
    json[PRECISE_CODES_KEY].SetJson(precise);
    json[ATTR_PARAMS_KEY][ATTR_HAS_BUCKETS_KEY].SetBool(true);
    json[GRAPH_BUILD_THRESHOLD_KEY].SetInt(0);
    return json;
}

ParamPtr
IVF::CheckAndMappingExternalParam(const JsonType& external_param,
                                  const IndexCommonParam& common_param) {
    check_ivf_data_type(common_param.data_type_);

    auto inner_json = build_default_ivf_param(external_param);
    for (const auto& [key, ignored] : external_param.GetInnerJson()->items()) {
        (void)ignored;
        auto value = external_param[key];
        if (key == IVF_BASE_QUANTIZATION_TYPE) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == IVF_BASE_IO_TYPE) {
            inner_json[BUCKET_PARAMS_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == IVF_BASE_FILE_PATH) {
            inner_json[BUCKET_PARAMS_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == IVF_BASE_CACHE_TOTAL_SIZE) {
            inner_json[BUCKET_PARAMS_KEY][IO_PARAMS_KEY][READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetJson(
                value);
        } else if (key == IVF_PRECISE_QUANTIZATION_TYPE) {
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == IVF_PRECISE_IO_TYPE) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == IVF_PRECISE_FILE_PATH) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(value);
        } else if (key == IVF_PRECISE_CACHE_TOTAL_SIZE) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_TOTAL_CACHE_SIZE_KEY].SetJson(
                value);
        } else if (key == IVF_BUCKETS_COUNT) {
            inner_json[BUCKET_PARAMS_KEY][BUCKETS_COUNT_KEY].SetJson(value);
        } else if (key == IVF_TRAIN_TYPE) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_TRAIN_TYPE_KEY].SetJson(value);
        } else if (key == IVF_PARTITION_STRATEGY_TYPE_KEY) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_PARTITION_STRATEGY_TYPE_KEY].SetJson(
                value);
        } else if (key == IVF_USE_ROUTE_GRAPH) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_USE_ROUTE_GRAPH_KEY].SetJson(value);
        } else if (key == IVF_ENABLE_GPU_BUILD) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_ENABLE_GPU_BUILD_KEY].SetJson(value);
        } else if (key == IVF_GPU_DEVICE_ID) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_GPU_DEVICE_ID_KEY].SetJson(value);
        } else if (key == IVF_GPU_MEMORY_BUDGET) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_GPU_MEMORY_BUDGET_KEY].SetJson(value);
        } else if (key == IVF_GPU_MIN_WORK_THRESHOLD) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_GPU_MIN_WORK_THRESHOLD_KEY].SetJson(
                value);
        } else if (key == IVF_KMEANS_ITER_COUNT) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_KMEANS_ITER_COUNT_KEY].SetJson(value);
        } else if (key == IVF_E_MEANS_EPOCHS) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_E_MEANS_EPOCHS_KEY].SetJson(value);
        } else if (key == GNO_IMI_FIRST_ORDER_BUCKETS_COUNT) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_PARTITION_STRATEGY_TYPE_GNO_IMI]
                      [GNO_IMI_FIRST_ORDER_BUCKETS_COUNT_KEY]
                          .SetJson(value);
        } else if (key == GNO_IMI_SECOND_ORDER_BUCKETS_COUNT) {
            inner_json[IVF_PARTITION_STRATEGY_PARAMS_KEY][IVF_PARTITION_STRATEGY_TYPE_GNO_IMI]
                      [GNO_IMI_SECOND_ORDER_BUCKETS_COUNT_KEY]
                          .SetJson(value);
        } else if (key == BUCKET_PER_DATA_KEY) {
            inner_json[BUCKET_PER_DATA_KEY].SetJson(value);
        } else if (key == IVF_USE_REORDER) {
            inner_json[USE_REORDER_KEY].SetJson(value);
        } else if (key == IVF_PRECISE_CODES_LAYOUT) {
            inner_json[PRECISE_CODES_LAYOUT_KEY].SetJson(value);
        } else if (key == IVF_USE_RESIDUAL) {
            inner_json[BUCKET_PARAMS_KEY][BUCKET_USE_RESIDUAL_KEY].SetJson(value);
        } else if (key == USE_ATTRIBUTE_FILTER) {
            inner_json[USE_ATTRIBUTE_FILTER_KEY].SetJson(value);
        } else if (key == IVF_BASE_PQ_DIM) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][PRODUCT_QUANTIZATION_DIM_KEY]
                .SetJson(value);
        } else if (key == RABITQ_PCA_DIM) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][PCA_DIM_KEY].SetJson(value);
        } else if (key == RABITQ_BITS_PER_DIM_QUERY) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_QUERY_KEY]
                          .SetJson(value);
        } else if (key == RABITQ_BITS_PER_DIM_BASE) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY]
                          .SetJson(value);
        } else if (key == RABITQ_BITS_PER_DIM_PRECISE) {
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY]
                          .SetJson(value);
        } else if (key == HGRAPH_BASE_SUPPLEMENT_IO_TYPE) {
            inner_json[BUCKET_PARAMS_KEY][SUPPLEMENT_IO_PARAMS_KEY][TYPE_KEY].SetJson(value);
        } else if (key == HGRAPH_BASE_SUPPLEMENT_FILE_PATH) {
            inner_json[BUCKET_PARAMS_KEY][SUPPLEMENT_IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(
                value);
        } else if (key == RABITQ_VERSION) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][RABITQ_QUANTIZATION_VERSION_KEY]
                .SetJson(value);
        } else if (key == RABITQ_ERROR_RATE) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY]
                      [RABITQ_QUANTIZATION_ERROR_RATE_KEY]
                          .SetJson(value);
        } else if (key == RABITQ_USE_FHT) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][USE_FHT_KEY].SetJson(value);
        } else if (key == FAST_ENCODE_RABITQ) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_KEY].SetJson(
                value);
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_KEY].SetJson(
                value);
        } else if (key == FAST_ENCODE_RABITQ_ROUNDS) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_ROUNDS_KEY]
                .SetJson(value);
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][FAST_ENCODE_RABITQ_ROUNDS_KEY]
                .SetJson(value);
        } else if (key == SAQ_AVG_BITS) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][SAQ_AVG_BITS_KEY].SetJson(value);
        } else if (key == SAQ_SEGMENT_COUNT) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][SAQ_SEGMENT_COUNT_KEY].SetJson(
                value);
        } else if (key == SAQ_RANDOM_ROTATION) {
            inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY][SAQ_RANDOM_ROTATION_KEY].SetJson(
                value);
        } else if (key == IVF_THREAD_COUNT) {
            inner_json[BUILD_THREAD_COUNT_KEY].SetJson(value);
        } else if (key == TRAIN_SAMPLE_COUNT_KEY) {
            inner_json[TRAIN_SAMPLE_COUNT_KEY].SetJson(value);
        } else if (key == GRAPH_BUILD_THRESHOLD_KEY) {
            inner_json[GRAPH_BUILD_THRESHOLD_KEY].SetJson(value);
        } else if (key == IVF_BASE_ENABLE_READ_CACHE) {
            inner_json[BUCKET_PARAMS_KEY][IO_PARAMS_KEY][READ_CACHE_ENABLED_KEY].SetJson(value);
        } else if (key == IVF_PRECISE_ENABLE_READ_CACHE) {
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][READ_CACHE_ENABLED_KEY].SetJson(value);
        } else {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("invalid config param: {}", key));
        }
    }

    if (external_param.Contains(RABITQ_BITS_PER_DIM_PRECISE)) {
        CHECK_ARGUMENT(
            external_param.Contains(RABITQ_BITS_PER_DIM_BASE),
            fmt::format("{} requires {}", RABITQ_BITS_PER_DIM_PRECISE, RABITQ_BITS_PER_DIM_BASE));
        CHECK_ARGUMENT(external_param.Contains(IVF_BASE_QUANTIZATION_TYPE) and
                           external_param[IVF_BASE_QUANTIZATION_TYPE].GetString() ==
                               QUANTIZATION_TYPE_VALUE_RABITQ,
                       fmt::format("{} requires {}={}",
                                   RABITQ_BITS_PER_DIM_PRECISE,
                                   IVF_BASE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_RABITQ));
        CHECK_ARGUMENT(external_param.Contains(IVF_PRECISE_QUANTIZATION_TYPE) and
                           external_param[IVF_PRECISE_QUANTIZATION_TYPE].GetString() ==
                               QUANTIZATION_TYPE_VALUE_RABITQ,
                       fmt::format("{} requires {}={}",
                                   RABITQ_BITS_PER_DIM_PRECISE,
                                   IVF_PRECISE_QUANTIZATION_TYPE,
                                   QUANTIZATION_TYPE_VALUE_RABITQ));
        CHECK_ARGUMENT(
            external_param.Contains(IVF_USE_REORDER) and
                external_param[IVF_USE_REORDER].IsBool() and
                external_param[IVF_USE_REORDER].GetBool(),
            fmt::format("{} requires {}=true", RABITQ_BITS_PER_DIM_PRECISE, IVF_USE_REORDER));

        const int64_t filter_bits = external_param[RABITQ_BITS_PER_DIM_BASE].GetInt();
        const int64_t supplement_bits = external_param[RABITQ_BITS_PER_DIM_PRECISE].GetInt();
        const auto filter_bits_error =
            fmt::format("{} must be in [1, 8], got {}", RABITQ_BITS_PER_DIM_BASE, filter_bits);
        CHECK_ARGUMENT(filter_bits >= 1, filter_bits_error);
        CHECK_ARGUMENT(filter_bits <= 8, filter_bits_error);
        const auto supplement_bits_error = fmt::format(
            "{} must be in [1, 8], got {}", RABITQ_BITS_PER_DIM_PRECISE, supplement_bits);
        CHECK_ARGUMENT(supplement_bits >= 1, supplement_bits_error);
        CHECK_ARGUMENT(supplement_bits <= 8, supplement_bits_error);
        CHECK_ARGUMENT(filter_bits + supplement_bits <= 8,
                       fmt::format("{} + {} must be no greater than 8, got {}",
                                   RABITQ_BITS_PER_DIM_BASE,
                                   RABITQ_BITS_PER_DIM_PRECISE,
                                   filter_bits + supplement_bits));
        if (external_param.Contains(RABITQ_BITS_PER_DIM_QUERY)) {
            CHECK_ARGUMENT(
                external_param[RABITQ_BITS_PER_DIM_QUERY].GetInt() == 32,
                fmt::format("split storage requires {} to be 32", RABITQ_BITS_PER_DIM_QUERY));
        }
        CHECK_ARGUMENT(inner_json[BUCKET_PER_DATA_KEY].GetInt() == 1,
                       "IVF RaBitQ split storage requires buckets_per_data=1");
        CHECK_ARGUMENT(inner_json[GRAPH_BUILD_THRESHOLD_KEY].GetInt() == 0,
                       "IVF RaBitQ split storage does not support bucket graphs");

        auto quant_json = inner_json[BUCKET_PARAMS_KEY][QUANTIZATION_PARAMS_KEY];
        quant_json[RABITQ_QUANTIZATION_VERSION_KEY].SetString(
            RaBitQuantizerParameter::RABITQ_VERSION_SPLIT);
        quant_json[RABITQ_QUANTIZATION_BITS_PER_DIM_QUERY_KEY].SetInt(32);
        quant_json[RABITQ_QUANTIZATION_BITS_PER_DIM_FILTER_KEY].SetInt(filter_bits);
        quant_json[RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY].SetInt(filter_bits + supplement_bits);
    }

    auto ivf_parameter = std::make_shared<IVFParameter>();
    ivf_parameter->FromJson(inner_json);

    return ivf_parameter;
}

IVF::IVF(const IVFParameterPtr& param, const IndexCommonParam& common_param)
    : IVF(
          param,
          [&] {
              check_ivf_data_type(common_param.data_type_);
              return common_param;
          }(),
          PrivateTrainingRowsPilot{}) {
}

IVF::IVF(const IVFParameterPtr& param,
         const IndexCommonParam& common_param,
         PrivateTrainingRowsPilot /*pilot*/)
    : InnerIndexInterface(param, common_param),
      buckets_per_data_(param->buckets_per_data),
      location_map_(common_param.allocator_.get()),
      bucket_graphs_(common_param.allocator_.get()),
      common_param_(common_param) {
    this->bucket_ = BucketInterface::MakeInstance(param->bucket_param, common_param);
    if (this->bucket_ == nullptr) {
        throw VsagException(ErrorType::INTERNAL_ERROR, "bucket init error");
    }
    if (this->bucket_->SupportSplitCodeStorage()) {
        this->bucket_searcher_ = std::make_shared<RaBitQSplitBucketSearcher>();
    } else {
        this->bucket_searcher_ = std::make_shared<FlatBucketSearcher>();
    }

    // Initialize thread pool before partition strategy construction
    this->thread_pool_ = common_param.thread_pool_;
    if (param->build_thread_count > 1 and this->thread_pool_ == nullptr) {
        this->thread_pool_ = SafeThreadPool::FactoryDefaultThreadPool();
        this->thread_pool_->SetPoolSize(param->build_thread_count);
    }

    // Create modified common_param with the initialized thread_pool_
    IndexCommonParam modified_common_param = common_param;
    modified_common_param.thread_pool_ = this->thread_pool_;

    if (param->ivf_partition_strategy_parameter->partition_strategy_type ==
        IVFPartitionStrategyType::IVF) {
        this->partition_strategy_ = std::make_shared<IVFNearestPartition>(
            bucket_->bucket_count_, modified_common_param, param->ivf_partition_strategy_parameter);
    } else if (param->ivf_partition_strategy_parameter->partition_strategy_type ==
               IVFPartitionStrategyType::GNO_IMI) {
        this->partition_strategy_ = std::make_shared<GNOIMIPartition>(
            modified_common_param, param->ivf_partition_strategy_parameter);
    }
    if (this->use_reorder_) {
        if (this->bucket_->SupportSplitCodeStorage()) {
            this->reorder_ = std::make_shared<SplitBucketReorder>(this->bucket_, this->allocator_);
        } else if (param->precise_codes_layout == PRECISE_CODES_LAYOUT_VALUE_BUCKET) {
            this->precise_bucket_ = BucketInterface::MakeInstance(make_precise_bucket_param(param),
                                                                  modified_common_param);
            CHECK_ARGUMENT(this->precise_bucket_ != nullptr,
                           "unsupported IO or quantizer for IVF precise bucket");
            this->reorder_ = std::make_shared<BucketReorder>(
                this->precise_bucket_,
                [this](InnerIdType inner_id) { return this->get_location(inner_id); },
                allocator_);
        } else {
            // IVF widens native half rows before passing them to precise flat codes.
            auto reorder_common_param = modified_common_param;
            reorder_common_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
            this->reorder_codes_ =
                FlattenInterface::MakeInstance(param->precise_codes_param, reorder_common_param);
            this->reorder_ = std::make_shared<FlattenReorder>(this->reorder_codes_, allocator_);
        }
    }
    if (param->bucket_param->use_residual_) {
        this->bucket_->SetStrategy(partition_strategy_);
    }

    this->graph_param_ = param->graph_param;
    this->graph_build_threshold_ = param->graph_build_threshold;
    if (this->graph_build_threshold_ > 0) {
        this->bucket_searcher_ = std::make_shared<GraphBucketSearcher>(
            this->graph_build_threshold_, this->bucket_graphs_, this->allocator_);
    }

    if (bucket_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32) {
        this->has_raw_vector_ = true;
    }
}

void
IVF::GetCodeByInnerId(InnerIdType inner_id, uint8_t* data) const {
    auto [bucket_id, offset_id] = this->get_location(inner_id);
    this->bucket_->GetCodesById(bucket_id, offset_id, data);
}

int64_t
IVF::GetNumElements() const {
    return this->total_elements_ - this->delete_count_;
}

namespace {
// Package is not idempotent. Restore each successfully unpacked store exactly
// once, even if the other store fails, preserving the original I/O error.
template <typename Operation>
void
with_unpacked_buckets(const BucketInterfacePtr& basic,
                      const BucketInterfacePtr& precise,
                      Operation operation) {
    bool basic_unpacked = false;
    bool precise_unpacked = false;
    std::exception_ptr error;
    try {
        // PQFastScan rolls a throwing Unpack back from packed bytes internally.
        // Never Package a mixed or already restored layout a second time.
        basic->Unpack();
        basic_unpacked = true;
        if (precise != nullptr) {
            precise->Unpack();
            precise_unpacked = true;
        }
        operation();
    } catch (...) {
        error = std::current_exception();
    }
    const auto restore = [&](const BucketInterfacePtr& bucket) {
        try {
            bucket->Package();
            // Repacking rewrites the source too. Surface deferred errors before
            // returning to the label publication callback.
            bucket->Flush();
        } catch (...) {
            if (not error) {
                error = std::current_exception();
            }
        }
    };
    if (basic_unpacked) {
        restore(basic);
    }
    if (precise_unpacked) {
        restore(precise);
    }
    if (error) {
        std::rethrow_exception(error);
    }
}
}  // namespace

void
IVF::Merge(const std::vector<MergeUnit>& merge_units) {
    // Reject outstanding deferred errors on every shard before mutating any store.
    this->bucket_->Flush();
    if (precise_bucket_ != nullptr) {
        this->precise_bucket_->Flush();
    }
    if (reorder_codes_ != nullptr) {
        this->reorder_codes_->Flush();
    }
    for (const auto& unit : merge_units) {
        this->preflight_merge_source(unit);
    }
    if (merge_units.empty()) {
        return;
    }
    with_unpacked_buckets(bucket_, precise_bucket_, [&] {
        const auto original_count = total_elements_;
        try {
            for (const auto& unit : merge_units) {
                this->merge_one_unit(unit);
            }
        } catch (...) {
            // Earlier units are already visible. Finish their lookup table even
            // if a later source failed after the whole-operation preflight.
            if (total_elements_ != original_count) {
                TryMergeRollback("IVF locations", [&] { this->fill_location_map(); });
            }
            throw;
        }
        this->fill_location_map();
    });
    if (this->reorder_codes_ != nullptr) {
        this->reorder_codes_->Flush();
    }
}

void
IVF::preflight_merge_source(const MergeUnit& unit) {
    check_merge_illegal(unit);
    const auto other_index = std::dynamic_pointer_cast<IVF>(
        std::dynamic_pointer_cast<IndexImpl<IVF>>(unit.index)->GetInnerIndex());
    other_index->bucket_->Flush();
    if (other_index->precise_bucket_ != nullptr) {
        other_index->precise_bucket_->Flush();
    }
    if (other_index->reorder_codes_ != nullptr) {
        other_index->reorder_codes_->Flush();
    }
}

std::pair<BucketIdType, InnerIdType>
IVF::get_location(InnerIdType inner_id) const {
    auto loc = this->location_map_[inner_id];
    constexpr uint64_t mask = (1ULL << LOCATION_SPLIT_BIT) - 1ULL;
    auto bucket_id = static_cast<BucketIdType>(loc >> LOCATION_SPLIT_BIT);
    auto offset_id = static_cast<InnerIdType>(loc & mask);
    return {bucket_id, offset_id};
}

InnerIndexPtr
IVF::ExportModel(const IndexCommonParam& param) const {
    auto index = std::make_shared<IVF>(this->create_param_ptr_, param);
    IVFPartitionStrategy::Clone(this->partition_strategy_, index->partition_strategy_);
    this->bucket_->ExportModel(index->bucket_);
    if (precise_bucket_ != nullptr) {
        this->precise_bucket_->ExportModel(index->precise_bucket_);
    } else if (reorder_codes_ != nullptr) {
        this->reorder_codes_->ExportModel(index->reorder_codes_);
    }
    index->is_trained_ = this->is_trained_;
    return index;
}

void
IVF::merge_one_unit(const MergeUnit& unit) {
    const auto other_index = std::dynamic_pointer_cast<IVF>(
        std::dynamic_pointer_cast<IndexImpl<IVF>>(unit.index)->GetInnerIndex());
    auto bucket_bias = static_cast<InnerIdType>(this->total_elements_ * this->buckets_per_data_);
    const auto copy_rows = [&] {
        with_unpacked_buckets(other_index->bucket_, other_index->precise_bucket_, [&] {
            // PQFastScan Unpack rewrites the source after preflight. Drain both
            // layouts before MergeOther starts appending buckets one at a time.
            other_index->bucket_->Flush();
            if (precise_bucket_ != nullptr) {
                other_index->precise_bucket_->Flush();
            }
            bucket_->MergeOther(other_index->bucket_, bucket_bias);
            if (precise_bucket_ != nullptr) {
                precise_bucket_->MergeOther(other_index->precise_bucket_, bucket_bias);
            } else if (reorder_codes_ != nullptr) {
                reorder_codes_->MergeOther(other_index->reorder_codes_, total_elements_);
                // Commit before source repacking can throw and before publishing labels.
                reorder_codes_->Flush();
            }
        });
        bucket_->Flush();
        if (precise_bucket_) {
            precise_bucket_->Flush();
        }
    };
    auto undo_basic = bucket_->PrepareMergeRollback();
    auto undo_precise = precise_bucket_ ? precise_bucket_->PrepareMergeRollback() : nullptr;
    const auto old_reorder_count = reorder_codes_ ? reorder_codes_->TotalCount() : 0;
    try {
        label_table_->MergeOther(other_index->label_table_, unit.id_map_func, copy_rows);
    } catch (...) {
        TryMergeRollback("IVF basic buckets", undo_basic);
        if (undo_precise) {
            TryMergeRollback("IVF precise buckets", undo_precise);
        }
        if (reorder_codes_) {
            reorder_codes_->RestoreTotalCount(old_reorder_count);
        }
        throw;
    }
    total_elements_ += other_index->total_elements_;
}

void
IVF::check_merge_illegal(const vsag::MergeUnit& unit) const {
    auto index = std::dynamic_pointer_cast<IndexImpl<IVF>>(unit.index);
    if (index == nullptr) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            "Merge Failed: index type not match, try to merge a non-ivf index to an IVF index");
    }
    auto other_ivf_index = std::dynamic_pointer_cast<IVF>(
        std::dynamic_pointer_cast<IndexImpl<IVF>>(unit.index)->GetInnerIndex());
    if (other_ivf_index->use_reorder_ != this->use_reorder_) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            fmt::format("Merge Failed: ivf use_reorder not match, current "
                                        "index is {}, other index is {}",
                                        this->use_reorder_,
                                        other_ivf_index->use_reorder_));
    }
    if ((other_ivf_index->precise_bucket_ == nullptr) != (this->precise_bucket_ == nullptr)) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "Merge Failed: IVF precise codes layout does not match");
    }
    auto cur_model = this->ExportModel(index->GetCommonParam());
    std::stringstream ss1;
    std::stringstream ss2;
    IOStreamWriter writer1(ss1);
    cur_model->Serialize(writer1);

    cur_model.reset();
    auto other_model = other_ivf_index->ExportModel(index->GetCommonParam());
    IOStreamWriter writer2(ss2);
    other_model->Serialize(writer2);

    other_model.reset();

    if (not check_equal_on_string_stream(ss1, ss2)) {
        throw VsagException(
            ErrorType::INVALID_ARGUMENT,
            "Merge Failed: IVF model not match, try to merge a different model ivf index");
    }
}

void
IVF::GetAttributeSetByInnerId(InnerIdType inner_id, AttributeSet* attr) const {
    auto [bucket_id, bucket_offset] = this->get_location(inner_id);
    this->attr_filter_index_->GetAttribute(bucket_id, bucket_offset, attr);
}

DatasetPtr
IVF::CalcDistancesById(const float* query,
                       const int64_t* ids,
                       int64_t count,
                       bool calculate_precise_distance,
                       int64_t topk) const {
    CHECK_ARGUMENT(count >= 0, "CalcDistancesById count must be non-negative");
    CHECK_ARGUMENT(
        static_cast<uint64_t>(count) <= std::numeric_limits<uint64_t>::max() / sizeof(float),
        "CalcDistancesById distance buffer size overflows");
    const bool invalid_topk = topk != -1 && topk <= 0;
    CHECK_ARGUMENT(not invalid_topk, "CalcDistancesById topk must be -1 or positive");
    if (count > 0) {
        CHECK_ARGUMENT(query != nullptr, "CalcDistancesById query must not be null");
        CHECK_ARGUMENT(ids != nullptr, "CalcDistancesById ids must not be null");
    }
    const int64_t result_count = (topk == -1) ? count : std::min(topk, count);
    auto result = Dataset::Make();
    result->NumElements(1)->Dim(result_count)->Owner(true, allocator_);
    if (count == 0) {
        return result;
    }
    auto* distances = static_cast<float*>(allocator_->Allocate(sizeof(float) * count));
    if (distances == nullptr) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to allocate distance buffer");
    }
    result->Distances(distances);
    Vector<InnerIdType> inner_ids(count, 0, allocator_);
    std::vector<bool> validity(count, false);
    {
        std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
        for (int64_t i = 0; i < count; ++i) {
            auto [success, inner_id] = this->label_table_->TryGetIdByLabel(ids[i]);
            if (success) {
                inner_ids[i] = inner_id;
                validity[i] = true;
            }
        }
    }
    if (this->bucket_->SupportSplitCodeStorage() and calculate_precise_distance) {
        auto computer = this->bucket_->FactoryComputer(query);
        Vector<InnerIdType> valid_inner_ids(allocator_);
        Vector<int64_t> valid_offsets(allocator_);
        valid_inner_ids.reserve(count);
        valid_offsets.reserve(count);
        for (int64_t i = 0; i < count; ++i) {
            if (validity[i]) {
                valid_inner_ids.push_back(inner_ids[i]);
                valid_offsets.push_back(i);
            }
        }
        if (not valid_inner_ids.empty()) {
            Vector<float> valid_distances(valid_inner_ids.size(), allocator_);
            this->bucket_->QueryWithDistanceHintByInnerId(
                valid_distances.data(),
                nullptr,
                computer,
                valid_inner_ids.data(),
                static_cast<InnerIdType>(valid_inner_ids.size()),
                nullptr);
            for (uint64_t i = 0; i < valid_inner_ids.size(); ++i) {
                distances[valid_offsets[i]] = valid_distances[i];
            }
        }
    } else if (this->use_reorder_ && calculate_precise_distance && reorder_codes_ != nullptr) {
        Vector<InnerIdType> valid_ids(allocator_);
        Vector<int64_t> positions(allocator_);
        for (int64_t i = 0; i < count; ++i) {
            if (validity[i]) {
                valid_ids.push_back(inner_ids[i]);
                positions.push_back(i);
            }
        }
        if (not valid_ids.empty()) {
            auto computer = this->reorder_codes_->FactoryComputer(query);
            Vector<float> valid_distances(valid_ids.size(), allocator_);
            this->reorder_codes_->Query(
                valid_distances.data(), computer, valid_ids.data(), valid_ids.size());
            for (uint64_t i = 0; i < positions.size(); ++i) {
                distances[positions[i]] = valid_distances[i];
            }
        }
    } else if (this->use_reorder_ && calculate_precise_distance && precise_bucket_ != nullptr) {
        auto computer = this->precise_bucket_->FactoryComputer(query);
        Vector<BucketIdType> bucket_ids(allocator_);
        Vector<InnerIdType> offset_ids(allocator_);
        Vector<int64_t> result_indices(allocator_);
        bucket_ids.reserve(count);
        offset_ids.reserve(count);
        result_indices.reserve(count);
        for (int64_t i = 0; i < count; ++i) {
            if (validity[i]) {
                auto [bucket_id, offset_id] = this->get_location(inner_ids[i]);
                bucket_ids.emplace_back(bucket_id);
                offset_ids.emplace_back(offset_id);
                result_indices.emplace_back(i);
            }
        }
        Vector<float> valid_distances(result_indices.size(), allocator_);
        this->precise_bucket_->Query(valid_distances.data(),
                                     computer,
                                     bucket_ids.data(),
                                     offset_ids.data(),
                                     static_cast<InnerIdType>(result_indices.size()));
        for (uint64_t i = 0; i < result_indices.size(); ++i) {
            distances[result_indices[i]] = valid_distances[i];
        }
    } else {
        auto computer = this->bucket_->FactoryComputer(query);
        for (int64_t i = 0; i < count; ++i) {
            if (validity[i]) {
                auto [bucket_id, offset_id] = this->get_location(inner_ids[i]);
                distances[i] = this->bucket_->QueryOneById(computer, bucket_id, offset_id);
            }
        }
    }
    for (int64_t i = 0; i < count; ++i) {
        if (not validity[i]) {
            distances[i] = std::numeric_limits<float>::quiet_NaN();
        }
    }
    if (topk == -1) {
        AttachValids(result, validity, allocator_);
        return result;
    }
    return ApplyTopkWithValidity(distances, ids, count, 1, topk, validity, allocator_);
}

float
IVF::CalcDistanceById(const DatasetPtr& query, int64_t id, bool calculate_precise_distance) const {
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(query->GetNumElements() == 1, "single-ID distance requires one query");
    CHECK_ARGUMENT(query->GetDim() == dim_, "distance query dimension mismatch");
    const IVFInput input(query, common_param_.data_type_);
    Vector<float> scratch(allocator_);
    return this->CalcDistanceById(input.Rows(0, 1, scratch), id, calculate_precise_distance);
}

float
IVF::CalcDistanceById(const float* query, int64_t id, bool calculate_precise_distance) const {
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
    auto [success, inner_id] = this->label_table_->TryGetIdByLabel(id);
    if (not success) {
        ThrowLabelNotFound(id);
    }
    if (this->bucket_->SupportSplitCodeStorage() and calculate_precise_distance) {
        float dist = 0.0F;
        auto computer = this->bucket_->FactoryComputer(query);
        this->bucket_->QueryWithDistanceHintByInnerId(
            &dist, nullptr, computer, &inner_id, 1, nullptr);
        return dist;
    }
    if (this->use_reorder_ && calculate_precise_distance && reorder_codes_ != nullptr) {
        float dist = 0.0F;
        auto computer = this->reorder_codes_->FactoryComputer(query);
        this->reorder_codes_->Query(&dist, computer, &inner_id, 1);
        return dist;
    }
    auto codes = this->use_reorder_ && calculate_precise_distance ? precise_bucket_ : bucket_;
    auto computer = codes->FactoryComputer(query);
    auto [bucket_id, offset_id] = this->get_location(inner_id);
    return codes->QueryOneById(computer, bucket_id, offset_id);
}

void
IVF::GetVectorByInnerId(InnerIdType inner_id, float* data) const {
    auto [bucket_id, bucket_offset] = this->get_location(inner_id);
    this->bucket_->GetCodesById(bucket_id, bucket_offset, reinterpret_cast<uint8_t*>(data));
}

float
calculate_percentile(const std::vector<float>& sorted_data, float percentile) {
    uint64_t n = sorted_data.size();
    float index = percentile * static_cast<float>(n - 1);
    auto floor_index = static_cast<uint64_t>(std::floor(index));
    uint64_t ceil_index = floor_index + 1;

    if (ceil_index >= n) {
        return sorted_data[floor_index];
    }

    float fractional = index - static_cast<float>(floor_index);
    return sorted_data[floor_index] * (1.0F - fractional) + sorted_data[ceil_index] * fractional;
}

JsonType
get_data_stats(const Vector<float>& data) {
    JsonType json;
    if (data.empty()) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "Vector cannot be empty.");
    }

    float sum = 0.0;
    for (float val : data) {
        sum += val;
    }
    float mean = sum / static_cast<float>(data.size());
    json["mean"].SetFloat(mean);

    float sq_diff_sum = 0.0;
    for (float val : data) {
        sq_diff_sum += (val - mean) * (val - mean);
    }
    float variance = sq_diff_sum / static_cast<float>(data.size());
    json["std"].SetFloat(std::sqrt(variance));

    float min_val = *std::min_element(data.begin(), data.end());
    json["min"].SetFloat(min_val);
    float max_val = *std::max_element(data.begin(), data.end());
    json["max"].SetFloat(max_val);

    std::vector<float> sorted_data(data.begin(), data.end());
    std::sort(sorted_data.begin(), sorted_data.end());

    float q25 = calculate_percentile(sorted_data, 0.25);
    float q50 = calculate_percentile(sorted_data, 0.5);
    float q75 = calculate_percentile(sorted_data, 0.75);
    json["q25"].SetFloat(q25);
    json["q50"].SetFloat(q50);
    json["q75"].SetFloat(q75);

    return json;
}

std::string
IVF::GetStats() const {
    JsonType stats;
    // bucket_radius
    stats["bucket_count"].SetInt(this->bucket_->bucket_count_);
    Vector<float> centroids(this->dim_, allocator_);
    Vector<float> bucket_counts(allocator_);
    Vector<float> bucket_radius(allocator_);
    for (int i = 0; i < this->bucket_->bucket_count_; ++i) {
        auto size = bucket_->GetBucketSize(i);
        if (size == 0) {
            bucket_counts.push_back(0);
            continue;
        }
        bucket_counts.push_back(static_cast<float>(size));
        Vector<float> dists(size, allocator_);
        partition_strategy_->GetCentroid(i, centroids);
        auto computer = bucket_->FactoryComputer(centroids.data());
        bucket_->ScanBucketById(dists.data(), computer, i);
        float max_distance = *std::max_element(dists.begin(), dists.end());
        bucket_radius.push_back(max_distance);
    }
    // bucket_count_std
    if (not bucket_counts.empty()) {
        stats["bucket_num"].SetJson(get_data_stats(bucket_counts));
    } else {
        stats["_analysis"]["skipped"]["bucket_num"].SetString("index has no buckets");
    }
    // bucket_radius
    if (not bucket_radius.empty()) {
        stats["bucket_radius"].SetJson(get_data_stats(bucket_radius));
    } else {
        stats["_analysis"]["skipped"]["bucket_radius"].SetString("index has no non-empty buckets");
    }
    AddAnalysisMetadata(stats, GetName(), "stats", bucket_radius.empty() ? "partial" : "complete");
    return stats.Dump(4);
}

std::string
IVF::AnalyzeIndexBySearch(const SearchRequest& request) {
    CHECK_ARGUMENT(request.query_ != nullptr, "analysis query cannot be null");
    CHECK_ARGUMENT(request.topk_ > 0, "analysis topk must be greater than 0");
    JsonType stats;
    // IVF cannot consume analyze input files, so report each requested option instead of
    // silently ignoring it.
    AnalyzeOptionSupport analyze_support{false, false, false, ""};
    analyze_support.base_path_reason = "ivf analysis does not use base_path";
    analyze_support.groundtruth_path_reason = "ivf analysis does not use groundtruth_path";
    analyze_support.save_groundtruth_path_reason =
        "ivf analysis does not use save_groundtruth_path";
    ReportUnsupportedAnalyzeOptions(
        stats, AnalyzeOptions::Parse(request.params_str_), analyze_support);
    auto querys = request.query_;
    CHECK_ARGUMENT(querys->GetNumElements() > 0, "analysis query must contain at least one vector");
    CHECK_ARGUMENT(querys->GetFloat32Vectors() != nullptr,
                   "IVF analysis requires float32 query vectors");
    CHECK_ARGUMENT(querys->GetDim() == dim_, "analysis query dimension mismatch");
    auto topk = std::min(request.topk_, GetNumElements());
    auto num_elements = querys->GetNumElements();
    auto param_str = request.params_str_;
    if (param_str.empty() || param_str == "default") {
        JsonType default_param;
        default_param[GetName()][IVF_SEARCH_PARAM_SCAN_BUCKETS_COUNT].SetInt(
            IVFSearchParameters::DEFAULT_SCAN_BUCKETS_COUNT);
        param_str = default_param.Dump();
    }
    // quantization error
    if (GetNumElements() == 0) {
        stats["quantization_bias_ratio"]["skipped_reason"].SetString("index is empty");
        stats["quantization_inversion_count_rate"]["skipped_reason"].SetString("index is empty");
        AddAnalysisMetadata(
            stats, GetName(), "search", "not_applicable", num_elements, request.topk_);
        return stats.Dump(4);
    }
    this->analyze_quantizer(stats, querys->GetFloat32Vectors(), num_elements, topk, param_str);
    const auto* const status = use_reorder_ ? "complete" : "partial";
    if (not use_reorder_) {
        stats["quantization_bias_ratio"]["skipped_reason"].SetString("reorder is disabled");
        stats["quantization_inversion_count_rate"]["skipped_reason"].SetString(
            "reorder is disabled");
    }
    AddAnalysisMetadata(stats, GetName(), "search", status, num_elements, request.topk_);
    return stats.Dump(4);
}

void
IVF::cal_memory_usage() {
    auto memory = sizeof(IVF);
    memory += this->bucket_->GetMemoryUsage();
    if (precise_bucket_ != nullptr) {
        memory += precise_bucket_->GetMemoryUsage();
    } else if (reorder_codes_ != nullptr) {
        memory += reorder_codes_->GetMemoryUsage();
    }
    if (this->extra_info_size_ > 0 and this->extra_infos_ != nullptr) {
        memory += this->extra_infos_->GetMemoryUsage();
    }
    memory += this->label_table_->GetMemoryUsage();
    memory += location_map_.size() * sizeof(uint64_t);
    memory += partition_strategy_->GetMemoryUsage();
    for (auto& g : bucket_graphs_) {
        if (g != nullptr) {
            memory += g->GetMemoryUsage();
        }
    }
    std::unique_lock lock(this->memory_usage_mutex_);
    this->current_memory_usage_.store(memory);
}

uint64_t
IVF::GetMemoryUsage() const {
    uint64_t memory = 0;
    {
        std::shared_lock lock(this->memory_usage_mutex_);
        memory = this->current_memory_usage_.load();
    }
    if (this->attr_filter_index_ != nullptr) {
        memory += this->attr_filter_index_->GetMemoryUsage();
    }
    return memory;
}
}  // namespace vsag
