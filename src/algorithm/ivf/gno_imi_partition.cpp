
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

#include "gno_imi_partition.h"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <fstream>
#include <numeric>
#include <vector>

#include "algorithm/inner_index_interface.h"
#include "centroid_assignment.h"
#include "centroid_router.h"
#include "gno_residual_rows.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/kmeans_cluster.h"
#include "inner_string_params.h"
#include "ivf_input.h"
#include "partition_trainer.h"
#include "query_context.h"
#include "utils/util_functions.h"
#include "vsag_exception.h"

namespace vsag {

static constexpr BucketIdType INVALID_BUCKET_ID = static_cast<BucketIdType>(-1);

GNOIMIPartition::GNOIMIPartition(const IndexCommonParam& common_param,
                                 const IVFPartitionStrategyParametersPtr& param)
    : IVFPartitionStrategy(common_param, param->gnoimi_param->GetBucketCount()),
      bucket_count_s_(param->gnoimi_param->first_order_buckets_count),
      bucket_count_t_(param->gnoimi_param->second_order_buckets_count),
      model_(allocator_),
      common_param_(common_param),
      ivf_partition_strategy_param_(param) {
    model_.data_centroids_s_.resize(bucket_count_s_ * dim_);
    model_.data_centroids_t_.resize(bucket_count_t_ * dim_);
    model_.norms_s_.resize(bucket_count_s_);
    model_.norms_t_.resize(bucket_count_t_);
    model_.precomputed_terms_st_.resize(static_cast<long>(bucket_count_s_) * bucket_count_t_);

    param_ptr_ = std::make_shared<BruteForceParameter>();
    param_ptr_->base_codes_param = std::make_shared<FlattenDataCellParameter>();
    JsonType memory_json;
    memory_json["type"].SetString(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    param_ptr_->base_codes_param->io_parameter = IOParameter::GetIOParameterByJson(memory_json);
    JsonType quantizer_json;
    quantizer_json["type"].SetString(QUANTIZATION_TYPE_VALUE_FP32);
    param_ptr_->base_codes_param->quantizer_parameter =
        QuantizerParameter::GetQuantizerParameterByJson(quantizer_json);
}

void
GNOIMIPartition::Train(const DatasetPtr dataset) {
    if (common_param_.data_type_ != DataTypes::DATA_TYPE_FLOAT) {
        if (dataset == nullptr || dataset->GetDim() != dim_ || dataset->GetNumElements() <= 0 ||
            (common_param_.data_type_ != DataTypes::DATA_TYPE_FP16 &&
             common_param_.data_type_ != DataTypes::DATA_TYPE_BF16)) {
            throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid GNO typed dataset");
        }
        const auto count = static_cast<uint64_t>(dataset->GetNumElements());
        const auto stride = static_cast<uint64_t>(dim_) * sizeof(uint16_t);
        if (dim_ <= 0 || dim_ > INT32_MAX || count > static_cast<uint64_t>(PTRDIFF_MAX) / stride) {
            throw VsagException(ErrorType::INVALID_ARGUMENT, "GNO typed extent overflow");
        }
        const auto input = IVFInput(dataset, common_param_.data_type_).AsTrainingRows();
        this->TrainRows(input);
        return;
    }
    auto dim = this->dim_;
    auto centroids_s = Dataset::Make();
    auto centroids_t = Dataset::Make();
    const auto* vectors = dataset->GetFloat32Vectors();
    auto num_element = dataset->GetNumElements();
    Vector<float> norm_vectors(allocator_);
    if (metric_type_ == MetricType::METRIC_TYPE_COSINE) {
        norm_vectors.resize(num_element * dim);
        for (int64_t i = 0; i < num_element; ++i) {
            Normalize(vectors + i * dim_, norm_vectors.data() + i * dim_, dim_);
        }
        vectors = norm_vectors.data();
    }

    Vector<LabelType> ids_centroids_s(this->bucket_count_s_, allocator_);
    Vector<LabelType> ids_centroids_t(this->bucket_count_t_, allocator_);
    Vector<float> data_centroids_s_tmp(this->bucket_count_s_ * dim_, allocator_);
    Vector<float> data_centroids_t_tmp(this->bucket_count_t_ * dim_, allocator_);

    std::iota(ids_centroids_s.begin(), ids_centroids_s.end(), 0);
    std::iota(ids_centroids_t.begin(), ids_centroids_t.end(), 0);
    centroids_s->Ids(ids_centroids_s.data())
        ->Dim(dim)
        ->Float32Vectors(data_centroids_s_tmp.data())
        ->NumElements(this->bucket_count_s_)
        ->Owner(false);
    centroids_t->Ids(ids_centroids_t.data())
        ->Dim(dim)
        ->Float32Vectors(data_centroids_t_tmp.data())
        ->NumElements(this->bucket_count_t_)
        ->Owner(false);

    KMeansCluster cls(static_cast<int32_t>(dim), this->allocator_);
    Vector<float> residuals(vectors, vectors + num_element * dim, allocator_);

    auto train_and_get_residual = [&, this](const DatasetPtr& centroids,
                                            float* data_centroids,
                                            double* err) {
        cls.Run(centroids->GetNumElements(),
                residuals.data(),
                num_element,
                ivf_partition_strategy_param_->GetKMeansIterCount(),
                err);
        std::memcpy(
            data_centroids, cls.k_centroids_, dim * centroids->GetNumElements() * sizeof(float));
        BruteForce route_index(param_ptr_, common_param_);
        auto build_result = route_index.Build(centroids);
        auto assign = this->inner_classify_datas(route_index, residuals.data(), num_element);
        this->GetResidual(num_element, vectors, residuals.data(), data_centroids, assign.data());
    };

    TrainAdditiveCentroids(centroids_s,
                           centroids_t,
                           data_centroids_s_tmp,
                           data_centroids_t_tmp,
                           model_.data_centroids_s_,
                           model_.data_centroids_t_,
                           train_and_get_residual);

    model_.Finalize(bucket_count_s_, bucket_count_t_, dim_, allocator_, ComputeCentroidDots);

    this->is_trained_ = true;
}

void
GNOIMIPartition::TrainRows(const TrainingRows& input) {
    auto dim = this->dim_;
    auto centroids_s = Dataset::Make();
    auto centroids_t = Dataset::Make();
    if (dim_ <= 0 || input.Dim() != dim_ ||
        input.Count() < std::max(bucket_count_s_, bucket_count_t_) ||
        input.Count() > static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / dim_) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid GNO TrainingRows shape");
    }
    if (ivf_partition_strategy_param_->enable_gpu_build) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "GNO TrainingRows GPU is unsupported");
    }
    const auto num_element = input.Count();
    GNOResidualRows residual_context(
        input, metric_type_ == MetricType::METRIC_TYPE_COSINE, allocator_);
    TrainingRows residuals(num_element, input.Dim(), GNOResidualRows::Read, &residual_context);

    Vector<LabelType> ids_centroids_s(this->bucket_count_s_, allocator_);
    Vector<LabelType> ids_centroids_t(this->bucket_count_t_, allocator_);
    Vector<float> data_centroids_s_tmp(this->bucket_count_s_ * dim_, allocator_);
    Vector<float> data_centroids_t_tmp(this->bucket_count_t_ * dim_, allocator_);

    std::iota(ids_centroids_s.begin(), ids_centroids_s.end(), 0);
    std::iota(ids_centroids_t.begin(), ids_centroids_t.end(), 0);
    centroids_s->Ids(ids_centroids_s.data())
        ->Dim(dim)
        ->Float32Vectors(data_centroids_s_tmp.data())
        ->NumElements(this->bucket_count_s_)
        ->Owner(false);
    centroids_t->Ids(ids_centroids_t.data())
        ->Dim(dim)
        ->Float32Vectors(data_centroids_t_tmp.data())
        ->NumElements(this->bucket_count_t_)
        ->Owner(false);

    KMeansCluster cls(static_cast<int32_t>(dim), this->allocator_);

    auto train_and_get_residual = [&, this](const DatasetPtr& centroids,
                                            float* data_centroids,
                                            double* err) {
        cls.Run(centroids->GetNumElements(),
                residuals,
                ivf_partition_strategy_param_->GetKMeansIterCount(),
                err);
        std::memcpy(
            data_centroids, cls.k_centroids_, dim * centroids->GetNumElements() * sizeof(float));
        // Routing centroids and decoded residual queries are FP32, irrespective of
        // the original input dtype. Keep original BF metric and external-ID routing.
        auto route_common = common_param_;
        route_common.data_type_ = DataTypes::DATA_TYPE_FLOAT;
        BruteForce route_index(param_ptr_, route_common);
        auto build_result = route_index.Build(centroids);
        if (!build_result.empty()) {
            throw VsagException(ErrorType::INTERNAL_ERROR, "GNO centroid BF build failed");
        }
        Vector<BucketIdType> assign(num_element, allocator_);
        Vector<float> row(dim_, allocator_);
        for (uint64_t i = 0; i < num_element; ++i) {
            residuals.Read(i, row.data());
            auto query = Dataset::Make()
                             ->Dim(dim_)
                             ->NumElements(1)
                             ->Float32Vectors(row.data())
                             ->Owner(false);
            auto result = route_index.KnnSearch(query, 1, "{}", nullptr);
            if (!result || result->GetDim() != 1 || result->GetIds() == nullptr ||
                result->GetIds()[0] < 0 ||
                static_cast<uint64_t>(result->GetIds()[0]) >=
                    static_cast<uint64_t>(centroids->GetNumElements())) {
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "invalid GNO centroid BF assignment");
            }
            assign[i] = static_cast<BucketIdType>(result->GetIds()[0]);
        }
        // Run and every synchronous BF query have completed before replacement.
        // Own the latest centroid snapshot: s/t temporary buffers may be overwritten
        // by a subsequent Run. Read always starts from original normalized X.
        residual_context.Replace(data_centroids, centroids->GetNumElements(), std::move(assign));
    };

    TrainAdditiveCentroids(centroids_s,
                           centroids_t,
                           data_centroids_s_tmp,
                           data_centroids_t_tmp,
                           model_.data_centroids_s_,
                           model_.data_centroids_t_,
                           train_and_get_residual);

    model_.Finalize(bucket_count_s_, bucket_count_t_, dim_, allocator_, ComputeCentroidDots);

    this->is_trained_ = true;
}

Vector<BucketIdType>
GNOIMIPartition::ClassifyDatas(const void* datas,
                               int64_t count,
                               BucketIdType buckets_per_data,
                               QueryContext* ctx) const {
    Vector<float> norm_vectors(allocator_);
    if (metric_type_ == MetricType::METRIC_TYPE_COSINE) {
        norm_vectors.resize(count * dim_);
        for (int64_t i = 0; i < count; ++i) {
            Normalize(
                static_cast<const float*>(datas) + i * dim_, norm_vectors.data() + i * dim_, dim_);
        }
        datas = norm_vectors.data();
    }
    Vector<BucketIdType> result(buckets_per_data * count, this->allocator_);
    inner_joint_classify_datas(
        reinterpret_cast<const float*>(datas), count, buckets_per_data, result.data(), ctx);
    return result;
}

Vector<BucketIdType>
GNOIMIPartition::ClassifyDatasForSearch(const void* datas,
                                        int64_t count,
                                        const InnerSearchParam& param,
                                        QueryContext* ctx,
                                        Vector<RoutedBucket>* routed) {
    return AdditiveCentroidRouter::RouteForSearch(
        CentroidRouterContext{
            allocator_, thread_pool_, bucket_count_, dim_, metric_type_, is_trained_},
        model_,
        bucket_count_s_,
        bucket_count_t_,
        datas,
        count,
        param,
        ctx,
        routed);
}

void
GNOIMIPartition::Serialize(StreamWriter& writer) {
    IVFPartitionStrategy::Serialize(writer);
    StreamWriter::WriteObj(writer, this->bucket_count_s_);
    StreamWriter::WriteObj(writer, this->bucket_count_t_);
    this->model_.Serialize(writer);
}
void
GNOIMIPartition::Deserialize(LvalueOrRvalue<StreamReader> reader) {
    IVFPartitionStrategy::Deserialize(reader);
    StreamReader::ReadObj<BucketIdType>(reader, this->bucket_count_s_);
    StreamReader::ReadObj<BucketIdType>(reader, this->bucket_count_t_);
    this->model_.Deserialize(reader);
}

Vector<BucketIdType>
GNOIMIPartition::inner_classify_datas(BruteForce& route_index, const float* datas, int64_t count) {
    BucketIdType buckets_per_data = 1;
    Vector<BucketIdType> result(buckets_per_data * count, this->allocator_);
    for (int64_t i = 0; i < count; ++i) {
        auto query = Dataset::Make();
        query->Dim(this->dim_)
            ->Float32Vectors(datas + i * this->dim_)
            ->NumElements(1)
            ->Owner(false);
        FilterPtr filter = nullptr;
        auto search_result = route_index.KnnSearch(query, buckets_per_data, "{}", filter);
        const auto* result_ids = search_result->GetIds();

        for (int64_t j = 0; j < buckets_per_data; ++j) {
            result[i * buckets_per_data + j] = static_cast<BucketIdType>(result_ids[j]);
        }
    }
    return result;
}

void
GNOIMIPartition::inner_joint_classify_datas(const float* datas,
                                            int64_t count,
                                            BucketIdType buckets_per_data,
                                            BucketIdType* result,
                                            QueryContext* ctx) const {
    AdditiveCentroidRouter::Assign(
        CentroidRouterContext{
            allocator_, thread_pool_, bucket_count_, dim_, metric_type_, is_trained_},
        model_,
        bucket_count_s_,
        bucket_count_t_,
        datas,
        count,
        buckets_per_data,
        result,
        ctx);
}

void
GNOIMIPartition::GetCentroid(BucketIdType bucket_id, Vector<float>& centroid) {
    if (!is_trained_) {
        throw VsagException(ErrorType::WRONG_STATUS, "Partition not trained");
    }
    if (bucket_id >= bucket_count_) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "Invalid bucket_id");
    }
    model_.GetCentroid(bucket_id, bucket_count_t_, dim_, centroid.data());
}

}  // namespace vsag
