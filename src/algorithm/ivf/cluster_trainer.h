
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

#pragma once

#include <cstring>

#include "impl/cluster/balanced_kmeans_cluster.h"
#include "impl/cluster/e_means_cluster.h"
#include "impl/cluster/kmeans_cluster.h"
#include "impl/cluster/kmedoids_cluster.h"
#include "ivf_input.h"
#include "ivf_partition_strategy_parameter.h"
#include "utils/util_functions.h"

namespace vsag {

static inline __attribute__((always_inline)) void
TrainFlatCentroids(const DatasetPtr& dataset,
                   DataTypes data_type,
                   int64_t dim,
                   BucketIdType bucket_count_,
                   Allocator* allocator_,
                   const SafeThreadPoolPtr& thread_pool_,
                   const IVFPartitionStrategyParametersPtr& ivf_partition_strategy_param_,
                   Vector<float>& data,
                   Vector<LabelType>& medoid_labels) {
    if (ivf_partition_strategy_param_->partition_train_type ==
        IVFNearestPartitionTrainerType::KMeansTrainer) {
        KMeansGpuConfig gpu_config;
        gpu_config.enabled = ivf_partition_strategy_param_->enable_gpu_build;
        gpu_config.device_id = ivf_partition_strategy_param_->gpu_device_id;
        gpu_config.memory_budget = ivf_partition_strategy_param_->gpu_memory_budget;
        gpu_config.min_work_threshold = ivf_partition_strategy_param_->gpu_min_work_threshold;
        KMeansCluster cls(static_cast<int32_t>(dim), allocator_, thread_pool_, gpu_config);
        if (data_type == DataTypes::DATA_TYPE_FLOAT) {
            cls.Run(bucket_count_,
                    dataset->GetFloat32Vectors(),
                    dataset->GetNumElements(),
                    ivf_partition_strategy_param_->GetKMeansIterCount());
        } else {
            const IVFInput input(dataset, data_type);
            const auto stride = static_cast<uint64_t>(dim) * sizeof(uint16_t);
            cls.Run(bucket_count_,
                    input.Data(),
                    dataset->GetNumElements(),
                    data_type,
                    stride,
                    stride * dataset->GetNumElements(),
                    ivf_partition_strategy_param_->GetKMeansIterCount());
        }
        std::memcpy(data.data(), cls.k_centroids_, dim * bucket_count_ * sizeof(float));
    } else if (ivf_partition_strategy_param_->partition_train_type ==
               IVFNearestPartitionTrainerType::EMeansTrainer) {
        EMeansCluster cls(static_cast<int32_t>(dim), allocator_, thread_pool_);
        if (data_type == DataTypes::DATA_TYPE_FLOAT) {
            cls.Run(bucket_count_,
                    dataset->GetFloat32Vectors(),
                    dataset->GetNumElements(),
                    ivf_partition_strategy_param_->e_means_epochs);
        } else {
            const IVFInput input(dataset, data_type);
            const auto rows = input.AsTrainingRows();
            cls.Run(bucket_count_, rows, ivf_partition_strategy_param_->e_means_epochs);
        }
        std::memcpy(data.data(), cls.k_centroids_, dim * bucket_count_ * sizeof(float));
    } else if (ivf_partition_strategy_param_->partition_train_type ==
               IVFNearestPartitionTrainerType::KMedoidsTrainer) {
        const auto* labels = dataset->GetIds();
        CHECK_ARGUMENT(labels != nullptr, "IVF kmedoids training requires document IDs");
        CHECK_ARGUMENT(dataset->GetNumElements() >= bucket_count_,
                       "IVF kmedoids training requires at least one sample per bucket");
        KMedoidsCluster cls(static_cast<int32_t>(dim), allocator_, thread_pool_);
        cls.Run(bucket_count_, dataset->GetFloat32Vectors(), dataset->GetNumElements());
        std::memcpy(data.data(), cls.k_centroids_, data.size() * sizeof(float));
        medoid_labels.reserve(bucket_count_);
        for (auto row : cls.medoid_ids_) {
            medoid_labels.push_back(labels[row]);
        }
    } else if (ivf_partition_strategy_param_->partition_train_type ==
               IVFNearestPartitionTrainerType::BalancedKMeansTrainer) {
        // The same squared-L2 objective, sample, iteration count and (in the caller) cosine
        // normalization as the kmeans trainer; only the cluster sizes are constrained.
        BalancedKMeansCluster cls(static_cast<int32_t>(dim), allocator_, thread_pool_);
        BalancedKMeansOptions options;
        options.iterations = ivf_partition_strategy_param_->GetKMeansIterCount();
        // FP32 samples are read in place. FP16/BF16 samples are decoded to FP32 once,
        // because the auction reads every vector in every iteration: the copy is as large
        // as an FP32 sample of the same size, twice the half-precision one.
        const IVFInput input(dataset, data_type);
        Vector<float> decoded(allocator_);
        const auto sample_count = static_cast<uint64_t>(dataset->GetNumElements());
        // Only the centroids are kept. The trainer's last assignment produced them but
        // is not one to them: a Build assigns afresh, as the residual codes do.
        cls.Run(static_cast<uint32_t>(bucket_count_),
                input.Rows(0, sample_count, decoded),
                sample_count,
                options);
        std::memcpy(data.data(), cls.k_centroids_, dim * bucket_count_ * sizeof(float));
    } else if (ivf_partition_strategy_param_->partition_train_type ==
               IVFNearestPartitionTrainerType::RandomTrainer) {
        auto selected = select_k_numbers(dataset->GetNumElements(), bucket_count_);
        const IVFInput input(dataset, data_type);
        Vector<float> row(allocator_);
        for (int i = 0; i < bucket_count_; ++i) {
            std::memcpy(
                data.data() + i * dim, input.Rows(selected[i], 1, row), dim * sizeof(float));
        }
    }
}

}  // namespace vsag
