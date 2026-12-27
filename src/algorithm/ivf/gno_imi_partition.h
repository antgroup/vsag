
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
#include "algorithm/bruteforce/bruteforce.h"
#include "algorithm/bruteforce/bruteforce_parameter.h"
#include "algorithm/inner_index_interface.h"
#include "centroid_model.h"
#include "index_common_param.h"
#include "ivf_nearest_partition.h"
#include "ivf_partition_strategy.h"
#include "ivf_partition_strategy_parameter.h"
#include "query_context.h"
#include "utils/training_rows.h"
#include "vsag/index.h"
namespace vsag {

class GNOIMIPartition : public IVFPartitionStrategy {
public:
    explicit GNOIMIPartition(const IndexCommonParam& common_param,
                             const IVFPartitionStrategyParametersPtr& param);

    void
    Train(const DatasetPtr dataset) override;

    TrainingCapabilities
    GetTrainingCapabilities() const override {
        return {true,
                ivf_partition_strategy_param_->enable_gpu_build,
                std::max(bucket_count_s_, bucket_count_t_)};
    }

    void
    TrainRows(const TrainingRows& input);

    Vector<BucketIdType>
    ClassifyDatas(const void* datas,
                  int64_t count,
                  BucketIdType buckets_per_data,
                  QueryContext* ctx) const override;

    Vector<BucketIdType>
    ClassifyDatasForSearch(const void* datas,
                           int64_t count,
                           const InnerSearchParam& param,
                           QueryContext* ctx,
                           Vector<RoutedBucket>* routed = nullptr) override;

    void
    GetCentroid(BucketIdType bucket_id, Vector<float>& centroid) override;

    void
    Serialize(StreamWriter& writer) override;

    void
    Deserialize(LvalueOrRvalue<StreamReader> reader) override;

public:
    IVFNearestPartitionTrainerType trainer_type_{IVFNearestPartitionTrainerType::KMeansTrainer};
    IndexCommonParam common_param_;
    IVFPartitionStrategyParametersPtr ivf_partition_strategy_param_{nullptr};
    std::shared_ptr<BruteForceParameter> param_ptr_{nullptr};
    BucketIdType bucket_count_s_{0};
    BucketIdType bucket_count_t_{0};

private:
    AdditiveCentroidModel model_;

    Vector<BucketIdType>
    inner_classify_datas(BruteForce& route_index, const float* datas, int64_t count);

    void
    inner_joint_classify_datas(const float* data,
                               int64_t count,
                               BucketIdType buckets_per_data,
                               BucketIdType* result,
                               QueryContext* ctx) const;
};

}  // namespace vsag
