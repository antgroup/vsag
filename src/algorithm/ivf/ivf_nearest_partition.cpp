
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

#include "ivf_nearest_partition.h"

#include <fmt/format.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <type_traits>

#include "algorithm/hgraph/hgraph.h"
#include "algorithm/inner_index_interface.h"
#include "centroid_assignment.h"
#include "centroid_router.h"
#include "cluster_trainer.h"
#include "container_types.h"
#include "gpu/cuda_backend.h"
#include "gpu/gpu_plan.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/cluster/balanced_kmeans_cluster.h"
#include "inner_string_params.h"
#include "ivf_input.h"
#include "query_context.h"
#include "simd/fp32_simd.h"
#include "utils/util_functions.h"
#include "vsag_exception.h"

namespace vsag {

namespace {

constexpr uint64_t K_CENTROID_SCAN_LAYOUT_MARKER = 0x565341475343414EULL;  // "VSAGSCAN"
constexpr uint64_t K_MEDOID_LABELS_MARKER = 0x565341474D45444FULL;         // "VSAGMEDO"
constexpr uint64_t K_CENTROID_SCAN_DOTS_BUFFER_SIZE_BYTES = 256ULL * 1024ULL * 1024ULL;

constexpr BucketIdType INVALID_BUCKET_ID = static_cast<BucketIdType>(-1);

}  // namespace

IVFNearestPartition::IVFNearestPartition(BucketIdType bucket_count,
                                         const IndexCommonParam& common_param,
                                         IVFPartitionStrategyParametersPtr param)
    : IVFPartitionStrategy(common_param, bucket_count),
      ivf_partition_strategy_param_(std::move(param)),
      use_route_graph_(this->ivf_partition_strategy_param_->use_route_graph),
      common_param_(common_param) {
    if (ivf_partition_strategy_param_->partition_train_type ==
        IVFNearestPartitionTrainerType::KMedoidsTrainer) {
        CHECK_ARGUMENT(common_param.data_type_ == DataTypes::DATA_TYPE_FLOAT,
                       "ivf_train_type kmedoids requires float32 data");
    }
    if (this->use_route_graph_) {
        this->factory_router_index(common_param);
    }
}

void
IVFNearestPartition::Train(const DatasetPtr dataset) {
    auto dim = this->dim_;
    CHECK_ARGUMENT(dim > 0, "IVF partition dimension must be positive");
    CHECK_ARGUMENT(dim <= INT32_MAX, "IVF partition dimension exceeds int32_t");
    Vector<LabelType> medoid_labels(allocator_);
    auto centroids = Dataset::Make();
    Vector<float> data(bucket_count_ * dim, allocator_);
    Vector<LabelType> ids(this->bucket_count_, allocator_);
    std::iota(ids.begin(), ids.end(), 0);
    centroids->Ids(ids.data())
        ->Dim(dim)
        ->Float32Vectors(data.data())
        ->NumElements(this->bucket_count_)
        ->Owner(false);

    if (ivf_partition_strategy_param_->partition_train_type ==
        IVFNearestPartitionTrainerType::BalancedKMeansTrainer) {
        // The same squared-L2 objective, sample, iteration count and (below) cosine
        // normalization as the kmeans trainer; only the cluster sizes are constrained.
        BalancedKMeansCluster cls(static_cast<int32_t>(dim), this->allocator_, this->thread_pool_);
        BalancedKMeansOptions options;
        options.iterations = ivf_partition_strategy_param_->GetKMeansIterCount();
        // FP32 samples are read in place. FP16/BF16 samples are decoded to FP32 once,
        // because the auction reads every vector in every iteration: the copy is as large
        // as an FP32 sample of the same size, twice the half-precision one.
        const IVFInput input(dataset, common_param_.data_type_);
        Vector<float> decoded(allocator_);
        const auto sample_count = static_cast<uint64_t>(dataset->GetNumElements());
        // Only the centroids are kept. The trainer's last assignment produced them but
        // is not one to them: a Build assigns afresh, as the residual codes do.
        cls.Run(static_cast<uint32_t>(this->bucket_count_),
                input.Rows(0, sample_count, decoded),
                sample_count,
                options);
        std::memcpy(data.data(), cls.k_centroids_, dim * this->bucket_count_ * sizeof(float));
    } else {
        TrainFlatCentroids(dataset,
                           common_param_.data_type_,
                           dim,
                           bucket_count_,
                           allocator_,
                           thread_pool_,
                           ivf_partition_strategy_param_,
                           data,
                           medoid_labels);
    }
    if (metric_type_ == MetricType::METRIC_TYPE_COSINE) {
        for (int i = 0; i < bucket_count_; ++i) {
            Normalize(data.data() + i * dim_, data.data() + i * dim_, dim_);
        }
    }

    if (this->use_route_graph_) {
        const auto failed_ids = this->route_index_ptr_->Build(centroids);
        if (not failed_ids.empty()) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "failed to build all IVF routing centroids");
        }
    } else {
        // Persist the trained centroids (normalized for cosine) so the scan routing path can
        // assign buckets without creating a routing HGraph.
        this->model_.centroids_.resize(this->bucket_count_ * this->dim_);
        std::memcpy(this->model_.centroids_.data(),
                    data.data(),
                    this->bucket_count_ * this->dim_ * sizeof(float));
        this->model_.norms_.resize(this->bucket_count_);
        if (metric_type_ == MetricType::METRIC_TYPE_L2SQR) {
            for (int i = 0; i < bucket_count_; ++i) {
                this->model_.norms_[i] = FP32ComputeIP(this->model_.centroids_.data() + i * dim_,
                                                       this->model_.centroids_.data() + i * dim_,
                                                       dim_) /
                                         2.0F;
            }
        } else {
            // IP/COSINE distances are defined as `1 - dot`; with normalized cosine centroids
            // the constant term is 1.0 for every centroid.
            std::fill(this->model_.norms_.begin(), this->model_.norms_.end(), 1.0F);
        }
    }
    this->set_medoid_labels(std::move(medoid_labels));
    this->is_trained_ = true;
}

Vector<BucketIdType>
IVFNearestPartition::ClassifyDatas(const void* datas,
                                   int64_t count,
                                   BucketIdType buckets_per_data,
                                   QueryContext* ctx) const {
    // Build time: one nearest centroid for every base vector at once, which is a
    // dense matrix product. Try the device first.
    if (auto assigned = classify_datas_on_device(datas, count, buckets_per_data)) {
        return std::move(assigned.value());
    }
    return classify_datas_on_host(datas, count, buckets_per_data, ctx);
}

Vector<BucketIdType>
IVFNearestPartition::ClassifyDatasForSearch(const void* datas,
                                            int64_t count,
                                            const InnerSearchParam& param,
                                            QueryContext* ctx,
                                            Vector<RoutedBucket>* routed) {
    // Search time: one query, a handful of buckets. The graph search is the right
    // shape, and the device would prepare the whole centroid set per query. The
    // routing statistics also come only from here.
    if (routed == nullptr) {
        return classify_datas_on_host(datas, count, param.scan_bucket_size, ctx);
    }
    const CentroidRouterContext state{
        allocator_, thread_pool_, bucket_count_, dim_, metric_type_, is_trained_};
    if (use_route_graph_) {
        return GraphCentroidRouter::Route(
            state, route_index_ptr_, datas, count, param.scan_bucket_size, ctx, routed);
    }
    return FlatCentroidRouter::Route(state,
                                     model_,
                                     datas,
                                     count,
                                     param.scan_bucket_size,
                                     ctx,
                                     K_CENTROID_SCAN_DOTS_BUFFER_SIZE_BYTES,
                                     routed);
}

bool
IVFNearestPartition::ClassifiesBuildJointly() const {
    return ivf_partition_strategy_param_->partition_train_type ==
           IVFNearestPartitionTrainerType::BalancedKMeansTrainer;
}

Vector<BucketIdType>
IVFNearestPartition::ClassifyDatasForBuild(const void* datas,
                                           int64_t count,
                                           BucketIdType buckets_per_data) {
    if (ivf_partition_strategy_param_->partition_train_type !=
            IVFNearestPartitionTrainerType::BalancedKMeansTrainer or
        not this->is_trained_ or count <= 0 or buckets_per_data <= 0) {
        return this->ClassifyDatas(datas, count, buckets_per_data, nullptr);
    }
    // The same assignment ClassifyDatasForTrain gives the residual codes: one auction,
    // deterministic, against the final centroids.
    auto labels = this->assign_balanced(datas, count);
    if (buckets_per_data == 1) {
        return labels;
    }
    // Further copies of a vector go to its nearest other buckets, as in Add; only the
    // first copy of every vector is balanced. A copy the routing leaves without a bucket
    // stays INVALID_BUCKET_ID, as ClassifyDatas leaves it, rather than naming bucket 0.
    const auto routed = this->ClassifyDatas(datas, count, buckets_per_data, nullptr);
    Vector<BucketIdType> result(
        static_cast<uint64_t>(count) * buckets_per_data, INVALID_BUCKET_ID, allocator_);
    for (int64_t i = 0; i < count; ++i) {
        auto* out = result.data() + i * buckets_per_data;
        const auto* nearest = routed.data() + i * buckets_per_data;
        out[0] = labels[i];
        BucketIdType filled = 1;
        for (BucketIdType j = 0; j < buckets_per_data and filled < buckets_per_data; ++j) {
            if (nearest[j] != labels[i]) {
                out[filled++] = nearest[j];
            }
        }
    }
    return result;
}

Vector<BucketIdType>
IVFNearestPartition::ClassifyDatasForTrain(const void* datas, int64_t count) {
    auto nearest = this->ClassifyDatas(datas, count, 1, nullptr);
    if (ivf_partition_strategy_param_->partition_train_type !=
            IVFNearestPartitionTrainerType::BalancedKMeansTrainer or
        not this->is_trained_ or count <= 0) {
        return nearest;
    }
    // A Build places its vectors under the size constraint, often away from their
    // nearest bucket, while Add routes every vector to the nearest one. Residual codes
    // trained on either assignment alone would not cover the other.
    const auto balanced = this->assign_balanced(datas, count);
    Vector<BucketIdType> buckets(static_cast<uint64_t>(count) * 2, allocator_);
    for (int64_t i = 0; i < count; ++i) {
        buckets[2 * i] = balanced[i];
        buckets[2 * i + 1] = nearest[i];
    }
    return buckets;
}

Vector<BucketIdType>
IVFNearestPartition::assign_balanced(const void* datas, int64_t count) {
    // Scored with the routing key of the metric against the final centroids, which
    // are unit length for cosine, so that a vector lands in the bucket a query near
    // it is routed to whenever the capacities allow.
    auto metric = BalancedAssignMetric::L2SQR;
    if (metric_type_ == MetricType::METRIC_TYPE_IP) {
        metric = BalancedAssignMetric::INNER_PRODUCT;
    } else if (metric_type_ == MetricType::METRIC_TYPE_COSINE) {
        metric = BalancedAssignMetric::COSINE;
    }
    const auto dim = static_cast<uint64_t>(this->dim_);
    Vector<float> centroids(static_cast<uint64_t>(bucket_count_) * dim, allocator_);
    Vector<float> centroid(dim, allocator_);
    for (BucketIdType b = 0; b < bucket_count_; ++b) {
        this->GetCentroid(b, centroid);
        std::copy(centroid.begin(), centroid.end(), centroids.data() + b * dim);
    }
    BalancedKMeansCluster cluster(static_cast<int32_t>(dim), allocator_, thread_pool_);
    return cluster.Assign(centroids.data(),
                          static_cast<uint32_t>(bucket_count_),
                          static_cast<const float*>(datas),
                          static_cast<uint64_t>(count),
                          metric);
}

/// The build-time assignment, offloaded. Nothing means use the host path: the
/// backend is off or absent, more than one bucket was asked for, the partition is
/// untrained, or the metric is not one this pass computes.
std::optional<Vector<BucketIdType>>
IVFNearestPartition::classify_datas_on_device(const void* datas,
                                              int64_t count,
                                              BucketIdType buckets_per_data) const {
    if (not ivf_partition_strategy_param_->enable_gpu_build) {
        return std::nullopt;
    }
    // Declining is a documented outcome rather than a fault, so this is trace and
    // not a warning. But a caller that asked for a device and stayed on the host
    // cannot otherwise tell which of these it was, which is the reason
    // KMeansCluster traces its own. Reached only past the flag above, so a build
    // that never asked still logs nothing.
    const auto decline = [](const char* why) -> std::optional<Vector<BucketIdType>> {
        logger::trace("IVFNearestPartition::ClassifyDatas stayed on the host: {}", why);
        return std::nullopt;
    };
    // One bucket per vector is what this computes; more is a nearest-k problem the
    // routing graph already answers.
    if (buckets_per_data != 1 or count <= 0 or datas == nullptr) {
        return decline("the input is empty or asks for more than one bucket per vector");
    }
    // Before Train() the centroids are uninitialised; the host path returns
    // INVALID_BUCKET_ID for that.
    if (not this->is_trained_ or this->bucket_count_ == 0) {
        return decline("the partition is not trained");
    }
    // This minimises squared L2, which orders the same as the host routing key for
    // L2SQR, and for cosine too because training normalises those centroids. Inner
    // product orders by the dot alone and would disagree where norms differ.
    if (metric_type_ != MetricType::METRIC_TYPE_L2SQR and
        metric_type_ != MetricType::METRIC_TYPE_COSINE) {
        return decline("the metric is not one this pass computes");
    }
    // Settled before a device is touched, because binding creates a context and
    // takes memory on the card.
    if (not gpu::WorthOffloading(static_cast<uint64_t>(count),
                                 static_cast<uint64_t>(bucket_count_),
                                 static_cast<int32_t>(this->dim_),
                                 ivf_partition_strategy_param_->gpu_min_work_threshold)) {
        return decline("the problem is below the offload threshold");
    }

    // Bound for this call only, since the thread belongs to whoever is building.
    // A scope that could not bind covers every reason there is no device. What the
    // card has free is read again here rather than carried over from training,
    // which ran earlier and has since released its own working set.
    const gpu::CudaDeviceScope device(ivf_partition_strategy_param_->gpu_device_id);
    if (not device.Bound()) {
        return decline("the device could not be bound");
    }

    // The layout decides where the centroids live, the same question GetCentroid
    // asks. With a routing graph they are inside it and gathered once here, which
    // is per build, not per query.
    Vector<float> gathered(this->allocator_);
    const float* centroids = nullptr;
    if (this->use_route_graph_) {
        gathered.resize(static_cast<uint64_t>(bucket_count_) * dim_);
        for (BucketIdType b = 0; b < bucket_count_; ++b) {
            this->route_index_ptr_->GetCodeByInnerId(
                b, reinterpret_cast<uint8_t*>(gathered.data() + static_cast<uint64_t>(b) * dim_));
        }
        centroids = gathered.data();
    } else {
        // Unreachable from a partition Train() finished, which sizes this exactly;
        // it bounds a trained partition whose centroids are the wrong size, which
        // the host path would read past.
        if (this->model_.centroids_.size() != static_cast<uint64_t>(bucket_count_) * dim_) {
            return decline("the centroid set is not the size the bucket count implies");
        }
        centroids = this->model_.centroids_.data();
    }

    // Cosine needs no query normalisation. In ||x||^2 - 2<x,c> + ||c||^2 the first
    // term is the same for every centroid and the last for every normalised one, so
    // the winner maximises <x,c>, which positive scaling does not move. Normalising
    // would cost a full copy of the base vectors.
    Vector<BucketIdType> result(count, INVALID_BUCKET_ID, this->allocator_);
    static_assert(std::is_same_v<BucketIdType, int32_t>,
                  "the pass writes labels straight into the bucket ids it returns");
    const uint64_t budget = gpu::CudaSuggestedBudget(
        gpu::EffectiveChunkedCap(ivf_partition_strategy_param_->gpu_memory_budget));
    // float32 is the interface's precondition, not this function's: ClassifyDatas
    // takes `const void*` in ivf_partition_strategy.h, and classify_datas_on_host
    // casts it the same way. IVF::add decodes typed input in bounded row blocks,
    // and bucket data cells pass their own `const float*`, so the device path
    // assumes nothing the host path does not.
    // There is also nothing left to assert on, the type being gone by the time it
    // arrives here.
    if (not gpu::CudaAssignNearest(static_cast<const float*>(datas),
                                   static_cast<uint64_t>(count),
                                   centroids,
                                   static_cast<uint64_t>(bucket_count_),
                                   static_cast<int32_t>(this->dim_),
                                   result.data(),
                                   nullptr,
                                   budget,
                                   ivf_partition_strategy_param_->gpu_min_work_threshold)) {
        return decline("the pass refused or failed on the device");
    }
    return result;
}

Vector<BucketIdType>
IVFNearestPartition::classify_datas_on_host(const void* datas,
                                            int64_t count,
                                            BucketIdType buckets_per_data,
                                            QueryContext* ctx) const {
    if (not this->use_route_graph_) {
        return this->classify_datas_by_scan(
            datas, count, buckets_per_data, ctx, K_CENTROID_SCAN_DOTS_BUFFER_SIZE_BYTES);
    }
    return GraphCentroidRouter::Route(
        CentroidRouterContext{
            allocator_, thread_pool_, bucket_count_, dim_, metric_type_, is_trained_},
        route_index_ptr_,
        datas,
        count,
        buckets_per_data,
        ctx);
}

void
IVFNearestPartition::set_medoid_labels(Vector<LabelType> labels) {
    auto sorted = labels;
    std::sort(sorted.begin(), sorted.end());
    medoid_labels_ = std::move(labels);
    sorted_medoid_labels_ = std::move(sorted);
}

bool
IVFNearestPartition::IsMedoidLabel(LabelType label) const {
    return std::binary_search(sorted_medoid_labels_.begin(), sorted_medoid_labels_.end(), label);
}

void
IVFNearestPartition::Serialize(StreamWriter& writer) {
    IVFPartitionStrategy::Serialize(writer);
    if (not medoid_labels_.empty()) {
        // Prefix the existing layout instead of appending to the nested HGraph footer.
        StreamWriter::WriteObj(writer, K_MEDOID_LABELS_MARKER);
        StreamWriter::WriteVector(writer, medoid_labels_);
    }
    if (this->use_route_graph_) {
        // Keep the route-graph layout byte-for-byte compatible with the legacy format.
        this->route_index_ptr_->Serialize(writer);
    } else {
        StreamWriter::WriteObj(writer, K_CENTROID_SCAN_LAYOUT_MARKER);
        this->model_.Serialize(writer);
    }
}
void
IVFNearestPartition::Deserialize(LvalueOrRvalue<StreamReader> reader) {
    IVFPartitionStrategy::Deserialize(reader);
    // Peek the layout marker without consuming bytes so legacy (marker-less) route-graph
    // indices remain loadable with any reader configuration.
    auto cursor = reader->GetCursor();
    uint64_t layout = 0;
    StreamReader::ReadObj(reader, layout);
    Vector<LabelType> medoid_labels(allocator_);
    const bool expect_medoids =
        this->is_trained_ && ivf_partition_strategy_param_->partition_train_type ==
                                 IVFNearestPartitionTrainerType::KMedoidsTrainer;
    if ((layout == K_MEDOID_LABELS_MARKER) != expect_medoids) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid IVF medoid routing layout");
    }
    if (expect_medoids) {
        uint64_t count = 0;
        StreamReader::ReadObj(reader, count);
        if (this->bucket_count_ <= 0 || count != static_cast<uint64_t>(this->bucket_count_)) {
            throw VsagException(ErrorType::INVALID_BINARY, "invalid IVF medoid label count");
        }
        medoid_labels.resize(count);
        reader->Read(reinterpret_cast<char*>(medoid_labels.data()), count * sizeof(LabelType));
        // Give the nested route graph a reader relative to its own start. Its footer offsets
        // are relative to the graph payload, not the enclosing IVF partition.
        cursor = reader->GetCursor();
        StreamReader::ReadObj(reader, layout);
    }
    reader->Seek(cursor);
    if (layout == K_CENTROID_SCAN_LAYOUT_MARKER) {
        StreamReader::ReadObj(reader, layout);
        this->model_.Deserialize(reader);
        const bool invalid_trained_layout =
            this->is_trained_ and
            (this->model_.centroids_.size() != this->bucket_count_ * this->dim_ or
             this->model_.norms_.size() != this->bucket_count_);
        const bool invalid_untrained_layout =
            not this->is_trained_ and
            (not this->model_.centroids_.empty() or not this->model_.norms_.empty());
        if (invalid_trained_layout or invalid_untrained_layout) {
            throw VsagException(ErrorType::INVALID_BINARY,
                                "invalid IVF centroid scan routing layout");
        }
        this->route_index_ptr_.reset();
        this->use_route_graph_ = false;
    } else {
        // Route-graph layout (the legacy marker-less format). Lazily create the routing HGraph
        // when the reader was configured with use_route_graph=false.
        if (this->route_index_ptr_ == nullptr) {
            this->factory_router_index(this->common_param_);
        }
        if (expect_medoids) {
            auto graph_reader = reader->Slice(cursor, reader->Length() - cursor);
            this->route_index_ptr_->Deserialize(graph_reader);
        } else {
            this->route_index_ptr_->Deserialize(reader);
        }
        const auto* graph = dynamic_cast<const HGraph*>(route_index_ptr_.get());
        if (graph == nullptr or not graph->HasFP32CodeLayout(dim_)) {
            throw VsagException(ErrorType::INVALID_BINARY, "IVF routing graph dimension mismatch");
        }
        this->model_.centroids_.clear();
        this->model_.norms_.clear();
        this->use_route_graph_ = true;
    }
    this->set_medoid_labels(std::move(medoid_labels));
}
void
IVFNearestPartition::factory_router_index(const IndexCommonParam& common_param) {
    ParamPtr param_ptr;
    JsonType hgraph_json;
    hgraph_json["base_quantization_type"].SetString("fp32");
    hgraph_json["max_degree"].SetInt(ivf_partition_strategy_param_->route_max_degree);
    hgraph_json["ef_construction"].SetInt(ivf_partition_strategy_param_->route_ef_construction);

    auto centroid_param = common_param;
    centroid_param.data_type_ = DataTypes::DATA_TYPE_FLOAT;
    param_ptr = HGraph::CheckAndMappingExternalParam(hgraph_json, centroid_param);
    this->route_index_ptr_ = std::make_shared<HGraph>(param_ptr, centroid_param);
}
void
IVFNearestPartition::GetCentroid(BucketIdType bucket_id, Vector<float>& centroid) {
    if (!is_trained_) {
        throw VsagException(ErrorType::WRONG_STATUS, "Partition not trained");
    }
    if (bucket_id >= bucket_count_) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "Invalid bucket_id");
    }
    if (this->use_route_graph_) {
        this->route_index_ptr_->GetCodeByInnerId(bucket_id, (uint8_t*)centroid.data());
    } else {
        this->model_.GetCentroid(bucket_id, dim_, centroid.data());
    }
}

float
IVFNearestPartition::ComputeResidualCentroidIP(BucketIdType bucket_id,
                                               const float* query,
                                               Allocator* scratch_allocator) {
    if (use_route_graph_ or not is_trained_ or bucket_id < 0 or bucket_id >= bucket_count_) {
        return IVFPartitionStrategy::ComputeResidualCentroidIP(bucket_id, query, scratch_allocator);
    }
    return FP32ComputeIP(query, model_.centroids_.data() + bucket_id * dim_, dim_);
}

[[nodiscard]] uint64_t
IVFNearestPartition::GetMemoryUsage() const {
    auto memory = static_cast<uint64_t>(sizeof(IVFNearestPartition));
    if (this->use_route_graph_) {
        memory += this->route_index_ptr_->GetMemoryUsage();
    }
    memory += this->model_.GetMemoryUsage();
    memory += (medoid_labels_.size() + sorted_medoid_labels_.size()) * sizeof(LabelType);
    return memory;
}
Vector<BucketIdType>
IVFNearestPartition::classify_datas_by_scan(const void* datas,
                                            int64_t count,
                                            BucketIdType buckets_per_data,
                                            QueryContext* ctx,
                                            uint64_t dots_buffer_size_bytes) const {
    return FlatCentroidRouter::Route(
        CentroidRouterContext{
            allocator_, thread_pool_, bucket_count_, dim_, metric_type_, is_trained_},
        model_,
        datas,
        count,
        buckets_per_data,
        ctx,
        dots_buffer_size_bytes);
}

}  // namespace vsag
