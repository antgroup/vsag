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
#include <chrono>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "datacell/flatten_datacell_parameter.h"
#include "datacell/flatten_interface.h"
#include "datacell/graph_datacell_parameter.h"
#include "impl/graph_build_helper.h"
#include "impl/heap/standard_heap.h"
#include "impl/inner_search_param.h"
#include "impl/logger/logger.h"
#include "impl/odescent/odescent_graph_builder.h"
#include "impl/pruning_strategy.h"
#include "impl/searcher/basic_searcher.h"
#include "index_feature_list.h"
#include "io/memory_io/memory_io_parameter.h"
#include "ivf.h"  // IWYU pragma: keep
#include "ivf_input.h"
#include "quantization/fp32_quantizer_parameter.h"
#include "query_context.h"
#include "utils/training_rows.h"
#include "utils/util_functions.h"
#include "utils/visited_list.h"
#include "vsag_exception.h"

namespace vsag {

namespace {

// Longest run of one bucket's postings that add() appends as a single task. A run is encoded
// with one batch call and stored with one write; big buckets split into several runs so that
// every build thread stays busy.
constexpr uint64_t BUILD_INSERT_RUN_SIZE = 512;

class IVFBucketOptimizedBuildSession {
public:
    IVFBucketOptimizedBuildSession(BucketInterfacePtr bucket,
                                   const FlattenOptimizedBuildContext& context,
                                   InnerIdType capacity)
        : bucket_(std::move(bucket)), active_(bucket_->BeginOptimizedBuild(context, capacity)) {
    }

    IVFBucketOptimizedBuildSession(const IVFBucketOptimizedBuildSession&) = delete;
    IVFBucketOptimizedBuildSession&
    operator=(const IVFBucketOptimizedBuildSession&) = delete;

    ~IVFBucketOptimizedBuildSession() {
        if (active_) {
            bucket_->AbortOptimizedBuild();
        }
    }

    void
    Commit() {
        if (not active_) {
            return;
        }
        bucket_->FinalizeOptimizedBuild();
        active_ = false;
    }

private:
    BucketInterfacePtr bucket_{nullptr};
    bool active_{false};
};

}  // namespace

void
IVF::InitFeatures() {
    // Common Init
    // Build & Add
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_ADD_AFTER_BUILD,
        IndexFeature::SUPPORT_ADD_CONCURRENT,
    });

    // search
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_BATCH_SEARCH,
    });
    // concurrency
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_SEARCH_CONCURRENT);

    // serialize
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_SERIALIZE_FILE,
        IndexFeature::SUPPORT_SERIALIZE_WRITE_FUNC,
    });

    auto name = this->bucket_->GetQuantizerName();
    if (name != QUANTIZATION_TYPE_VALUE_FP32 and name != QUANTIZATION_TYPE_VALUE_BF16 and
        name != QUANTIZATION_TYPE_VALUE_FP16) {
        this->index_feature_list_->SetFeature(IndexFeature::NEED_TRAIN);
    } else {
        this->index_feature_list_->SetFeatures({
            IndexFeature::SUPPORT_RANGE_SEARCH,
            IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER,
        });
    }

    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID);

    if (name == QUANTIZATION_TYPE_VALUE_FP32 and
        this->bucket_->GetMetricType() != MetricType::METRIC_TYPE_COSINE and
        not bucket_->UseResidual()) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_DATA_BY_IDS);
    }

    this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_CLONE,
                                            IndexFeature::SUPPORT_EXPORT_MODEL,
                                            IndexFeature::SUPPORT_GET_MEMORY_USAGE,
                                            IndexFeature::SUPPORT_MERGE_INDEX});
    if (this->bucket_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_PQFS) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_AFTER_BUILD, false);
    }
}

std::vector<int64_t>
IVF::Build(const DatasetPtr& base) {
    if (graph_build_threshold_ > 0) {
        CHECK_ARGUMENT(this->total_elements_ == 0,
                       "graph bucket searcher requires a fresh Build with no prior data");
    }
    const auto nodes = base->GetNumElements();
    if (global_graph_degree_ > 0) {
        CHECK_ARGUMENT(total_elements_ == 0, "global graph requires a fresh IVF Build");
        CHECK_ARGUMENT(common_param_.data_type_ == DataTypes::DATA_TYPE_FLOAT and
                           base->GetDim() == dim_ and nodes <= std::numeric_limits<int>::max(),
                       "global graph requires dense FP32 rows with a supported shape");
    }
    const auto build_begin = std::chrono::steady_clock::now();
    logger::info("[ivf_build] build starting nodes={}", nodes);
    this->Train(base);
    // TODO(LHT): duplicate
    auto result = this->add(base, true);
    if (global_graph_degree_ > 0 and nodes > 1) {
        build_global_graph(base);
    }
    if (graph_build_threshold_ > 0) {
        const auto graph_build_begin = std::chrono::steady_clock::now();
        this->build_bucket_graphs();
        const auto graph_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                                  std::chrono::steady_clock::now() - graph_build_begin)
                                  .count();
        logger::info("[ivf_build] phase=bucket_graph_build duration={}ms", graph_ms);
    }
    this->cal_memory_usage();
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - build_begin)
                              .count();
    // IVF::add() reports failures by throwing, so there is no failed-id list to log here.
    logger::info("[ivf_build] build completed nodes={} duration={}ms", nodes, total_ms);
    return result;
}

void
IVF::Train(const DatasetPtr& data) {
    if (this->is_trained_) {
        return;
    }

    if (common_param_.data_type_ != DataTypes::DATA_TYPE_FLOAT) {
        const IVFInput original(data, common_param_.data_type_);
        const auto capabilities = partition_strategy_->GetTrainingCapabilities();
        CHECK_ARGUMENT(capabilities.supports_typed_rows,
                       "TrainingRows pilot requires nearest or GNO partition");
        CHECK_ARGUMENT(!capabilities.gpu_enabled,
                       "TrainingRows pilot does not support GPU partition training");
        CHECK_ARGUMENT(bucket_->SupportsTrainingRows(), "base bucket rejects TrainingRows");
        CHECK_ARGUMENT(precise_bucket_ == nullptr || precise_bucket_->SupportsTrainingRows(),
                       "precise bucket rejects TrainingRows");
        CHECK_ARGUMENT(reorder_codes_ == nullptr || reorder_codes_->SupportsTrainingRows(),
                       "reorder storage rejects TrainingRows");
        const bool valid_shape =
            data->GetNumElements() > 0 && data->GetDim() == dim_ && dim_ <= INT32_MAX;
        CHECK_ARGUMENT(valid_shape, "invalid IVF TrainingRows shape");
        auto sampled = sample_train_data(data,
                                         data->GetNumElements(),
                                         data->GetDim(),
                                         train_sample_count_,
                                         allocator_,
                                         std::nullopt,
                                         common_param_.data_type_);
        CHECK_ARGUMENT(sampled->GetNumElements() >= capabilities.minimum_samples,
                       "TrainingRows pilot requires at least one sample per centroid");
        const IVFInput sampled_input(sampled, common_param_.data_type_);
        const auto sample_rows = sampled_input.AsTrainingRows();
        const auto all_rows = original.AsTrainingRows();
        // All capabilities, shapes and descriptors are validated before model mutation.
        partition_strategy_->Train(sampled);
        bucket_->TrainRows(sample_rows);
        if (precise_bucket_) {
            precise_bucket_->TrainRows(all_rows);
        } else if (reorder_codes_) {
            reorder_codes_->TrainRows(all_rows);
        }
        this->is_trained_ = true;
        return;
    }

    int64_t total_elements = data->GetNumElements();
    if (total_elements > 0 and data->GetFloat32Vectors() == nullptr) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "IVF requires float32 vectors for non-empty datasets");
    }
    int64_t dim = data->GetDim();
    DatasetPtr train_data = vsag::sample_train_data(data,
                                                    total_elements,
                                                    dim,
                                                    train_sample_count_,
                                                    allocator_,
                                                    std::nullopt,
                                                    common_param_.data_type_);
    int64_t sample_count = train_data->GetNumElements();

    partition_strategy_->Train(train_data);

    const auto* data_ptr = train_data->GetFloat32Vectors();
    this->bucket_->Train(data_ptr, sample_count);
    if (precise_bucket_ != nullptr) {
        this->precise_bucket_->Train(data->GetFloat32Vectors(), data->GetNumElements());
    } else if (reorder_codes_ != nullptr) {
        this->reorder_codes_->Train(data->GetFloat32Vectors(), data->GetNumElements());
    }
    this->is_trained_ = true;
}

std::vector<int64_t>
IVF::Add(const DatasetPtr& base) {
    return this->add(base, false);
}

std::vector<int64_t>
IVF::add(const DatasetPtr& base, bool try_optimized_build) {
    // TODO(LHT): duplicate
    if (not partition_strategy_->is_trained_) {
        throw VsagException(ErrorType::INTERNAL_ERROR, "ivf index add without train error");
    }
    const IVFInput input(base, common_param_.data_type_);
    this->bucket_->Unpack();
    if (precise_bucket_ != nullptr) {
        this->precise_bucket_->Unpack();
    }
    auto num_element = base->GetNumElements();
    const auto* ids = base->GetIds();
    const auto* attr_sets = base->GetAttributeSets();
    const auto* extra_info = base->GetExtraInfos();
    const auto extra_info_size = base->GetExtraInfoSize();
    Vector<BucketIdType> buckets(allocator_);
    constexpr uint64_t block_rows = 256;
    Vector<float> classify_buffer(allocator_);
    if (common_param_.data_type_ == DataTypes::DATA_TYPE_FLOAT) {
        buckets = partition_strategy_->ClassifyDatas(
            input.Data(), num_element, buckets_per_data_, nullptr);
    } else {
        buckets.resize(num_element * buckets_per_data_);
        for (uint64_t first = 0; first < static_cast<uint64_t>(num_element); first += block_rows) {
            const auto count = std::min(block_rows, static_cast<uint64_t>(num_element) - first);
            auto assigned =
                partition_strategy_->ClassifyDatas(input.Rows(first, count, classify_buffer),
                                                   static_cast<int64_t>(count),
                                                   buckets_per_data_,
                                                   nullptr);
            std::copy(assigned.begin(), assigned.end(), buckets.data() + first * buckets_per_data_);
        }
    }

    int64_t current_num;
    bool need_cal_memory_usage = false;
    {
        std::lock_guard lock(label_lookup_mutex_);
        current_num = this->total_elements_;
        if (num_element > 0 and global_graph_degree_ > 0) {
            std::atomic_store(&global_graph_, GraphInterfacePtr{});
        }
        if (precise_bucket_ != nullptr) {
            if (num_element < 0 or current_num < 0) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "invalid IVF precise bucket element count");
            }
            const auto posting_count = static_cast<uint64_t>(num_element);
            const auto current_count = static_cast<uint64_t>(current_num);
            const auto max_inner_id =
                static_cast<uint64_t>(std::numeric_limits<InnerIdType>::max());
            if (posting_count > max_inner_id or current_count > max_inner_id - posting_count) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "IVF precise bucket batch exceeds inner id capacity");
            }
        } else {
            // Vector i takes posting ids [i * buckets_per_data_, (i + 1) * buckets_per_data_).
            // Runs of different buckets append a vector's postings independently, so every id
            // of this batch must stay below EMPTY_INNER_ID before anything is appended.
            if (num_element < 0 or current_num < 0) {
                throw VsagException(ErrorType::INVALID_ARGUMENT, "invalid IVF element count");
            }
            const auto vector_count =
                static_cast<uint64_t>(current_num) + static_cast<uint64_t>(num_element);
            const auto max_inner_id =
                static_cast<uint64_t>(std::numeric_limits<InnerIdType>::max());
            const auto ids_per_vector =
                std::max<uint64_t>(static_cast<uint64_t>(buckets_per_data_), 1);
            if (vector_count > max_inner_id / ids_per_vector) {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    "IVF batch exceeds posting id capacity");
            }
        }
        if (reorder_codes_ != nullptr) {
            Vector<float> reorder_buffer(allocator_);
            const auto step = common_param_.data_type_ == DataTypes::DATA_TYPE_FLOAT
                                  ? std::max(uint64_t{1}, static_cast<uint64_t>(num_element))
                                  : block_rows;
            for (uint64_t first = 0; first < static_cast<uint64_t>(num_element); first += step) {
                const auto count = std::min(step, static_cast<uint64_t>(num_element) - first);
                this->reorder_codes_->BatchInsertVector(input.Rows(first, count, reorder_buffer),
                                                        count);
            }
        }
        for (int64_t i = 0; i < num_element; ++i) {
            this->label_table_->Insert(i + total_elements_, ids[i]);
        }
        this->total_elements_ += num_element;
        if (this->total_elements_ - last_cal_memory_element_ >= cal_memory_element_interval_) {
            need_cal_memory_usage = true;
            last_cal_memory_element_ = this->total_elements_;
        }
        location_map_.resize(this->total_elements_);
    }

    std::optional<IVFBucketOptimizedBuildSession> optimized_build_session;
    // The scalar-code finalizer covers IDs [0, total_count), so only use it for a fresh Build.
    // Online and incremental Add retain the existing fully-published x/y storage semantics.
    if (try_optimized_build and current_num == 0 and this->thread_pool_ != nullptr and
        this->build_thread_count_ > 1) {
        const auto bucket_multiplier = static_cast<uint64_t>(this->buckets_per_data_);
        const auto final_vector_count = static_cast<uint64_t>(this->total_elements_);
        const uint64_t max_capacity = std::numeric_limits<InnerIdType>::max();
        if (bucket_multiplier > 0 and final_vector_count <= max_capacity / bucket_multiplier) {
            const auto capacity = static_cast<InnerIdType>(final_vector_count * bucket_multiplier);
            FlattenOptimizedBuildContext context{this->thread_pool_, this->build_thread_count_};
            optimized_build_session.emplace(this->bucket_, context, capacity);
        }
    }

    Vector<InnerIdType> precise_offsets(allocator_);
    if (precise_bucket_ != nullptr) {
        const auto posting_count = static_cast<uint64_t>(num_element);
        Vector<InnerIdType> posting_ids(posting_count, allocator_);
        precise_offsets.resize(posting_count);
        for (uint64_t i = 0; i < posting_count; ++i) {
            posting_ids[i] = static_cast<InnerIdType>(i + static_cast<uint64_t>(current_num));
        }
        Vector<float> precise_buffer(allocator_);
        const auto step = common_param_.data_type_ == DataTypes::DATA_TYPE_FLOAT
                              ? std::max(uint64_t{1}, posting_count)
                              : block_rows;
        for (uint64_t first = 0; first < posting_count; first += step) {
            const auto count = std::min(step, posting_count - first);
            precise_bucket_->BatchInsertVector(input.Rows(first, count, precise_buffer),
                                               buckets.data() + first,
                                               posting_ids.data() + first,
                                               static_cast<InnerIdType>(count),
                                               precise_offsets.data() + first);
        }
    }

    auto record_posting = [&](int64_t idx, InnerIdType offset_id) -> void {
        const auto i = idx / buckets_per_data_;
        if (use_attribute_filter_ and this->attr_filter_index_ != nullptr and
            attr_sets != nullptr) {
            const auto& attr_set = attr_sets[i];
            this->attr_filter_index_->Insert(attr_set, offset_id, buckets[idx]);
        }
        // Every posting of a vector carries the same extra info; write it once per vector so
        // runs of different buckets never write the same slot concurrently.
        if (extra_info_size > 0 and idx % buckets_per_data_ == 0) {
            this->extra_infos_->InsertExtraInfo(extra_info + i * extra_info_size, i + current_num);
        }
    };
    auto add_func = [&](int64_t i) -> void {
        Vector<float> row_buffer(allocator_);
        const auto* data_ptr = input.Rows(i, 1, row_buffer);
        for (int64_t j = 0; j < buckets_per_data_; ++j) {
            auto idx = i * buckets_per_data_ + j;
            auto posting_id = static_cast<InnerIdType>(idx + current_num * buckets_per_data_);
            // Publish the basic posting only after its precise mirror is ready. Precise buckets
            // exist only with precise_codes_layout=bucket, which IVFParameter accepts only with
            // buckets_per_data=1, so idx == i and precise_offsets (one per vector) covers it.
            InnerIdType offset_id = precise_offsets[idx];
            bucket_->InsertVectorWithOffset(data_ptr, buckets[idx], posting_id, offset_id);
            if (j == 0) {
                std::lock_guard lock(label_lookup_mutex_);
                location_map_[i + current_num] =
                    (static_cast<uint64_t>(buckets[idx]) << LOCATION_SPLIT_BIT) |
                    static_cast<uint64_t>(offset_id);
            }
            record_posting(idx, offset_id);
        }
    };

    // Without precise codes, the postings are grouped by bucket and appended in runs, so a
    // bucket grows once per run instead of once per vector, and each run is encoded in one batch.
    const auto posting_count =
        static_cast<uint64_t>(num_element) * static_cast<uint64_t>(buckets_per_data_);
    Vector<uint64_t> run_postings(this->allocator_);  // posting indexes, grouped by bucket
    Vector<uint64_t> run_begins(this->allocator_);    // run r: [run_begins[r], run_begins[r + 1])
    Vector<BucketIdType> run_buckets(this->allocator_);
    if (precise_bucket_ == nullptr and posting_count > 0) {
        const auto bucket_count = static_cast<uint64_t>(this->bucket_->GetBucketCount());
        for (uint64_t idx = 0; idx < posting_count; ++idx) {
            if (buckets[idx] < 0 or static_cast<uint64_t>(buckets[idx]) >= bucket_count) {
                throw VsagException(ErrorType::INTERNAL_ERROR, "IVF classified an invalid bucket");
            }
        }
        // Both orders are stable, so without a thread pool every bucket receives its postings
        // in input order, as when they were inserted one at a time.
        run_postings.resize(posting_count);
        if (posting_count < bucket_count) {
            // A small Add should not pay for every bucket of a large index.
            std::iota(run_postings.begin(), run_postings.end(), uint64_t{0});
            std::stable_sort(run_postings.begin(), run_postings.end(), [&](uint64_t a, uint64_t b) {
                return buckets[a] < buckets[b];
            });
        } else {
            Vector<uint64_t> next_positions(bucket_count + 1, 0, this->allocator_);
            for (uint64_t idx = 0; idx < posting_count; ++idx) {
                ++next_positions[static_cast<uint64_t>(buckets[idx]) + 1];
            }
            for (uint64_t bucket_id = 0; bucket_id < bucket_count; ++bucket_id) {
                next_positions[bucket_id + 1] += next_positions[bucket_id];
            }
            for (uint64_t idx = 0; idx < posting_count; ++idx) {
                run_postings[next_positions[static_cast<uint64_t>(buckets[idx])]++] = idx;
            }
        }
        // Shorter runs for small builds, so they still spread over every build thread.
        auto run_size = BUILD_INSERT_RUN_SIZE;
        if (this->thread_pool_ != nullptr and this->build_thread_count_ > 1) {
            run_size = std::clamp<uint64_t>(
                posting_count / (4 * this->build_thread_count_), 1, BUILD_INSERT_RUN_SIZE);
        }
        for (uint64_t position = 0; position < posting_count; ++position) {
            const auto bucket_id = buckets[run_postings[position]];
            if (position == 0 or bucket_id != run_buckets.back() or
                position - run_begins.back() == run_size) {
                run_begins.push_back(position);
                run_buckets.push_back(bucket_id);
            }
        }
        run_begins.push_back(posting_count);
    }
    auto append_run = [&](uint64_t run) -> void {
        const auto begin = run_begins[run];
        const auto count = run_begins[run + 1] - begin;
        const auto bucket_id = run_buckets[run];
        Vector<const void*> run_vectors(count, nullptr, this->allocator_);
        Vector<InnerIdType> run_ids(count, this->allocator_);
        Vector<InnerIdType> run_offsets(count, this->allocator_);
        // Float input is used in place. FP16/BF16 rows are decoded into one float buffer for
        // the run, so it holds at most BUILD_INSERT_RUN_SIZE rows.
        const bool decode_rows = common_param_.data_type_ != DataTypes::DATA_TYPE_FLOAT;
        const auto row_dim = static_cast<uint64_t>(dim_);
        Vector<float> run_rows(decode_rows ? count * row_dim : 0, this->allocator_);
        Vector<float> row_scratch(this->allocator_);
        for (uint64_t k = 0; k < count; ++k) {
            const auto idx = static_cast<int64_t>(run_postings[begin + k]);
            const auto* row =
                input.Rows(static_cast<uint64_t>(idx / buckets_per_data_), 1, row_scratch);
            if (decode_rows) {
                std::copy_n(row, row_dim, run_rows.data() + k * row_dim);
                row = run_rows.data() + k * row_dim;
            }
            run_vectors[k] = row;
            run_ids[k] = static_cast<InnerIdType>(idx + current_num * buckets_per_data_);
        }
        bucket_->AppendVectorsToBucket(bucket_id,
                                       run_vectors.data(),
                                       run_ids.data(),
                                       static_cast<InnerIdType>(count),
                                       run_offsets.data());
        {
            std::lock_guard lock(label_lookup_mutex_);
            for (uint64_t k = 0; k < count; ++k) {
                const auto idx = static_cast<int64_t>(run_postings[begin + k]);
                if (idx % buckets_per_data_ == 0) {
                    location_map_[idx / buckets_per_data_ + current_num] =
                        (static_cast<uint64_t>(bucket_id) << LOCATION_SPLIT_BIT) |
                        static_cast<uint64_t>(run_offsets[k]);
                }
            }
        }
        for (uint64_t k = 0; k < count; ++k) {
            record_posting(static_cast<int64_t>(run_postings[begin + k]), run_offsets[k]);
        }
    };

    const bool use_parallel =
        this->thread_pool_ != nullptr and not this->thread_pool_->IsCurrentThread();
    std::vector<std::future<void>> futures;
    if (use_parallel) {
        futures.reserve(precise_bucket_ != nullptr ? static_cast<uint64_t>(num_element)
                                                   : run_buckets.size());
    }
    std::exception_ptr first_exception = nullptr;
    try {
        if (precise_bucket_ != nullptr) {
            for (int64_t i = 0; i < num_element; ++i) {
                if (use_parallel) {
                    futures.emplace_back(thread_pool_->GeneralEnqueue(add_func, i));
                } else {
                    add_func(i);
                }
            }
        } else {
            const auto run_count = run_buckets.size();
            for (uint64_t run = 0; run < run_count; ++run) {
                if (use_parallel) {
                    futures.emplace_back(thread_pool_->GeneralEnqueue(append_run, run));
                } else {
                    append_run(run);
                }
            }
        }
    } catch (...) {
        first_exception = std::current_exception();
    }

    if (use_parallel) {
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (first_exception == nullptr) {
                    first_exception = std::current_exception();
                }
            }
        }
    }
    if (first_exception != nullptr) {
        std::rethrow_exception(first_exception);
    }
    if (optimized_build_session.has_value()) {
        optimized_build_session->Commit();
    }
    this->bucket_->Package();
    if (precise_bucket_ != nullptr) {
        this->precise_bucket_->Package();
    }
    if (need_cal_memory_usage) {
        this->cal_memory_usage();
    }
    return {};
}

class PairwiseBucketDistanceProvider final : public DistanceProviderForGraph {
public:
    PairwiseBucketDistanceProvider(std::shared_ptr<BucketInterface> bucket,
                                   BucketIdType bucket_id,
                                   InnerIdType query_id)
        : bucket_(std::move(bucket)), bucket_id_(bucket_id), query_id_(query_id) {
    }

    [[nodiscard]] float
    QueryDistance(InnerIdType id, QueryContext* ctx = nullptr) const override {
        return bucket_->ComputePairVectors(bucket_id_, query_id_, id);
    }

    void
    BatchQueryDistance(float* distances,
                       const InnerIdType* ids,
                       InnerIdType count,
                       QueryContext* ctx = nullptr) const override {
        for (InnerIdType i = 0; i < count; ++i) {
            distances[i] = bucket_->ComputePairVectors(bucket_id_, query_id_, ids[i]);
        }
    }

    [[nodiscard]] float
    PairwiseDistance(InnerIdType id1,
                     InnerIdType id2,
                     const ComputerInterfacePtr& computer = nullptr) const override {
        return bucket_->ComputePairVectors(bucket_id_, id1, id2);
    }

    [[nodiscard]] ComputerInterfacePtr
    FactoryComputerById(InnerIdType id) const override {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "PairwiseBucketDistanceProvider does not support FactoryComputerById");
    }

private:
    std::shared_ptr<BucketInterface> bucket_;
    InnerIdType query_id_;
    BucketIdType bucket_id_;
};

struct BucketGraphBuildOperations {
    struct State {
        InnerIdType id;
        uint64_t position;
        PairwiseBucketDistanceProvider distance;
        InnerSearchParam param;

        State(InnerIdType id,
              uint64_t position,
              const std::shared_ptr<BucketInterface>& bucket,
              BucketIdType bucket_id)
            : id(id), position(position), distance(bucket, bucket_id, id) {
        }
    };
    const std::shared_ptr<BucketInterface>& bucket;
    BucketIdType bucket_id;
    const GraphInterfacePtr& graph;
    BasicSearcher& searcher;
    const VisitedListPtr& visited;
    const std::shared_ptr<EmptyMutex>& mutexes;
    Allocator* allocator;
    InnerIdType entry;
    uint64_t ef_construction;

    State
    MakeState(InnerIdType id, uint64_t position) {
        return {id, position, bucket, bucket_id};
    }
    bool
    Prepare(State& state) {
        if (state.position == 0) {
            graph->InsertNeighborsById(state.id, Vector<InnerIdType>(allocator));
            return true;
        }
        state.param.ep = entry;
        state.param.ef = std::min(ef_construction, state.position);
        state.param.topk = static_cast<int64_t>(state.param.ef);
        visited->Reset();
        return false;
    }
    DistHeapPtr
    Search(State& state) {
        return searcher.Search(graph, state.distance, visited, state.param, nullptr, nullptr);
    }
    static bool
    AcceptDuplicate(const State& /*state*/, const DistHeapPtr& /*candidates*/) {
        return false;
    }
    void
    Connect(State& state, const DistHeapPtr& candidates) {
        mutually_connect_new_element(
            state.id, candidates, graph, state.distance, mutexes, allocator);
    }
    void
    Finish(const State& /*state*/) {
    }
};

void
IVF::build_global_graph(const DatasetPtr& base) {
    // Fresh Build assigns origin ID i to input row i, regardless of posting replication.
    const auto count = base->GetNumElements();
    const auto degree = std::min<int64_t>(global_graph_degree_, count - 1);
    auto flat_param = std::make_shared<FlattenDataCellParameter>();
    flat_param->quantizer_parameter = std::make_shared<FP32QuantizerParameter>();
    flat_param->io_parameter = std::make_shared<MemoryIOParameter>();
    auto codes = FlattenInterface::MakeInstance(flat_param, common_param_);
    codes->Train(base->GetFloat32Vectors(), count);
    codes->BatchInsertVector(base->GetFloat32Vectors(), count);

    auto graph_param = std::make_shared<GraphDataCellParameter>();
    graph_param->max_degree_ = degree;
    graph_param->io_parameter_ = std::make_shared<MemoryIOParameter>();
    auto graph = GraphInterface::MakeInstance(graph_param, common_param_);
    graph->Resize(static_cast<InnerIdType>(count));
    auto params = std::make_shared<ODescentParameter>();
    params->max_degree = degree;
    params->min_in_degree = 1;
    ODescent builder(params, codes, allocator_, thread_pool_.get());
    builder.Build();
    builder.SaveGraph(graph);
    std::atomic_store(&global_graph_, std::move(graph));
}

void
IVF::build_bucket_graphs() {
    if (graph_build_threshold_ <= 0) {
        return;
    }
    if (graph_param_ == nullptr) {
        graph_param_ = std::make_shared<GraphDataCellParameter>();
    }

    constexpr int64_t max_degree = 64;
    constexpr uint64_t ef_construction = 300;
    const auto bucket_count = bucket_->bucket_count_;
    bucket_graphs_.resize(bucket_count);

    auto build_one_bucket = [&](BucketIdType b) {
        const auto bucket_size = bucket_->GetBucketSize(b);
        if (bucket_size < graph_build_threshold_) {
            return;
        }

        const auto* inner_ids = bucket_->GetInnerIds(b);
        Vector<InnerIdType> valid_ids(allocator_);
        valid_ids.reserve(bucket_size);
        for (InnerIdType i = 0; i < static_cast<InnerIdType>(bucket_size); ++i) {
            if (inner_ids[i] != std::numeric_limits<InnerIdType>::max()) {
                valid_ids.push_back(i);
            }
        }
        if (valid_ids.size() < static_cast<uint64_t>(graph_build_threshold_)) {
            return;
        }

        const auto effective_degree =
            std::min(max_degree, static_cast<int64_t>(valid_ids.size()) - 1);
        if (effective_degree <= 0) {
            return;
        }

        auto graph = GraphInterface::MakeInstance(graph_param_, this->common_param_);
        graph->Resize(bucket_size);
        graph->SetTotalCount(bucket_size);
        graph->SetMaximumDegree(static_cast<uint32_t>(effective_degree));

        auto mutexes = std::make_shared<EmptyMutex>();
        BasicSearcher searcher(common_param_);

        const auto entry = valid_ids.front();
        auto visited = std::make_shared<VisitedList>(bucket_size, allocator_);
        BucketGraphBuildOperations operations{
            bucket_, b, graph, searcher, visited, mutexes, allocator_, entry, ef_construction};
        GraphBuildProgress progress;
        GraphBuildHelper::AppendIds(valid_ids, progress, operations);

        bucket_graphs_[b] = std::move(graph);
    };

    if (this->thread_pool_ != nullptr and not this->thread_pool_->IsCurrentThread()) {
        std::vector<std::future<void>> futures;
        futures.reserve(bucket_count);
        std::exception_ptr first_exception = nullptr;
        try {
            for (BucketIdType b = 0; b < bucket_count; ++b) {
                futures.emplace_back(this->thread_pool_->GeneralEnqueue(build_one_bucket, b));
            }
        } catch (...) {
            first_exception = std::current_exception();
        }
        for (auto& future : futures) {
            try {
                future.get();
            } catch (...) {
                if (first_exception == nullptr) {
                    first_exception = std::current_exception();
                }
            }
        }
        if (first_exception != nullptr) {
            std::rethrow_exception(first_exception);
        }
    } else {
        for (BucketIdType b = 0; b < bucket_count; ++b) {
            build_one_bucket(b);
        }
    }
}
void
IVF::fill_location_map() {
    this->location_map_.resize(this->total_elements_ * buckets_per_data_);
    auto bucket_count = this->bucket_->bucket_count_;
    if (precise_bucket_ != nullptr and precise_bucket_->GetBucketCount() != bucket_count) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "basic and precise bucket counts do not match");
    }
    for (BucketIdType i = 0; i < bucket_count; ++i) {
        auto* ids = this->bucket_->GetInnerIds(i);
        auto bucket_size = this->bucket_->GetBucketSize(i);
        InnerIdType* precise_ids = nullptr;
        if (precise_bucket_ != nullptr) {
            auto precise_bucket_size = precise_bucket_->GetBucketSize(i);
            if (precise_bucket_size != bucket_size) {
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "basic and precise bucket sizes do not match");
            }
            precise_ids = precise_bucket_->GetInnerIds(i);
        }
        for (uint64_t j = 0; j < bucket_size; ++j) {
            if (precise_ids != nullptr and precise_ids[j] != ids[j]) {
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "basic and precise bucket inner ids do not match");
            }
            if (ids[j] == std::numeric_limits<InnerIdType>::max()) {
                continue;
            }
            if (ids[j] >= this->total_elements_ * buckets_per_data_) {
                throw VsagException(ErrorType::INTERNAL_ERROR, "invalid inner_id");
            }
            this->location_map_[ids[j] / buckets_per_data_] =
                (static_cast<uint64_t>(i) << LOCATION_SPLIT_BIT) | static_cast<uint64_t>(j);
        }
    }
}

void
IVF::RebuildBucketGraphs() {
    if (graph_build_threshold_ <= 0) {
        throw VsagException(
            ErrorType::UNSUPPORTED_INDEX_OPERATION,
            "RebuildIVFBucketGraphs: index was not configured with graph_build_threshold > 0");
    }
    if (common_param_.data_type_ != DataTypes::DATA_TYPE_FLOAT) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "RebuildIVFBucketGraphs: only supports float32 data type");
    }

    // Build new graphs in temp storage first (exception safety)
    auto old_graphs = std::move(bucket_graphs_);
    bucket_graphs_.resize(old_graphs.size(), nullptr);

    try {
        this->build_bucket_graphs();
        this->cal_memory_usage();
    } catch (...) {
        // Restore old graphs on failure
        bucket_graphs_ = std::move(old_graphs);
        throw;
    }
}
}  // namespace vsag
