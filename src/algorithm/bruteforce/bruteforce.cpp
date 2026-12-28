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

#include "bruteforce.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <nlohmann/json.hpp>
#include <optional>
#include <tuple>
#include <vector>

#include "attr/argparse.h"
#include "attr/executor/executor.h"
#include "datacell/attribute_inverted_interface.h"
#include "datacell/flatten_datacell.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/flatten_interface.h"
#include "datacell/multi_vector_datacell_parameter.h"
#include "datacell/token_code_interface.h"
#include "fmt/chrono.h"
#include "impl/heap/standard_heap.h"
#include "impl/logger/logger.h"
#include "impl/reasoning/reasoning_context.h"
#include "index_common_param.h"
#include "index_feature_list.h"
#include "inner_string_params.h"
#include "io/common/io_parameter.h"
#include "search_metrics_internal.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/tlv_section.h"
#include "typing.h"
#include "utils/multi_vector_input.h"
#include "utils/search_threshold.h"
#include "utils/slow_task_timer.h"
#include "utils/training_rows.h"
#include "utils/util_functions.h"
namespace vsag {

namespace {

constexpr const char* WARP_MODE_MARKER = "_warp_mode";

void
require_string_member(const JsonType& json, const std::string& key) {
    CHECK_ARGUMENT(json[key].IsString(),
                   fmt::format("BruteForce streaming load parameter '{}' must be a string", key));
}

void
require_object_member(const JsonType& json, const std::string& key) {
    CHECK_ARGUMENT(json[key].IsObject(),
                   fmt::format("BruteForce streaming load parameter '{}' must be an object", key));
}

void
require_bool_or_string_member(const JsonType& json, const std::string& key) {
    CHECK_ARGUMENT(
        json[key].IsBool() or json[key].IsString(),
        fmt::format("BruteForce streaming load parameter '{}' must be a bool or string", key));
}

}  // namespace

BruteForce::BruteForce(const BruteForceParameterPtr& param, const IndexCommonParam& common_param)
    : InnerIndexInterface(param, common_param) {
    is_multi_vector_ = (param->base_codes_param->name == MULTI_VECTOR_DATA_CELL);
    is_sparse_vector_ = (param->base_codes_param->name == SPARSE_VECTOR_DATA_CELL);
    if (is_sparse_vector_) {
        const auto& base_io_type = param->base_codes_param->io_parameter->GetTypeName();
        // Fork and streaming load reuse the creation parameters, including any file path.
        const bool in_memory = base_io_type == IO_TYPE_VALUE_MEMORY_IO or
                               base_io_type == IO_TYPE_VALUE_BLOCK_MEMORY_IO;
        CHECK_ARGUMENT(in_memory, "sparse BruteForce requires memory_io or block_memory_io");
    }
    inner_codes_ = FlattenInterface::MakeInstance(param->base_codes_param, common_param);
    this->resize_increase_count_bit_ = param->resize_increase_count_bit;
    this->use_attribute_filter_ = param->use_attribute_filter;
    this->has_raw_vector_ = !is_multi_vector_ && !is_sparse_vector_;
}

uint64_t
BruteForce::EstimateMemory(uint64_t num_elements) const {
    if (is_multi_vector_) {
        uint64_t avg_vectors_per_doc = 10;
        return num_elements * (avg_vectors_per_doc * this->dim_ * sizeof(float) +
                               sizeof(LabelType) * 2 + sizeof(InnerIdType) + sizeof(uint32_t) * 2);
    }
    if (is_sparse_vector_) {
        return num_elements *
               (sizeof(uint32_t) + this->dim_ * (sizeof(uint32_t) + sizeof(float)) +
                sizeof(uint64_t) + sizeof(uint32_t) + sizeof(LabelType) * 2 + sizeof(InnerIdType));
    }
    return num_elements *
           (this->dim_ * sizeof(float) + sizeof(LabelType) * 2 + sizeof(InnerIdType));
}

std::vector<int64_t>
BruteForce::Build(const vsag::DatasetPtr& data) {
    const auto nodes = data->GetNumElements();
    const auto build_begin = std::chrono::steady_clock::now();
    logger::info("[bruteforce_build] build starting nodes={}", nodes);
    this->Train(data);
    auto result = this->Add(data);
    const auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - build_begin)
                              .count();
    logger::info("[bruteforce_build] build completed nodes={} failed={} duration={}ms",
                 nodes,
                 result.size(),
                 total_ms);
    return result;
}

void
BruteForce::train_multi_vector(const DatasetPtr& data) {
    const MultiVectorInput input(*data, data_type_ == DataTypes::DATA_TYPE_FP16, dim_);
    const int64_t num_elements = data->GetNumElements();
    if (num_elements == 0) {
        return;
    }
    CHECK_ARGUMENT(num_elements > 0, "invalid WARP document count");
    if (input.fp16 != nullptr) {
        auto& cell = dynamic_cast<TokenCodeInterface&>(*inner_codes_);
        if (!cell.SupportsTokenTrainingRows()) {
            // The other WARP storage codecs do not calibrate on the input.
            // Pass one valid token to initialize them without materializing the dataset.
            input.validate(0);
            Vector<float> scratch(dim_, allocator_);
            inner_codes_->Train(input.token(0, 0, scratch.data()), 1);
            return;
        }
        struct TokenRows {
            const MultiVectorInput& input;
            Vector<uint64_t> starts;

            [[nodiscard]] const uint16_t*
            Find(uint64_t row) const {
                const auto doc =
                    std::upper_bound(starts.begin(), starts.end(), row) - starts.begin() - 1;
                return input.fp16[doc].vectors_ + (row - starts[doc]) * input.dim;
            }
        } provider{input, Vector<uint64_t>(static_cast<uint64_t>(num_elements) + 1, allocator_)};
        for (int64_t i = 0; i < num_elements; ++i) {
            input.validate(i);
            CHECK_ARGUMENT(input.length(i) <= UINT64_MAX - provider.starts[i],
                           "WARP token count overflow");
            provider.starts[i + 1] = provider.starts[i] + input.length(i);
        }
        const auto read = +[](const void* context, uint64_t row, float* output) {
            const auto& provider = *static_cast<const TokenRows*>(context);
            pipnn_half::GetDispatch().decode_fp16(provider.Find(row), output, provider.input.dim);
        };
        const auto columns =
            +[](const void* context, uint64_t row, uint64_t first, uint64_t count, float* output) {
                const auto& provider = *static_cast<const TokenRows*>(context);
                pipnn_half::GetDispatch().decode_fp16(provider.Find(row) + first, output, count);
            };
        CHECK_ARGUMENT(dim_ <= std::numeric_limits<int32_t>::max(), "WARP dimension overflow");
        cell.TrainTokenRows(TrainingRows(
            provider.starts.back(), static_cast<int32_t>(dim_), read, &provider, columns));
        return;
    }
    const auto* multi_vectors = input.fp32;
    const auto mv_dim = input.dim;
    uint64_t total_vectors = 0;
    for (int64_t i = 0; i < num_elements; ++i) {
        if (input.length(i) != 0) {
            input.validate(i);
        }
        CHECK_ARGUMENT(input.length(i) <= UINT64_MAX - total_vectors, "WARP token count overflow");
        total_vectors += input.length(i);
    }
    CHECK_ARGUMENT(total_vectors <= static_cast<uint64_t>(PTRDIFF_MAX) / sizeof(float) / mv_dim,
                   "WARP training size overflow");
    Vector<float> buffer(total_vectors * mv_dim, allocator_);
    uint64_t offset = 0;
    for (int64_t i = 0; i < num_elements; ++i) {
        uint64_t num_floats = static_cast<uint64_t>(multi_vectors[i].len_) * mv_dim;
        if (num_floats != 0) {
            std::memcpy(
                buffer.data() + offset, multi_vectors[i].vectors_, num_floats * sizeof(float));
        }
        offset += num_floats;
    }
    this->inner_codes_->Train(buffer.data(), total_vectors);
}

void
BruteForce::Train(const DatasetPtr& data) {
    CHECK_ARGUMENT(data != nullptr, "base is nullptr");
    if (is_multi_vector_) {
        this->train_multi_vector(data);
    } else {
        const auto* vectors = this->get_data(data);
        CHECK_ARGUMENT(vectors != nullptr, "base.float_vector is nullptr");
        this->inner_codes_->Train(vectors, data->GetNumElements());
    }
}

std::optional<InnerIdType>
BruteForce::claim_slot(int64_t label, const AttributeSet* attr) {
    InnerIdType inner_id;
    {
        std::scoped_lock add_lock(this->label_lookup_mutex_, this->add_mutex_);
        if (this->label_table_->CheckLabel(label)) {
            return std::nullopt;
        }
        inner_id = this->total_count_.load();
        ++this->total_count_;
        this->resize(total_count_.load());
        this->label_table_->Insert(inner_id, label);
    }
    std::shared_lock global_lock(this->global_mutex_);
    if (use_attribute_filter_ && attr != nullptr) {
        this->attr_filter_index_->Insert(*attr, inner_id);
    }
    return inner_id;
}

std::vector<int64_t>
BruteForce::add_multi_vector(const DatasetPtr& data) {
    std::vector<int64_t> failed_ids;
    const MultiVectorInput input(*data, data_type_ == DataTypes::DATA_TYPE_FP16, dim_);
    const int64_t num_elements = data->GetNumElements();
    CHECK_ARGUMENT(num_elements >= 0, "invalid WARP document count");
    const int64_t* labels = data->GetIds();
    if (num_elements > 0) {
        CHECK_ARGUMENT(labels != nullptr, "WARP document IDs are null");
    }
    // Keep the FP32 duplicate check ahead of document validation, as before.
    if (input.fp16 != nullptr) {
        for (int64_t i = 0; i < num_elements; ++i) {
            input.validate(i);
        }
    }

    {
        std::lock_guard lock(this->add_mutex_);
        if (this->total_count_.load() == 0) {
            this->Train(data);
        }
    }

    const AttributeSet* attrs = data->GetAttributeSets();
    auto* token_cell =
        input.fp16 == nullptr ? nullptr : &dynamic_cast<TokenCodeInterface&>(*inner_codes_);
    const bool use_parallel =
        this->thread_pool_ != nullptr and not this->thread_pool_->IsCurrentThread();
    Vector<float> serial_scratch(allocator_);
    if (token_cell != nullptr && not use_parallel) {
        serial_scratch.resize(dim_);
    }
    auto add_func =
        [&](int64_t i, const int64_t label, const AttributeSet* attr) -> std::optional<int64_t> {
        auto slot = this->claim_slot(label, attr);
        if (not slot.has_value()) {
            return label;
        }
        if (token_cell == nullptr) {
            this->inner_codes_->InsertVector(input.fp32 + i, slot.value());
        } else if (not use_parallel) {
            token_cell->InsertFloat16Document(input.fp16[i], slot.value(), serial_scratch.data());
        } else {
            thread_local std::vector<float> scratch;
            scratch.resize(dim_);
            token_cell->InsertFloat16Document(input.fp16[i], slot.value(), scratch.data());
        }
        return std::nullopt;
    };

    std::vector<std::future<std::optional<int64_t>>> futures;
    try {
        for (int64_t i = 0; i < num_elements; ++i) {
            const int64_t label = labels[i];
            {
                std::lock_guard label_lock(this->label_lookup_mutex_);
                if (this->label_table_->CheckLabel(label)) {
                    failed_ids.emplace_back(label);
                    continue;
                }
            }
            const auto* attr = attrs == nullptr ? nullptr : attrs + i;
            if (use_parallel) {
                // Allocate the slot before submitting: once queued, the future must be tracked.
                auto& future = futures.emplace_back();
                future = this->thread_pool_->GeneralEnqueue(add_func, i, label, attr);
            } else if (auto reply = add_func(i, label, attr); reply.has_value()) {
                failed_ids.emplace_back(reply.value());
            }
        }
        for (auto& future : futures) {
            if (auto reply = future.get(); reply.has_value()) {
                failed_ids.emplace_back(reply.value());
            }
        }
    } catch (...) {
        // A packaged-task future does not join when destroyed. Keep inputs and captures
        // alive until every accepted task exits, then propagate the original exception.
        for (auto& future : futures) {
            if (future.valid()) {
                future.wait();
            }
        }
        throw;
    }
    return failed_ids;
}

std::vector<int64_t>
BruteForce::Add(const DatasetPtr& data) {
    CHECK_ARGUMENT(data != nullptr, "base is nullptr");
    if (is_multi_vector_) {
        return this->add_multi_vector(data);
    }

    std::vector<int64_t> failed_ids;
    const auto total = data->GetNumElements();
    CHECK_ARGUMENT(total >= 0, "base count must be non-negative");
    const void* first = nullptr;
    uint64_t row_bytes = 0;
    if (is_sparse_vector_) {
        const bool has_labels = total == 0 || data->GetIds() != nullptr;
        CHECK_ARGUMENT(has_labels, "sparse base requires IDs");
        const auto* sparse = data->GetSparseVectors();
        CHECK_ARGUMENT(sparse != nullptr, "base.sparse_vectors is nullptr");
        first = sparse;
        row_bytes = sizeof(SparseVector);
    } else {
        const auto base_dim = data->GetDim();
        CHECK_ARGUMENT(base_dim == dim_,
                       fmt::format("base.dim({}) must be equal to index.dim({})", base_dim, dim_));
        void* vectors = nullptr;
        get_vectors(data_type_, dim_, data, &vectors, &row_bytes);
        CHECK_ARGUMENT(vectors != nullptr, "base.float_vector is nullptr");
        first = vectors;
    }
    const bool valid_extent =
        static_cast<uint64_t>(total) <=
        static_cast<uint64_t>(std::numeric_limits<std::ptrdiff_t>::max()) / row_bytes;
    CHECK_ARGUMENT(valid_extent, "base vectors size overflows");
    const auto* first_row = static_cast<const uint8_t*>(first);
    if (is_sparse_vector_) {
        const auto* vectors = data->GetSparseVectors();
        for (int64_t i = 0; i < data->GetNumElements(); ++i) {
            this->validate_sparse_vector(vectors[i], "base vector");
        }
    }

    {
        std::lock_guard lock(this->add_mutex_);
        if (this->total_count_.load() == 0) {
            this->Train(data);
        }
    }

    auto add_func = [&](const void* vector,
                        const int64_t label,
                        const AttributeSet* attr,
                        const char* extra_info) -> std::optional<int64_t> {
        if (this->is_sparse_vector_) {
            // A sparse row can still fail to allocate during encoding or payload growth.
            // Keep this slot private until its location is readable, even with queued writers.
            std::scoped_lock add_lock(this->label_lookup_mutex_, this->add_mutex_);
            if (this->label_table_->CheckLabel(label)) {
                return label;
            }
            const auto inner_id = this->total_count_.load();
            this->resize(inner_id + 1);
            std::unique_lock global_lock(this->global_mutex_);
            this->label_table_->Reserve(this->max_capacity_.load());
            this->add_one(vector, inner_id);
            try {
                if (this->extra_infos_ != nullptr) {
                    this->extra_infos_->InsertExtraInfo(extra_info, inner_id);
                }
                // Reserve covers the label vector, but publishing the reverse map can still fail.
                auto publish = [&] { this->label_table_->Insert(inner_id, label); };
                if (this->use_attribute_filter_ && attr != nullptr) {
                    this->attr_filter_index_->Append(*attr, inner_id, publish);
                } else {
                    publish();
                }
            } catch (...) {
                // Keep the allocated capacity. The next append overwrites this private slot.
                this->inner_codes_->total_count_.store(inner_id, std::memory_order_release);
                if (this->extra_infos_ != nullptr) {
                    this->extra_infos_->total_count_ = inner_id;
                }
                throw;
            }
            ++this->total_count_;
            return std::nullopt;
        }
        auto slot = this->claim_slot(label, attr);
        if (not slot.has_value()) {
            return label;
        }
        if (this->extra_infos_ != nullptr) {
            std::lock_guard lock(this->add_mutex_);
            this->extra_infos_->InsertExtraInfo(extra_info, slot.value());
        }
        this->add_one(vector, slot.value());
        return std::nullopt;
    };

    std::vector<std::future<std::optional<int64_t>>> futures;
    const auto* labels = data->GetIds();
    const auto* attrs = data->GetAttributeSets();
    const auto* extra_info = data->GetExtraInfos();
    const auto extra_info_size = data->GetExtraInfoSize();
    if (this->extra_infos_ != nullptr) {
        CHECK_ARGUMENT(extra_info != nullptr, "extra_infos is nullptr");
        CHECK_ARGUMENT(extra_info_size == static_cast<int64_t>(this->extra_info_size_),
                       "extra_infos size mismatch");
    }
    const bool use_parallel =
        this->thread_pool_ != nullptr and not this->thread_pool_->IsCurrentThread();
    std::exception_ptr first_exception;
    try {
        for (int64_t j = 0; j < total; ++j) {
            const auto label = labels[j];
            {
                std::lock_guard label_lock(this->label_lookup_mutex_);
                if (this->label_table_->CheckLabel(label)) {
                    failed_ids.emplace_back(label);
                    continue;
                }
            }
            const auto* row = first_row + static_cast<uint64_t>(j) * row_bytes;
            const auto* attr = attrs == nullptr ? nullptr : attrs + j;
            const auto* ei_ptr = extra_info == nullptr ? nullptr : extra_info + j * extra_info_size;
            if (use_parallel) {
                // Allocate the slot before enqueueing so vector growth cannot lose a future.
                futures.emplace_back();
                futures.back() =
                    this->thread_pool_->GeneralEnqueue(add_func, row, label, attr, ei_ptr);
            } else if (auto add_res = add_func(row, label, attr, ei_ptr); add_res.has_value()) {
                failed_ids.emplace_back(add_res.value());
            }
        }
    } catch (...) {
        first_exception = std::current_exception();
    }
    // Drain every submitted task before the caller can release the borrowed dataset buffers.
    for (auto& future : futures) {
        if (not future.valid()) {
            continue;
        }
        try {
            auto reply = future.get();
            if (reply.has_value() and first_exception == nullptr) {
                failed_ids.emplace_back(reply.value());
            }
        } catch (...) {
            if (first_exception == nullptr) {
                first_exception = std::current_exception();
            }
        }
    }
    if (first_exception != nullptr) {
        std::rethrow_exception(first_exception);
    }
    return failed_ids;
}

uint32_t
BruteForce::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    if ((is_multi_vector_ || is_sparse_vector_) && mode != RemoveMode::MARK_REMOVE) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "multi-vector and sparse modes only support MARK_REMOVE");
    }
    if (not is_multi_vector_ && not is_sparse_vector_) {
        CHECK_ARGUMENT(not use_attribute_filter_,
                       "remove is not supported when use_attribute_filter is true");
    }

    uint32_t delete_count = 0;
    if (mode == RemoveMode::MARK_REMOVE) {
        std::scoped_lock label_lock(this->label_lookup_mutex_);
        delete_count = this->label_table_->MarkRemove(ids);
        delete_count_.fetch_add(delete_count, std::memory_order_relaxed);
        return delete_count;
    }

    std::scoped_lock add_label_lock(this->add_mutex_, this->label_lookup_mutex_);
    std::unique_lock global_lock(this->global_mutex_);
    for (auto label : ids) {
        InnerIdType inner_id;
        bool found = false;
        std::tie(found, inner_id) = this->label_table_->TryGetIdByLabel(label, true);
        auto current_total = this->total_count_.load();
        if (not found or inner_id >= current_total) {
            continue;
        }

        const auto last_inner_id = static_cast<InnerIdType>(current_total - 1);
        Vector<float> data(allocator_);
        if (inner_id < last_inner_id) {
            data.resize(dim_);
            GetVectorByInnerId(last_inner_id, data.data());
        }
        bool was_mark_removed = this->label_table_->IsRemoved(inner_id);
        this->label_table_->ForceRemove(label, inner_id);

        if (inner_id < last_inner_id) {
            this->inner_codes_->InsertVector(data.data(), inner_id);
            this->label_table_->Move(last_inner_id, inner_id);
            if (this->extra_infos_ != nullptr) {
                this->extra_infos_->Move(last_inner_id, inner_id);
            }
        }

        if (was_mark_removed and this->delete_count_.load(std::memory_order_relaxed) > 0) {
            this->delete_count_.fetch_sub(1, std::memory_order_relaxed);
        }
        this->total_count_.fetch_sub(1);
        delete_count++;
    }
    if (delete_count != 0) {
        this->shrink_to_fit();
    }
    return delete_count;
}

DatasetPtr
BruteForce::KnnSearch(const DatasetPtr& query,
                      int64_t k,
                      const std::string& parameters,
                      const FilterPtr& filter) const {
    SearchRequest req;
    req.query_ = query;
    req.topk_ = k;
    req.params_str_ = parameters;
    req.threshold_ = ParseSearchThreshold(parameters);
    if (filter != nullptr) {
        req.filter_ = filter;
    }
    return this->SearchWithRequest(req);
}

DatasetPtr
BruteForce::SearchWithRequest(const SearchRequest& request) const {
    // Preserve typed and legacy JSON statistics for direct/legacy callers; IndexImpl uses the
    // collector-aware overload to suppress collection when requested. Direct callers of this
    // overload therefore always collect statistics — request-level `want_statistics:false` is only
    // honored through IndexImpl::SearchWithRequest, not through the legacy KnnSearch/RangeSearch
    // overloads nor this wrapper.
    SearchMetrics metrics;
    auto result = this->SearchWithRequest(request, &metrics);
    CHECK_ARGUMENT(AttachSearchMetrics(result, std::move(metrics).Snapshot()),
                   "search result does not support typed metrics");
    return result;
}

DatasetPtr
BruteForce::SearchWithRequest(const SearchRequest& request, SearchMetrics* metrics) const {
    return search_with_request(request, metrics, nullptr);
}

DatasetPtr
BruteForce::SearchWithParsedParameters(const SearchRequest& request,
                                       const BruteForceSearchParameters& parameters) const {
    SearchMetrics metrics;
    auto result = search_with_request(request, &metrics, &parameters);
    CHECK_ARGUMENT(AttachSearchMetrics(result, std::move(metrics).Snapshot()),
                   "search result does not support typed metrics");
    return result;
}

DatasetPtr
BruteForce::search_with_request(const SearchRequest& request,
                                SearchMetrics* metrics,
                                const BruteForceSearchParameters* parameters) const {
    ValidateSearchThreshold(request.threshold_);
    std::shared_lock read_lock(this->global_mutex_);
    auto* statistics = metrics == nullptr ? nullptr : &metrics->base;
    QueryContext query_context{.stats = statistics};

    const bool use_custom_distance = request.distance_batch_func_ != nullptr;
    if (use_custom_distance) {
        CHECK_ARGUMENT(request.distance_batch_size_ > 0,
                       "distance_batch_size must be greater than 0");
    }

    ComputerInterfacePtr computer = nullptr;
    if (not use_custom_distance) {
        computer = this->make_search_computer(request.query_);
    }

    bool is_range = (request.mode_ == SearchMode::RANGE_SEARCH);
    if (is_range) {
        if (use_custom_distance) {
            CHECK_ARGUMENT(std::isfinite(request.radius_), "radius must be finite");
            CHECK_ARGUMENT(request.radius_ >= 0.0F, "radius must be non-negative");
            CHECK_ARGUMENT(request.limited_size_ != 0, "limited_size must not be 0");
        } else if (not is_multi_vector_) {
            this->validate_range_args(request.query_, request.radius_, request.limited_size_);
        }
    } else {
        if (use_custom_distance) {
            CHECK_ARGUMENT(request.topk_ > 0, "topk must be greater than 0");
        } else if (not is_multi_vector_) {
            this->validate_knn_args(request.query_, request.topk_);
        }
    }

    auto heap_size = is_range ? request.limited_size_ : request.topk_;
    if (heap_size < 0) {
        heap_size = static_cast<int64_t>(this->total_count_.load());
    }
    auto radius = is_range ? request.radius_ : std::numeric_limits<float>::max();

    if (total_count_.load() == 0) {
        // SearchMetrics is value-initialized, so the wrapper publishes an explicit all-zero snapshot.
        return make_empty_result();
    }

    DistHeapPtr heap = nullptr;
    ExecutorPtr executor = nullptr;
    Filter* attr_filter = nullptr;

    const auto brute_force_params = parameters != nullptr
                                        ? *parameters
                                        : BruteForceSearchParameters::FromJson(request.params_str_);
    FilterPtr ft =
        this->create_search_filter(request.filter_, brute_force_params.use_extra_info_filter);

    if (request.enable_attribute_filter_) {
        CHECK_ARGUMENT(this->use_attribute_filter_ && this->attr_filter_index_ != nullptr,
                       "attribute filter is not available");
        ExprPtr expression = request.expression_;
        if (expression == nullptr) {
            auto& schema = this->attr_filter_index_->field_type_map_;
            expression = AstParse(request.attribute_filter_str_, &schema);
        }
        executor = Executor::MakeInstance(this->allocator_, expression, this->attr_filter_index_);
        executor->Init();
        executor->Clear();
        attr_filter = executor->Run();
    }

    // Setup reasoning context if expected labels are provided.
    std::shared_ptr<ReasoningContext> reasoning_ctx;
    if (not request.expected_labels_.empty()) {
        reasoning_ctx = std::make_shared<ReasoningContext>(this->allocator_);
        reasoning_ctx->SetSearchParams(
            request.mode_ == SearchMode::RANGE_SEARCH ? -1 : request.topk_,
            is_multi_vector_ ? "WARP" : "BruteForce",
            false,
            ft != nullptr,
            request.mode_ == SearchMode::RANGE_SEARCH);

        UnorderedMap<int64_t, InnerIdType> label_to_inner_id(this->allocator_);
        for (const auto& label : request.expected_labels_) {
            auto [success, inner_id] = label_table_->TryGetIdByLabel(label, true);
            if (success) {
                label_to_inner_id[label] = inner_id;
            }
        }

        Vector<int64_t> expected_labels_vec(
            request.expected_labels_.begin(), request.expected_labels_.end(), this->allocator_);
        reasoning_ctx->InitializeExpectedTargets(expected_labels_vec,
                                                 label_to_inner_id);  // [reasoning]

        // Compute true distances for expected targets.
        // BruteForce uses inner_codes_ directly; for multi-vector, this is the
        // same tokenizer used during search, so the distance is already precise.
        for (const auto& pair : label_to_inner_id) {
            float dist = 0.0F;
            const auto inner_id = pair.second;
            if (use_custom_distance) {
                const auto label = this->label_table_->GetLabelById(inner_id);
                request.distance_batch_func_(&label, 1, &dist);
                CHECK_ARGUMENT(std::isfinite(dist), "distance callback must return finite scores");
                if (statistics != nullptr) {
                    statistics->AddDistance(SearchStatistics::DistancePhase::APPROXIMATE,
                                            DistanceEvaluationBackend::UNKNOWN);
                }
            } else {
                this->inner_codes_->Query(&dist, computer, &inner_id, 1, &query_context);
            }
            reasoning_ctx->SetTrueDistance(inner_id, dist);  // [reasoning]
        }
    }

    std::atomic<uint32_t> dist_cmp{0};

    auto* reasoning = reasoning_ctx ? reasoning_ctx.get() : nullptr;
    const bool run_inline = (this->thread_pool_ == nullptr ||
                             this->thread_pool_->IsCurrentThread() || reasoning != nullptr);
    auto parallel_count = run_inline ? int64_t{1} : brute_force_params.parallel_search_thread_count;
    std::vector<DistHeapPtr> heaps(parallel_count);
    for (auto& cur_heap : heaps) {
        cur_heap = DistanceHeap::MakeInstanceBySize<true, true>(this->allocator_, heap_size);
    }

    auto search_func = [&](InnerIdType start, InnerIdType end, const DistHeapPtr& cur_heap) {
        uint32_t dist_cmp_local = 0;
        constexpr uint64_t sparse_batch_size = 64;
        const uint64_t native_batch_size = is_sparse_vector_ ? sparse_batch_size : 1;
        std::vector<InnerIdType> custom_inner_ids;
        std::vector<int64_t> custom_labels;
        std::vector<float> custom_dists;
        std::array<InnerIdType, sparse_batch_size> native_inner_ids;
        std::array<float, sparse_batch_size> native_dists;
        InnerIdType native_count = 0;
        if (use_custom_distance) {
            const uint64_t batch_capacity =
                std::min<uint64_t>(request.distance_batch_size_, end - start);
            custom_inner_ids.reserve(batch_capacity);
            custom_labels.reserve(batch_capacity);
            custom_dists.resize(batch_capacity);
        }

        auto flush_custom_batch = [&]() {
            if (custom_inner_ids.empty()) {
                return;
            }
            request.distance_batch_func_(
                custom_labels.data(), custom_labels.size(), custom_dists.data());
            for (uint64_t j = 0; j < custom_inner_ids.size(); ++j) {
                const float dist = custom_dists[j];
                CHECK_ARGUMENT(std::isfinite(dist), "distance callback must return finite scores");
                if (reasoning != nullptr) {
                    reasoning->RecordVisit(custom_inner_ids[j], dist, 0);  // [reasoning]
                }
                if (not is_range || dist <= radius) {
                    cur_heap->Push(dist, custom_inner_ids[j]);
                }
            }
            if (statistics != nullptr) {
                dist_cmp_local += static_cast<uint32_t>(custom_inner_ids.size());
            }
            custom_inner_ids.clear();
            custom_labels.clear();
        };
        QueryContext local_query_context = query_context;
        // Worker distances are counted locally and merged once below. Keep the statistics sink for
        // legacy IO counters, but suppress only the datacell's per-call distance aggregation.
        local_query_context.track_distance_evaluations = false;
        auto flush_native_batch = [&]() {
            if (native_count == 0) {
                return;
            }
            inner_codes_->Query(native_dists.data(),
                                computer,
                                native_inner_ids.data(),
                                native_count,
                                &local_query_context);
            for (uint64_t j = 0; j < native_count; ++j) {
                const float dist = native_dists[j];
                const auto inner_id = native_inner_ids[j];
                if (statistics != nullptr) {
                    ++dist_cmp_local;
                }
                if (reasoning != nullptr) {
                    reasoning->RecordVisit(inner_id, dist, 0);
                }
                if (is_range and dist > radius) {
                    continue;
                }
                if (is_range || not request.threshold_.has_value() || std::isfinite(dist)) {
                    cur_heap->Push(dist, inner_id);
                }
            }
            native_count = 0;
        };
        for (InnerIdType i = start; i < end; ++i) {
            if (attr_filter != nullptr and not attr_filter->CheckValid(i)) {
                if (reasoning != nullptr) {
                    reasoning->RecordFilterReject(i);  // [reasoning]
                }
                continue;
            }
            if (ft == nullptr or ft->CheckValid(i)) {
                if (use_custom_distance) {
                    custom_inner_ids.push_back(i);
                    custom_labels.push_back(this->label_table_->GetLabelById(i));
                    if (custom_inner_ids.size() == request.distance_batch_size_) {
                        flush_custom_batch();
                    }
                } else {
                    native_inner_ids[native_count++] = i;
                    if (native_count == native_batch_size) {
                        flush_native_batch();
                    }
                }
            } else {
                if (reasoning != nullptr) {
                    reasoning->RecordFilterReject(i);  // [reasoning]
                }
            }
        }
        flush_custom_batch();
        flush_native_batch();
        if (statistics != nullptr) {
            dist_cmp.fetch_add(dist_cmp_local, std::memory_order_relaxed);
            statistics->AddDistance(
                SearchStatistics::DistancePhase::APPROXIMATE,
                use_custom_distance ? DistanceEvaluationBackend::UNKNOWN : inner_codes_->backend_,
                dist_cmp_local);
        }
    };

    auto count = total_count_.load();
    // Reasoning context is not thread-safe; force single-threaded search when
    // reasoning is enabled so that RecordVisit / RecordFilterReject calls are
    // serialized.  Reasoning is a diagnostic tool and does not need maximum
    // throughput.
    if (parallel_count == 1 || this->thread_pool_ == nullptr ||
        this->thread_pool_->IsCurrentThread() || reasoning != nullptr) {
        search_func(0, count, heaps[0]);
        heap = heaps[0];
    } else {
        std::vector<std::future<void>> futures;
        futures.reserve(parallel_count);
        auto chunk_size = (count + parallel_count - 1) / parallel_count;
        std::exception_ptr first_error = nullptr;
        try {
            for (auto i = 0; i < parallel_count; ++i) {
                auto start = i * chunk_size;
                auto end = std::min(start + chunk_size, count);
                if (start >= end) {
                    continue;
                }
                auto future = this->thread_pool_->GeneralEnqueue(search_func, start, end, heaps[i]);
                futures.emplace_back(std::move(future));
            }
        } catch (...) {
            first_error = std::current_exception();
        }
        for (auto& future : futures) {
            if (not future.valid()) {
                continue;
            }
            try {
                future.get();
            } catch (...) {
                if (first_error == nullptr) {
                    first_error = std::current_exception();
                }
            }
        }
        if (first_error != nullptr) {
            std::rethrow_exception(first_error);
        }
        heap = heaps[0];
        for (auto i = 1; i < parallel_count; ++i) {
            heap->Merge(*heaps[i]);
        }
    }

    if (not is_range) {
        filter_search_result_by_threshold(
            heap,
            request.threshold_,
            select_query_allocator(request.search_allocator_, this->allocator_));
    }

    // Collect result inner IDs before pack_knn_result_with_extra_info consumes the heap,
    // so we can call MarkResult for reasoning analysis.
    Vector<InnerIdType> result_inner_ids(this->allocator_);
    if (reasoning_ctx && heap != nullptr && !heap->Empty()) {
        auto heap_size = static_cast<uint64_t>(heap->Size());
        result_inner_ids.reserve(heap_size);
        const auto* data = heap->GetData();
        for (uint64_t i = 0; i < heap_size; ++i) {
            result_inner_ids.push_back(data[i].second);
        }
    }

    auto result = this->pack_knn_result_with_extra_info(heap);

    // Generate reasoning report if reasoning context was created.
    if (reasoning_ctx) {
        if (not result_inner_ids.empty()) {
            reasoning_ctx->MarkResult(result_inner_ids);  // [reasoning]
        }
        reasoning_ctx->SetTermination(ReasoningTermination::kLowerBoundReached);  // [reasoning]
        reasoning_ctx->DiagnoseExpectedTargets();                                 // [reasoning]
        result->Reasoning(reasoning_ctx->GenerateReport());                       // [reasoning]
    }

    if (statistics != nullptr) {
        // `dist_cmp` was already updated via fetch_add by workers; storing its own value back
        // reflects the final count into the SearchStatistics base for downstream consumers.
        statistics->dist_cmp.store(dist_cmp.load(std::memory_order_relaxed),
                                   std::memory_order_relaxed);
    }
    return result;
}

DatasetPtr
BruteForce::RangeSearch(const vsag::DatasetPtr& query,
                        float radius,
                        const std::string& parameters,
                        const vsag::FilterPtr& filter,
                        int64_t limited_size) const {
    SearchRequest req;
    req.mode_ = SearchMode::RANGE_SEARCH;
    req.query_ = query;
    req.radius_ = radius;
    req.limited_size_ = limited_size;
    req.params_str_ = parameters;
    if (filter != nullptr) {
        req.filter_ = filter;
    }
    return this->SearchWithRequest(req);
}

ComputerInterfacePtr
BruteForce::make_search_computer(const DatasetPtr& query) const {
    CHECK_ARGUMENT(query != nullptr, "query is nullptr");
    if (is_multi_vector_) {
        CHECK_ARGUMENT(query->GetNumElements() == 1, "WARP expects one query document");
        const MultiVectorInput input(*query, data_type_ == DataTypes::DATA_TYPE_FP16, dim_);
        input.validate(0);
        if (input.fp16 != nullptr) {
            auto& cell = dynamic_cast<TokenCodeInterface&>(*inner_codes_);
            return cell.MakeFloat16QueryComputer(input.fp16[0]);
        }
        return this->inner_codes_->FactoryComputer(input.fp32);
    }
    if (is_sparse_vector_) {
        CHECK_ARGUMENT(query->GetNumElements() == 1, "sparse search expects one query");
        const auto* vectors = query->GetSparseVectors();
        CHECK_ARGUMENT(vectors != nullptr, "query.sparse_vectors is nullptr");
        this->validate_sparse_vector(vectors[0], "query vector");
        return this->inner_codes_->FactoryComputer(vectors);
    }
    const auto* vector = this->get_data(query);
    CHECK_ARGUMENT(vector != nullptr, "query.float_vector is nullptr");
    return this->inner_codes_->FactoryComputer(vector);
}

float
BruteForce::CalcDistanceById(const DatasetPtr& query,
                             int64_t id,
                             bool calculate_precise_distance) const {
    const bool half =
        data_type_ == DataTypes::DATA_TYPE_FP16 || data_type_ == DataTypes::DATA_TYPE_BF16;
    if (!is_multi_vector_ && !half && !is_sparse_vector_) {
        return InnerIndexInterface::CalcDistanceById(query, id, calculate_precise_distance);
    }
    CHECK_ARGUMENT(query != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(query->GetNumElements() == 1, "single-ID distance requires one query");
    if (!is_multi_vector_ && !is_sparse_vector_) {
        CHECK_ARGUMENT(query->GetDim() == dim_, "distance query dimension mismatch");
    }
    auto computer = this->make_search_computer(query);
    std::shared_lock global_lock(global_mutex_, std::defer_lock);
    std::shared_lock label_lock(label_lookup_mutex_, std::defer_lock);
    std::lock(global_lock, label_lock);
    const auto [valid, inner_id] = label_table_->TryGetIdByLabel(id);
    if (not valid) {
        ThrowLabelNotFound(id);
    }
    float distance = 0.0F;
    inner_codes_->Query(&distance, computer, &inner_id, 1);
    return distance;
}

float
BruteForce::CalcDistanceById(const float* vector,
                             int64_t id,
                             bool calculate_precise_distance) const {
    CHECK_ARGUMENT(not is_multi_vector_, "multi-vector distance requires a Dataset query");
    CHECK_ARGUMENT(data_type_ == DataTypes::DATA_TYPE_FLOAT,
                   "non-float32 distance requires a native Dataset query");
    CHECK_ARGUMENT(vector != nullptr, "distance query must not be null");
    // ForceRemove can move the last vector into this slot. Keep label mapping and code
    // storage stable through Query, using deadlock-safe acquisition as in the native path.
    std::shared_lock global_lock(global_mutex_, std::defer_lock);
    std::shared_lock label_lock(label_lookup_mutex_, std::defer_lock);
    std::lock(global_lock, label_lock);
    const auto [success, inner_id] = label_table_->TryGetIdByLabel(id);
    if (not success) {
        ThrowLabelNotFound(id);
    }
    auto computer = inner_codes_->FactoryComputer(vector);
    float result = 0.0F;
    inner_codes_->Query(&result, computer, &inner_id, 1);
    return result;
}

void
BruteForce::serialize_labels(StreamWriter& writer) const {
    label_table_->Serialize(writer);
    if (is_sparse_vector_) {
        StreamWriter::WriteVector(writer, label_table_->GetAllDeletedIds(allocator_));
    }
}

void
BruteForce::deserialize_labels(StreamReader& reader, const JsonType& basic_info) {
    label_table_->Deserialize(reader);
    if (is_sparse_vector_ && basic_info.Contains("sparse_deletion_mask") &&
        basic_info["sparse_deletion_mask"].GetBool()) {
        uint64_t count = 0;
        StreamReader::ReadObj(reader, count);
        const uint64_t total = total_count_.load();
        CHECK_ARGUMENT(count <= total, "invalid sparse deletion count");
        Vector<InnerIdType> removed(count, allocator_);
        if (count != 0) {
            reader.Read(reinterpret_cast<char*>(removed.data()), count * sizeof(InnerIdType));
        }
        label_table_->RestoreDeletedIds(removed, total);
    }
}

void
BruteForce::Serialize(StreamWriter& writer) const {
    if (this->use_attribute_filter_ and this->attr_filter_index_ != nullptr) {
        this->attr_filter_index_->Serialize(writer);
    }
    if (this->extra_info_size_ > 0 and this->extra_infos_ != nullptr) {
        this->extra_infos_->Serialize(writer);
    }
    this->inner_codes_->Serialize(writer);
    this->serialize_labels(writer);

    // serialize footer (introduced since v0.15)
    JsonType basic_info;
    basic_info["dim"].SetInt(dim_);
    // Persist the user-facing common fields so the index can be rebuilt from the footer alone
    // (older files do not contain them and still require the original build parameters).
    basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    basic_info["total_count"].SetUint64(total_count_.load());
    basic_info["is_multi_vector"].SetBool(is_multi_vector_);
    basic_info["is_sparse_vector"].SetBool(is_sparse_vector_);
    if (is_sparse_vector_) {
        basic_info["sparse_deletion_mask"].SetBool(true);
    }
    basic_info["extra_info_size"].SetUint64(this->extra_info_size_);
    basic_info["has_extra_info"].SetBool(this->extra_info_size_ > 0 and
                                         this->extra_infos_ != nullptr);
    basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    write_index_footer(writer, basic_info);
}

MetadataPtr
BruteForce::collect_streaming_header() const {
    auto metadata = std::make_shared<Metadata>();
    metadata->Set("format", "vsag_stream_v1");
    metadata->Set("index_name", this->GetName());

    JsonType basic_info;
    basic_info["dim"].SetInt(dim_);
    basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    basic_info["total_count"].SetUint64(total_count_.load());
    basic_info["is_multi_vector"].SetBool(is_multi_vector_);
    basic_info["is_sparse_vector"].SetBool(is_sparse_vector_);
    if (is_sparse_vector_) {
        basic_info["sparse_deletion_mask"].SetBool(true);
        basic_info["extra_info_size"].SetUint64(this->extra_info_size_);
    }
    basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    metadata->Set("basic_info", basic_info);

    JsonType manifest;
    auto attribute_filter_tag = static_cast<uint32_t>(StreamSerializationTag::ATTRIBUTE_FILTER);
    auto base_codes_tag = static_cast<uint32_t>(StreamSerializationTag::BASE_CODES);
    auto label_table_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    if (this->use_attribute_filter_ && this->attr_filter_index_ != nullptr) {
        AppendStreamingManifestBlock(manifest,
                                     attribute_filter_tag,
                                     StreamSerializationBlockCurrentVersion(attribute_filter_tag),
                                     StreamSerializationTagCritical(attribute_filter_tag));
    }
    AppendStreamingManifestBlock(manifest,
                                 base_codes_tag,
                                 StreamSerializationBlockCurrentVersion(base_codes_tag),
                                 StreamSerializationTagCritical(base_codes_tag));
    AppendStreamingManifestBlock(manifest,
                                 label_table_tag,
                                 StreamSerializationBlockCurrentVersion(label_table_tag),
                                 StreamSerializationTagCritical(label_table_tag));
    if (is_sparse_vector_ && this->extra_info_size_ > 0) {
        const auto tag = static_cast<uint32_t>(StreamSerializationTag::EXTRA_INFO);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    metadata->Set("block_manifest", manifest);
    metadata->SetEmptyIndex(this->GetNumElements() == 0);
    return metadata;
}

void
BruteForce::serialize_streaming_body(StreamWriter& writer) const {
    if (this->use_attribute_filter_ && this->attr_filter_index_ != nullptr) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::ATTRIBUTE_FILTER);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                this->attr_filter_index_->Serialize(block_writer);
            });
    }

    auto base_codes_tag = static_cast<uint32_t>(StreamSerializationTag::BASE_CODES);
    auto label_table_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    WriteStreamingBlock(
        writer,
        base_codes_tag,
        StreamSerializationTagCritical(base_codes_tag),
        [this](StreamWriter& block_writer) { this->inner_codes_->Serialize(block_writer); });
    WriteStreamingBlock(
        writer,
        label_table_tag,
        StreamSerializationTagCritical(label_table_tag),
        [this](StreamWriter& block_writer) { this->serialize_labels(block_writer); });
    if (is_sparse_vector_ && this->extra_info_size_ > 0) {
        CHECK_ARGUMENT(this->extra_infos_ != nullptr, "missing sparse BruteForce extra info");
        const auto tag = static_cast<uint32_t>(StreamSerializationTag::EXTRA_INFO);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block_writer) {
                this->extra_infos_->Serialize(block_writer);
            });
    }
}

void
BruteForce::deserialize_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    StreamingLoadPlan plan;
    plan.base_codes = StreamingLoadTarget::MEMORY;
    plan.precise_codes = StreamingLoadTarget::MEMORY;
    plan.raw_vector = StreamingLoadTarget::MEMORY;
    plan.attribute_filter = StreamingLoadTarget::MEMORY;
    this->read_streaming_body(reader, metadata, plan, true);
}

void
BruteForce::load_streaming_body(StreamReader& reader,
                                const MetadataPtr& metadata,
                                const LoadParameters& parameters) {
    auto plan = BruteForce::parse_streaming_load_parameters(parameters);
    this->read_streaming_body(reader, metadata, plan, false);
}

BruteForce::StreamingLoadPlan
BruteForce::parse_streaming_load_parameters(const LoadParameters& parameters) {
    StreamingLoadPlan plan;
    auto parameter_string = parameters.Dump();
    auto json = JsonType::Parse(parameter_string.empty() ? "{}" : parameter_string, false);
    CHECK_ARGUMENT(not json.IsDiscarded(),
                   "BruteForce streaming load parameters must be valid JSON");
    CHECK_ARGUMENT(json.IsObject(), "BruteForce streaming load parameters must be a JSON object");
    if (json.Contains(BRUTE_FORCE_BASE_IO_TYPE)) {
        require_string_member(json, BRUTE_FORCE_BASE_IO_TYPE);
        plan.base_codes = BruteForce::streaming_load_target_from_io_type(
            json[BRUTE_FORCE_BASE_IO_TYPE].GetString());
    }
    if (json.Contains(BRUTE_FORCE_PRECISE_IO_TYPE)) {
        require_string_member(json, BRUTE_FORCE_PRECISE_IO_TYPE);
        plan.precise_codes = BruteForce::streaming_load_target_from_io_type(
            json[BRUTE_FORCE_PRECISE_IO_TYPE].GetString());
    }
    if (json.Contains(RAW_VECTOR_IO_TYPE)) {
        require_string_member(json, RAW_VECTOR_IO_TYPE);
        plan.raw_vector =
            BruteForce::streaming_load_target_from_io_type(json[RAW_VECTOR_IO_TYPE].GetString());
    }
    if (json.Contains(USE_ATTRIBUTE_FILTER)) {
        CHECK_ARGUMENT(json[USE_ATTRIBUTE_FILTER].IsBool(),
                       fmt::format("BruteForce streaming load parameter '{}' must be a bool",
                                   USE_ATTRIBUTE_FILTER));
        if (not json[USE_ATTRIBUTE_FILTER].GetBool()) {
            plan.attribute_filter = StreamingLoadTarget::SKIP;
        }
    }
    if (json.Contains("load")) {
        require_object_member(json, "load");
        auto load_json = json["load"];
        if (load_json.Contains(BASE_CODES_KEY)) {
            require_string_member(load_json, BASE_CODES_KEY);
            plan.base_codes = BruteForce::streaming_load_target_from_string(
                load_json[BASE_CODES_KEY].GetString());
        }
        if (load_json.Contains(PRECISE_CODES_KEY)) {
            require_string_member(load_json, PRECISE_CODES_KEY);
            plan.precise_codes = BruteForce::streaming_load_target_from_string(
                load_json[PRECISE_CODES_KEY].GetString());
        }
        if (load_json.Contains(RAW_VECTOR_KEY)) {
            require_string_member(load_json, RAW_VECTOR_KEY);
            plan.raw_vector = BruteForce::streaming_load_target_from_string(
                load_json[RAW_VECTOR_KEY].GetString());
        }
        if (load_json.Contains(USE_ATTRIBUTE_FILTER_KEY)) {
            require_bool_or_string_member(load_json, USE_ATTRIBUTE_FILTER_KEY);
            auto attr_policy = load_json[USE_ATTRIBUTE_FILTER_KEY];
            if (attr_policy.IsBool()) {
                plan.attribute_filter =
                    attr_policy.GetBool() ? StreamingLoadTarget::MEMORY : StreamingLoadTarget::SKIP;
            } else {
                plan.attribute_filter =
                    BruteForce::streaming_load_target_from_string(attr_policy.GetString());
            }
        }
    }
    return plan;
}

BruteForce::StreamingLoadTarget
BruteForce::streaming_load_target_from_io_type(const std::string& io_type) {
    if (io_type == IO_TYPE_VALUE_READER_IO || io_type == IO_TYPE_VALUE_MMAP_IO ||
        io_type == IO_TYPE_VALUE_ASYNC_IO) {
        return StreamingLoadTarget::READER;
    }
    if (io_type == IO_TYPE_VALUE_MEMORY_IO || io_type == IO_TYPE_VALUE_BLOCK_MEMORY_IO ||
        io_type == IO_TYPE_VALUE_BUFFER_IO) {
        return StreamingLoadTarget::MEMORY;
    }
    throw VsagException(ErrorType::INVALID_ARGUMENT,
                        fmt::format("unsupported BruteForce streaming load io_type: {}", io_type));
}

BruteForce::StreamingLoadTarget
BruteForce::streaming_load_target_from_string(const std::string& value) {
    if (value == "skip") {
        return StreamingLoadTarget::SKIP;
    }
    if (value == "reader") {
        return StreamingLoadTarget::READER;
    }
    if (value == "memory") {
        return StreamingLoadTarget::MEMORY;
    }
    throw VsagException(
        ErrorType::INVALID_ARGUMENT,
        fmt::format("unsupported BruteForce streaming load placement policy: {}", value));
}

void
BruteForce::read_streaming_body(StreamReader& reader,
                                const MetadataPtr& metadata,
                                const StreamingLoadPlan& plan,
                                bool full_deserialize) {
    auto basic_info = metadata->Get("basic_info");
    if (basic_info.Contains("is_sparse_vector")) {
        CHECK_ARGUMENT(basic_info["is_sparse_vector"].GetBool() == is_sparse_vector_,
                       "BruteForce sparse representation mismatch");
    }
    if (basic_info.Contains(INDEX_PARAM)) {
        std::string index_param_string = basic_info[INDEX_PARAM].GetString();
        auto index_param = std::make_shared<BruteForceParameter>();
        index_param->FromString(index_param_string);
        if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
            auto message = fmt::format("BruteForce index parameter not match, current: {}, new: {}",
                                       this->create_param_ptr_->ToString(),
                                       index_param->ToString());
            logger::error(message);
            throw VsagException(ErrorType::INVALID_ARGUMENT, message);
        }
        auto effective_param = std::make_shared<BruteForceParameter>(
            *std::static_pointer_cast<BruteForceParameter>(this->create_param_ptr_));
        effective_param->resize_increase_count_bit = index_param->resize_increase_count_bit;
        this->create_param_ptr_ = effective_param;
        this->resize_increase_count_bit_ = index_param->resize_increase_count_bit;
    }

    dim_ = basic_info["dim"].GetInt();
    total_count_.store(basic_info["total_count"].GetUint64());

    const auto stored_width =
        basic_info.Contains("extra_info_size") ? basic_info["extra_info_size"].GetUint64() : 0;
    if (is_sparse_vector_) {
        CHECK_ARGUMENT(stored_width == this->extra_info_size_,
                       "sparse BruteForce extra_info_size mismatch");
    }
    bool loaded_extra_info = false;
    bool loaded_base_codes = false;
    bool loaded_label_table = false;
    bool loaded_attribute_filter = false;
    while (true) {
        auto block_header = StreamBlockHeader::Read(reader);
        if (block_header.IsSectionEnd()) {
            break;
        }
        BoundedForwardReader block_reader(&reader, block_header.value_len);
        if (!StreamSerializationBlockVersionSupported(block_header.tag,
                                                      block_header.block_version)) {
            if (block_header.IsCritical()) {
                throw VsagException(
                    ErrorType::UNSUPPORTED_INDEX_OPERATION,
                    fmt::format("unsupported BruteForce streaming block version: tag={}, name={}, "
                                "version={}, flags={}, value_len={}",
                                block_header.tag,
                                StreamSerializationTagName(block_header.tag),
                                block_header.block_version,
                                block_header.flags,
                                block_header.value_len));
            }
            block_reader.SkipRemaining();
            continue;
        }
        switch (static_cast<StreamSerializationTag>(block_header.tag)) {
            case StreamSerializationTag::ATTRIBUTE_FILTER:
                if ((full_deserialize || plan.attribute_filter == StreamingLoadTarget::MEMORY) &&
                    this->use_attribute_filter_ && this->attr_filter_index_ != nullptr) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            this->attr_filter_index_->Deserialize(block);
                        });
                    loaded_attribute_filter = true;
                } else if (plan.attribute_filter == StreamingLoadTarget::READER &&
                           this->use_attribute_filter_ && this->attr_filter_index_ != nullptr) {
                    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                        "BruteForce attribute filter does not support reader load");
                }
                break;
            case StreamSerializationTag::BASE_CODES:
                if (!full_deserialize && plan.base_codes != StreamingLoadTarget::MEMORY) {
                    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                        "BruteForce base codes must be loaded into memory");
                }
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->inner_codes_->Deserialize(block);
                });
                loaded_base_codes = true;
                break;
            case StreamSerializationTag::EXTRA_INFO:
                if (!is_sparse_vector_) {
                    break;
                }
                if (loaded_extra_info || stored_width == 0 || this->extra_infos_ == nullptr) {
                    throw VsagException(ErrorType::INVALID_BINARY,
                                        "unexpected sparse BruteForce extra info block");
                }
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->extra_infos_->Deserialize(block);
                });
                if (this->extra_infos_->ExtraInfoSize() != stored_width ||
                    this->extra_infos_->TotalCount() != total_count_.load()) {
                    throw VsagException(ErrorType::INVALID_BINARY,
                                        "invalid sparse BruteForce extra info dimensions");
                }
                loaded_extra_info = true;
                break;
            case StreamSerializationTag::LABEL_TABLE:
                ReadSeekableBlockPayload(
                    block_reader, block_header, [this, &basic_info](StreamReader& block) {
                        this->deserialize_labels(block, basic_info);
                    });
                loaded_label_table = true;
                break;
            default:
                if (block_header.IsCritical()) {
                    throw VsagException(
                        ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        fmt::format("unknown streaming serialization block: tag={}, name={}, "
                                    "version={}, flags={}, value_len={}",
                                    block_header.tag,
                                    StreamSerializationTagName(block_header.tag),
                                    block_header.block_version,
                                    block_header.flags,
                                    block_header.value_len));
                }
                break;
        }
        block_reader.SkipRemaining();
    }

    if (is_sparse_vector_ && stored_width > 0 && !loaded_extra_info) {
        throw VsagException(ErrorType::READ_ERROR, "missing sparse BruteForce extra info block");
    }
    if (not loaded_base_codes || not loaded_label_table) {
        throw VsagException(ErrorType::READ_ERROR,
                            "BruteForce streaming serialization required block is missing");
    }
    if (this->use_attribute_filter_ && this->attr_filter_index_ != nullptr &&
        (full_deserialize || plan.attribute_filter == StreamingLoadTarget::MEMORY) &&
        !loaded_attribute_filter) {
        throw VsagException(ErrorType::READ_ERROR,
                            "BruteForce streaming serialization attribute filter block is missing");
    }
    if (!full_deserialize && plan.attribute_filter == StreamingLoadTarget::SKIP) {
        this->use_attribute_filter_ = false;
        this->has_attribute_ = false;
        this->attr_filter_index_.reset();
    }
    delete_count_.store(label_table_->GetAllDeletedIds().size(), std::memory_order_relaxed);
    this->cal_memory_usage();
}

void
BruteForce::Deserialize(StreamReader& reader) {
    JsonType basic_info;
    bool has_footer = read_index_footer(reader, basic_info);

    BufferStreamReader buffer_reader(
        &reader, std::numeric_limits<uint64_t>::max(), this->allocator_);

    if (not has_footer) {
        logger::debug("parse with v0.13 version format");

        StreamReader::ReadObj(buffer_reader, dim_);
        uint64_t count = 0;
        StreamReader::ReadObj(buffer_reader, count);
        total_count_.store(count);
        this->inner_codes_->Deserialize(buffer_reader);
        this->label_table_->Deserialize(buffer_reader);
    } else {
        logger::debug("parse with new version format");

        if (basic_info.Contains(INDEX_PARAM)) {
            std::string index_param_string = basic_info[INDEX_PARAM].GetString();
            auto index_param = std::make_shared<BruteForceParameter>();
            index_param->FromString(index_param_string);
            if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
                auto message =
                    fmt::format("BruteForce index parameter not match, current: {}, new: {}",
                                this->create_param_ptr_->ToString(),
                                index_param->ToString());
                logger::error(message);
                throw VsagException(ErrorType::INVALID_ARGUMENT, message);
            }
            auto effective_param = std::make_shared<BruteForceParameter>(
                *std::static_pointer_cast<BruteForceParameter>(this->create_param_ptr_));
            effective_param->resize_increase_count_bit = index_param->resize_increase_count_bit;
            this->create_param_ptr_ = effective_param;
            this->resize_increase_count_bit_ = index_param->resize_increase_count_bit;
        }
        dim_ = basic_info["dim"].GetInt();
        total_count_.store(basic_info["total_count"].GetUint64());
        if (basic_info.Contains("extra_info_size")) {
            CHECK_ARGUMENT(basic_info["extra_info_size"].GetUint64() == this->extra_info_size_,
                           "BruteForce index extra_info_size not match");
        }

        if (basic_info.Contains("is_sparse_vector")) {
            CHECK_ARGUMENT(basic_info["is_sparse_vector"].GetBool() == is_sparse_vector_,
                           "BruteForce sparse representation mismatch");
        }
        if (basic_info.Contains("is_multi_vector")) {
            is_multi_vector_ = basic_info["is_multi_vector"].GetBool();
            this->has_raw_vector_ = !is_multi_vector_ && !is_sparse_vector_;
        }

        if (this->use_attribute_filter_ and this->attr_filter_index_ != nullptr) {
            this->attr_filter_index_->Deserialize(buffer_reader);
        }
        const bool has_extra_info =
            basic_info.Contains("has_extra_info") and basic_info["has_extra_info"].GetBool();
        if (has_extra_info) {
            CHECK_ARGUMENT(this->extra_info_size_ > 0,
                           "BruteForce serialized extra_info is not supported by current index");
            CHECK_ARGUMENT(this->extra_infos_ != nullptr,
                           "BruteForce serialized extra_info is not supported by current index");
            this->extra_infos_->Deserialize(buffer_reader);
        }

        this->inner_codes_->Deserialize(buffer_reader);
        this->deserialize_labels(buffer_reader, basic_info);
    }
    delete_count_.store(label_table_->GetAllDeletedIds().size(), std::memory_order_relaxed);
    this->cal_memory_usage();
}

void
BruteForce::InitFeatures() {
    this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
                                            IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID});
    const auto quantizer_name = this->inner_codes_->GetQuantizerName();
    const bool native_half =
        data_type_ == DataTypes::DATA_TYPE_FP16 or data_type_ == DataTypes::DATA_TYPE_BF16;
    const std::string_view name =
        native_half ? GetBaseQuantizerName(quantizer_name) : std::string_view(quantizer_name);
    if (is_sparse_vector_) {
        this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_ADD_FROM_EMPTY,
                                                IndexFeature::SUPPORT_RANGE_SEARCH,
                                                IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
                                                IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
                                                IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER});
    } else if (is_multi_vector_) {
        if (name != QUANTIZATION_TYPE_VALUE_FP32 and name != QUANTIZATION_TYPE_VALUE_BF16) {
            this->index_feature_list_->SetFeature(IndexFeature::NEED_TRAIN);
        } else {
            this->index_feature_list_->SetFeatures(
                {IndexFeature::SUPPORT_ADD_FROM_EMPTY,
                 IndexFeature::SUPPORT_RANGE_SEARCH,
                 IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
                 IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER});
        }
    } else {
        if (name != QUANTIZATION_TYPE_VALUE_FP32 and name != QUANTIZATION_TYPE_VALUE_BF16 and
            name != QUANTIZATION_TYPE_VALUE_FP16) {
            this->index_feature_list_->SetFeature(IndexFeature::NEED_TRAIN);
        } else {
            this->index_feature_list_->SetFeatures(
                {IndexFeature::SUPPORT_ADD_FROM_EMPTY,
                 IndexFeature::SUPPORT_RANGE_SEARCH,
                 IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
                 IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID,
                 IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER});
        }
        if (name == QUANTIZATION_TYPE_VALUE_FP32 and
            (metric_ != MetricType::METRIC_TYPE_COSINE || this->inner_codes_->HoldMolds())) {
            this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS);
        }
    }

    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_ADD_AFTER_BUILD,
        IndexFeature::SUPPORT_DELETE_BY_ID,
    });

    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
    });

    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_SEARCH_CONCURRENT,
        IndexFeature::SUPPORT_ADD_CONCURRENT,
        IndexFeature::SUPPORT_DELETE_CONCURRENT,
    });

    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_SERIALIZE_FILE,
        IndexFeature::SUPPORT_SERIALIZE_WRITE_FUNC,
    });

    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_ESTIMATE_MEMORY,
        IndexFeature::SUPPORT_GET_MEMORY_USAGE,
        IndexFeature::SUPPORT_CHECK_ID_EXIST,
        IndexFeature::SUPPORT_CLONE,
    });

    if (this->extra_infos_ != nullptr) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_KNN_SEARCH_WITH_EX_FILTER);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_UPDATE_EXTRA_INFO_CONCURRENT);
    }
    if (!is_sparse_vector_) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT);
    }
}

JsonType
build_default_brute_force_param(const JsonType& external_param, bool warp, bool sparse) {
    const auto base_io_type = external_param.Contains(BRUTE_FORCE_BASE_IO_TYPE)
                                  ? external_param[BRUTE_FORCE_BASE_IO_TYPE].GetString()
                                  : IO_TYPE_VALUE_BLOCK_MEMORY_IO;
    JsonType json;
    json[TYPE_KEY].SetString(INDEX_BRUTE_FORCE);
    json[USE_REORDER_KEY].SetBool(false);
    json[RESIZE_INCREASE_COUNT_BIT].SetUint64(DEFAULT_RESIZE_INCREASE_COUNT_BIT);
    if (warp) {
        json[BASE_CODES_KEY].SetJson(
            MultiVectorDataCellParameter::CreateDefault(base_io_type)->ToJson());
    } else if (sparse) {
        auto sparse_codes =
            FlattenDataCellParameter::CreateDefault(QUANTIZATION_TYPE_VALUE_SPARSE, base_io_type)
                ->ToJson();
        sparse_codes[CODES_TYPE_KEY].SetString(SPARSE_CODES);
        json[BASE_CODES_KEY].SetJson(sparse_codes);
        json[EXTRA_INFO_KEY][IO_PARAMS_KEY].SetJson(
            IOParameter::CreateDefault(IO_TYPE_VALUE_BLOCK_MEMORY_IO)->ToJson());
    } else {
        const auto base_quantization_type =
            external_param.Contains(BRUTE_FORCE_BASE_QUANTIZATION_TYPE)
                ? external_param[BRUTE_FORCE_BASE_QUANTIZATION_TYPE].GetString()
                : QUANTIZATION_TYPE_VALUE_FP32;
        const auto precise_quantization_type =
            external_param.Contains(BRUTE_FORCE_PRECISE_QUANTIZATION_TYPE)
                ? external_param[BRUTE_FORCE_PRECISE_QUANTIZATION_TYPE].GetString()
                : QUANTIZATION_TYPE_VALUE_FP32;
        const auto precise_io_type = external_param.Contains(BRUTE_FORCE_PRECISE_IO_TYPE)
                                         ? external_param[BRUTE_FORCE_PRECISE_IO_TYPE].GetString()
                                         : IO_TYPE_VALUE_BLOCK_MEMORY_IO;
        json[BASE_CODES_KEY].SetJson(
            FlattenDataCellParameter::CreateDefault(base_quantization_type, base_io_type)
                ->ToJson());
        json[PRECISE_CODES_KEY].SetJson(
            FlattenDataCellParameter::CreateDefault(precise_quantization_type, precise_io_type)
                ->ToJson());
        json[EXTRA_INFO_KEY][IO_PARAMS_KEY].SetJson(
            IOParameter::CreateDefault(IO_TYPE_VALUE_BLOCK_MEMORY_IO)->ToJson());
    }
    json[BUILD_THREAD_COUNT_KEY].SetInt(1);
    json[USE_ATTRIBUTE_FILTER_KEY].SetBool(false);
    json[ATTR_PARAMS_KEY][ATTR_HAS_BUCKETS_KEY].SetBool(true);
    return json;
}

ParamPtr
BruteForce::CheckAndMappingExternalParam(const JsonType& external_param,
                                         const IndexCommonParam& common_param) {
    // Detect if this is a WARP (multi-vector) index request
    bool is_warp = external_param.Contains(WARP_MODE_MARKER);

    if (is_warp) {
        // Remove the marker key before mapping (it would cause "invalid config param" error)
        JsonType warp_external_param = external_param;
        warp_external_param.Erase(WARP_MODE_MARKER);

        if (common_param.data_type_ == DataTypes::DATA_TYPE_INT8) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("WARP not support {} datatype", DATATYPE_INT8));
        }

        auto inner_json = build_default_brute_force_param(warp_external_param, true, false);
        for (const auto& [key, value] : warp_external_param.GetInnerJson()->items()) {
            (void)value;
            auto field = warp_external_param[key];
            if (key == RESIZE_INCREASE_COUNT_BIT) {
                inner_json[RESIZE_INCREASE_COUNT_BIT].SetJson(field);
            } else if (key == BRUTE_FORCE_BASE_QUANTIZATION_TYPE) {
                inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(field);
            } else if (key == BRUTE_FORCE_BASE_IO_TYPE) {
                inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(field);
            } else if (key == BRUTE_FORCE_BASE_FILE_PATH) {
                inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(field);
            } else {
                throw VsagException(ErrorType::INVALID_ARGUMENT,
                                    fmt::format("invalid config param: {}", key));
            }
        }

        auto brute_force_parameter = std::make_shared<BruteForceParameter>();
        brute_force_parameter->FromJson(inner_json);
        return brute_force_parameter;
    }

    if (common_param.data_type_ == DataTypes::DATA_TYPE_INT8) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            fmt::format("BruteForce not support {} datatype", DATATYPE_INT8));
    }

    const bool is_sparse = common_param.data_type_ == DataTypes::DATA_TYPE_SPARSE;
    if (is_sparse) {
        CHECK_ARGUMENT(common_param.metric_ == MetricType::METRIC_TYPE_IP,
                       "sparse BruteForce only supports inner product metric");
    }

    auto inner_json = build_default_brute_force_param(external_param, false, is_sparse);
    for (const auto& [key, value] : external_param.GetInnerJson()->items()) {
        (void)value;
        auto field = external_param[key];
        if (key == RESIZE_INCREASE_COUNT_BIT) {
            inner_json[RESIZE_INCREASE_COUNT_BIT].SetJson(field);
        } else if (key == BRUTE_FORCE_BASE_QUANTIZATION_TYPE) {
            if (is_sparse) {
                CHECK_ARGUMENT(
                    field.IsString() && field.GetString() == QUANTIZATION_TYPE_VALUE_SPARSE,
                    "sparse BruteForce only supports sparse quantization");
            }
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(field);
        } else if (key == BRUTE_FORCE_BASE_IO_TYPE) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(field);
        } else if (key == BRUTE_FORCE_BASE_PQ_DIM) {
            CHECK_ARGUMENT(!is_sparse, "base_pq_dim is not supported by sparse BruteForce");
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY][PRODUCT_QUANTIZATION_DIM_KEY]
                .SetJson(field);
        } else if (key == BRUTE_FORCE_BASE_FILE_PATH) {
            inner_json[BASE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(field);
        } else if (key == BRUTE_FORCE_PRECISE_QUANTIZATION_TYPE) {
            CHECK_ARGUMENT(!is_sparse,
                           "precise_quantization_type is not supported by sparse BruteForce");
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY][TYPE_KEY].SetJson(field);
        } else if (key == BRUTE_FORCE_PRECISE_IO_TYPE) {
            CHECK_ARGUMENT(!is_sparse, "precise_io_type is not supported by sparse BruteForce");
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][TYPE_KEY].SetJson(field);
        } else if (key == BRUTE_FORCE_PRECISE_FILE_PATH) {
            CHECK_ARGUMENT(!is_sparse, "precise_file_path is not supported by sparse BruteForce");
            inner_json[PRECISE_CODES_KEY][IO_PARAMS_KEY][IO_FILE_PATH_KEY].SetJson(field);
        } else if (key == BRUTE_FORCE_THREAD_COUNT) {
            inner_json[BUILD_THREAD_COUNT_KEY].SetJson(field);
        } else if (key == STORE_RAW_VECTOR) {
            CHECK_ARGUMENT(!is_sparse, "store_raw_vector is not supported by sparse BruteForce");
            inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY].SetJson(ApplyHoldMoldsToQuantizer(
                inner_json[BASE_CODES_KEY][QUANTIZATION_PARAMS_KEY], field.GetBool()));
            inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY].SetJson(
                ApplyHoldMoldsToQuantizer(inner_json[PRECISE_CODES_KEY][QUANTIZATION_PARAMS_KEY],
                                          field.GetBool()));
        } else if (key == USE_ATTRIBUTE_FILTER) {
            inner_json[USE_ATTRIBUTE_FILTER_KEY].SetJson(field);
        } else if (key == BRUTE_FORCE_USE_RESIDUAL) {
            CHECK_ARGUMENT(!is_sparse, "use_residual is not supported by sparse BruteForce");
            inner_json[USE_REORDER_KEY].SetJson(field);
        } else {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                fmt::format("invalid config param: {}", key));
        }
    }

    auto brute_force_parameter = std::make_shared<BruteForceParameter>();
    brute_force_parameter->FromJson(inner_json);

    return brute_force_parameter;
}

void
BruteForce::resize(uint64_t new_size) {
    uint64_t new_size_power_2 =
        next_multiple_of_power_of_two(new_size, this->resize_increase_count_bit_);
    auto cur_size = this->max_capacity_.load();
    if (cur_size >= new_size_power_2) {
        return;
    }
    std::lock_guard lock(this->global_mutex_);
    cur_size = this->max_capacity_.load();
    if (cur_size < new_size_power_2) {
        this->inner_codes_->Resize(new_size_power_2);
        if (this->extra_infos_ != nullptr) {
            this->extra_infos_->Resize(new_size_power_2);
        }
        this->max_capacity_.store(new_size_power_2);
        this->cal_memory_usage();
    }
}

void
BruteForce::shrink_to_fit() {
    auto total_count = this->total_count_.load();
    try {
        this->inner_codes_->ShrinkToFit(total_count);
        this->label_table_->ShrinkToFit(total_count);
        if (this->extra_infos_ != nullptr) {
            this->extra_infos_->ShrinkToFit(total_count);
        }
    } catch (const VsagException& e) {
        if (e.error_.type != ErrorType::NO_ENOUGH_MEMORY) {
            throw;
        }
        // Deletion has already completed; compaction is best effort when memory is exhausted.
    } catch (const std::bad_alloc&) {  // NOLINT(bugprone-empty-catch)
                                       // Cleanup must preserve the primary result or exception.
        // SafeAllocator reports failed storage shrinking as std::bad_alloc.
    }
    this->max_capacity_.store(total_count);
    this->cal_memory_usage();
}

void
BruteForce::add_one(const void* data, InnerIdType inner_id) {
    this->inner_codes_->InsertVector(data, inner_id);
}

void
BruteForce::validate_sparse_vector(const SparseVector& vector, std::string_view name) const {
    CHECK_ARGUMENT(
        vector.len_ <= static_cast<uint64_t>(dim_),
        fmt::format("{}.len_({}) must not exceed index.dim({})", name, vector.len_, dim_));
    const bool has_valid_data =
        vector.len_ == 0 || (vector.ids_ != nullptr && vector.vals_ != nullptr);
    CHECK_ARGUMENT(has_valid_data, fmt::format("{} requires term IDs and values", name));
}

void
BruteForce::GetFloat32VectorByInnerId(InnerIdType inner_id, float* data) const {
    CHECK_ARGUMENT(!is_sparse_vector_, "sparse BruteForce does not expose dense vectors");
    if (is_multi_vector_) {
        this->GetVectorByInnerId(inner_id, data);
        return;
    }
    Vector<uint8_t> codes(inner_codes_->code_size_, allocator_);
    inner_codes_->GetCodesById(inner_id, codes.data());
    if (data_type_ == DataTypes::DATA_TYPE_FP16 or data_type_ == DataTypes::DATA_TYPE_BF16) {
        Vector<float> native_row(dim_, allocator_);
        if (not inner_codes_->Decode(codes.data(), native_row.data())) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "BruteForce vector source does not support decode");
        }
        this->expand_native_half_row(native_row.data(), data);
    } else if (not inner_codes_->Decode(codes.data(), data)) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            "BruteForce vector source does not support decode");
    }
}

void
BruteForce::GetVectorByInnerId(InnerIdType inner_id, float* data) const {
    CHECK_ARGUMENT(!is_sparse_vector_, "sparse BruteForce does not expose dense vectors");
    if (is_multi_vector_) {
        auto codes = inner_codes_->AcquireCodesById(inner_id);
        if (not codes) {
            std::memset(data, 0, dim_ * sizeof(float));
            return;
        }
        uint32_t token_count = 0;
        std::memcpy(&token_count, codes.Data(), sizeof(uint32_t));
        if (token_count > 0) {
            std::memcpy(data, codes.Data() + sizeof(uint32_t), dim_ * sizeof(float));
        } else {
            std::memset(data, 0, dim_ * sizeof(float));
        }
    } else {
        Vector<uint8_t> codes(inner_codes_->code_size_, allocator_);
        inner_codes_->GetCodesById(inner_id, codes.data());
        inner_codes_->Decode(codes.data(), data);
    }
}

bool
BruteForce::UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update) {
    (void)force_update;
    CHECK_ARGUMENT(!is_sparse_vector_, "sparse BruteForce does not support UpdateVector");
    CHECK_ARGUMENT(new_base != nullptr, "new_base is nullptr");
    auto base_dim = new_base->GetDim();
    CHECK_ARGUMENT(base_dim == dim_,
                   fmt::format("base.dim({}) must be equal to index.dim({})", base_dim, dim_));
    const auto* vectors = this->get_data(new_base);
    CHECK_ARGUMENT(vectors != nullptr, "base.float_vector is nullptr");

    std::shared_lock add_lock(this->add_mutex_, std::defer_lock);
    std::shared_lock label_lock(this->label_lookup_mutex_, std::defer_lock);
    std::lock(add_lock, label_lock);
    std::unique_lock global_lock(this->global_mutex_);
    InnerIdType inner_id = this->label_table_->GetIdByLabel(id);
    return this->inner_codes_->UpdateVector(vectors, inner_id);
}

DatasetPtr
BruteForce::GetNativeDataByIds(const int64_t* ids, int64_t count) const {
    CHECK_ARGUMENT(not is_multi_vector_, "native dense export does not support multi-vectors");
    if (data_type_ == DataTypes::DATA_TYPE_FLOAT) {
        return this->GetDataByIds(ids, count);
    }
    const bool supported_dtype =
        data_type_ == DataTypes::DATA_TYPE_FP16 or data_type_ == DataTypes::DATA_TYPE_BF16;
    CHECK_ARGUMENT(supported_dtype, "native dense export requires float32, float16 or bfloat16");
    uint64_t flags = DATA_FLAG_ID;
    if (this->extra_info_size_ > 0) {
        flags |= DATA_FLAG_EXTRA_INFO;
    }
    if (this->has_attribute_) {
        flags |= DATA_FLAG_ATTRIBUTE;
    }
    auto dataset = this->GetDataByIdsWithFlag(ids, count, flags);
    if (count == 0) {
        return dataset;
    }
    const bool valid_extent = dim_ > 0 and static_cast<uint64_t>(count) <=
                                               std::numeric_limits<uint64_t>::max() /
                                                   static_cast<uint64_t>(dim_) / sizeof(uint16_t);
    CHECK_ARGUMENT(valid_extent, "native dense export size overflows");
    auto release_buffer = [this](uint16_t* buffer) { allocator_->Deallocate(buffer); };
    std::unique_ptr<uint16_t, decltype(release_buffer)> buffer(
        static_cast<uint16_t*>(
            allocator_->Allocate(static_cast<uint64_t>(count) * dim_ * sizeof(uint16_t))),
        release_buffer);
    if (buffer == nullptr) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY, "failed to allocate native export rows");
    }
    auto* vectors = buffer.get();
    dataset->Float16Vectors(vectors);
    // Ownership has already been transferred to the dataset.
    // NOLINTNEXTLINE(bugprone-unused-return-value)
    static_cast<void>(buffer.release());
    // Decode writes packed native half values into a float-aligned scratch row.
    // Never expose it as Float32Vectors or allocate a full FP32 replay matrix.
    Vector<float> row(dim_, allocator_);
    std::shared_lock global_lock(global_mutex_, std::defer_lock);
    std::shared_lock label_lock(label_lookup_mutex_, std::defer_lock);
    std::lock(global_lock, label_lock);
    for (int64_t i = 0; i < count; ++i) {
        const auto inner_id = label_table_->GetIdByLabel(ids[i]);
        this->GetVectorByInnerId(inner_id, row.data());
        std::memcpy(vectors + i * dim_, row.data(), dim_ * sizeof(uint16_t));
    }
    return dataset;
}

void
BruteForce::UpdateAttribute(int64_t id, const AttributeSet& new_attrs) {
    auto inner_id = this->label_table_->GetIdByLabel(id);
    this->attr_filter_index_->UpdateBitsetsByAttr(new_attrs, inner_id, 0);
}

void
BruteForce::UpdateAttribute(int64_t id,
                            const AttributeSet& new_attrs,
                            const AttributeSet& origin_attrs) {
    auto inner_id = this->label_table_->GetIdByLabel(id);
    this->attr_filter_index_->UpdateBitsetsByAttr(new_attrs, inner_id, 0, origin_attrs);
}

void
BruteForce::GetAttributeSetByInnerId(InnerIdType inner_id, AttributeSet* attr) const {
    this->attr_filter_index_->GetAttribute(0, inner_id, attr);
}

void
BruteForce::cal_memory_usage() {
    auto memory_usage = this->inner_codes_->GetMemoryUsage();
    memory_usage += sizeof(BruteForce);
    memory_usage += this->label_table_->GetMemoryUsage();
    if (this->extra_infos_ != nullptr) {
        memory_usage += this->extra_infos_->GetMemoryUsage();
    }
    std::unique_lock lock(this->memory_usage_mutex_);
    this->current_memory_usage_.store(memory_usage);
}

uint64_t
BruteForce::GetMemoryUsage() const {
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
