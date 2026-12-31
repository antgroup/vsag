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

#include "hgraph.h"

#include <datacell/compressed_graph_datacell_parameter.h>
#include <fmt/format.h>

#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <typeinfo>
#include <utility>

#include "algorithm/inner_index_interface.h"
#include "analyzer/analyzer.h"
#include "attr/argparse.h"
#include "common.h"
#include "datacell/code_slot_flatten_adapter.h"
#include "datacell/flatten_interface.h"
#include "datacell/rabitq_split_datacell.h"
#include "datacell/sparse_graph_datacell.h"
#include "dataset_impl.h"
#include "hgraph_storage_state.h"
#include "impl/filter/filter_headers.h"
#include "impl/filter/iterator_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/odescent/odescent_graph_builder.h"
#include "impl/pruning_strategy.h"
#include "impl/reasoning/search_reasoning.h"
#include "impl/reorder/flatten_reorder.h"
#include "index/index_impl.h"
#include "io/reader_io/reader_io_parameter.h"
#include "typing.h"
#include "utils/float_utils.h"
#include "utils/util_functions.h"
#include "utils/visited_list.h"
#include "vsag/options.h"

namespace vsag {

class HGraphAnalyzer;

HGraph::~HGraph() = default;

HGraph::HGraph(const HGraphParameterPtr& hgraph_param, const vsag::IndexCommonParam& common_param)
    : InnerIndexInterface(hgraph_param, common_param),
      route_graphs_(common_param.allocator_.get()),
      cache_(std::make_unique<BuildCache>(common_param.allocator_.get())),
      use_elp_optimizer_(hgraph_param->use_elp_optimizer),
      ignore_reorder_(hgraph_param->ignore_reorder),
      build_by_base_(hgraph_param->build_by_base),
      reorder_by_base_(hgraph_param->reorder_source == HGRAPH_REORDER_SOURCE_BASE),
      ef_construct_(hgraph_param->ef_construction),
      alpha_(hgraph_param->alpha),
      duplicate_distance_threshold_(hgraph_param->duplicate_distance_threshold),
      support_force_remove_(hgraph_param->support_force_remove),
      odescent_param_(hgraph_param->odescent_param),
      pipnn_param_(hgraph_param->pipnn_param),
      graph_type_(hgraph_param->graph_type),
      hierarchical_datacell_param_(hgraph_param->hierarchical_graph_param),
      mci_parameters_(hgraph_param->mci_parameters),
      use_old_serial_format_(common_param.use_old_serial_format_) {
    this->support_duplicate_ = hgraph_param->support_duplicate;
    if (this->graph_type_ == GRAPH_TYPE_VALUE_PIPNN) {
        if (this->pipnn_param_.cng_reverse) {
            CHECK_ARGUMENT(common_param.metric_ == MetricType::METRIC_TYPE_L2SQR,
                           "PiPNN Alpha-CNG reverse insertion requires L2");
        }
        const bool valid_adaptive_metric = not this->pipnn_param_.adaptive_pruning or
                                           common_param.metric_ == MetricType::METRIC_TYPE_L2SQR;
        CHECK_ARGUMENT(valid_adaptive_metric, "PiPNN adaptive pruning only supports L2");
        if (this->pipnn_param_.build_quantization_type == QUANTIZATION_TYPE_VALUE_SQ8_LOCAL) {
            CHECK_ARGUMENT(common_param.dim_ <= 65535,
                           "PiPNN sq8_local build quantization requires dimensions <= 65535");
        }
        if (common_param.repr_ != RecordRepr::DENSE or
            common_param.data_type_ != DataTypes::DATA_TYPE_FLOAT) {
            throw VsagException(ErrorType::INVALID_ARGUMENT,
                                "HGraph PiPNN only supports dense float32 indexes");
        }
    }
    const bool deduplicate_storage = hgraph_param->deduplicate_storage;
    const bool is_dense_vector = common_param.repr_ == RecordRepr::DENSE &&
                                 common_param.data_type_ != DataTypes::DATA_TYPE_SPARSE;
    if (deduplicate_storage && not is_dense_vector) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "HGraph deduplicate_storage only supports dense vectors");
    }
    if (deduplicate_storage && this->graph_type_ != GRAPH_TYPE_VALUE_NSW &&
        this->graph_type_ != GRAPH_TYPE_VALUE_PIPNN) {
        throw VsagException(ErrorType::INVALID_ARGUMENT,
                            "HGraph deduplicate_storage only supports nsw or pipnn graph");
    }
    this->persist_source_id_ = hgraph_param->persist_source_id;
    this->storage_state_ = std::make_unique<StorageState>(
        this->support_duplicate_ and deduplicate_storage, this->allocator_);
    neighbors_mutex_ = std::make_shared<PointsMutex>(0, common_param.allocator_.get());
    this->basic_flatten_codes_ =
        FlattenInterface::MakeInstance(hgraph_param->base_codes_param, common_param);
    if (has_precise_reorder()) {
        this->high_precise_codes_ =
            FlattenInterface::MakeInstance(hgraph_param->precise_codes_param, common_param);
    }
    this->searcher_ = std::make_shared<BasicSearcher>(common_param, neighbors_mutex_);
    this->mci_searcher_ = std::make_shared<MCISearcher>(common_param);
    this->hybrid_mci_searcher_ = std::make_shared<HybridMCISearcher>(common_param);
    if (this->mci_parameters_.enabled) {
        this->mci_cliques_ = std::make_shared<CliqueDataCell>(common_param.allocator_.get());
    }

    this->bottom_graph_ =
        GraphInterface::MakeInstance(hgraph_param->bottom_graph_param, common_param);
    if (this->support_duplicate_) {
        this->label_table_->SetDuplicateTracker(this->bottom_graph_->GetDuplicateTracker());
    }
    mult_ = 1 / log(1.0 * static_cast<double>(this->bottom_graph_->MaximumDegree()));

    this->parallel_searcher_ =
        std::make_shared<ParallelSearcher>(common_param, thread_pool_, neighbors_mutex_);

    UnorderedMap<std::string, float> default_param(common_param.allocator_.get());
    default_param.insert(
        {PREFETCH_DEPTH_CODE, (this->basic_flatten_codes_->code_size_ + 63.0) / 64.0});
    this->basic_flatten_codes_->SetRuntimeParameters(default_param);

    if (use_elp_optimizer_) {
        optimizer_ = std::make_shared<Optimizer<BasicSearcher>>(common_param);
    }
    check_and_init_raw_vector(hgraph_param->raw_vector_param, common_param);
    if (this->storage_state_->deduplicate_storage_) {
        this->basic_flatten_codes_ =
            MakeCodeSlotFlattenAdapter(this->basic_flatten_codes_,
                                       this->storage_state_->code_slot_map_,
                                       allocator_,
                                       &this->total_count_);
        if (this->high_precise_codes_ != nullptr) {
            this->high_precise_codes_ =
                MakeCodeSlotFlattenAdapter(this->high_precise_codes_,
                                           this->storage_state_->code_slot_map_,
                                           allocator_,
                                           &this->total_count_);
        }
        if (this->raw_vector_ != nullptr and not this->create_new_raw_vector_) {
            // Rebind an existing FP32 raw alias to the wrapped base/reorder codes.
            // false refreshes the alias/flags without allocating another raw flatten.
            this->check_and_init_raw_vector(hgraph_param->raw_vector_param, common_param, false);
        }
        if (this->create_new_raw_vector_ && this->raw_vector_ != nullptr) {
            this->raw_vector_ = MakeCodeSlotFlattenAdapter(this->raw_vector_,
                                                           this->storage_state_->code_slot_map_,
                                                           allocator_,
                                                           &this->total_count_);
        }
    }
    // Reorder retains its flatten pointer, so initialize it after slot wrapping.
    init_resize_bit_and_reorder();
    resize(bottom_graph_->max_capacity_);
}

bool
HGraph::Tune(const std::string& parameters, bool disable_future_tuning) {
    std::scoped_lock lock(this->add_mutex_);
    if (this->immutable_.load(std::memory_order_acquire) or
        not this->index_feature_list_->CheckFeature(IndexFeature::SUPPORT_TUNE)) {
        return false;
    }

    // parse
    auto parsed_params = JsonType::Parse(parameters);
    JsonType hgraph_json;
    if (parsed_params.Contains(INDEX_PARAM)) {
        hgraph_json = parsed_params[INDEX_PARAM];
    }

    // map
    auto inner_json = map_hgraph_param(hgraph_json);

    // construct param obj
    auto hgraph_parameter = std::make_shared<HGraphParameter>();
    hgraph_parameter->FromJson(inner_json);
    auto inner_parameter = std::make_shared<InnerIndexParameter>();
    inner_parameter->FromJson(inner_json);

    // A change of Split layout needs a rebuild. Comparing only the quantizer
    // name would silently retain old codes while reporting a successful Tune.
    const auto current = std::dynamic_pointer_cast<HGraphParameter>(create_param_ptr_);
    const auto& target = hgraph_parameter->base_codes_param;
    if ((is_rabitq_split() or target->name == RABITQ_SPLIT_DATA_CELL) and
        not current->base_codes_param->CheckCompatibility(target)) {
        return false;
    }

    // init new_basic_code obj
    auto common_param = this->basic_flatten_codes_->ExportCommonParam();
    auto new_basic_code =
        FlattenInterface::MakeInstance(hgraph_parameter->base_codes_param, common_param);
    FlattenInterfacePtr new_precise_code;
    const bool new_use_reorder = inner_parameter->use_reorder;
    const bool new_reorder_by_base = inner_parameter->reorder_source == HGRAPH_REORDER_SOURCE_BASE;
    const bool need_precise_codes = new_use_reorder and not new_reorder_by_base;
    if (need_precise_codes) {
        new_precise_code =
            FlattenInterface::MakeInstance(hgraph_parameter->precise_codes_param, common_param);
    }

    const auto current_count = total_count_.load(std::memory_order_acquire);
    auto covers_active_ids = [current_count](const FlattenInterfacePtr& codes) {
        return codes != nullptr and codes->TotalCount() >= current_count;
    };

    // Check which codes need to be rebuilt.
    bool is_tune_base_code = false;
    bool is_tune_precise_code = false;
    const bool drop_precise_codes = not need_precise_codes;
    if (basic_flatten_codes_->GetQuantizerName() != new_basic_code->GetQuantizerName()) {
        is_tune_base_code = true;
    }
    if (need_precise_codes and
        (not covers_active_ids(high_precise_codes_) or
         high_precise_codes_->GetQuantizerName() != new_precise_code->GetQuantizerName())) {
        is_tune_precise_code = true;
    }

    FlattenInterfacePtr tune_source;
    if (is_tune_base_code or is_tune_precise_code) {
        if (covers_active_ids(raw_vector_)) {
            tune_source = raw_vector_;
        } else if (covers_active_ids(high_precise_codes_) and
                   high_precise_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32) {
            tune_source = high_precise_codes_;
        } else if (covers_active_ids(basic_flatten_codes_) and
                   basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32) {
            tune_source = basic_flatten_codes_;
        } else {
            return false;
        }
    }

    auto decode_tune_source = [&](InnerIdType inner_id, float* data) {
        bool need_release = false;
        const auto* buffer = tune_source->GetCodesById(inner_id, need_release);
        if (buffer == nullptr) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                fmt::format("failed to get vector by inner id {}", inner_id));
        }
        try {
            tune_source->Decode(buffer, data);
        } catch (...) {
            if (need_release) {
                tune_source->Release(buffer);
            }
            throw;
        }
        if (need_release) {
            tune_source->Release(buffer);
        }
    };

    auto train_count = std::min(this->train_sample_count_, this->GetNumElements());
    Vector<float> train_data(train_count * dim_, 0, allocator_);
    if (is_tune_base_code or is_tune_precise_code) {
        for (InnerIdType i = 0; i < train_count; i++) {
            decode_tune_source(i, train_data.data() + i * dim_);
        }
    }

    auto wrap_new_code = [this](FlattenInterfacePtr code) -> FlattenInterfacePtr {
        if (not this->storage_state_->deduplicate_storage_ or code == nullptr) {
            return code;
        }

        auto physical_capacity =
            this->storage_state_->physical_code_capacity_.load(std::memory_order_acquire);
        if (physical_capacity > 0) {
            code->Resize(physical_capacity);
        }
        return MakeCodeSlotFlattenAdapter(std::move(code),
                                          this->storage_state_->code_slot_map_,
                                          this->allocator_,
                                          &this->total_count_);
    };

    auto tune_and_rebuild =
        [&](bool need_tune, FlattenInterfacePtr old_code, FlattenInterfacePtr new_code) {
            if (not need_tune) {
                return old_code;
            }

            new_code = wrap_new_code(new_code);
            new_code->Train(train_data.data(), train_count);

            Vector<float> insert_buffer(dim_, 0, allocator_);
            for (int64_t i = 0; i < total_count_; ++i) {
                decode_tune_source(i, insert_buffer.data());
                new_code->InsertVector(static_cast<const void*>(insert_buffer.data()), i);
            }
            return new_code;
        };

    auto new_basic = tune_and_rebuild(is_tune_base_code, basic_flatten_codes_, new_basic_code);
    auto new_precise =
        tune_and_rebuild(is_tune_precise_code, high_precise_codes_, new_precise_code);

    // Acquire exclusive global lock to atomically swap flatten codes,
    // preventing concurrent searches from accessing partially updated state.
    {
        std::scoped_lock<std::shared_mutex> wlock(this->global_mutex_);
        auto param = std::dynamic_pointer_cast<HGraphParameter>(create_param_ptr_);
        basic_flatten_codes_ = new_basic;
        if (drop_precise_codes) {
            high_precise_codes_.reset();
            param->precise_codes_param.reset();
        } else {
            high_precise_codes_ = new_precise;
            if (is_tune_precise_code) {
                param->precise_codes_param = hgraph_parameter->precise_codes_param;
            }
        }
        if (is_tune_base_code) {
            param->base_codes_param = hgraph_parameter->base_codes_param;
        }
        use_reorder_ = new_use_reorder;
        reorder_by_base_ = new_reorder_by_base;
        param->use_reorder = new_use_reorder;
        param->reorder_source = inner_parameter->reorder_source;

        check_and_init_raw_vector(param->raw_vector_param, common_param, false);
        init_resize_bit_and_reorder();

        // set status
        if (disable_future_tuning) {
            this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_TUNE, false);
            this->raw_vector_.reset();
            has_raw_vector_ = false;
            create_new_raw_vector_ = false;
        }
    }
    return true;
}

bool
HGraph::InMemory() const {
    return basic_flatten_codes_->InMemory() and bottom_graph_->InMemory() and
           (high_precise_codes_ == nullptr or high_precise_codes_->InMemory()) and
           (raw_vector_ == nullptr or raw_vector_->InMemory()) and
           (extra_infos_ == nullptr or extra_infos_->InMemory());
}

uint64_t
HGraph::EstimateMemory(uint64_t num_elements) const {
    uint64_t estimate_memory = 0;
    auto block_size = Options::Instance().block_size_limit();
    auto element_count =
        next_multiple_of_power_of_two(num_elements, this->resize_increase_count_bit_);

    auto block_memory_ceil = [](uint64_t memory, uint64_t block_size) -> uint64_t {
        return static_cast<uint64_t>(
            std::ceil(static_cast<double>(memory) / static_cast<double>(block_size)) *
            static_cast<double>(block_size));
    };

    if (this->basic_flatten_codes_->InMemory()) {
        auto base_memory = this->basic_flatten_codes_->code_size_ * element_count;
        estimate_memory += block_memory_ceil(base_memory, block_size);
    }

    if (bottom_graph_->InMemory()) {
        auto bottom_graph_memory =
            (this->bottom_graph_->maximum_degree_ + 1) * sizeof(InnerIdType) * element_count;
        estimate_memory += block_memory_ceil(bottom_graph_memory, block_size);
    }

    if (has_precise_reorder() && this->high_precise_codes_->InMemory() &&
        not this->ignore_reorder_) {
        auto precise_memory = this->high_precise_codes_->code_size_ * element_count;
        estimate_memory += block_memory_ceil(precise_memory, block_size);
    }

    if (extra_info_size_ > 0 && this->extra_infos_ != nullptr && this->extra_infos_->InMemory()) {
        auto extra_info_memory = this->extra_infos_->ExtraInfoSize() * element_count;
        estimate_memory += block_memory_ceil(extra_info_memory, block_size);
    }

    auto label_map_memory =
        element_count * (sizeof(std::pair<LabelType, InnerIdType>) + 2 * sizeof(void*));
    estimate_memory += label_map_memory;

    auto sparse_graph_memory = (this->mult_ * 0.05 * static_cast<double>(element_count)) *
                               sizeof(InnerIdType) *
                               (static_cast<double>(this->bottom_graph_->maximum_degree_) / 2 + 1);
    estimate_memory += static_cast<uint64_t>(sparse_graph_memory);

    auto other_memory = element_count * (sizeof(LabelType) + sizeof(std::shared_mutex) +
                                         sizeof(std::shared_ptr<std::shared_mutex>));
    estimate_memory += other_memory;

    if (this->mci_parameters_.enabled) {
        const auto mci_membership_memory =
            element_count * this->mci_parameters_.clique_max * 2 * sizeof(InnerIdType);
        const auto mci_offset_memory = element_count * 2 * sizeof(InnerIdType);
        const auto mci_delta_row_memory = element_count * 2 * sizeof(Vector<InnerIdType>);
        estimate_memory += mci_membership_memory + mci_offset_memory + mci_delta_row_memory;
    }

    return estimate_memory;
}

GraphInterfacePtr
HGraph::generate_one_route_graph() {
    return std::make_shared<SparseGraphDataCell>(hierarchical_datacell_param_, this->allocator_);
}

const float*
HGraph::get_distance_query(const DatasetPtr& query) const {
    CHECK_ARGUMENT(query != nullptr, "distance query is null");
    if (data_type_ != DataTypes::DATA_TYPE_FLOAT) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "HGraph dataset distance requires a float32 index");
    }
    validate_search_query(query);
    const auto* vector = query->GetFloat32Vectors();
    CHECK_ARGUMENT(vector != nullptr, "distance query has no float32 vector");
    return vector;
}

float
HGraph::CalcDistanceById(const DatasetPtr& query,
                         int64_t id,
                         bool calculate_precise_distance) const {
    return CalcDistanceById(get_distance_query(query), id, calculate_precise_distance);
}

DatasetPtr
HGraph::CalDistanceById(const DatasetPtr& query,
                        const int64_t* ids,
                        int64_t count,
                        bool calculate_precise_distance) const {
    CHECK_ARGUMENT(count >= 0, "distance ID count must be non-negative");
    if (count > 0) {
        CHECK_ARGUMENT(ids != nullptr, "distance IDs are null");
    }
    return CalDistanceById(get_distance_query(query), ids, count, calculate_precise_distance);
}

std::shared_lock<std::shared_mutex>
HGraph::pin_physical_ids() const {
    if (not support_force_remove() or immutable_.load(std::memory_order_acquire)) {
        return {};
    }
    return std::shared_lock(force_remove_mutex_);
}

float
HGraph::CalcDistanceById(const float* query, int64_t id, bool calculate_precise_distance) const {
    auto ids_lock = pin_physical_ids();
    return distance_with_pinned_ids(query, id, calculate_precise_distance);
}

float
HGraph::distance_with_pinned_ids(const float* query,
                                 int64_t id,
                                 bool calculate_precise_distance) const {
    FlattenInterfacePtr flat;
    std::shared_lock<std::shared_mutex> lock;
    if (!this->immutable_.load(std::memory_order_acquire)) {
        lock = this->storage_state_->AcquireReadLock(this->global_mutex_);
    }
    flat = this->basic_flatten_codes_;
    if (has_precise_reorder() && calculate_precise_distance) {
        flat = this->high_precise_codes_;
    }
    if (create_new_raw_vector_ && calculate_precise_distance) {
        flat = this->raw_vector_;
    }
    // Shared physical storage needs the read lock through the distance query to exclude resize.
    if (lock.owns_lock() && not this->storage_state_->deduplicate_storage_) {
        lock.unlock();
    }
    return InnerIndexInterface::calc_distance_by_id(query, id, flat, &persistent_codes_mutex_);
}

DatasetPtr
HGraph::CalDistanceById(const float* query,
                        const int64_t* ids,
                        int64_t count,
                        bool calculate_precise_distance) const {
    auto ids_lock = pin_physical_ids();
    FlattenInterfacePtr flat;
    std::shared_lock<std::shared_mutex> lock;
    if (!this->immutable_.load(std::memory_order_acquire)) {
        lock = this->storage_state_->AcquireReadLock(this->global_mutex_);
    }
    flat = this->basic_flatten_codes_;
    if (has_precise_reorder() && calculate_precise_distance) {
        flat = this->high_precise_codes_;
    }
    if (create_new_raw_vector_ && calculate_precise_distance) {
        flat = this->raw_vector_;
    }
    // Shared physical storage needs the read lock through the distance query to exclude resize.
    if (lock.owns_lock() && not this->storage_state_->deduplicate_storage_) {
        lock.unlock();
    }
    // Use the non-virtual helper. The public overloads would pin physical IDs again.
    return InnerIndexInterface::cal_distance_by_id(
        query, ids, count, flat, nullptr, &persistent_codes_mutex_);
}

std::pair<int64_t, int64_t>
HGraph::GetMinAndMaxId() const {
    int64_t min_id = INT64_MAX;
    int64_t max_id = INT64_MIN;
    std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
    if (this->total_count_ == 0) {
        throw VsagException(ErrorType::INTERNAL_ERROR, "Label map size is zero");
    }
    for (int i = 0; i < this->total_count_; ++i) {
        if (this->label_table_->IsRemoved(i)) {
            continue;
        }
        auto label = this->label_table_->GetLabelById(i);
        max_id = std::max(label, max_id);
        min_id = std::min(label, min_id);
    }
    return {min_id, max_id};
}

bool
HGraph::is_rabitq_split() const {
    const auto config = std::dynamic_pointer_cast<HGraphParameter>(create_param_ptr_);
    return config != nullptr and config->base_codes_param != nullptr and
           config->base_codes_param->name == RABITQ_SPLIT_DATA_CELL;
}

void
HGraph::validate_split_input(const DatasetPtr& data, bool require_ids) const {
    if (not is_rabitq_split()) {
        return;
    }
    CHECK_ARGUMENT(data != nullptr, "missing RaBitQ Split input");
    CHECK_ARGUMENT(dim_ > 0, "invalid RaBitQ Split dimension");
    CHECK_ARGUMENT(data->GetDim() == dim_, "RaBitQ Split dimension mismatch");
    CHECK_ARGUMENT(data->GetNumElements() >= 0, "negative RaBitQ Split vector count");
    if (require_ids) {
        CHECK_ARGUMENT(data->GetIds() != nullptr, "missing Split IDs");
    }
    const auto* values = data->GetFloat32Vectors();
    CHECK_ARGUMENT(values != nullptr, "missing RaBitQ Split vectors");
    // Reject invalid rows before reserving IDs, including rows outside the training sample.
    const auto count = static_cast<uint64_t>(data->GetNumElements());
    CHECK_ARGUMENT(count <= std::numeric_limits<size_t>::max() / sizeof(float) / dim_,
                   "invalid RaBitQ Split vector count");
    CHECK_ARGUMENT(std::all_of(values, values + count * dim_, IsFiniteFloatBits),
                   "non-finite RaBitQ Split vector");
}

InnerIndexPtr
HGraph::Fork(const IndexCommonParam& param) {
    return std::make_shared<HGraph>(fork_parameters(), param);
}

HGraphParameterPtr
HGraph::fork_parameters() const {
    auto config = std::dynamic_pointer_cast<HGraphParameter>(create_param_ptr_);
    if (not is_rabitq_split()) {
        return config;
    }
    // A clone or exported model must never reopen the original writable code files.
    auto copy = std::make_shared<HGraphParameter>(*config);
    auto json = config->base_codes_param->ToJson();
    for (const auto* key : {IO_PARAMS_KEY, SUPPLEMENT_IO_PARAMS_KEY}) {
        if (json.Contains(key) and json[key].Contains(IO_FILE_PATH_KEY)) {
            auto path = json[key][IO_FILE_PATH_KEY].GetString();
            std::random_device random;
            json[key][IO_FILE_PATH_KEY].SetString(
                fmt::format("{}.fork-{:08x}{:08x}", path, random(), random()));
        }
    }
    copy->base_codes_param = CreateFlattenParam(json);
    return copy;
}

InnerIndexPtr
HGraph::ExportModel(const IndexCommonParam& param) const {
    auto index = std::make_shared<HGraph>(fork_parameters(), param);
    this->basic_flatten_codes_->ExportModel(index->basic_flatten_codes_);
    if (has_precise_reorder()) {
        this->high_precise_codes_->ExportModel(index->high_precise_codes_);
    }
    return index;
}
void
HGraph::GetCodeByInnerId(InnerIdType inner_id, uint8_t* data) const {
    std::shared_lock<std::shared_mutex> lock;
    if (this->storage_state_->deduplicate_storage_ &&
        !this->immutable_.load(std::memory_order_acquire)) {
        lock = this->storage_state_->AcquireReadLock(this->global_mutex_);
    }
    std::shared_lock codes_lock(this->persistent_codes_mutex_);
    if (raw_vector_ != nullptr) {
        raw_vector_->GetCodesById(inner_id, data);
        return;
    }

    if (has_precise_reorder()) {
        high_precise_codes_->GetCodesById(inner_id, data);
    } else {
        basic_flatten_codes_->GetCodesById(inner_id, data);
    }
}

void
HGraph::Merge(const std::vector<MergeUnit>& merge_units) {
    CHECK_ARGUMENT(not this->storage_state_->deduplicate_storage_,
                   "HGraph deduplicate_storage does not support Merge");
    // Preflight every shard before changing capacity, entry points, codes or labels.
    auto check_split = [](const FlattenInterfacePtr& dst, const FlattenInterfacePtr& src) {
        if (const auto* split = dynamic_cast<const RaBitQSplitDataCellBase*>(dst.get())) {
            split->ValidateMergeSource(src);
        } else {
            CHECK_ARGUMENT(dynamic_cast<const RaBitQSplitDataCellBase*>(src.get()) == nullptr,
                           "Cannot merge RaBitQ Split records into a different datacell");
        }
    };
    const bool split_merge =
        dynamic_cast<const RaBitQSplitDataCellBase*>(basic_flatten_codes_.get()) != nullptr or
        dynamic_cast<const RaBitQSplitDataCellBase*>(high_precise_codes_.get()) != nullptr;
    // The copy loop transfers dense physical rows, graph edges and labels. It cannot
    // compact tombstones or reconstruct independent per-row stores from Split codes.
    auto check_split_rows = [](const HGraph& shard) {
        CHECK_ARGUMENT(not shard.create_new_raw_vector_,
                       "RaBitQ Split merge does not support a separate raw vector store");
        CHECK_ARGUMENT(shard.GetNumberRemoved() == 0,
                       "RaBitQ Split merge requires shards without marked removals");
        CHECK_ARGUMENT(not shard.support_duplicate_,
                       "RaBitQ Split merge does not support duplicate tracking");
        CHECK_ARGUMENT(shard.extra_infos_ == nullptr and shard.attr_filter_index_ == nullptr and
                           shard.label_table_->GetSourceIdTableRef().empty(),
                       "RaBitQ Split merge cannot preserve extra info, attributes or source IDs");
    };
    if (split_merge) {
        check_split_rows(*this);
    }
    std::vector<std::shared_ptr<HGraph>> sources;
    sources.reserve(merge_units.size());
    Vector<LabelType> mapped_labels(allocator_);
    UnorderedSet<LabelType> pending(allocator_);
    int64_t total_count = this->GetNumElements();
    for (const auto& unit : merge_units) {
        const auto source = std::dynamic_pointer_cast<IndexImpl<HGraph>>(unit.index);
        CHECK_ARGUMENT(source != nullptr, "HGraph merge requires HGraph sources");
        const auto other_index = std::dynamic_pointer_cast<HGraph>(source->GetInnerIndex());
        CHECK_ARGUMENT(other_index != nullptr, "HGraph merge requires HGraph sources");
        CHECK_ARGUMENT(other_index.get() != this, "HGraph cannot merge itself");
        CHECK_ARGUMENT(this->support_duplicate_ == other_index->support_duplicate_,
                       "cannot merge HGraph with different support_duplicate settings");
        CHECK_ARGUMENT(not other_index->storage_state_->deduplicate_storage_,
                       "HGraph deduplicate_storage does not support Merge");
        check_split(basic_flatten_codes_, other_index->basic_flatten_codes_);
        check_split(high_precise_codes_, other_index->high_precise_codes_);
        if (split_merge) {
            check_split_rows(*other_index);
            CHECK_ARGUMENT(unit.id_map_func != nullptr, "RaBitQ Split merge requires a label map");
            const auto* dst_graph = this->bottom_graph_.get();
            const auto* src_graph = other_index->bottom_graph_.get();
            CHECK_ARGUMENT(
                typeid(*dst_graph) == typeid(*src_graph) and
                    create_param_ptr_->CheckCompatibility(other_index->create_param_ptr_),
                "RaBitQ Split merge requires compatible HGraph layouts");
            // LabelTable copies dense rows in order. Validate every mapping before any
            // mutation, and do not invoke a stateful mapping function a second time.
            const auto count = other_index->label_table_->GetTotalCount();
            CHECK_ARGUMENT(count == other_index->GetNumElements(),
                           "inconsistent Split label count");
            for (int64_t i = 0; i < count; ++i) {
                const auto label = other_index->label_table_->GetLabelById(i);
                const auto [keep, mapped] = unit.id_map_func(label);
                CHECK_ARGUMENT(keep, "Split merge requires a mapping for every row");
                if (label_table_->CheckLabel(mapped) or not pending.insert(mapped).second) {
                    throw VsagException(ErrorType::INVALID_ARGUMENT,
                                        "duplicate label in Split merge");
                }
                mapped_labels.push_back(mapped);
            }
        }
        total_count += other_index->GetNumElements();
        sources.push_back(other_index);
    }
    if (max_capacity_ < total_count) {
        this->resize(total_count);
    }
    uint64_t cursor = 0;
    for (uint64_t i = 0; i < merge_units.size(); ++i) {
        const auto& merge_unit = merge_units[i];
        const auto& other_index = sources[i];
        auto logical_bias = this->total_count_.load(std::memory_order_acquire);
        if (total_count_ == 0) {
            this->entry_point_id_ = other_index->entry_point_id_;
        }
        basic_flatten_codes_->MergeOther(other_index->basic_flatten_codes_, logical_bias);
        if (split_merge) {
            label_table_->MergeOther(other_index->label_table_, [&](int64_t) {
                return std::make_tuple(true, mapped_labels.at(cursor++));
            });
        } else {
            label_table_->MergeOther(other_index->label_table_, merge_unit.id_map_func);
        }
        if (has_precise_reorder()) {
            high_precise_codes_->MergeOther(other_index->high_precise_codes_, logical_bias);
        }
        bottom_graph_->MergeOther(other_index->bottom_graph_, logical_bias);
        if (route_graphs_.size() < other_index->route_graphs_.size()) {
            route_graphs_.push_back(this->generate_one_route_graph());
        }
        for (int j = 0; j < std::min(other_index->route_graphs_.size(), route_graphs_.size());
             ++j) {
            route_graphs_[j]->MergeOther(other_index->route_graphs_[j], logical_bias);
        }
        this->total_count_ += other_index->GetNumElements();
    }
    if (this->odescent_param_ == nullptr) {
        odescent_param_ = std::make_shared<ODescentParameter>();
    }

    auto build_data = (has_precise_reorder() and not build_by_base_) ? this->high_precise_codes_
                                                                     : this->basic_flatten_codes_;
    for (InnerIdType inner_id = 0; inner_id < this->total_count_; ++inner_id) {
        Vector<InnerIdType> neighbors(this->allocator_);
        this->bottom_graph_->GetNeighbors(inner_id, neighbors);
        neighbors.resize(neighbors.size() / 2);
        this->bottom_graph_->InsertNeighborsById(inner_id, neighbors);
    }
    {
        odescent_param_->max_degree = bottom_graph_->MaximumDegree();
        ODescent odescent_builder(
            odescent_param_, build_data, allocator_, this->thread_pool_.get());
        odescent_builder.Build(bottom_graph_);
        odescent_builder.SaveGraph(bottom_graph_);
    }
    for (auto& graph : route_graphs_) {
        odescent_param_->max_degree = bottom_graph_->MaximumDegree() / 2;
        ODescent sparse_odescent_builder(
            odescent_param_, build_data, allocator_, this->thread_pool_.get());
        auto ids = graph->GetIds();
        sparse_odescent_builder.Build(ids, graph);
        sparse_odescent_builder.SaveGraph(graph);
        this->entry_point_id_ = ids.back();
    }
    if (this->mci_parameters_.enabled) {
        this->build_mci_clique_index();
    }
}

DatasetPtr
HGraph::GetVectorByIds(const int64_t* ids, int64_t count, Allocator* specified_allocator) const {
    auto ids_lock = pin_physical_ids();
    return InnerIndexInterface::GetVectorByIds(ids, count, specified_allocator);
}

DatasetPtr
HGraph::GetDataByIdsWithFlag(const int64_t* ids, int64_t count, uint64_t selected_data_flag) const {
    auto ids_lock = pin_physical_ids();
    return InnerIndexInterface::GetDataByIdsWithFlag(ids, count, selected_data_flag);
}

void
HGraph::GetVectorByInnerId(InnerIdType inner_id, float* data) const {
    std::shared_lock<std::shared_mutex> lock;
    if (this->storage_state_->deduplicate_storage_ &&
        !this->immutable_.load(std::memory_order_acquire)) {
        lock = this->storage_state_->AcquireReadLock(this->global_mutex_);
    }
    auto codes = (has_precise_reorder()) ? high_precise_codes_ : basic_flatten_codes_;
    codes = (create_new_raw_vector_) ? raw_vector_ : codes;
    // An in-memory datacell can lend its backing buffer until Decode finishes.
    std::shared_lock codes_lock(this->persistent_codes_mutex_);
    bool release;
    const auto* buffer = codes->GetCodesById(inner_id, release);
    if (buffer == nullptr) {
        throw VsagException(ErrorType::INTERNAL_ERROR,
                            fmt::format("failed to get vector by inner id {}", inner_id));
    }
    codes->Decode(buffer, data);
    if (release) {
        codes->Release(buffer);
    }
}

void
HGraph::SetImmutable() {
    if (this->immutable_.load(std::memory_order_acquire)) {
        return;
    }
    // Add takes the mutation lock before the graph locks. Finalize its CSR before publishing
    // immutability so subsequent serialization cannot replace storage under a lock-free query.
    std::unique_lock<std::mutex> mci_mutation_lock(this->mci_mutation_mutex_, std::defer_lock);
    if (this->mci_parameters_.enabled) {
        mci_mutation_lock.lock();
        this->storage_state_->FlushPendingMCISingleAdds(*this);
        if (auto* split = dynamic_cast<RaBitQSplitDataCellBase*>(basic_flatten_codes_.get())) {
            split->ReleaseScalarBuildCache();
            this->mark_memory_usage_dirty();
        }
    }
    std::scoped_lock<std::shared_mutex> add_lock(this->add_mutex_);
    if (this->immutable_.load(std::memory_order_acquire)) {
        return;
    }
    std::scoped_lock<std::shared_mutex> wlock(this->global_mutex_);
    auto empty_mutex = std::make_shared<EmptyMutex>();
    this->searcher_->SetMutexArray(empty_mutex);
    this->parallel_searcher_->SetMutexArray(empty_mutex);
    this->neighbors_mutex_ = empty_mutex;
    this->immutable_.store(true, std::memory_order_release);
}

void
HGraph::SetIO(const std::shared_ptr<Reader> reader) {
    auto reader_param = std::make_shared<ReaderIOParameter>();
    reader_param->reader = reader;
    if (has_precise_reorder()) {
        high_precise_codes_->InitIO(reader_param);
    }
    basic_flatten_codes_->InitIO(reader_param);
    bottom_graph_->InitIO(reader_param);
}

void
HGraph::SetPreciseCodesIO(const std::shared_ptr<Reader>& reader) {
    auto reader_param = std::make_shared<ReaderIOParameter>();
    reader_param->reader = reader;
    high_precise_codes_->InitIO(reader_param);
}

const static uint64_t QUERY_SAMPLE_SIZE = 10;
const static int64_t DEFAULT_TOPK = 100;

std::string
HGraph::GetStats() const {
    AnalyzerParam analyzer_param(allocator_);
    analyzer_param.topk = DEFAULT_TOPK;
    analyzer_param.base_sample_size = std::min(QUERY_SAMPLE_SIZE, this->total_count_.load());
    analyzer_param.search_params =
        fmt::format(R"({{"hgraph": {{"ef_search": {}}}}})", ef_construct_);
    auto analyzer = CreateAnalyzer(this, analyzer_param);
    JsonType stats = analyzer->GetStats();
    // Build-time cache hit-rate is a transient property of the
    // build_with_cache() path (taken only after ImportCache()), so it lives on
    // HGraph rather than in the post-hoc analyzer. A negative rate means this
    // index was not built from an imported cache.
    if (this->build_cache_hit_rate_ >= 0.0F) {
        stats["build_cache_hit_rate"].SetFloat(this->build_cache_hit_rate_);
        stats["build_cache_hit_nodes"].SetUint64(this->build_cache_hit_nodes_);
        stats["build_cache_missed_nodes"].SetUint64(this->build_cache_missed_nodes_);
    } else {
        stats["build_cache_hit_rate"]["skipped_reason"].SetString(
            "index was not built from an imported cache");
    }
    if (graph_type_ == GRAPH_TYPE_VALUE_PIPNN and cache_ != nullptr and cache_->pipnn != nullptr) {
        stats["pipnn_build"].SetJson(cache_->pipnn->GetBuildStats());
    }
    if (this->mci_cliques_ != nullptr) {
        const auto mci_stats = this->mci_cliques_->CollectStats(this->total_count_.load());
        stats["mci_has_index"].SetBool(mci_stats.has_index);
        stats["mci_add_candidate_reuse_count"].SetUint64(
            this->storage_state_->mci_add_candidate_reuse_count_.load(std::memory_order_relaxed));
        stats["mci_total_nodes"].SetInt(static_cast<int64_t>(mci_stats.total_nodes));
        stats["mci_covered_nodes"].SetInt(static_cast<int64_t>(mci_stats.covered_nodes));
        stats["mci_covered_node_ratio"].SetFloat(static_cast<float>(mci_stats.covered_node_ratio));
        stats["mci_base_clique_count"].SetInt(static_cast<int64_t>(mci_stats.base_clique_count));
        stats["mci_delta_clique_count"].SetInt(static_cast<int64_t>(mci_stats.delta_clique_count));
        stats["mci_total_clique_count"].SetInt(static_cast<int64_t>(mci_stats.total_clique_count));
        stats["mci_retired_clique_count"].SetInt(
            static_cast<int64_t>(mci_stats.retired_clique_count));
        stats["mci_inactive_node_count"].SetInt(
            static_cast<int64_t>(mci_stats.inactive_node_count));
        stats["mci_base_membership_count"].SetInt(
            static_cast<int64_t>(mci_stats.base_membership_count));
        stats["mci_delta_extra_membership_count"].SetInt(
            static_cast<int64_t>(mci_stats.delta_extra_membership_count));
        stats["mci_delta_clique_membership_count"].SetInt(
            static_cast<int64_t>(mci_stats.delta_clique_membership_count));
        stats["mci_total_membership_count"].SetInt(
            static_cast<int64_t>(mci_stats.total_membership_count));
        stats["mci_avg_membership_per_node"].SetFloat(
            static_cast<float>(mci_stats.avg_membership_per_node));
        stats["mci_avg_clique_size"].SetFloat(static_cast<float>(mci_stats.avg_clique_size));
        stats["mci_max_membership_per_node"].SetInt(
            static_cast<int64_t>(mci_stats.max_membership_per_node));
        stats["mci_max_clique_size"].SetInt(static_cast<int64_t>(mci_stats.max_clique_size));
        stats["mci_memory_usage"].SetInt(
            static_cast<int64_t>(this->mci_cliques_->GetMemoryUsage()));
    }
    return stats.Dump(4);
}

void
HGraph::init_resize_bit_and_reorder() {
    auto step_block_size = Options::Instance().block_size_limit();
    auto block_size_per_vector = this->basic_flatten_codes_->code_size_;
    block_size_per_vector =
        std::max(block_size_per_vector,
                 static_cast<uint32_t>(this->bottom_graph_->maximum_degree_ * sizeof(InnerIdType)));
    if (use_reorder_) {
        auto reorder_codes = this->get_reorder_codes();
        if (this->storage_state_->deduplicate_storage_ and
            GetCodeSlotPhysicalFlatten(reorder_codes) == reorder_codes) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "storage deduplication requires wrapped reorder codes");
        }
        block_size_per_vector = std::max(block_size_per_vector, reorder_codes->code_size_);
        reorder_ = std::make_shared<FlattenReorder>(reorder_codes, allocator_);
    }
    if (this->extra_infos_ != nullptr) {
        block_size_per_vector =
            std::max<int64_t>(block_size_per_vector, static_cast<uint32_t>(this->extra_info_size_));
    }
    auto increase_count = step_block_size / block_size_per_vector;
    this->resize_increase_count_bit_ = std::max(
        DEFAULT_RESIZE_BIT, static_cast<uint64_t>(log2(static_cast<double>(increase_count))));
}

void
HGraph::check_and_init_raw_vector(const FlattenInterfaceParamPtr& raw_vector_param,
                                  const IndexCommonParam& common_param,
                                  bool is_create_new) {
    if (raw_vector_param == nullptr) {
        return;
    }

    if (is_create_new) {
        raw_vector_ = FlattenInterface::MakeInstance(raw_vector_param, common_param);
    }

    if (basic_flatten_codes_->GetQuantizerName() != QUANTIZATION_TYPE_VALUE_FP32 and
        high_precise_codes_ == nullptr) {
        create_new_raw_vector_ = true;
        has_raw_vector_ = true;
        return;
    }
    if (basic_flatten_codes_->GetQuantizerName() != QUANTIZATION_TYPE_VALUE_FP32 and
        high_precise_codes_ != nullptr and
        high_precise_codes_->GetQuantizerName() != QUANTIZATION_TYPE_VALUE_FP32) {
        create_new_raw_vector_ = true;
        has_raw_vector_ = true;
        return;
    }

    auto io_type_name = raw_vector_param->io_parameter->GetTypeName();
    if (io_type_name != IO_TYPE_VALUE_BLOCK_MEMORY_IO and io_type_name != IO_TYPE_VALUE_MEMORY_IO) {
        create_new_raw_vector_ = true;
        has_raw_vector_ = true;
        return;
    }

    if (basic_flatten_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32) {
        raw_vector_ = basic_flatten_codes_;
        has_raw_vector_ = true;
        return;
    }

    if (high_precise_codes_ != nullptr and
        high_precise_codes_->GetQuantizerName() == QUANTIZATION_TYPE_VALUE_FP32) {
        raw_vector_ = high_precise_codes_;
        has_raw_vector_ = true;
        return;
    }
}

bool
HGraph::needs_add_storage_lock() const {
    return this->storage_state_->deduplicate_storage_ or create_new_raw_vector_ or
           (this->raw_vector_ == nullptr and dynamic_cast<const RaBitQSplitDataCellBase*>(
                                                 this->basic_flatten_codes_.get()) != nullptr);
}

bool
HGraph::UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update) {
    // Match Add's lock order. Keep independent raw rows stable through neighborhood
    // validation and commit, and protect both planes of a split overwrite.
    std::unique_lock<std::shared_mutex> storage_lock(this->storage_state_->storage_mutation_mutex_,
                                                     std::defer_lock);
    if (this->needs_add_storage_lock()) {
        storage_lock.lock();
        CHECK_ARGUMENT(
            not this->storage_state_->pipnn_initial_add_pending_.load(std::memory_order_acquire),
            "initial PiPNN Add failed after reserving IDs; recreate the index before updating "
            "vectors");
    }
    // Validation uses the pinned helper below to avoid locking this shared_mutex twice.
    auto ids_lock = pin_physical_ids();
    // check if id exists and get copied base data
    uint32_t inner_id = 0;
    {
        std::shared_lock label_lock(this->label_lookup_mutex_);
        inner_id = this->label_table_->GetIdByLabel(id);
    }

    if (is_rabitq_split()) {
        validate_split_input(new_base);
        CHECK_ARGUMENT(new_base->GetNumElements() == 1, "update requires one vector");
    }
    // the validation of the new vector
    void* new_base_vec = nullptr;
    uint64_t data_size = 0;
    get_vectors(data_type_, dim_, new_base, &new_base_vec, &data_size);

    if (not force_update) {
        // 1. check whether vectors are same
        Vector<int8_t> base_data(data_size, allocator_);
        GetVectorByInnerId(inner_id, (float*)base_data.data());
        float old_self_dist = distance_with_pinned_ids((float*)base_data.data(), id, true);
        float self_dist = distance_with_pinned_ids((float*)new_base_vec, id, true);
        // A small distance change is not proof that the raw vector is unchanged.
        if ((is_rabitq_split() or create_new_raw_vector_)
                ? std::memcmp(base_data.data(), new_base_vec, data_size) == 0
                : std::abs(old_self_dist - self_dist) < 1e-3) {
            return true;
        }

        // 2. check whether the neighborhood relationship is same
        Vector<InnerIdType> neighbors(allocator_);
        this->bottom_graph_->GetNeighbors(inner_id, neighbors);
        for (auto neighbor_inner_id : neighbors) {
            // don't compare with itself
            if (neighbor_inner_id == inner_id) {
                continue;
            }

            float neighbor_dist = 0;
            int64_t neighbor_label = 0;
            try {
                {
                    std::shared_lock label_lock(this->label_lookup_mutex_);
                    neighbor_label = this->label_table_->GetLabelById(neighbor_inner_id);
                }
                neighbor_dist = distance_with_pinned_ids(
                    static_cast<float*>(new_base_vec), neighbor_label, true);
            } catch (const VsagException& e) {
                // A removed neighbor keeps its graph slot but loses its label, so computing its
                // distance fails with INVALID_ARGUMENT. Skip exactly that case and rethrow the
                // rest (e.g. allocation failures).
                if (e.error_.type != ErrorType::INVALID_ARGUMENT) {
                    throw;
                }
                std::shared_lock label_lock(this->label_lookup_mutex_);
                if (this->label_table_->CheckLabel(neighbor_label)) {
                    throw;
                }
                continue;
            }
            if (neighbor_dist < self_dist) {
                return false;
            }
        }
    }

    if (this->storage_state_->deduplicate_storage_) {
        auto duplicate_tracker = this->bottom_graph_->GetDuplicateTracker();
        CHECK_ARGUMENT(duplicate_tracker != nullptr,
                       "deduplicate_storage update requires duplicate tracker");
        if (duplicate_tracker->GetGroupSize(inner_id) > 1) {
            throw VsagException(
                ErrorType::UNSUPPORTED_INDEX_OPERATION,
                "updating a member of a deduplicated vector group is not supported");
        }
    }

    // note that only modify vector need to obtain unique lock
    // and the lock has been obtained inside datacell
    std::shared_lock<std::shared_mutex> map_lock;
    if (this->storage_state_->deduplicate_storage_ &&
        !this->immutable_.load(std::memory_order_acquire)) {
        map_lock = this->storage_state_->AcquireReadLock(this->global_mutex_);
    }
    std::unique_lock<std::shared_mutex> codes_lock(this->persistent_codes_mutex_);
    bool update_status = basic_flatten_codes_->UpdateVector(new_base_vec, inner_id);
    if (has_precise_reorder()) {
        update_status = update_status && high_precise_codes_->UpdateVector(new_base_vec, inner_id);
    }
    // Shared raw storage was already updated through the base or reorder codes.
    if (update_status and create_new_raw_vector_) {
        update_status = raw_vector_->UpdateVector(new_base_vec, inner_id);
    }
    return update_status;
}

std::string
HGraph::AnalyzeIndexBySearch(const SearchRequest& request) {
    AnalyzerParam analyzer_param(allocator_);
    analyzer_param.topk = request.topk_;
    auto analyzer = CreateAnalyzer(this, analyzer_param);
    JsonType stats = analyzer->AnalyzeIndexBySearch(request);
    return stats.Dump(4);
}

void
HGraph::GetAttributeSetByInnerId(InnerIdType inner_id, AttributeSet* attr) const {
    this->attr_filter_index_->GetAttribute(0, inner_id, attr);
}

void
HGraph::cal_memory_usage() const {
    // Read the version before walking the components, so a mutation that lands mid-walk stays
    // unaccounted and simply forces one more recalculation on the next query.
    const auto version = this->memory_usage_version_.load(std::memory_order_acquire);
    auto memory = sizeof(HGraph) + sizeof(StorageState);
    memory += this->neighbors_mutex_->GetMemoryUsage();
    memory += this->pool_->GetMemoryUsage();
    memory += this->label_table_->GetMemoryUsage();
    memory += this->basic_flatten_codes_->GetMemoryUsage();
    if (this->storage_state_->code_slot_map_ != nullptr) {
        memory += this->storage_state_->code_slot_map_->GetMemoryUsage();
    }
    memory += this->bottom_graph_->GetMemoryUsage();
    for (const auto& graph : this->route_graphs_) {
        memory += graph->GetMemoryUsage();
    }
    if (has_precise_reorder()) {
        memory += this->high_precise_codes_->GetMemoryUsage();
    }

    if (this->extra_infos_ != nullptr and this->extra_info_size_ > 0) {
        memory += this->extra_infos_->GetMemoryUsage();
    }

    if (this->create_new_raw_vector_ and this->raw_vector_ != nullptr) {
        memory += raw_vector_->GetMemoryUsage();
    }
    if (this->mci_cliques_ != nullptr) {
        memory += this->mci_cliques_->GetMemoryUsage();
    }

    std::unique_lock lock(this->memory_usage_mutex_);
    // A concurrent walk that sampled a younger version may have published already; never
    // downgrade the accounting to an older snapshot.
    if (version < this->memory_usage_accounted_version_.load(std::memory_order_acquire)) {
        return;
    }
    this->current_memory_usage_.store(memory);
    this->memory_usage_accounted_version_.store(version, std::memory_order_release);
}

void
HGraph::mark_memory_usage_dirty() const {
    this->memory_usage_version_.fetch_add(1, std::memory_order_release);
}

uint64_t
HGraph::GetMemoryUsage() const {
    const bool stale = this->memory_usage_accounted_version_.load(std::memory_order_acquire) !=
                       this->memory_usage_version_.load(std::memory_order_acquire);
    if (not stale) {
        return InnerIndexInterface::GetMemoryUsage() +
               pipnn_cache_memory_.load(std::memory_order_acquire);
    }
    // The breakdown dereferences component containers that mutating paths replace or grow, and
    // those paths nest the locks in mutually incompatible orders: force_remove_one() takes
    // label_lookup_mutex_ and then global_mutex_ (hgraph_modify.cpp:268, :288), while
    // add_one_point()'s duplicate path and the fused UpdateId take global_mutex_ first. Waiting
    // here would deadlock against one of them, so the walk never waits: it takes the locks only
    // when they are free and otherwise reports the cached value. The counter is a statistic, so a
    // caller polling it during a mutation gets the previous value instead of a stall.
    std::shared_lock<std::shared_mutex> force_remove_lock(this->force_remove_mutex_,
                                                          std::defer_lock);
    std::shared_lock<std::shared_mutex> label_lock(this->label_lookup_mutex_, std::defer_lock);
    std::shared_lock<std::shared_mutex> global_lock(this->global_mutex_, std::defer_lock);
    const bool force_remove_needed =
        not this->immutable_.load(std::memory_order_acquire) and this->support_force_remove();
    if ((not force_remove_needed or force_remove_lock.try_lock()) and label_lock.try_lock() and
        global_lock.try_lock()) {
        // Readiness is only meaningful under the structural lock: resize(), Merge() and
        // SetImmutable() replace these pointers while holding global_mutex_ exclusively, so
        // comparing them with nullptr outside it would itself be a data race.
        if (this->neighbors_mutex_ != nullptr and this->pool_ != nullptr and
            this->label_table_ != nullptr and this->basic_flatten_codes_ != nullptr and
            this->bottom_graph_ != nullptr) {
            this->cal_memory_usage();
        }
    }
    return InnerIndexInterface::GetMemoryUsage() +
           pipnn_cache_memory_.load(std::memory_order_acquire);
}

}  // namespace vsag
