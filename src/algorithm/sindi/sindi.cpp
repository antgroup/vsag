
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

#include "sindi.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <shared_mutex>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "analyzer/analyzer.h"
#include "analyzer/sindi_analyzer.h"
#include "datacell/sparse_dmq_datacell.h"
#include "datacell/sparse_vector_datacell_parameter.h"
#include "impl/filter/filter_callback_limiter.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/searcher/sindi_cpu_timer.h"
#include "impl/searcher/sindi_parallel_search.h"
#include "index_feature_list.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "quantization/sparse_quantization/sparse_quantizer_parameter.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "sindi_maxscore.h"
#include "sindi_slots.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/tlv_section.h"
#include "utils/search_threshold.h"
#include "utils/timer.h"
#include "utils/util_functions.h"
#include "vsag/allocator.h"
#include "vsag/options.h"
#include "vsag_exception.h"

namespace vsag {
namespace {

// Approximate per mapped term: one reverse-map uint32_t plus one uint32_t->uint32_t map node.
constexpr uint64_t TERM_ID_MAPPER_ENTRY_MEMORY_BYTES = 54;
constexpr const char* SINDI_RERANK_FLAT_FORMAT_KEY = "sindi_rerank_flat_format";
constexpr int64_t SINDI_RERANK_FLAT_FORMAT_DATACELL = 2;
constexpr int64_t SINDI_RERANK_FLAT_FORMAT_DMQ = 3;
constexpr const char* SINDI_POSTING_LIST_FORMAT_VERSION_KEY = "sindi_posting_list_format_version";
constexpr int64_t SINDI_SORTED_POSTING_LIST_FORMAT_VERSION = 1;
bool
has_sorted_posting_lists(const JsonType& basic_info) {
    return basic_info.Contains(SINDI_POSTING_LIST_FORMAT_VERSION_KEY) and
           basic_info[SINDI_POSTING_LIST_FORMAT_VERSION_KEY].GetInt() >=
               SINDI_SORTED_POSTING_LIST_FORMAT_VERSION;
}

uint32_t
sparse_value_code_size(SparseValueQuantizationType type) {
    switch (type) {
        case SparseValueQuantizationType::FP32:
            return sizeof(float);
        case SparseValueQuantizationType::SQ8:
            return sizeof(uint8_t);
        case SparseValueQuantizationType::FP16:
            return sizeof(uint16_t);
        default:
            CHECK_ARGUMENT(false, "unknown sparse value quantization type");
    }
    return sizeof(float);
}

DatasetPtr
collect_heap_results(const DistHeapPtr& results, Allocator* allocator, const LabelTable& labels) {
    auto [result, dists, ids] =
        create_fast_dataset(static_cast<int64_t>(results->Size()), allocator);
    if (results->Empty()) {
        result->Dim(0)->NumElements(1);
        return result;
    }

    for (auto j = static_cast<int64_t>(results->Size() - 1); j >= 0; --j) {
        dists[j] = results->Top().first;
        ids[j] = labels.GetLabelById(results->Top().second);
        results->Pop();
    }
    return result;
}

FlattenInterfacePtr
create_rerank_flat(const IndexCommonParam& common_param,
                   const std::string& rerank_type,
                   uint32_t term_id_limit,
                   uint32_t dmq_shared_codebook_threshold) {
    if (rerank_type == SPARSE_RERANK_TYPE_DMQ8) {
        return std::make_shared<SparseDmqDataCell>(
            term_id_limit, common_param, dmq_shared_codebook_threshold);
    }
    auto rerank_param = std::make_shared<SparseVectorDataCellParameter>();
    rerank_param->io_parameter = std::make_shared<MemoryBlockIOParameter>();
    auto quantizer_param = std::make_shared<SparseQuantizerParameter>();
    if (rerank_type == SPARSE_RERANK_TYPE_FP16) {
        quantizer_param->value_type = SparseQuantizerValueType::FP16;
    }
    rerank_param->quantizer_parameter = quantizer_param;
    return FlattenInterface::MakeInstance(rerank_param, common_param);
}

void
deserialize_legacy_rerank_flat(StreamReader& reader,
                               const FlattenInterfacePtr& flat,
                               Allocator* allocator) {
    int64_t cur_element_count = 0;
    StreamReader::ReadObj(reader, cur_element_count);
    flat->Resize(cur_element_count);
    std::vector<uint32_t> ids;
    std::vector<float> vals;
    for (int64_t i = 0; i < cur_element_count; ++i) {
        uint32_t len = 0;
        StreamReader::ReadObj(reader, len);
        ids.resize(len);
        vals.resize(len);
        reader.Read(reinterpret_cast<char*>(ids.data()),
                    static_cast<uint64_t>(len) * sizeof(uint32_t));
        reader.Read(reinterpret_cast<char*>(vals.data()),
                    static_cast<uint64_t>(len) * sizeof(float));
        SparseVector vector;
        vector.len_ = len;
        vector.ids_ = ids.data();
        vector.vals_ = vals.data();
        flat->InsertVector(&vector, i);
    }
    LabelTable legacy_label_table(allocator);
    legacy_label_table.Deserialize(reader);
}

void
deserialize_rerank_flat(StreamReader& reader,
                        const FlattenInterfacePtr& flat,
                        Allocator* allocator,
                        bool has_datacell_format) {
    if (has_datacell_format) {
        flat->Deserialize(reader);
        return;
    }
    deserialize_legacy_rerank_flat(reader, flat, allocator);
}

bool
detect_datacell_rerank_flat(StreamReader& reader, int64_t cur_element_count) {
    if (reader.Length() < reader.GetCursor() + 4 * sizeof(uint32_t)) {
        return false;
    }

    uint32_t total_count = 0;
    uint32_t max_capacity = 0;
    uint32_t code_size = 0;
    uint32_t maybe_sentinel = 0;
    reader.PushSeek(reader.GetCursor());
    StreamReader::ReadObj(reader, total_count);
    StreamReader::ReadObj(reader, max_capacity);
    StreamReader::ReadObj(reader, code_size);
    StreamReader::ReadObj(reader, maybe_sentinel);
    reader.PopSeek();

    (void)max_capacity;
    (void)code_size;
    return total_count == static_cast<uint32_t>(cur_element_count) &&
           maybe_sentinel == std::numeric_limits<uint32_t>::max();
}

uint32_t
get_bits_for_term_id_limit(uint32_t term_id_limit) {
    if (term_id_limit <= 1) {
        return 1;
    }

    uint32_t max_value = term_id_limit;
    uint32_t bits = 0;
    do {
        ++bits;
        max_value >>= 1;
    } while (max_value > 0);
    return bits;
}

}  // namespace

ParamPtr
SINDI::CheckAndMappingExternalParam(const JsonType& external_param,
                                    const IndexCommonParam& common_param) {
    static const std::unordered_set<std::string> supported_keys = {
        SPARSE_TERM_ID_LIMIT,
        SPARSE_DOC_PRUNE_RATIO,
        SPARSE_TERM_PRUNE_RATIO,
        SPARSE_TERM_RETAIN_THRESHOLD,
        USE_REORDER_KEY,
        USE_QUANTIZATION,
        SPARSE_WINDOW_SIZE,
        SPARSE_AVG_DOC_TERM_LENGTH,
        SPARSE_DESERIALIZE_WITHOUT_FOOTER,
        SPARSE_DESERIALIZE_WITHOUT_BUFFER,
        SPARSE_REMAP_TERM_IDS,
        SPARSE_RERANK_TYPE,
        SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD,
        SPARSE_IMMUTABLE,
        SINDI_HARD_REMOVE,
    };
    for (const auto& [key, value] : external_param.GetInnerJson()->items()) {
        (void)value;
        CHECK_ARGUMENT(supported_keys.find(key) != supported_keys.end(),
                       fmt::format("invalid config param: {}", key));
    }
    // SINDI does not serialize extra-info records, so accepting them would silently drop them on
    // the next save.
    CHECK_ARGUMENT(common_param.extra_info_size_ == 0,
                   "sindi does not support extra_info_size > 0; use sindi_v2 instead");
    auto ptr = std::make_shared<SINDIParameter>();
    ptr->FromJson(external_param);
    return ptr;
}

SINDI::SINDI(const SINDIParameterPtr& param, const IndexCommonParam& common_param)
    : InnerIndexInterface(param, common_param),
      term_id_limit_(param->term_id_limit),
      window_size_(param->window_size),
      use_reorder_(param->use_reorder),
      build_term_prune_ratio_(param->term_prune_ratio),
      build_term_retain_threshold_(param->term_retain_threshold),
      doc_prune_ratio_(param->doc_prune_ratio),
      sparse_value_quant_type_(param->sparse_value_quant_type),
      rerank_type_(param->rerank_type),
      dmq_shared_codebook_threshold_(param->dmq_shared_codebook_threshold),
      metadata_filter_(common_param.allocator_.get()),
      deserialize_without_footer_(param->deserialize_without_footer),
      deserialize_without_buffer_(param->deserialize_without_buffer),
      quantization_params_(std::make_shared<QuantizationParams>()),
      avg_doc_term_length_(param->avg_doc_term_length),
      remap_term_ids_(param->remap_term_ids),
      immutable_enabled_(param->immutable) {
    if (param->enable_hard_remove) {
        slots_ = std::make_shared<SindiSlots>(*param, common_param);
    }
    if (immutable_enabled_) {
        immutable_term_datacell_ =
            std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                         window_size_,
                                                         remap_term_ids_,
                                                         sparse_value_quant_type_,
                                                         quantization_params_,
                                                         allocator_);
        term_datacell_ = immutable_term_datacell_;
    } else {
        mutable_term_datacell_ =
            std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                       window_size_,
                                                       allocator_,
                                                       sparse_value_quant_type_,
                                                       quantization_params_);
        term_datacell_ = mutable_term_datacell_;
    }
    if (remap_term_ids_) {
        term_id_mapper_ =
            std::make_shared<TermIdMapper>(term_id_limit_, common_param.allocator_.get());
    }
    if (use_reorder_) {
        uint32_t rerank_term_id_limit =
            remap_term_ids_ ? std::numeric_limits<uint32_t>::max() : term_id_limit_;
        rerank_flat_ = create_rerank_flat(
            common_param, rerank_type_, rerank_term_id_limit, param->dmq_shared_codebook_threshold);
    }
}

constexpr int64_t K_ANALYZE_DEFAULT_TOPK = 10;
constexpr uint64_t K_ANALYZE_BASE_SAMPLE_SIZE = 10;

std::unordered_map<std::string, uint64_t>
SINDI::GetMemoryUsageDetail() const {
    std::shared_lock rlock(this->global_mutex_);
    if (slots_) {
        return {{"slot_storage", slots_->MemoryUsage()},
                {"postings", term_datacell_->GetMemoryUsage()}};
    }
    if (rerank_type_ != SPARSE_RERANK_TYPE_DMQ8 || rerank_flat_ == nullptr) {
        return {};
    }

    return {{"rerank_backend", rerank_flat_->GetMemoryUsage()}};
}

std::string
SINDI::GetStats() const {
    if (slots_) {
        std::shared_lock lock(global_mutex_);
        JsonType stats;
        stats["total_count"].SetInt64(cur_element_count_.load());
        stats["live_count"].SetInt64(GetNumElements());
        stats["deleted_count"].SetInt64(GetNumberRemoved());
        stats["free_count"].SetInt64(static_cast<int64_t>(slots_->free_ids.size()));
        return stats.Dump();
    }
    if (GetNumElements() == 0) {
        JsonType stats;
        stats["total_count"].SetInt64(0);
        stats["live_count"].SetInt64(0);
        stats["deleted_count"].SetInt64(GetNumberRemoved());
        stats["_analysis"]["skipped"]["structure"].SetString("index is empty");
        AddAnalysisMetadata(stats, GetName(), "stats", "partial");
        return stats.Dump(4);
    }
    AnalyzerParam analyzer_param(allocator_);
    analyzer_param.topk = K_ANALYZE_DEFAULT_TOPK;
    analyzer_param.base_sample_size =
        std::min<uint64_t>(K_ANALYZE_BASE_SAMPLE_SIZE, cur_element_count_);
    analyzer_param.search_params =
        R"({"sindi": {"query_prune_ratio": 0, "term_prune_ratio": 0, "n_candidate": 500}})";
    auto analyzer = CreateAnalyzer(analyzer_param);
    JsonType stats = analyzer->GetStats();
    AddAnalysisMetadata(stats, GetName(), "stats", "complete");
    return stats.Dump(4);
}

AnalyzerBasePtr
SINDI::CreateAnalyzer(const AnalyzerParam& param) const {
    return std::make_shared<SINDIAnalyzer>(this, param);
}

std::string
SINDI::AnalyzeIndexBySearch(const SearchRequest& request) {
    if (slots_) {
        if (request.query_ == nullptr) {
            return GetStats();
        }
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "SINDI slot indexes do not support dense-row search analysis");
    }
    // Preserve the legacy null-query fallback to stats analysis for SINDI callers.
    // Query-driven analysis still validates top-k and handles empty indexes explicitly.
    if (request.query_ != nullptr) {
        CHECK_ARGUMENT(request.topk_ > 0, "analysis topk must be greater than 0");
        if (GetNumElements() == 0) {
            JsonType stats;
            stats["_analysis"]["skipped"]["search"].SetString("index is empty");
            AddAnalysisMetadata(stats,
                                GetName(),
                                "search",
                                "not_applicable",
                                request.query_->GetNumElements(),
                                request.topk_);
            return stats.Dump(4);
        }
    }
    AnalyzerParam analyzer_param(allocator_);
    analyzer_param.topk = request.query_ == nullptr ? K_ANALYZE_DEFAULT_TOPK : request.topk_;
    analyzer_param.base_sample_size =
        std::min<uint64_t>(K_ANALYZE_BASE_SAMPLE_SIZE, cur_element_count_);
    analyzer_param.search_params = request.params_str_;
    auto analyzer = CreateAnalyzer(analyzer_param);
    JsonType stats =
        request.query_ == nullptr ? analyzer->GetStats() : analyzer->AnalyzeIndexBySearch(request);
    AddAnalysisMetadata(stats,
                        GetName(),
                        request.query_ == nullptr ? "stats" : "search",
                        "complete",
                        request.query_ == nullptr ? 0 : request.query_->GetNumElements(),
                        request.topk_);
    return stats.Dump(4);
}

SparseVector
SINDI::sort_and_prune_sparse_vector_for_build(const SparseVector& input,
                                              Vector<std::pair<uint32_t, float>>& sorted_terms,
                                              Vector<uint32_t>& pruned_ids,
                                              Vector<float>& pruned_vals) const {
    if (not remap_term_ids_) {
        for (uint32_t index = 0; index < input.len_; ++index) {
            CHECK_ARGUMENT(
                input.ids_[index] <= term_id_limit_,
                fmt::format("term id of sparse vector {} is greater than term id limit {}",
                            input.ids_[index],
                            term_id_limit_));
        }
    }

    if (doc_prune_ratio_ == 0.0F) {
        return input;
    }

    sorted_terms.clear();
    sorted_terms.reserve(input.len_);
    for (uint32_t index = 0; index < input.len_; ++index) {
        float val = input.vals_[index];
        if (data_type_ == DataTypes::DATA_TYPE_FP16) {
            val = generic::FP16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[index]);
        } else if (data_type_ == DataTypes::DATA_TYPE_BF16) {
            val = generic::BF16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[index]);
        }
        sorted_terms.emplace_back(input.ids_[index], val);
    }
    std::sort(sorted_terms.begin(), sorted_terms.end(), [](const auto& lhs, const auto& rhs) {
        if (lhs.second != rhs.second) {
            return lhs.second > rhs.second;
        }
        return lhs.first < rhs.first;
    });

    auto retained_count = static_cast<uint32_t>(sorted_terms.size());
    if (sorted_terms.size() > 1) {
        float total_mass = 0.0F;
        for (const auto& [_, value] : sorted_terms) {
            total_mass += value;
        }
        const float retained_mass = total_mass * (1.0F - doc_prune_ratio_);
        float current_mass = 0.0F;
        retained_count = 0;
        while (current_mass < retained_mass && retained_count < sorted_terms.size()) {
            current_mass += sorted_terms[retained_count].second;
            ++retained_count;
        }
    }

    pruned_ids.resize(retained_count);
    pruned_vals.resize(retained_count);
    for (uint32_t index = 0; index < retained_count; ++index) {
        pruned_ids[index] = sorted_terms[index].first;
        pruned_vals[index] = sorted_terms[index].second;
    }
    return {retained_count, pruned_ids.data(), pruned_vals.data()};
}

void
SINDI::init_quantization_params_from_vectors(const DatasetPtr& base) {
    float min_val = std::numeric_limits<float>::max();
    float max_val = std::numeric_limits<float>::lowest();
    bool has_value = false;
    const auto* sparse_vectors = base->GetSparseVectors();
    for (int64_t document = 0; document < base->GetNumElements(); ++document) {
        const auto& sparse_vector = sparse_vectors[document];
        for (uint32_t term = 0; term < sparse_vector.len_; ++term) {
            float val = sparse_vector.vals_[term];
            if (data_type_ == DataTypes::DATA_TYPE_FP16) {
                val = generic::FP16ToFloat(
                    reinterpret_cast<const uint16_t*>(sparse_vector.vals_)[term]);
            } else if (data_type_ == DataTypes::DATA_TYPE_BF16) {
                val = generic::BF16ToFloat(
                    reinterpret_cast<const uint16_t*>(sparse_vector.vals_)[term]);
            }
            min_val = std::min(min_val, val);
            max_val = std::max(max_val, val);
            has_value = true;
        }
    }
    if (not has_value) {
        min_val = 0.0F;
        max_val = 0.0F;
    }
    quantization_params_->min_val = min_val;
    quantization_params_->max_val = max_val;
    quantization_params_->diff = max_val - min_val;
    if (quantization_params_->diff < 1e-6F) {
        quantization_params_->diff = 1.0F;
    }
}

std::vector<int64_t>
SINDI::Add(const DatasetPtr& base) {
    if (slots_) {
        SindiSlots::SearchScope::CheckWrite(slots_.get());
        std::unique_lock pin(slot_mutex_);
        std::unique_lock lock(global_mutex_);
        std::unique_lock labels(label_lookup_mutex_);
        return add_slots(base, false);
    }
    std::scoped_lock wlock(this->global_mutex_);
    CHECK_ARGUMENT(not immutable_enabled_, "immutable SINDI runtime does not support Add");
    if (rerank_type_ == SPARSE_RERANK_TYPE_DMQ8 and
        cur_element_count_.load(std::memory_order_relaxed) != 0) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "SINDI DMQ rerank does not support incremental Add");
    }
    const auto previous_window_count = mutable_term_datacell_->GetWindowCount();
    auto failed_ids = this->add(base, true);
    if (mutable_term_datacell_->GetWindowCount() != previous_window_count or
        metadata_filter_.HasTimeMetadata()) {
        this->cal_memory_usage();
    }
    return failed_ids;
}

std::vector<int64_t>
SINDI::add(const DatasetPtr& base, bool sort_affected_windows) {
    CHECK_ARGUMENT(mutable_term_datacell_ != nullptr, "mutable SINDI data cell is not initialized");
    std::vector<int64_t> failed_ids;

    auto data_num = base->GetNumElements();
    CHECK_ARGUMENT(data_num > 0, "data_num is zero when add vectors");
    const auto current_element_count = cur_element_count_.load(std::memory_order_relaxed);
    auto metadata_build = metadata_filter_.PrepareBuild(base, current_element_count, window_size_);
    const auto first_inner_id = static_cast<uint32_t>(current_element_count);

    const auto* sparse_vectors = base->GetSparseVectors();
    const auto* ids = base->GetIds();
    const auto* extra_info = base->GetExtraInfos();
    const auto extra_info_size = base->GetExtraInfoSize();

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8 && cur_element_count_ == 0) {
        this->init_quantization_params_from_vectors(base);
    }

    // add process
    Vector<std::pair<uint32_t, float>> sorted_terms(allocator_);
    Vector<uint32_t> pruned_ids(allocator_);
    Vector<float> pruned_vals(allocator_);
    Vector<uint32_t> remapped_ids(allocator_);
    const auto first_affected_window = cur_element_count_ / window_size_;
    // This remains -1 when every input vector is rejected, so post-insert loops are no-ops.
    int64_t last_affected_window = -1;
    std::vector<SparseVector> rerank_vectors;
    if (use_reorder_) {
        rerank_vectors.reserve(data_num);
    }
    for (int64_t position = 0; position < data_num; ++position) {
        const auto i =
            metadata_build.Enabled()
                ? static_cast<int64_t>(metadata_build.SourceIndex(static_cast<uint32_t>(position)))
                : position;
        const auto& sparse_vector = sparse_vectors[i];
        if (label_table_->CheckLabel(ids[i])) {
            failed_ids.push_back(ids[i]);
            logger::warn("id ({}) already exists", ids[i]);
            continue;
        }
        if (sparse_vector.len_ <= 0) {
            failed_ids.push_back(ids[i]);
            logger::warn(
                "sparse_vector.len_ ({}) is invalid for id ({})", sparse_vector.len_, ids[i]);
            continue;
        }

        try {
            const auto pruned = this->sort_and_prune_sparse_vector_for_build(
                sparse_vector, sorted_terms, pruned_ids, pruned_vals);
            if (remap_term_ids_) {
                auto remapped = remap_sparse_vector_for_build(pruned, remapped_ids);
                mutable_term_datacell_->InsertVector(remapped, cur_element_count_);
            } else {
                mutable_term_datacell_->InsertVector(pruned, cur_element_count_);
            }
        } catch (const std::runtime_error& e) {
            failed_ids.push_back(ids[i]);
            logger::warn("runtime error: {}", e.what());
            continue;
        } catch (const VsagException& e) {
            failed_ids.push_back(ids[i]);
            logger::warn("vsag exception: {}", e.what());
            continue;
        } catch (const std::bad_alloc& e) {
            logger::warn("memory allocation failed: {}", e.what());
            throw;
        }

        label_table_->Insert(cur_element_count_, ids[i]);  // todo(zxy): check id exists

        if (extra_info_size > 0) {
            extra_infos_->InsertExtraInfo(extra_info + i * extra_info_size, cur_element_count_);
        }

        if (use_reorder_) {
            rerank_vectors.push_back(sparse_vectors[i]);
        }
        metadata_build.RecordSuccess(static_cast<uint32_t>(position));
        last_affected_window = cur_element_count_ / window_size_;
        cur_element_count_++;
    }
    if (not rerank_vectors.empty()) {
        rerank_flat_->BatchInsertVector(rerank_vectors.data(),
                                        static_cast<InnerIdType>(rerank_vectors.size()));
    }
    metadata_filter_.CommitBuild(std::move(metadata_build),
                                 first_inner_id,
                                 static_cast<uint32_t>(cur_element_count_.load()));
    if (sort_affected_windows) {
        for (int64_t window = first_affected_window; window <= last_affected_window; ++window) {
            mutable_term_datacell_->SortByValue(static_cast<uint32_t>(window));
        }
    }
    return failed_ids;
}

std::vector<int64_t>
SINDI::Build(const DatasetPtr& base) {
    if (slots_) {
        SindiSlots::SearchScope::CheckWrite(slots_.get());
        std::unique_lock pin(slot_mutex_);
        std::unique_lock lock(global_mutex_);
        std::unique_lock labels(label_lookup_mutex_);
        return add_slots(base, true);
    }
    if (immutable_enabled_) {
        return this->build_immutable(base);
    }
    std::scoped_lock wlock(this->global_mutex_);
    CHECK_ARGUMENT(base->GetNumElements() > 0, "data_num is zero when add vectors");
    auto failed_ids = this->add(base, false);
    mutable_term_datacell_->PruneTerms(build_term_prune_ratio_, build_term_retain_threshold_);
    mutable_term_datacell_->Finalize();
    this->cal_memory_usage();
    return failed_ids;
}

std::vector<int64_t>
SINDI::build_immutable(const DatasetPtr& base) {
    std::scoped_lock wlock(this->global_mutex_);
    CHECK_ARGUMENT(immutable_enabled_, "mutable SINDI cannot use immutable build");
    CHECK_ARGUMENT(not immutable_build_started_, "immutable SINDI has already been built");

    const auto data_num = base->GetNumElements();
    CHECK_ARGUMENT(data_num > 0, "data_num is zero when build immutable SINDI");
    const auto* sparse_vectors = base->GetSparseVectors();
    const auto* ids = base->GetIds();
    const auto* extra_info = base->GetExtraInfos();
    const auto extra_info_size = base->GetExtraInfoSize();
    auto metadata_build = metadata_filter_.PrepareBuild(base, 0, window_size_);

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        this->init_quantization_params_from_vectors(base);
    }

    CHECK_ARGUMENT(immutable_term_datacell_ != nullptr,
                   "immutable SINDI data cell is not initialized");
    immutable_build_started_ = true;
    immutable_term_datacell_->Reserve(align_up(data_num, window_size_) / window_size_);

    std::vector<int64_t> failed_ids;
    Vector<std::pair<uint32_t, float>> sorted_terms(allocator_);
    Vector<uint32_t> pruned_ids(allocator_);
    Vector<float> pruned_vals(allocator_);
    Vector<uint32_t> remapped_ids(allocator_);
    std::vector<SparseVector> rerank_vectors;
    auto mutable_term_datacell = std::make_shared<MutableSindiTermDataCell>(
        term_id_limit_, window_size_, allocator_, sparse_value_quant_type_, quantization_params_);
    auto flush_staging_window = [&]() {
        mutable_term_datacell->PruneTerms(build_term_prune_ratio_,
                                          build_term_retain_threshold_,
                                          align_up(data_num, window_size_) / window_size_);
        mutable_term_datacell->SortByValue(0);
        immutable_term_datacell_->AppendWindow(mutable_term_datacell->GetWindow(0));
        mutable_term_datacell = std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                                           window_size_,
                                                                           allocator_,
                                                                           sparse_value_quant_type_,
                                                                           quantization_params_);
    };
    if (use_reorder_) {
        rerank_vectors.reserve(data_num);
    }
    for (int64_t position = 0; position < data_num; ++position) {
        const auto i =
            metadata_build.Enabled()
                ? static_cast<int64_t>(metadata_build.SourceIndex(static_cast<uint32_t>(position)))
                : position;
        const auto& sparse_vector = sparse_vectors[i];
        if (label_table_->CheckLabel(ids[i])) {
            failed_ids.push_back(ids[i]);
            logger::warn("id ({}) already exists", ids[i]);
            continue;
        }
        if (sparse_vector.len_ <= 0) {
            failed_ids.push_back(ids[i]);
            logger::warn(
                "sparse_vector.len_ ({}) is invalid for id ({})", sparse_vector.len_, ids[i]);
            continue;
        }

        try {
            const auto local_id = static_cast<uint32_t>(cur_element_count_ % window_size_);
            const auto pruned = this->sort_and_prune_sparse_vector_for_build(
                sparse_vector, sorted_terms, pruned_ids, pruned_vals);
            if (remap_term_ids_) {
                const auto remapped = remap_sparse_vector_for_build(pruned, remapped_ids);
                mutable_term_datacell->InsertVector(remapped, local_id);
            } else {
                mutable_term_datacell->InsertVector(pruned, local_id);
            }
        } catch (const std::runtime_error& e) {
            failed_ids.push_back(ids[i]);
            logger::warn("runtime error: {}", e.what());
            continue;
        } catch (const VsagException& e) {
            failed_ids.push_back(ids[i]);
            logger::warn("vsag exception: {}", e.what());
            continue;
        } catch (const std::bad_alloc& e) {
            logger::warn("memory allocation failed: {}", e.what());
            throw;
        }

        label_table_->Insert(cur_element_count_, ids[i]);
        if (extra_info_size > 0) {
            extra_infos_->InsertExtraInfo(extra_info + i * extra_info_size, cur_element_count_);
        }
        if (use_reorder_) {
            rerank_vectors.push_back(sparse_vectors[i]);
        }
        metadata_build.RecordSuccess(static_cast<uint32_t>(position));
        ++cur_element_count_;

        if (cur_element_count_ % window_size_ == 0) {
            flush_staging_window();
        }
    }
    if (mutable_term_datacell->total_count_ > 0) {
        flush_staging_window();
    }
    if (not rerank_vectors.empty()) {
        rerank_flat_->BatchInsertVector(rerank_vectors.data(),
                                        static_cast<InnerIdType>(rerank_vectors.size()));
    }
    metadata_filter_.CommitBuild(
        std::move(metadata_build), 0, static_cast<uint32_t>(cur_element_count_.load()));
    this->cal_memory_usage();
    return failed_ids;
}

bool
SINDI::UpdateVector(int64_t id, const DatasetPtr& new_base, bool force_update) {
    std::shared_lock pin(slot_mutex_);
    // Note:
    // 1. we only check whether the old vector is a subset of the new vector
    // 2. we do not actually update the vector
    if (rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "SINDI DMQ rerank does not support UpdateVector");
    }
    CHECK_ARGUMENT(new_base != nullptr, "new base dataset is nullptr");
    CHECK_ARGUMENT(new_base->GetNumElements() == 1, "num of new base should be 1");
    CHECK_ARGUMENT(new_base->GetSparseVectors() != nullptr, "new base sparse vectors is nullptr");
    uint32_t inner_id;
    {
        std::shared_lock rlock(this->global_mutex_);
        inner_id = this->label_table_->GetIdByLabel(id);
    }
    const auto& new_sv = *new_base->GetSparseVectors();
    auto check_and_cleanup = [this, inner_id, &new_sv](auto&& get_sparse_vector) -> bool {
        SparseVector old_sv;
        get_sparse_vector(inner_id, &old_sv, this->allocator_);
        bool ret = false;
        if (rerank_type_ == SPARSE_RERANK_TYPE_FP16) {
            Vector<float> rounded_values(new_sv.len_, allocator_);
            for (uint32_t i = 0; i < new_sv.len_; ++i) {
                rounded_values[i] = generic::FP16ToFloat(generic::FloatToFP16(new_sv.vals_[i]));
            }
            SparseVector rounded_new_sv{new_sv.len_, new_sv.ids_, rounded_values.data()};
            ret = is_subset_of_sparse_vector(old_sv, rounded_new_sv);
        } else {
            ret = is_subset_of_sparse_vector(old_sv, new_sv);
        }

        this->allocator_->Deallocate(old_sv.vals_);
        this->allocator_->Deallocate(old_sv.ids_);
        return ret;
    };

    if (use_reorder_) {
        if (not check_and_cleanup(
                [this](InnerIdType inner_id, SparseVector* data, Allocator* allocator) {
                    read_rerank(inner_id, data, allocator);
                })) {
            return false;
        }
    }

    return check_and_cleanup(
        [this](InnerIdType inner_id, SparseVector* data, Allocator* allocator) {
            this->GetSparseVectorByInnerId(inner_id, data, allocator);
        });
}

DatasetPtr
SINDI::KnnSearch(const DatasetPtr& query,
                 int64_t k,
                 const std::string& parameters,
                 const FilterPtr& filter) const {
    return KnnSearch(query, k, parameters, filter, allocator_);
}

DatasetPtr
SINDI::KnnSearch(const DatasetPtr& query,
                 int64_t k,
                 const std::string& parameters,
                 const FilterPtr& filter,
                 vsag::Allocator* allocator) const {
    return knn_search_impl(
        query, k, parameters, filter, allocator, SindiParallelState::Clock::now());
}

DatasetPtr
SINDI::knn_search_impl(const DatasetPtr& query,
                       int64_t k,
                       const std::string& parameters,
                       const FilterPtr& filter,
                       Allocator* allocator,
                       std::chrono::steady_clock::time_point entered) const {
    SindiSlots::SearchScope scope(slots_.get());
    std::shared_lock rlock(this->global_mutex_);

    const auto* sparse_vectors = query->GetSparseVectors();
    CHECK_ARGUMENT(query->GetNumElements() == 1, "num of query should be 1");
    auto sparse_query = sparse_vectors[0];
    CHECK_ARGUMENT(
        sparse_query.len_ > 0,
        fmt::format("query->GetSparseVectors()->len_ ({}) is invalid", sparse_query.len_));

    // search parameter
    SINDISearchParameter search_param;
    const auto search_json = JsonType::Parse(parameters);
    search_param.FromJson(search_json);
    if (search_param.use_maxscore) {
        const bool valid_k =
            k > 0 and k <= std::numeric_limits<int64_t>::max() / SPARSE_AMPLIFICATION_FACTOR;
        CHECK_ARGUMENT(valid_k, "invalid SINDI MaxScore k");
        // Validate every original weight before remapping can drop unknown terms.
        // Keep the input contract independent of remapping and never read packed halves as floats.
        const bool float_weights =
            data_type_ == DataTypes::DATA_TYPE_SPARSE or data_type_ == DataTypes::DATA_TYPE_FLOAT;
        CHECK_ARGUMENT(float_weights, "SINDI MaxScore requires FP32 query weights");
        for (uint32_t i = 0; i < sparse_query.len_; ++i) {
            const auto weight = sparse_query.vals_[i];
            const bool valid_weight = std::isfinite(weight) and weight >= 0;
            CHECK_ARGUMENT(valid_weight,
                           "SINDI MaxScore requires finite nonnegative query weights");
        }
    }
    const auto requested_slots = search_param.window_parallelism;
    const bool serial_fallback = requested_slots > 1 and search_resources_ == nullptr;
    std::unique_ptr<ConcurrentFilterLease> serial_filter_lease;
    FilterPtr effective_filter = filter;
    if (serial_fallback) {
        // Reuse the original serial path, including its global candidate heap,
        // timer and callback budget. Do not enter the partition executor.
        search_param.window_parallelism = 1;
        if (const auto* provider = dynamic_cast<const ConcurrentFilterProvider*>(filter.get())) {
            serial_filter_lease = provider->TryLease(1);
            const bool valid_serial_filter_lease =
                serial_filter_lease != nullptr and serial_filter_lease->evaluators.size() == 1 and
                serial_filter_lease->evaluators.front() != nullptr;
            CHECK_ARGUMENT(valid_serial_filter_lease, "SINDI serial filter resources unavailable");
            effective_filter = serial_filter_lease->evaluators.front();
        }
    }
    SindiCpuTime caller_cpu;
    SindiCpuTimer cpu_timer(search_param.profile_cpu, caller_cpu);
    std::unique_ptr<SindiParallelState> parallel;
    if (search_param.window_parallelism > 1) {
        CHECK_ARGUMENT(immutable_term_datacell_ != nullptr,
                       "SINDI parallel search requires an immutable in-memory datacell");
        parallel = std::make_unique<SindiParallelState>();
        parallel->resources = search_resources_;
        parallel->user_filter = filter;
        parallel->ratio = search_param.parallel_n_candidate_ratio;
        parallel->requested = search_param.window_parallelism;
        parallel->callback_limit = search_param.filter_callback_limit;
        parallel->profile_cpu = search_param.profile_cpu;
        if (search_param.enable_time_record) {
            const auto available = std::chrono::duration<double, std::milli>(
                                       SindiParallelState::Clock::time_point::max() - entered)
                                       .count();
            if (search_param.timeout_ms <= 0) {
                parallel->deadline = entered;
            } else if (search_param.timeout_ms < available) {
                parallel->deadline =
                    entered +
                    std::chrono::duration_cast<SindiParallelState::Clock::duration>(
                        std::chrono::duration<double, std::milli>(search_param.timeout_ms));
            }
        }
    }
    const auto threshold = ParseSearchThreshold(parameters);
    CHECK_ARGUMENT(search_param.n_candidate <= SPARSE_AMPLIFICATION_FACTOR * k,
                   fmt::format("n_candidate ({}) should be less than {} * k ({})",
                               search_param.n_candidate,
                               AMPLIFICATION_FACTOR,
                               k));
    InnerSearchParam inner_param;
    inner_param.ef = std::max(static_cast<int64_t>(search_param.n_candidate), k);
    inner_param.topk = threshold.has_value() ? static_cast<int64_t>(inner_param.ef) : k;
    inner_param.distance_threshold = threshold;
    inner_param.enable_reorder = use_reorder_;
    if (search_param.enable_time_record and search_param.window_parallelism == 1) {
        inner_param.time_cost = std::make_shared<Timer>();
        inner_param.time_cost->SetThreshold(search_param.timeout_ms);
    }

    auto filter_callback_remaining =
        parallel == nullptr and effective_filter != nullptr and
                search_param.filter_callback_limit > 0
            ? std::make_shared<uint64_t>(search_param.filter_callback_limit)
            : nullptr;
    const uint64_t* filter_callback_remaining_ptr = filter_callback_remaining.get();
    inner_param.is_inner_id_allowed = this->slot_filter(
        create_filter_callback_limiter(effective_filter, filter_callback_remaining));

    SearchStatistics statistics;
    auto* statistics_ptr = &statistics;
    const auto annotate = [&](const DatasetPtr& result) {
        if (parallel and SindiParallelState::Clock::now() >= parallel->deadline) {
            throw VsagException(ErrorType::INTERNAL_ERROR,
                                "SINDI deadline exceeded before result publication");
        }
        cpu_timer.Stop();
        result->Statistics(SindiExecutionStatistics(statistics.ToJson(),
                                                    parallel.get(),
                                                    caller_cpu,
                                                    search_param.profile_cpu,
                                                    requested_slots));
    };
    const auto metadata_route = metadata_filter_.Classify(query, window_size_);
    if (metadata_route.kind == SindiHostRouteKind::EMPTY) {
        auto result = make_empty_result();
        if (parallel) {
            parallel->plan =
                SindiParallelPlan::Make(0, inner_param.ef, parallel->ratio, inner_param.topk);
        }
        annotate(result);
        return result;
    }
    metadata_filter_.ApplyFilter(metadata_route, inner_param.is_inner_id_allowed);
    if (parallel) {
        parallel->map_filter = [this, &metadata_route](const FilterPtr& evaluator) {
            auto mapped = this->slot_filter(evaluator);
            metadata_filter_.ApplyFilter(metadata_route, mapped);
            return mapped;
        };
    }
    SparseVector effective_query = sparse_query;
    Vector<uint32_t> tmp_ids(allocator);
    Vector<float> tmp_vals(allocator);
    if (remap_term_ids_) {
        effective_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
        if (effective_query.len_ == 0) {
            auto result = make_empty_result();
            if (parallel) {
                parallel->plan =
                    SindiParallelPlan::Make(0, inner_param.ef, parallel->ratio, inner_param.topk);
            }
            annotate(result);
            return result;
        }
    }

    auto computer = std::make_shared<SparseTermComputer>(
        effective_query, search_param, allocator_, term_datacell_->GetWindowCount());
    const SparseVector* rerank_query = (remap_term_ids_ && use_reorder_) ? &sparse_query : nullptr;
    auto result = search_impl<KNN_SEARCH>(computer,
                                          inner_param,
                                          allocator,
                                          UseTermListsHeapInsert(search_param, threshold),
                                          rerank_query,
                                          nullptr,
                                          statistics_ptr,
                                          filter_callback_remaining_ptr,
                                          metadata_route,
                                          parallel.get(),
                                          search_param.use_maxscore);
    annotate(result);
    return FilterDatasetByThreshold(result, threshold, allocator, k);
}

template <InnerSearchMode mode>
DatasetPtr
SINDI::search_impl(const SparseTermComputerPtr& computer,
                   const InnerSearchParam& inner_param,
                   Allocator* allocator,
                   bool use_term_lists_heap_insert,
                   const SparseVector* original_query,
                   ReasoningContext* reasoning_ctx,
                   SearchStatistics* statistics,
                   const uint64_t* filter_callback_remaining,
                   const SindiMetadataSearchRoute& metadata_route,
                   SindiParallelState* parallel,
                   bool use_maxscore) const {
    auto* search_allocator = allocator != nullptr ? allocator : allocator_;
    // computer and heap
    MaxHeap heap(CompareByFirst{use_maxscore}, search_allocator);
    int64_t k = 0;

    if constexpr (mode == KNN_SEARCH) {
        k = inner_param.topk;
    }

    // window iteration
    auto filter = inner_param.is_inner_id_allowed;
    auto [min_window_id, max_window_id] = this->get_min_max_window_id(filter);
    SindiMetadataFilter::ApplyWindowRoute(
        metadata_route, window_size_, min_window_id, max_window_id);
    auto selected_buckets = reasoning_ctx != nullptr
                                ? std::make_unique<Vector<BucketIdType>>(search_allocator)
                                : nullptr;
    if (use_maxscore) {
        SindiMaxScore scorer(window_size_, sparse_value_quant_type_, search_allocator);
        for (auto cur = min_window_id; cur <= max_window_id; ++cur) {
            cur = metadata_filter_.NextMatchingWindow(
                metadata_route, window_size_, cur, max_window_id);
            if (cur > max_window_id) {
                break;
            }
            if (scorer.SearchWindow(static_cast<uint32_t>(cur),
                                    mutable_term_datacell_.get(),
                                    immutable_term_datacell_.get(),
                                    computer->raw_query_,
                                    inner_param,
                                    heap,
                                    filter_callback_remaining)) {
                break;
            }
            if (inner_param.time_cost != nullptr and inner_param.time_cost->CheckOvertime()) {
                if (statistics != nullptr) {
                    statistics->is_timeout.store(true, std::memory_order_relaxed);
                }
                break;
            }
        }
        if (statistics != nullptr) {
            // As in QueryWindow, partial sparse scores are not counted individually.
            statistics->complete.store(false, std::memory_order_relaxed);
        }
    } else if (parallel != nullptr) {
        std::vector<uint32_t> windows;
        for (auto cur = min_window_id; cur <= max_window_id; ++cur) {
            cur = metadata_filter_.NextMatchingWindow(
                metadata_route, window_size_, cur, max_window_id);
            if (cur > max_window_id) {
                break;
            }
            windows.push_back(static_cast<uint32_t>(cur));
        }
        const SindiPartitionSearchRequest request{
            windows,
            term_datacell_,
            computer,
            inner_param,
            [this, &metadata_route](uint32_t window) {
                return not metadata_filter_.RequiresFullTermScan(
                    metadata_route, window, window_size_);
            },
            search_allocator,
            window_size_,
            static_cast<uint64_t>(cur_element_count_.load()),
            use_term_lists_heap_insert,
            statistics};
        SearchSindiPartitions(request, *parallel, heap);
    } else {
        Vector<float> dists(window_size_, 0.0F, search_allocator);
        SindiQueryContext query_context(search_allocator);
        for (auto cur = min_window_id; cur <= max_window_id; ++cur) {
            cur = metadata_filter_.NextMatchingWindow(
                metadata_route, window_size_, cur, max_window_id);
            if (cur > max_window_id) {
                break;
            }
            const auto window_id = static_cast<uint32_t>(cur);
            const auto window_start_id = window_id * window_size_;
            computer->SetTermPruneEnabled(
                not metadata_filter_.RequiresFullTermScan(metadata_route, window_id, window_size_));
            // compute
            term_datacell_->QueryWindow(
                dists.data(), window_id, computer, use_term_lists_heap_insert, query_context);

            if (reasoning_ctx != nullptr) {
                selected_buckets->push_back(static_cast<BucketIdType>(cur));
                auto doc_count = static_cast<uint32_t>(std::min<int64_t>(
                    window_size_, cur_element_count_ - static_cast<int64_t>(window_start_id)));
                for (uint32_t i = 0; i < doc_count; ++i) {
                    if (dists[i] != 0.0F) {
                        auto inner_id = window_start_id + i;
                        reasoning_ctx->RecordVisit(inner_id, 1.0F + dists[i], 0);  // [reasoning]
                        if (filter_callback_remaining == nullptr and filter and
                            not filter->CheckValid(inner_id)) {
                            reasoning_ctx->RecordFilterReject(inner_id);  // [reasoning]
                        }
                    }
                }
            }

            // insert heap
            bool filter_callback_limit_reached = false;
            if (use_term_lists_heap_insert) {
                filter_callback_limit_reached =
                    term_datacell_->InsertHeapByWindow(dists.data(),
                                                       window_id,
                                                       computer,
                                                       heap,
                                                       inner_param,
                                                       window_start_id,
                                                       mode,
                                                       inner_param.is_inner_id_allowed != nullptr,
                                                       query_context,
                                                       filter_callback_remaining);
            } else {
                const auto remaining_count =
                    static_cast<uint64_t>(cur_element_count_.load()) - window_start_id;
                const auto window_document_count =
                    static_cast<uint32_t>(std::min<uint64_t>(window_size_, remaining_count));
                filter_callback_limit_reached =
                    term_datacell_->InsertHeapByDists(dists.data(),
                                                      window_document_count,
                                                      heap,
                                                      inner_param,
                                                      window_start_id,
                                                      mode,
                                                      inner_param.is_inner_id_allowed != nullptr,
                                                      filter_callback_remaining);
            }
            if (filter_callback_limit_reached) {
                break;
            }
            if (inner_param.time_cost != nullptr and inner_param.time_cost->CheckOvertime()) {
                if (statistics != nullptr) {
                    statistics->is_timeout.store(true, std::memory_order_relaxed);
                }
                break;
            }
        }
        if (statistics != nullptr and query_context.has_untracked_approximate_evaluations) {
            statistics->complete.store(false, std::memory_order_relaxed);
        }
    }

    if (selected_buckets != nullptr and not selected_buckets->empty()) {
        reasoning_ctx->RecordBucketSelection(*selected_buckets);  // [reasoning]
    }

    // rerank
    if (use_reorder_) {
        // high precision
        float cur_heap_top = std::numeric_limits<float>::max();
        auto candidate_size = heap.size();
        auto high_precise_heap = std::make_shared<StandardHeap<true, false>>(search_allocator, -1);
        const auto& rerank_query = original_query ? *original_query : computer->raw_query_;
        auto* rerank_datacell = rerank_flat_.get();
        auto rerank_computer = rerank_datacell->FactoryComputer(&rerank_query);
        constexpr uint64_t deadline_batch_size = 64;
        const auto check_deadline = [parallel] {
            if (parallel != nullptr and SindiParallelState::Clock::now() >= parallel->deadline) {
                throw VsagException(ErrorType::INTERNAL_ERROR,
                                    "SINDI deadline exceeded during rerank");
            }
        };
        Vector<InnerIdType> rerank_ids(search_allocator);
        Vector<float> approximate_distances(search_allocator);
        Vector<float> rerank_distances(search_allocator);
        rerank_ids.reserve(candidate_size);
        rerank_distances.resize(candidate_size);
        if (reasoning_ctx != nullptr) {
            approximate_distances.reserve(candidate_size);
        }
        while (not heap.empty()) {
            if (parallel != nullptr and rerank_ids.size() % deadline_batch_size == 0) {
                check_deadline();
            }
            rerank_ids.push_back(heap.top().second);
            if (reasoning_ctx != nullptr) {
                approximate_distances.push_back(heap.top().first);
            }
            heap.pop();
        }
        // Ordinary serial searches retain one batched Query. Parallel searches poll their
        // deadline between bounded batches instead of taking the datacell lock per candidate.
        const uint64_t rerank_batch_size =
            parallel == nullptr ? std::max<uint64_t>(1, candidate_size) : deadline_batch_size;
        for (uint64_t start = 0; start < candidate_size; start += rerank_batch_size) {
            check_deadline();
            QueryContext query_context{.stats = statistics,
                                       .distance_phase = DistanceEvaluationPhase::RERANK};
            query_rerank(rerank_distances.data() + start,
                         rerank_computer,
                         rerank_ids.data() + start,
                         std::min<uint64_t>(rerank_batch_size, candidate_size - start),
                         &query_context);
        }
        for (uint64_t i = 0; i < candidate_size; ++i) {
            if (parallel != nullptr and i % deadline_batch_size == 0) {
                check_deadline();
            }
            const auto inner_id = rerank_ids[i];
            const auto high_precise_distance = rerank_distances[i];
            if (reasoning_ctx != nullptr) {
                reasoning_ctx->RecordReorder(
                    inner_id, 1.0F + approximate_distances[i], high_precise_distance);
            }
            if constexpr (mode == KNN_SEARCH) {
                const bool eligible =
                    not inner_param.distance_threshold.has_value() or
                    (std::isfinite(high_precise_distance) and
                     high_precise_distance <= inner_param.distance_threshold.value());
                if (eligible and
                    (high_precise_distance < cur_heap_top or high_precise_heap->Size() < k)) {
                    high_precise_heap->Push(high_precise_distance, inner_id);
                    if (high_precise_heap->Size() > k) {
                        if (reasoning_ctx != nullptr) {
                            auto evicted_inner_id = high_precise_heap->Top().second;
                            reasoning_ctx->RecordReorderEviction(evicted_inner_id,
                                                                 0);  // [reasoning]
                        }
                        high_precise_heap->Pop();
                    }
                    cur_heap_top = high_precise_heap->Top().first;
                }
            }
            if constexpr (mode == RANGE_SEARCH) {
                if (high_precise_distance <= inner_param.radius) {
                    high_precise_heap->Push(high_precise_distance, inner_id);
                }
                if (inner_param.range_search_limit_size != -1 and
                    high_precise_heap->Size() > inner_param.range_search_limit_size) {
                    if (reasoning_ctx != nullptr) {
                        auto evicted_inner_id = high_precise_heap->Top().second;
                        reasoning_ctx->RecordReorderEviction(evicted_inner_id, 0);  // [reasoning]
                    }
                    high_precise_heap->Pop();
                }
            }
        }

        return collect_heap_results(high_precise_heap, search_allocator, *label_table_);
    }

    // low precision
    if constexpr (mode == RANGE_SEARCH) {
        k = static_cast<int64_t>(heap.size());
        if (inner_param.range_search_limit_size != -1) {
            k = inner_param.range_search_limit_size;
        }
    }

    int64_t cur_size = std::min(static_cast<int64_t>(heap.size()), k);

    auto [results, ret_dists, ret_ids] = create_fast_dataset(cur_size, search_allocator);
    if (cur_size == 0) {
        return results;
    }

    while (heap.size() > k) {
        heap.pop();
    }

    for (auto j = cur_size - 1; j >= 0; j--) {
        ret_dists[j] = 1 + heap.top().first;  // dist = -ip -> 1 + dist = 1 - ip
        ret_ids[j] = label_table_->GetLabelById(heap.top().second);
        heap.pop();
    }

    return results;
}

DatasetPtr
SINDI::RangeSearch(const DatasetPtr& query,
                   float radius,
                   const std::string& parameters,
                   const FilterPtr& filter,
                   int64_t limited_size) const {
    SindiSlots::SearchScope scope(slots_.get());
    std::shared_lock rlock(this->global_mutex_);

    const auto* sparse_vectors = query->GetSparseVectors();
    CHECK_ARGUMENT(query->GetNumElements() == 1, "num of query should be 1");
    auto sparse_query = sparse_vectors[0];
    CHECK_ARGUMENT(
        sparse_query.len_ > 0,
        fmt::format("query->GetSparseVectors()->len_ ({}) is invalid", sparse_query.len_));

    // search parameter
    SINDISearchParameter search_param;
    const auto search_json = JsonType::Parse(parameters);
    search_param.FromJson(search_json);
    CHECK_ARGUMENT(not search_param.use_maxscore, "SINDI MaxScore only supports KNN");
    CHECK_ARGUMENT(search_param.window_parallelism == 1,
                   "SINDI RangeSearch does not support window parallelism");
    InnerSearchParam inner_param;

    inner_param.range_search_limit_size = static_cast<int>(limited_size);
    inner_param.radius = radius;
    if (search_param.enable_time_record) {
        inner_param.time_cost = std::make_shared<Timer>();
        inner_param.time_cost->SetThreshold(search_param.timeout_ms);
    }

    SearchStatistics statistics;
    auto* statistics_ptr = &statistics;
    SparseVector effective_query = sparse_query;
    Vector<uint32_t> tmp_ids(allocator_);
    Vector<float> tmp_vals(allocator_);
    if (remap_term_ids_) {
        effective_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
        if (effective_query.len_ == 0) {
            auto result = make_empty_result();
            if (statistics_ptr != nullptr) {
                result->Statistics(statistics.Dump());
            }
            return result;
        }
    }

    // Empty remapped queries do not need a callback budget or search filter.
    auto filter_callback_remaining =
        filter != nullptr and search_param.filter_callback_limit > 0
            ? std::make_shared<uint64_t>(search_param.filter_callback_limit)
            : nullptr;
    const uint64_t* filter_callback_remaining_ptr = filter_callback_remaining.get();
    inner_param.is_inner_id_allowed =
        this->slot_filter(create_filter_callback_limiter(filter, filter_callback_remaining));

    auto computer = std::make_shared<SparseTermComputer>(
        effective_query, search_param, allocator_, term_datacell_->GetWindowCount());
    const SparseVector* rerank_query = (remap_term_ids_ && use_reorder_) ? &sparse_query : nullptr;
    auto result = search_impl<RANGE_SEARCH>(computer,
                                            inner_param,
                                            allocator_,
                                            UseTermListsHeapInsert(search_param),
                                            rerank_query,
                                            nullptr,
                                            statistics_ptr,
                                            filter_callback_remaining_ptr);
    if (statistics_ptr != nullptr) {
        result->Statistics(statistics.Dump());
    }
    return result;
}

DatasetPtr
SINDI::SearchWithRequest(const SearchRequest& request) const {
    const auto entered = SindiParallelState::Clock::now();
    SindiSlots::SearchScope scope(slots_.get());
    std::shared_lock rlock(this->global_mutex_);

    CHECK_ARGUMENT(request.query_ != nullptr, "query should not be null");
    const auto* sparse_vectors = request.query_->GetSparseVectors();
    CHECK_ARGUMENT(request.query_->GetNumElements() == 1, "num of query should be 1");
    auto sparse_query = sparse_vectors[0];
    CHECK_ARGUMENT(
        sparse_query.len_ > 0,
        fmt::format("query->GetSparseVectors()->len_ ({}) is invalid", sparse_query.len_));

    SINDISearchParameter search_param;
    const auto search_json = JsonType::Parse(request.params_str_);
    search_param.FromJson(search_json);
    if (search_param.window_parallelism > 1 or search_param.use_maxscore) {
        const bool supported_request =
            request.mode_ == SearchMode::KNN_SEARCH and request.expected_labels_.empty();
        CHECK_ARGUMENT(supported_request,
                       "SINDI parallel search and MaxScore do not support Range or reasoning");
        rlock.unlock();
        return knn_search_impl(request.query_,
                               request.topk_,
                               request.params_str_,
                               request.enable_filter_ ? request.filter_ : nullptr,
                               select_query_allocator(request.search_allocator_, this->allocator_),
                               entered);
    }

    Allocator* allocator = select_query_allocator(request.search_allocator_, this->allocator_);

    bool is_range = (request.mode_ == SearchMode::RANGE_SEARCH);
    SearchStatistics statistics;
    auto* statistics_ptr = &statistics;
    SindiCpuTime caller_cpu;
    const bool profile_cpu = search_param.profile_cpu and not is_range;
    SindiCpuTimer cpu_timer(profile_cpu, caller_cpu);
    const auto annotate = [&](const DatasetPtr& result) {
        cpu_timer.Stop();
        result->Statistics(
            SindiExecutionStatistics(statistics.ToJson(), nullptr, caller_cpu, profile_cpu));
    };

    InnerSearchParam inner_param;
    const bool filter_enabled = request.enable_filter_ and request.filter_ != nullptr;
    auto filter_callback_remaining =
        filter_enabled and search_param.filter_callback_limit > 0
            ? std::make_shared<uint64_t>(search_param.filter_callback_limit)
            : nullptr;
    const uint64_t* filter_callback_remaining_ptr = filter_callback_remaining.get();
    const auto user_filter =
        filter_enabled ? create_filter_callback_limiter(request.filter_, filter_callback_remaining)
                       : nullptr;
    inner_param.is_inner_id_allowed = this->slot_filter(user_filter);
    if (search_param.enable_time_record and (is_range or search_param.window_parallelism == 1)) {
        inner_param.time_cost = std::make_shared<Timer>();
        inner_param.time_cost->SetThreshold(search_param.timeout_ms);
    }

    std::shared_ptr<ReasoningContext> reasoning_ctx;
    if (not request.expected_labels_.empty()) {
        reasoning_ctx = std::make_shared<ReasoningContext>(allocator);
        reasoning_ctx->SetSearchParams(
            request.mode_ == SearchMode::RANGE_SEARCH ? -1 : request.topk_,
            "SINDI",
            use_reorder_,
            filter_enabled,
            request.mode_ == SearchMode::RANGE_SEARCH);  // [reasoning]

        UnorderedMap<int64_t, InnerIdType> label_to_inner_id(allocator);
        {
            std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
            for (const auto& label : request.expected_labels_) {
                auto [success, inner_id] = this->label_table_->TryGetIdByLabel(label, true);
                if (success) {
                    label_to_inner_id[label] = inner_id;
                }
            }
        }

        Vector<int64_t> expected_labels_vec(allocator);
        expected_labels_vec.reserve(request.expected_labels_.size());
        for (const auto& label : request.expected_labels_) {
            expected_labels_vec.push_back(label);
        }
        reasoning_ctx->InitializeExpectedTargets(expected_labels_vec,
                                                 label_to_inner_id);  // [reasoning]
    }

    const auto metadata_route = is_range ? SindiMetadataSearchRoute{}
                                         : metadata_filter_.Classify(request.query_, window_size_);
    if (metadata_route.kind == SindiHostRouteKind::EMPTY) {
        auto result = make_empty_result();
        annotate(result);
        this->AttachReasoningReport(result, reasoning_ctx.get());
        return result;
    }
    metadata_filter_.ApplyFilter(metadata_route, inner_param.is_inner_id_allowed);

    SparseVector effective_query = sparse_query;
    Vector<uint32_t> tmp_ids(allocator);
    Vector<float> tmp_vals(allocator);
    if (remap_term_ids_) {
        effective_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
        if (effective_query.len_ == 0) {
            auto result = make_empty_result();
            annotate(result);
            this->AttachReasoningReport(result, reasoning_ctx.get());
            return result;
        }
    }

    auto computer = std::make_shared<SparseTermComputer>(
        effective_query, search_param, allocator, term_datacell_->GetWindowCount());
    const SparseVector* rerank_query = (remap_term_ids_ && use_reorder_) ? &sparse_query : nullptr;

    DatasetPtr result;
    if (is_range) {
        inner_param.range_search_limit_size = static_cast<int>(request.limited_size_);
        inner_param.radius = request.radius_;
        result = search_impl<RANGE_SEARCH>(computer,
                                           inner_param,
                                           allocator,
                                           UseTermListsHeapInsert(search_param),
                                           rerank_query,
                                           reasoning_ctx.get(),
                                           statistics_ptr,
                                           filter_callback_remaining_ptr);
    } else {
        CHECK_ARGUMENT(search_param.n_candidate <= SPARSE_AMPLIFICATION_FACTOR * request.topk_,
                       fmt::format("n_candidate ({}) should be less than {} * k ({})",
                                   search_param.n_candidate,
                                   SPARSE_AMPLIFICATION_FACTOR,
                                   request.topk_));
        inner_param.ef = std::max(static_cast<int64_t>(search_param.n_candidate), request.topk_);
        inner_param.topk = request.topk_;
        result = search_impl<KNN_SEARCH>(computer,
                                         inner_param,
                                         allocator,
                                         UseTermListsHeapInsert(search_param),
                                         rerank_query,
                                         reasoning_ctx.get(),
                                         statistics_ptr,
                                         filter_callback_remaining_ptr,
                                         metadata_route);
    }

    annotate(result);
    this->AttachReasoningReport(result, reasoning_ctx.get());
    return result;
}

void
SINDI::AttachReasoningReport(const DatasetPtr& dataset_results,
                             ReasoningContext* reasoning_ctx) const {
    if (reasoning_ctx == nullptr or dataset_results == nullptr) {
        return;
    }
    auto count = dataset_results->GetDim();
    if (count > 0 and dataset_results->GetIds() != nullptr) {
        Vector<InnerIdType> result_inner_ids(static_cast<uint64_t>(count),
                                             reasoning_ctx->GetAllocator());
        {
            std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
            for (int64_t i = 0; i < count; ++i) {
                result_inner_ids[i] =
                    this->label_table_->GetIdByLabel(dataset_results->GetIds()[i]);
            }
        }
        reasoning_ctx->MarkResult(result_inner_ids);  // [reasoning]
    }
    reasoning_ctx->DiagnoseExpectedTargets();                     // [reasoning]
    dataset_results->Reasoning(reasoning_ctx->GenerateReport());  // [reasoning]
}

bool
SINDI::UseTermListsHeapInsert(const SINDISearchParameter& search_param,
                              const std::optional<float>& distance_threshold) const {
    // Low build-time doc pruning and low search-time query pruning keep the old
    // distance-array heap insertion path for accuracy. Once either side exceeds the
    // threshold, term-list heap insertion avoids scanning the whole window for heap updates.
    const bool term_lists_enabled =
        doc_prune_ratio_ > SINDI::K_TERM_LISTS_HEAP_INSERT_PRUNE_THRESHOLD ||
        search_param.query_prune_ratio > SINDI::K_TERM_LISTS_HEAP_INSERT_PRUNE_THRESHOLD;
    if (not term_lists_enabled or not distance_threshold.has_value()) {
        return term_lists_enabled;
    }
    // Posting lists omit zero-overlap documents, whose non-reorder distance is exactly 1.
    return not use_reorder_ and distance_threshold.value() < 1.0F;
}

void
SINDI::cal_memory_usage() {
    auto memory = sizeof(SINDI);
    if (term_datacell_ != nullptr) {
        memory += term_datacell_->GetMemoryUsage();
    }
    memory += label_table_->GetMemoryUsage();
    if (rerank_flat_ != nullptr) {
        memory += rerank_flat_->GetMemoryUsage();
    }
    memory += sizeof(QuantizationParams);
    if (remap_term_ids_ && term_id_mapper_) {
        memory +=
            static_cast<uint64_t>(term_id_mapper_->Size()) * TERM_ID_MAPPER_ENTRY_MEMORY_BYTES;
    }
    memory += metadata_filter_.GetMemoryUsage();

    std::unique_lock lock(this->memory_usage_mutex_);
    this->current_memory_usage_.store(static_cast<int64_t>(memory));
}

void
SINDI::Serialize(StreamWriter& writer) const {
    std::shared_lock rlock(this->global_mutex_);

    if (!slots_ && cur_element_count_ == 0) {
        const auto cur_element_count = cur_element_count_.load();
        StreamWriter::WriteObj(writer, cur_element_count);
        if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
            StreamWriter::WriteObj(writer, quantization_params_->min_val);
            StreamWriter::WriteObj(writer, quantization_params_->max_val);
            StreamWriter::WriteObj(writer, quantization_params_->diff);
        }
        uint32_t window_term_list_size = 0;
        StreamWriter::WriteObj(writer, window_term_list_size);
        label_table_->Serialize(writer);

        auto metadata = std::make_shared<Metadata>();
        metadata->SetEmptyIndex(true);
        auto footer = std::make_shared<Footer>(metadata);
        footer->Write(writer);
        return;
    }

    const auto cur_element_count = cur_element_count_.load();
    if (slots_) {
        StreamWriter::WriteObj(writer, SindiSlots::MAGIC);
    }
    StreamWriter::WriteObj(writer, cur_element_count);

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamWriter::WriteObj(writer, quantization_params_->min_val);
        StreamWriter::WriteObj(writer, quantization_params_->max_val);
        StreamWriter::WriteObj(writer, quantization_params_->diff);
    }

    uint32_t window_term_list_size = term_datacell_->GetWindowCount();
    StreamWriter::WriteObj(writer, window_term_list_size);
    if (immutable_term_datacell_ != nullptr) {
        immutable_term_datacell_->SerializeWindows(writer);
    } else {
        mutable_term_datacell_->SerializeWindows(writer);
    }

    serialize_labels(writer);

    if (use_reorder_ && !slots_) {
        rerank_flat_->Serialize(writer);
    }

    if (remap_term_ids_ && term_id_mapper_) {
        if (slots_) {
            term_id_mapper_->SerializeSlots(writer);
        } else {
            term_id_mapper_->Serialize(writer);
        }
    }
    if (metadata_filter_.HasHostMetadata()) {
        metadata_filter_.SerializeHostMetadata(writer);
    } else if (metadata_filter_.HasTimeMetadata()) {
        metadata_filter_.SerializeTimeMetadata(writer);
    }

    JsonType jsonify_basic_info;
    jsonify_basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    jsonify_basic_info[EXTRA_INFO_SIZE].SetInt(static_cast<int64_t>(extra_info_size_));
    // Persist the common fields so the index can be rebuilt from the footer alone. Sparse
    // indexes also take float16/bfloat16 values, which change how inputs are read.
    jsonify_basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    jsonify_basic_info[DIM].SetInt(static_cast<int64_t>(dim_));
    jsonify_basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    jsonify_basic_info[SINDI_POSTING_LIST_FORMAT_VERSION_KEY].SetInt(
        SINDI_SORTED_POSTING_LIST_FORMAT_VERSION);
    if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        jsonify_basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].SetInt(SINDI_RERANK_FLAT_FORMAT_DMQ);
    } else if (use_reorder_) {
        jsonify_basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].SetInt(SINDI_RERANK_FLAT_FORMAT_DATACELL);
    }
    if (metadata_filter_.HasHostMetadata()) {
        jsonify_basic_info[SINDI_HAS_HOST_METADATA_KEY].SetBool(true);
    } else if (metadata_filter_.HasTimeMetadata()) {
        jsonify_basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].SetInt(
            SINDI_TIME_METADATA_FORMAT_VERSION);
    }
    write_index_footer(writer, jsonify_basic_info);
}

MetadataPtr
SINDI::collect_streaming_header() const {
    auto metadata = std::make_shared<Metadata>();
    metadata->Set("format", "vsag_stream_v1");
    metadata->Set("index_name", this->GetName());

    JsonType basic_info;
    basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    basic_info["dim"].SetInt(dim_);
    basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    basic_info["extra_info_size"].SetInt(static_cast<int64_t>(extra_info_size_));
    basic_info["cur_element_count"].SetInt(this->cur_element_count_.load());
    basic_info["use_reorder"].SetBool(this->use_reorder_);
    basic_info["remap_term_ids"].SetBool(this->remap_term_ids_);
    basic_info[SINDI_POSTING_LIST_FORMAT_VERSION_KEY].SetInt(
        SINDI_SORTED_POSTING_LIST_FORMAT_VERSION);
    if (use_reorder_) {
        const auto rerank_format = rerank_type_ == SPARSE_RERANK_TYPE_DMQ8
                                       ? SINDI_RERANK_FLAT_FORMAT_DMQ
                                       : SINDI_RERANK_FLAT_FORMAT_DATACELL;
        basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].SetInt(rerank_format);
    }
    if (metadata_filter_.HasHostMetadata()) {
        basic_info[SINDI_HAS_HOST_METADATA_KEY].SetBool(true);
    }
    if (metadata_filter_.HasTimeMetadata()) {
        basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].SetInt(
            SINDI_TIME_METADATA_FORMAT_VERSION);
    }
    metadata->Set(BASIC_INFO, basic_info);

    JsonType manifest;
    auto windows_tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_WINDOWS);
    auto label_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    AppendStreamingManifestBlock(manifest,
                                 windows_tag,
                                 StreamSerializationBlockCurrentVersion(windows_tag),
                                 StreamSerializationTagCritical(windows_tag));
    AppendStreamingManifestBlock(manifest,
                                 label_tag,
                                 StreamSerializationBlockCurrentVersion(label_tag),
                                 StreamSerializationTagCritical(label_tag));
    if (this->use_reorder_ && !slots_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_RERANK_INDEX);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    if (this->remap_term_ids_ && this->term_id_mapper_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TERM_ID_MAPPER);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    if (metadata_filter_.HasHostMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_HOST_METADATA);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    if (metadata_filter_.HasTimeMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TIME_METADATA);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    }
    metadata->Set("block_manifest", manifest);
    metadata->SetEmptyIndex(slots_ ? cur_element_count_ == 0 : GetNumElements() == 0);
    return metadata;
}

void
SINDI::serialize_windows(StreamWriter& writer) const {
    auto cur_element_count = cur_element_count_.load();
    if (slots_) {
        StreamWriter::WriteObj(writer, SindiSlots::MAGIC);
    }
    StreamWriter::WriteObj(writer, cur_element_count);

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamWriter::WriteObj(writer, quantization_params_->min_val);
        StreamWriter::WriteObj(writer, quantization_params_->max_val);
        StreamWriter::WriteObj(writer, quantization_params_->diff);
    }

    const uint32_t window_term_list_size =
        term_datacell_ == nullptr ? 0 : term_datacell_->GetWindowCount();
    StreamWriter::WriteObj(writer, window_term_list_size);
    if (immutable_term_datacell_ != nullptr) {
        immutable_term_datacell_->SerializeWindows(writer);
    } else if (mutable_term_datacell_ != nullptr) {
        mutable_term_datacell_->SerializeWindows(writer);
    }
}

void
SINDI::serialize_streaming_body(StreamWriter& writer) const {
    std::shared_lock rlock(this->global_mutex_);

    auto windows_tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_WINDOWS);
    auto label_tag = static_cast<uint32_t>(StreamSerializationTag::LABEL_TABLE);
    WriteStreamingBlock(
        writer, windows_tag, StreamSerializationTagCritical(windows_tag), [this](StreamWriter& w) {
            this->serialize_windows(w);
        });
    WriteStreamingBlock(
        writer, label_tag, StreamSerializationTagCritical(label_tag), [this](StreamWriter& w) {
            this->serialize_labels(w);
        });
    if (this->use_reorder_ && !slots_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_RERANK_INDEX);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& w) {
                this->rerank_flat_->Serialize(w);
            });
    }
    if (this->remap_term_ids_ && this->term_id_mapper_) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TERM_ID_MAPPER);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& w) {
                if (slots_) {
                    this->term_id_mapper_->SerializeSlots(w);
                } else {
                    this->term_id_mapper_->Serialize(w);
                }
            });
    }
    if (metadata_filter_.HasHostMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_HOST_METADATA);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block) {
                metadata_filter_.SerializeHostMetadata(block);
            });
    }
    if (metadata_filter_.HasTimeMetadata()) {
        auto tag = static_cast<uint32_t>(StreamSerializationTag::SINDI_TIME_METADATA);
        WriteStreamingBlock(
            writer, tag, StreamSerializationTagCritical(tag), [this](StreamWriter& block) {
                metadata_filter_.SerializeTimeMetadata(block);
            });
    }
}

void
SINDI::deserialize_windows(StreamReader& reader_ref, bool postings_sorted) {
    uint64_t cur_element_count = 0;
    if (slots_) {
        uint64_t marker;
        StreamReader::ReadObj(reader_ref, marker);
        CHECK_ARGUMENT(marker == SindiSlots::MAGIC, "invalid SINDI slot format");
    }
    StreamReader::ReadObj(reader_ref, cur_element_count);
    CHECK_ARGUMENT(cur_element_count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                   "SINDI element count overflows int64_t");
    cur_element_count_.store(static_cast<int64_t>(cur_element_count));

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamReader::ReadObj(reader_ref, quantization_params_->min_val);
        StreamReader::ReadObj(reader_ref, quantization_params_->max_val);
        StreamReader::ReadObj(reader_ref, quantization_params_->diff);
    }

    uint32_t window_term_list_size = 0;
    StreamReader::ReadObj(reader_ref, window_term_list_size);
    const bool valid_windows =
        !slots_ || (cur_element_count <= LabelTable::INVALID_ID &&
                    window_term_list_size == (cur_element_count + window_size_ - 1) / window_size_);
    CHECK_ARGUMENT(valid_windows, "invalid SINDI slot window count");
    if (immutable_enabled_) {
        auto immutable = std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                                      window_size_,
                                                                      remap_term_ids_,
                                                                      sparse_value_quant_type_,
                                                                      quantization_params_,
                                                                      allocator_);
        immutable->DeserializeWindows(reader_ref, window_term_list_size, postings_sorted);
        immutable_term_datacell_ = std::move(immutable);
        mutable_term_datacell_.reset();
        term_datacell_ = immutable_term_datacell_;
        immutable_build_started_ = true;
    } else {
        auto mutable_datacell = std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                                           window_size_,
                                                                           allocator_,
                                                                           sparse_value_quant_type_,
                                                                           quantization_params_);
        mutable_datacell->DeserializeWindows(reader_ref, window_term_list_size, postings_sorted);
        mutable_term_datacell_ = std::move(mutable_datacell);
        immutable_term_datacell_.reset();
        term_datacell_ = mutable_term_datacell_;
    }
    this->trim_deserialized_trailing_windows();
}

void
SINDI::trim_deserialized_trailing_windows() {
    const auto element_count = static_cast<uint64_t>(cur_element_count_.load());
    const auto populated_window_count =
        element_count / window_size_ + static_cast<uint64_t>(element_count % window_size_ != 0);
    const auto serialized_window_count =
        term_datacell_ == nullptr ? 0 : term_datacell_->GetWindowCount();
    CHECK_ARGUMENT(serialized_window_count >= populated_window_count,
                   "serialized SINDI has fewer windows than its element count requires");
    if (immutable_term_datacell_ != nullptr) {
        immutable_term_datacell_->ResizeWindowCount(static_cast<uint32_t>(populated_window_count));
    } else if (mutable_term_datacell_ != nullptr) {
        mutable_term_datacell_->ResizeWindowCount(static_cast<uint32_t>(populated_window_count));
    }
}

void
SINDI::deserialize_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    this->read_streaming_body(reader, metadata);
}

void
SINDI::load_streaming_body(StreamReader& reader,
                           const MetadataPtr& metadata,
                           const LoadParameters& parameters) {
    (void)parameters;
    this->read_streaming_body(reader, metadata);
}

void
SINDI::read_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    SindiSlots::SearchScope::CheckWrite(slots_.get());
    std::unique_lock pin(slot_mutex_);
    std::scoped_lock wlock(this->global_mutex_);
    if (slots_) {
        load_slots(reader, metadata);
    } else {
        read_streaming_in_place(reader, metadata);
    }
}

void
SINDI::read_streaming_in_place(StreamReader& reader, const MetadataPtr& metadata) {
    auto basic_info = metadata->Get(BASIC_INFO);
    const auto postings_sorted = has_sorted_posting_lists(basic_info);
    const bool expects_host_metadata = basic_info.Contains(SINDI_HAS_HOST_METADATA_KEY) &&
                                       basic_info[SINDI_HAS_HOST_METADATA_KEY].GetBool();
    const bool expects_time_metadata = basic_info.Contains(SINDI_TIME_METADATA_FORMAT_VERSION_KEY);
    if (expects_time_metadata) {
        CHECK_ARGUMENT(IsSupportedSindiTimeMetadataVersion(
                           basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].GetInt()),
                       "unsupported SINDI streaming time metadata version");
    }
    CHECK_ARGUMENT(not(expects_host_metadata and expects_time_metadata),
                   "SINDI streaming metadata cannot contain separate host and time blocks");
    if (basic_info.Contains(INDEX_PARAM)) {
        auto index_param = std::make_shared<SINDIParameter>();
        index_param->FromString(basic_info[INDEX_PARAM].GetString());
        if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
            auto message = fmt::format("SINDI index parameter not match, current: {}, new: {}",
                                       this->create_param_ptr_->ToString(),
                                       index_param->ToString());
            logger::error(message);
            throw VsagException(ErrorType::INVALID_ARGUMENT, message);
        }
    }

    bool loaded_windows = false;
    bool loaded_label_table = false;
    bool loaded_rerank = false;
    bool loaded_term_mapper = false;
    bool loaded_host_metadata = false;
    bool loaded_time_metadata = false;

    bool has_dmq_rerank_format = false;
    if (this->use_reorder_) {
        auto rerank_format = SINDI_RERANK_FLAT_FORMAT_DATACELL;
        if (basic_info.Contains(SINDI_RERANK_FLAT_FORMAT_KEY)) {
            rerank_format = basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].GetInt();
        }
        has_dmq_rerank_format = rerank_format == SINDI_RERANK_FLAT_FORMAT_DMQ;
        const bool expects_dmq = this->rerank_type_ == SPARSE_RERANK_TYPE_DMQ8;
        CHECK_ARGUMENT(has_dmq_rerank_format == expects_dmq,
                       "SINDI streaming rerank format does not match rerank_type");
    }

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
                    fmt::format("unsupported SINDI streaming block version: tag={}, "
                                "name={}, version={}, flags={}, value_len={}",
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
            case StreamSerializationTag::SINDI_WINDOWS: {
                const bool valid_windows = !slots_ || !loaded_windows;
                CHECK_ARGUMENT(valid_windows, "duplicate SINDI windows");
                ReadSeekableBlockPayload(
                    block_reader, block_header, [this, postings_sorted](StreamReader& block) {
                        this->deserialize_windows(block, postings_sorted);
                    });
                loaded_windows = true;
                break;
            }
            case StreamSerializationTag::LABEL_TABLE: {
                const bool valid_labels = !slots_ || (loaded_windows && !loaded_label_table);
                CHECK_ARGUMENT(valid_labels, "missing SINDI windows or duplicate SINDI slot block");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->deserialize_labels(block);
                });
                this->delete_count_.store(
                    static_cast<int64_t>(this->label_table_->GetAllDeletedIds().size()),
                    std::memory_order_relaxed);
                loaded_label_table = true;
                break;
            }
            case StreamSerializationTag::SINDI_RERANK_INDEX:
                CHECK_ARGUMENT(!slots_, "unexpected rerank block in SINDI slot format");
                if (this->use_reorder_) {
                    ReadSeekableBlockPayload(
                        block_reader,
                        block_header,
                        [this, has_dmq_rerank_format](StreamReader& block) {
                            if (has_dmq_rerank_format) {
                                this->rerank_flat_->Deserialize(block);
                            } else {
                                deserialize_rerank_flat(
                                    block, this->rerank_flat_, this->allocator_, true);
                            }
                        });
                    loaded_rerank = true;
                }
                break;
            case StreamSerializationTag::SINDI_TERM_ID_MAPPER:
                if (this->remap_term_ids_ && this->term_id_mapper_) {
                    ReadSeekableBlockPayload(
                        block_reader, block_header, [this](StreamReader& block) {
                            if (slots_) {
                                this->term_id_mapper_->DeserializeSlots(block);
                            } else {
                                this->term_id_mapper_->Deserialize(block);
                            }
                        });
                    loaded_term_mapper = true;
                }
                break;
            case StreamSerializationTag::SINDI_HOST_METADATA:
                CHECK_ARGUMENT(expects_host_metadata,
                               "unexpected SINDI streaming host metadata block");
                CHECK_ARGUMENT(not loaded_host_metadata,
                               "duplicate SINDI streaming host metadata block");
                CHECK_ARGUMENT(loaded_windows, "SINDI streaming host metadata must follow windows");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    metadata_filter_.DeserializeHostMetadata(
                        block, static_cast<uint64_t>(cur_element_count_.load()));
                });
                loaded_host_metadata = true;
                break;
            case StreamSerializationTag::SINDI_TIME_METADATA:
                CHECK_ARGUMENT(expects_time_metadata,
                               "unexpected SINDI streaming time metadata block");
                CHECK_ARGUMENT(not loaded_time_metadata,
                               "duplicate SINDI streaming time metadata block");
                CHECK_ARGUMENT(not loaded_host_metadata,
                               "SINDI streaming metadata cannot load host and time blocks");
                CHECK_ARGUMENT(loaded_windows, "SINDI streaming time metadata must follow windows");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    metadata_filter_.DeserializeTimeMetadata(
                        block, static_cast<uint64_t>(cur_element_count_.load()));
                });
                loaded_time_metadata = true;
                break;
            default:
                if (block_header.IsCritical()) {
                    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                                        fmt::format("unknown SINDI streaming serialization block: "
                                                    "tag={}, name={}, version={}, flags={}, "
                                                    "value_len={}",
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

    if (!loaded_windows || !loaded_label_table) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization required block is missing");
    }
    if (this->use_reorder_ && !slots_ && !loaded_rerank) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization rerank block is missing");
    }
    if (this->remap_term_ids_ && this->term_id_mapper_ && !loaded_term_mapper) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization term mapper block is missing");
    }
    if (expects_host_metadata && !loaded_host_metadata) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization host metadata block is missing");
    }
    if (expects_time_metadata && !loaded_time_metadata) {
        throw VsagException(ErrorType::READ_ERROR,
                            "SINDI streaming serialization time metadata block is missing");
    }
    if (!loaded_host_metadata && !loaded_time_metadata) {
        metadata_filter_.Clear();
    }
    if (slots_) {
        validate_slots();
    }
    this->cal_memory_usage();
}

void
SINDI::Deserialize(StreamReader& reader) {
    SindiSlots::SearchScope::CheckWrite(slots_.get());
    std::unique_lock pin(slot_mutex_);
    std::scoped_lock wlock(this->global_mutex_);
    if (slots_) {
        load_slots(reader, nullptr);
    } else {
        deserialize_in_place(reader);
    }
}

void
SINDI::deserialize_in_place(StreamReader& reader) {
    metadata_filter_.Clear();

    bool has_datacell_rerank_format = false;
    bool has_footer = false;
    bool has_dmq_rerank_format = false;
    bool has_host_metadata = false;
    bool has_time_metadata = false;
    bool postings_sorted = false;
    if (not deserialize_without_footer_) {
        JsonType jsonify_basic_info;
        try {
            if (read_index_footer(reader, jsonify_basic_info)) {
                has_footer = true;
                postings_sorted = has_sorted_posting_lists(jsonify_basic_info);
                // Check if the index parameter is compatible
                {
                    auto param = jsonify_basic_info[INDEX_PARAM].GetString();
                    SINDIParameterPtr index_param = std::make_shared<SINDIParameter>();
                    index_param->FromString(param);
                    CHECK_ARGUMENT(
                        index_param->immutable == immutable_enabled_,
                        fmt::format("SINDI immutable format mismatch: runtime={}, storage={}",
                                    immutable_enabled_,
                                    index_param->immutable));
                    if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
                        auto message =
                            fmt::format("SINDI index parameter not match, current: {}, new: {}",
                                        this->create_param_ptr_->ToString(),
                                        index_param->ToString());
                        logger::error(message);
                        throw VsagException(ErrorType::INVALID_ARGUMENT, message);
                    }
                    doc_prune_ratio_ = index_param->doc_prune_ratio;
                }
                if (jsonify_basic_info.Contains(SINDI_RERANK_FLAT_FORMAT_KEY)) {
                    const auto rerank_format =
                        jsonify_basic_info[SINDI_RERANK_FLAT_FORMAT_KEY].GetInt();
                    has_datacell_rerank_format = rerank_format == SINDI_RERANK_FLAT_FORMAT_DATACELL;
                    has_dmq_rerank_format = rerank_format == SINDI_RERANK_FLAT_FORMAT_DMQ;
                }
                if (jsonify_basic_info.Contains(SINDI_TIME_METADATA_FORMAT_VERSION_KEY)) {
                    CHECK_ARGUMENT(
                        IsSupportedSindiTimeMetadataVersion(
                            jsonify_basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].GetInt()),
                        "unsupported SINDI time metadata version");
                    has_time_metadata = true;
                }
                has_host_metadata = jsonify_basic_info.Contains(SINDI_HAS_HOST_METADATA_KEY) &&
                                    jsonify_basic_info[SINDI_HAS_HOST_METADATA_KEY].GetBool();
                CHECK_ARGUMENT(not(has_host_metadata and has_time_metadata),
                               "SINDI metadata cannot contain separate host and time payloads");
            } else {
                logger::debug("SINDI footer not found, fallback to legacy deserialize path");
            }
        } catch (const VsagException& e) {
            if (e.error_.type == ErrorType::INDEX_EMPTY) {
                return;
            }
            throw;
        }
    }
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        has_footer || (!immutable_enabled_ && !slots_),
        "cannot deserialize SINDI storage without immutable format metadata into "
        "immutable runtime");
    auto* reader_ptr = &reader;

    BufferStreamReader buffer_reader(
        &reader, std::numeric_limits<uint64_t>::max(), this->allocator_);
    if (not deserialize_without_buffer_ && not immutable_enabled_) {
        reader_ptr = &buffer_reader;
    }
    auto& reader_ref = *reader_ptr;

    uint64_t cur_element_count = 0;
    if (slots_) {
        uint64_t marker;
        StreamReader::ReadObj(reader_ref, marker);
        CHECK_ARGUMENT(marker == SindiSlots::MAGIC, "invalid SINDI slot format");
    }
    StreamReader::ReadObj(reader_ref, cur_element_count);
    CHECK_ARGUMENT(cur_element_count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                   "SINDI element count overflows int64_t");
    cur_element_count_.store(static_cast<int64_t>(cur_element_count));

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamReader::ReadObj(reader_ref, quantization_params_->min_val);
        StreamReader::ReadObj(reader_ref, quantization_params_->max_val);
        StreamReader::ReadObj(reader_ref, quantization_params_->diff);
    }

    uint32_t window_term_list_size = 0;
    StreamReader::ReadObj(reader_ref, window_term_list_size);
    const bool valid_windows =
        !slots_ || (cur_element_count <= LabelTable::INVALID_ID &&
                    window_term_list_size == (cur_element_count + window_size_ - 1) / window_size_);
    CHECK_ARGUMENT(valid_windows, "invalid SINDI slot window count");
    if (immutable_enabled_) {
        auto immutable = std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                                      window_size_,
                                                                      remap_term_ids_,
                                                                      sparse_value_quant_type_,
                                                                      quantization_params_,
                                                                      allocator_);
        immutable->DeserializeWindows(reader_ref, window_term_list_size, postings_sorted);
        immutable_term_datacell_ = std::move(immutable);
        mutable_term_datacell_.reset();
        term_datacell_ = immutable_term_datacell_;
        immutable_build_started_ = true;
    } else {
        auto mutable_datacell = std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                                           window_size_,
                                                                           allocator_,
                                                                           sparse_value_quant_type_,
                                                                           quantization_params_);
        mutable_datacell->DeserializeWindows(reader_ref, window_term_list_size, postings_sorted);
        mutable_term_datacell_ = std::move(mutable_datacell);
        immutable_term_datacell_.reset();
        term_datacell_ = mutable_term_datacell_;
    }
    this->trim_deserialized_trailing_windows();

    deserialize_labels(reader_ref);
    delete_count_.store(static_cast<int64_t>(label_table_->GetAllDeletedIds().size()),
                        std::memory_order_relaxed);

    if (!slots_ && cur_element_count_ == 0) {
        this->cal_memory_usage();
        return;
    }

    if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        CHECK_ARGUMENT(has_dmq_rerank_format || deserialize_without_footer_,
                       "serialized SINDI rerank payload is not DMQ format");
        rerank_flat_->Deserialize(reader_ref);
    } else if (use_reorder_ && !slots_) {
        has_datacell_rerank_format = has_datacell_rerank_format ||
                                     detect_datacell_rerank_flat(reader_ref, cur_element_count_);
        deserialize_rerank_flat(reader_ref, rerank_flat_, allocator_, has_datacell_rerank_format);
    }

    if (remap_term_ids_ && term_id_mapper_) {
        if (slots_) {
            term_id_mapper_->DeserializeSlots(reader_ref);
        } else {
            term_id_mapper_->Deserialize(reader_ref);
        }
    }

    if (has_host_metadata) {
        metadata_filter_.DeserializeHostMetadata(reader_ref,
                                                 static_cast<uint64_t>(cur_element_count_.load()));
    } else if (has_time_metadata) {
        metadata_filter_.DeserializeTimeMetadata(reader_ref,
                                                 static_cast<uint64_t>(cur_element_count_.load()));
    }
    if (slots_) {
        validate_slots();
    }
    this->cal_memory_usage();
}

void
SINDI::serialize_immutable_window(StreamWriter& writer, const ImmutableSINDIWindow& window) const {
    ImmutableSindiTermDataCell adapter(term_id_limit_,
                                       window_size_,
                                       remap_term_ids_,
                                       sparse_value_quant_type_,
                                       quantization_params_,
                                       allocator_);
    ImmutableSindiTermDataCell::SerializeWindow(writer, window);
}

void
SINDI::deserialize_immutable_window(StreamReader& reader_ref,
                                    ImmutableSINDIWindow& window,
                                    bool postings_sorted) const {
    ImmutableSindiTermDataCell adapter(term_id_limit_,
                                       window_size_,
                                       remap_term_ids_,
                                       sparse_value_quant_type_,
                                       quantization_params_,
                                       allocator_);
    adapter.DeserializeWindow(reader_ref, window, postings_sorted);
}

std::pair<int64_t, int64_t>
SINDI::GetMinAndMaxId() const {
    int64_t min_id = INT64_MAX;
    int64_t max_id = INT64_MIN;
    std::shared_lock<std::shared_mutex> lock(this->label_lookup_mutex_);
    if (this->GetNumElements() == 0) {
        throw VsagException(ErrorType::INTERNAL_ERROR, "Label map size is zero");
    }
    for (InnerIdType i = 0; i < this->cur_element_count_; ++i) {
        if ((slots_ && slots_->records[i].empty()) || this->label_table_->IsRemoved(i)) {
            continue;
        }
        auto label = this->label_table_->GetLabelById(i);
        max_id = std::max(label, max_id);
        min_id = std::min(label, min_id);
    }
    return {min_id, max_id};
}

uint64_t
SINDI::EstimateMemory(uint64_t num_elements) const {
    uint64_t mem = 0;
    // size of label table
    mem += 2 * sizeof(int64_t) * num_elements;
    if (slots_) {
        mem += num_elements * (sizeof(Vector<uint8_t>) + 3 * sizeof(uint32_t));
        if (!use_reorder_) {
            mem += num_elements * (1 + 2ULL * avg_doc_term_length_);
        }
    }

    // size of term id + term data
    mem += avg_doc_term_length_ * num_elements *
           (sparse_value_code_size(sparse_value_quant_type_) + sizeof(uint16_t));

    if (use_reorder_) {
        uint64_t total_sparse_values = static_cast<uint64_t>(avg_doc_term_length_) * num_elements;
        if (rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
            const uint64_t estimated_term_count =
                std::min<uint64_t>(term_id_limit_, total_sparse_values);
            const uint32_t rerank_id_bits = get_bits_for_term_id_limit(
                estimated_term_count == 0 ? 0 : static_cast<uint32_t>(estimated_term_count - 1));
            mem += (total_sparse_values * rerank_id_bits + 7) / 8;
            mem += total_sparse_values;
            mem += num_elements * (sizeof(uint64_t) + sizeof(SparseDmqQuantizer::EncodedHeader));
            uint64_t estimated_codebook_count = estimated_term_count;
            if (dmq_shared_codebook_threshold_ != 0 && total_sparse_values != 0) {
                const uint64_t minimum_dedicated_term_frequency =
                    static_cast<uint64_t>(dmq_shared_codebook_threshold_) + 1;
                estimated_codebook_count =
                    std::min(estimated_term_count,
                             total_sparse_values / minimum_dedicated_term_frequency + 1);
            }
            mem += estimated_codebook_count * sizeof(SparseDmqQuantizer::Codebook);
            mem += estimated_term_count * 2 * sizeof(uint32_t);
        } else {
            const uint64_t rerank_value_size =
                rerank_type_ == SPARSE_RERANK_TYPE_FP16 ? sizeof(uint16_t) : sizeof(float);
            uint64_t rerank_code_size =
                sizeof(uint32_t) + static_cast<uint64_t>(avg_doc_term_length_) *
                                       (sizeof(uint32_t) + rerank_value_size);
            if (rerank_type_ == SPARSE_RERANK_TYPE_FP16) {
                constexpr uint64_t alignment = alignof(uint32_t);
                rerank_code_size = (rerank_code_size + alignment - 1) / alignment * alignment;
            }
            mem += num_elements * rerank_code_size;

            const auto block_size = Options::Instance().block_size_limit();
            const auto offset_bytes = num_elements * (sizeof(uint64_t) + sizeof(uint32_t));
            if (!slots_) {
                mem += ((offset_bytes + block_size - 1) / block_size) * block_size;
            }
        }
    }

    // size of term list
    mem += sizeof(std::vector<float>) * 2 * term_id_limit_;

    // size of term id mapper (unordered_map ~50B per entry + vector 4B per entry)
    if (remap_term_ids_) {
        mem += static_cast<uint64_t>(term_id_limit_) * 54;
    }

    return mem;
}

void
SINDI::GetSparseVectorByInnerId(InnerIdType inner_id,
                                SparseVector* data,
                                Allocator* specified_allocator) const {
    std::shared_lock rlock(this->global_mutex_);
    CHECK_ARGUMENT(immutable_term_datacell_ == nullptr,
                   "immutable SINDI runtime does not support GetSparseVectorByInnerId");

    if (use_reorder_) {
        read_rerank(inner_id, data, specified_allocator);
        return;
    }

    term_datacell_->GetSparseVector(inner_id, data, specified_allocator);

    // Reverse map compact IDs back to original term IDs
    if (remap_term_ids_ && term_id_mapper_) {
        for (uint32_t i = 0; i < data->len_; ++i) {
            data->ids_[i] = term_id_mapper_->ReverseMap(data->ids_[i]);
        }
    }
}

float
SINDI::CalcDistanceById(const DatasetPtr& vector,
                        int64_t id,
                        bool calculate_precise_distance) const {
    std::shared_lock rlock(this->global_mutex_);

    CHECK_ARGUMENT(vector != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(vector->GetNumElements() == 1, "single-ID distance requires one query");
    CHECK_ARGUMENT(vector->GetSparseVectors() != nullptr, "query must contain sparse vectors");

    if (use_reorder_ && calculate_precise_distance) {
        const auto [success, inner_id] = this->label_table_->TryGetIdByLabel(id);
        if (not success) {
            ThrowLabelNotFound(id);
        }
        auto* rerank_datacell = rerank_flat_.get();
        auto computer = rerank_datacell->FactoryComputer(vector->GetSparseVectors());
        float distance = 0.0F;
        query_rerank(&distance, computer, &inner_id, 1);
        return distance;
    }

    const auto [success, inner_id] = this->label_table_->TryGetIdByLabel(id);
    if (not success) {
        ThrowLabelNotFound(id);
    }
    auto sparse_query = vector->GetSparseVectors()[0];
    Vector<uint32_t> tmp_ids(allocator_);
    Vector<float> tmp_vals(allocator_);
    if (remap_term_ids_) {
        sparse_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
    }
    SINDISearchParameter search_param;
    search_param.query_prune_ratio = 0;
    auto computer = std::make_shared<SparseTermComputer>(sparse_query, search_param, allocator_);
    const QueryTermBuffers query_term_buffers(allocator_);
    return term_datacell_->CalcDistanceByInnerId(computer, inner_id, query_term_buffers);
}

DatasetPtr
SINDI::CalcDistancesById(const DatasetPtr& query,
                         const int64_t* ids,
                         int64_t count,
                         bool calculate_precise_distance,
                         int64_t topk) const {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        topk == -1 || topk > 0,
        "CalcDistancesById topk must be -1 or positive");
    CHECK_ARGUMENT(query != nullptr, "CalcDistancesById query must not be null");
    CHECK_ARGUMENT(count >= 0, "CalcDistancesById count must be non-negative");
    if (count > 0) {
        CHECK_ARGUMENT(ids != nullptr, "CalcDistancesById ids must not be null");
    }
    const int64_t num_queries = query->GetNumElements();
    CHECK_ARGUMENT(num_queries > 0, "CalcDistancesById query count must be positive");
    CHECK_ARGUMENT(query->GetSparseVectors() != nullptr,
                   "CalcDistancesById query sparse vectors must not be null");

    const auto count_size = static_cast<uint64_t>(count);
    const auto num_queries_size = static_cast<uint64_t>(num_queries);
    const auto max_distance_count = std::numeric_limits<uint64_t>::max() / sizeof(float);
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        count_size == 0 || num_queries_size <= max_distance_count / count_size,
        "CalcDistancesById distance buffer size overflows");

    auto result = Dataset::Make();
    result->NumElements(num_queries)->Dim(count)->Owner(true, allocator_);
    if (count == 0) {
        return result;
    }

    auto* distances =
        static_cast<float*>(allocator_->Allocate(sizeof(float) * num_queries_size * count_size));
    if (distances == nullptr) {
        throw VsagException(ErrorType::NO_ENOUGH_MEMORY,
                            "Failed to allocate SINDI multi-query distance buffer");
    }
    result->Distances(distances);

    std::shared_lock rlock(this->global_mutex_);

    Vector<int64_t> inner_ids(count, -1, allocator_);
    std::unordered_map<int64_t, std::vector<int64_t>> window_positions;
    Vector<float> window_dists(window_size_, 0.0F, allocator_);
    std::vector<bool> validity(num_queries_size * count_size, false);
    for (int64_t query_index = 0; query_index < num_queries; ++query_index) {
        const auto& sparse_query = query->GetSparseVectors()[query_index];
        const auto* row_ids = ids + query_index * count;
        auto* row_distances = distances + query_index * count;
        const auto validity_offset = static_cast<uint64_t>(query_index) * count_size;

        if (use_reorder_ && calculate_precise_distance) {
            auto* rerank_datacell = rerank_flat_.get();
            auto computer = rerank_datacell->FactoryComputer(&sparse_query);
            for (int64_t index = 0; index < count; ++index) {
                const auto [success, inner_id] =
                    this->label_table_->TryGetIdByLabel(row_ids[index]);
                if (not success) {
                    row_distances[index] = std::numeric_limits<float>::quiet_NaN();
                    continue;
                }
                validity[validity_offset + static_cast<uint64_t>(index)] = true;
                query_rerank(row_distances + index, computer, &inner_id, 1);
            }
            continue;
        }

        auto mapped_query = sparse_query;
        Vector<uint32_t> tmp_ids(allocator_);
        Vector<float> tmp_vals(allocator_);
        if (remap_term_ids_) {
            mapped_query = remap_sparse_vector_for_query(mapped_query, tmp_ids, tmp_vals);
        }
        SINDISearchParameter search_param;
        search_param.query_prune_ratio = 0;
        auto computer =
            std::make_shared<SparseTermComputer>(mapped_query, search_param, allocator_);
        const QueryTermBuffers query_term_buffers(allocator_);
        window_positions.clear();
        for (int64_t index = 0; index < count; ++index) {
            const auto [success, inner_id] = this->label_table_->TryGetIdByLabel(row_ids[index]);
            if (not success) {
                inner_ids[index] = -1;
                row_distances[index] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            inner_ids[index] = inner_id;
            validity[validity_offset + static_cast<uint64_t>(index)] = true;
            window_positions[inner_id / window_size_].push_back(index);
        }

        if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
            for (int64_t index = 0; index < count; ++index) {
                if (inner_ids[index] < 0) {
                    continue;
                }
                row_distances[index] = term_datacell_->CalcDistanceByInnerId(
                    computer, static_cast<uint32_t>(inner_ids[index]), query_term_buffers);
            }
        } else {
            SindiQueryContext query_context(allocator_);
            for (const auto& [window_id, positions] : window_positions) {
                std::fill(window_dists.begin(), window_dists.end(), 0.0F);
                term_datacell_->QueryWindow(window_dists.data(),
                                            static_cast<uint32_t>(window_id),
                                            computer,
                                            false,
                                            query_context);
                const auto window_start_id = window_id * window_size_;
                for (const auto position : positions) {
                    row_distances[position] =
                        1.0F + window_dists[inner_ids[position] - window_start_id];
                }
            }
        }
    }

    if (topk == -1) {
        AttachValids(result, validity, allocator_);
        return result;
    }
    return ApplyTopkWithValidity(distances, ids, count, num_queries, topk, validity, allocator_);
}

void
SINDI::SetImmutable() {
    SindiSlots::SearchScope::CheckWrite(slots_.get());
    std::scoped_lock wlock(this->global_mutex_);
    this->immutable_.store(true, std::memory_order_release);
}

void
SINDI::InitFeatures() {
    // build & add
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_BUILD_WITH_MULTI_THREAD,
        IndexFeature::SUPPORT_ADD_AFTER_BUILD,
    });

    // search
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_RANGE_SEARCH,
        IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER,
    });

    // serialize
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_SERIALIZE_FILE,
    });

    // info
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ESTIMATE_MEMORY);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS);

    // concurrency
    this->index_feature_list_->SetFeatures({IndexFeature::SUPPORT_SEARCH_CONCURRENT,
                                            IndexFeature::SUPPORT_ADD_CONCURRENT,
                                            IndexFeature::SUPPORT_UPDATE_ID_CONCURRENT,
                                            IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT});

    // metric
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_DELETE_BY_ID);
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_METRIC_TYPE_INNER_PRODUCT);
}

std::pair<int64_t, int64_t>
SINDI::get_min_max_window_id(const FilterPtr& filter) const {
    int64_t min_window_id = 0;
    auto num_windows = term_datacell_ == nullptr ? 0 : term_datacell_->GetWindowCount();
    auto max_window_id = static_cast<int64_t>(num_windows) - 1;

    // get min and max window id
    if (filter) {
        const int64_t* valid_ids = nullptr;
        int64_t valid_count = 0;
        filter->GetValidIds(&valid_ids, valid_count);
        int64_t min_inner_id = INT64_MAX;
        int64_t max_inner_id = INT64_MIN;
        int64_t id;
        for (int i = 0; i < valid_count; i++) {
            if (__builtin_expect(static_cast<long>(label_table_->CheckLabel(valid_ids[i])), 1) !=
                0) {
                id = label_table_->GetIdByLabel(valid_ids[i]);
                min_inner_id = std::min(min_inner_id, id);
                max_inner_id = std::max(max_inner_id, id);
            }
        }
        if (min_inner_id != INT64_MAX) {
            min_window_id = min_inner_id / window_size_;
        }
        if (max_inner_id != INT64_MIN) {
            max_window_id = max_inner_id / window_size_;
        }
    }

    return {min_window_id, max_window_id};
}

SparseVector
SINDI::remap_sparse_vector_for_query(const SparseVector& input,
                                     Vector<uint32_t>& tmp_ids,
                                     Vector<float>& tmp_vals) const {
    tmp_ids.clear();
    tmp_vals.clear();
    tmp_ids.reserve(input.len_);
    tmp_vals.reserve(input.len_);
    for (uint32_t i = 0; i < input.len_; ++i) {
        auto compact = term_id_mapper_->TryMap(input.ids_[i]);
        if (compact.has_value()) {
            tmp_ids.push_back(compact.value());
            float val = input.vals_[i];
            if (data_type_ == DataTypes::DATA_TYPE_FP16) {
                val = generic::FP16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[i]);
            } else if (data_type_ == DataTypes::DATA_TYPE_BF16) {
                val = generic::BF16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[i]);
            }
            tmp_vals.push_back(val);
        }
    }
    SparseVector remapped;
    remapped.len_ = static_cast<uint32_t>(tmp_ids.size());
    remapped.ids_ = tmp_ids.data();
    remapped.vals_ = tmp_vals.data();
    return remapped;
}

SparseVector
SINDI::remap_sparse_vector_for_build(const SparseVector& input, Vector<uint32_t>& tmp_ids) {
    if (doc_prune_ratio_ != 0.0F) {
        tmp_ids.clear();
        tmp_ids.reserve(input.len_);
        for (uint32_t index = 0; index < input.len_; ++index) {
            if (not term_id_mapper_->TryMap(input.ids_[index]).has_value()) {
                tmp_ids.push_back(input.ids_[index]);
            }
        }
        std::sort(tmp_ids.begin(), tmp_ids.end());
        tmp_ids.erase(std::unique(tmp_ids.begin(), tmp_ids.end()), tmp_ids.end());
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            term_id_mapper_->Size() <= term_id_limit_ &&
                tmp_ids.size() <= static_cast<uint64_t>(term_id_limit_ - term_id_mapper_->Size()),
            fmt::format("term id mapper is full: mapper size ({}) + new terms ({}) exceeds "
                        "term_id_limit ({})",
                        term_id_mapper_->Size(),
                        tmp_ids.size(),
                        term_id_limit_));
    }

    tmp_ids.resize(input.len_);
    for (uint32_t i = 0; i < input.len_; ++i) {
        tmp_ids[i] = term_id_mapper_->Map(input.ids_[i]);
    }
    SparseVector remapped;
    remapped.len_ = input.len_;
    remapped.ids_ = tmp_ids.data();
    remapped.vals_ = input.vals_;
    return remapped;
}
uint32_t
SINDI::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    SindiSlots::SearchScope::CheckWrite(slots_.get());
    std::unique_lock pin(slot_mutex_);
    if (slots_) {
        std::unique_lock lock(global_mutex_);
        std::unique_lock labels(label_lookup_mutex_);
        CHECK_ARGUMENT(!immutable_.load(), "immutable SINDI cannot remove vectors");
        if (mode == RemoveMode::FORCE_REMOVE) {
            return remove_slots(ids);
        }
        CHECK_ARGUMENT(mode == RemoveMode::MARK_REMOVE, "invalid SINDI remove mode");
        const auto removed = label_table_->MarkRemove(ids);
        delete_count_ += removed;
        live_count_ -= removed;
        return removed;
    }
    if (mode != RemoveMode::MARK_REMOVE) {
        throw VsagException(ErrorType::INVALID_ARGUMENT, "SINDI only supports MARK_REMOVE");
    }
    std::scoped_lock lock(this->global_mutex_, this->label_lookup_mutex_);
    uint32_t delete_count = this->label_table_->MarkRemove(ids);
    delete_count_.fetch_add(delete_count, std::memory_order_relaxed);
    return delete_count;
}

}  // namespace vsag
