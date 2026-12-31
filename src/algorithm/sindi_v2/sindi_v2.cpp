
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

#include "sindi_v2.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <istream>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <sstream>
#include <unordered_set>
#include <vector>

#include "algorithm/sindi/sindi_maxscore.h"
#include "analyzer/sindi_analyzer.h"
#include "datacell/extra_info_datacell_parameter.h"
#include "datacell/sparse_dmq_datacell.h"
#include "datacell/sparse_vector_datacell_parameter.h"
#include "impl/filter/filter_callback_limiter.h"
#include "impl/filter/white_list_filter.h"
#include "impl/heap/standard_heap.h"
#include "impl/reasoning/reasoning_context.h"
#include "impl/searcher/search_execution_context.h"
#include "index_feature_list.h"
#include "inner_string_params.h"
#include "io/reader_io/reader_io_parameter.h"
#include "quantization/sparse_quantization/sparse_quantizer_parameter.h"
#include "simd/bf16_simd.h"
#include "simd/fp16_simd.h"
#include "storage/empty_index_binary_set.h"
#include "storage/serialization.h"
#include "storage/serialization_tags.h"
#include "storage/tlv_section.h"
#include "utils/search_threshold.h"
#include "utils/sparse_vector_transform.h"
#include "utils/timer.h"
#include "utils/util_functions.h"
#include "vsag/allocator.h"
#include "vsag/options.h"
#include "vsag_exception.h"

namespace vsag {

namespace {

FilterPtr
lease_serial_filter(const FilterPtr& filter,
                    std::unique_ptr<ConcurrentFilterLease>& lease,
                    const std::shared_ptr<SearchExecutionContext>& resources) {
    const auto* provider =
        filter ? dynamic_cast<const ConcurrentFilterProvider*>(filter.get()) : nullptr;
    if (provider == nullptr) {
        return filter;
    }
    lease = provider->TryLease(1);
    const bool valid_lease =
        lease != nullptr and lease->evaluators.size() == 1 and lease->evaluators[0] != nullptr;
    CHECK_ARGUMENT(valid_lease, "SINDI_V2 serial filter evaluator unavailable");
    lease = ObserveSindiFilterLease(std::move(lease), resources);
    return lease->evaluators[0];
}

constexpr const char* SINDI_V2_TERM_LAYOUT_VERSION_KEY = "sindi_v2_term_layout_version";
constexpr int64_t SINDI_V2_TERM_LAYOUT_VERSION = 2;
// Older readers must reject images with tombstones, never silently revive removed labels.
constexpr int64_t SINDI_V2_DELETION_LAYOUT_VERSION = 3;

bool
is_legacy_window_parameter(const JsonType& stored) {
    if (!stored.IsString()) {
        return false;
    }
    const auto params = JsonType::Parse(stored.GetString());
    // The first SINDI footer (2025) predates term_id_limit.
    const bool has_window_options =
        params.Contains(SPARSE_TERM_ID_LIMIT) ||
        (params.Contains(SPARSE_DOC_PRUNE_RATIO) && params.Contains(USE_REORDER_KEY));
    return params.Contains(SPARSE_WINDOW_SIZE) && has_window_options &&
           !params.Contains("term_io") && !params.Contains("rerank_io");
}

bool
has_deletion_layout(const JsonType& info) {
    CHECK_ARGUMENT(info.Contains(SINDI_V2_TERM_LAYOUT_VERSION_KEY),
                   "SINDI_V2 term layout version is missing");
    const auto version = info[SINDI_V2_TERM_LAYOUT_VERSION_KEY].GetInt();
    const bool supported =
        version == SINDI_V2_TERM_LAYOUT_VERSION || version == SINDI_V2_DELETION_LAYOUT_VERSION;
    CHECK_ARGUMENT(supported, "unsupported SINDI_V2 term layout version");
    return version == SINDI_V2_DELETION_LAYOUT_VERSION;
}
constexpr const char* SINDI_V2_TERM_LAYOUT_KIND_KEY = "sindi_v2_term_layout_kind";
constexpr const char* SINDI_V2_TERM_LAYOUT_KIND = "term";
constexpr uint64_t TERM_ID_MAPPER_ENTRY_MEMORY_BYTES = 54;

class BinaryReader : public Reader {
public:
    explicit BinaryReader(Binary binary) : binary_(std::move(binary)) {
        CHECK_ARGUMENT(binary_.size <= std::numeric_limits<size_t>::max(),
                       "SINDI_V2 binary is too large");
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            offset <= binary_.size && len <= binary_.size - offset,
            "SINDI_V2 binary read is out of range");
        if (len == 0) {
            return;
        }
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            binary_.data != nullptr && dest != nullptr,
            "SINDI_V2 binary read has a null buffer");
        std::memcpy(
            dest, binary_.data.get() + static_cast<size_t>(offset), static_cast<size_t>(len));
    }

    void
    AsyncRead(uint64_t offset, uint64_t len, void* dest, CallBack callback) override {
        try {
            Read(offset, len, dest);
            callback(IOErrorCode::IO_SUCCESS, "success");
        } catch (const std::exception& error) {
            callback(IOErrorCode::IO_ERROR, error.what());
        }
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return binary_.size;
    }

private:
    Binary binary_;
};

class StreamBackedReader : public Reader {
public:
    explicit StreamBackedReader(std::istream& stream) {
        const auto cursor = stream.tellg();
        CHECK_ARGUMENT(cursor >= 0, "SINDI_V2 stream cursor is invalid");
        stream.clear();
        stream.seekg(0, std::ios::end);
        const auto end = stream.tellg();
        CHECK_ARGUMENT(end >= 0, "SINDI_V2 stream size is invalid");
        size_ = static_cast<uint64_t>(end);
        CHECK_ARGUMENT(size_ <= std::numeric_limits<size_t>::max(), "SINDI_V2 stream is too large");
        CHECK_ARGUMENT(size_ <= static_cast<uint64_t>(std::numeric_limits<std::streamsize>::max()),
                       "SINDI_V2 stream is too large");
        data_.resize(static_cast<size_t>(size_));
        stream.clear();
        stream.seekg(0, std::ios::beg);
        if (size_ != 0) {
            stream.read(reinterpret_cast<char*>(data_.data()), static_cast<std::streamsize>(size_));
            CHECK_ARGUMENT(static_cast<uint64_t>(stream.gcount()) == size_,
                           "SINDI_V2 stream read is truncated");
        }
        stream.clear();
        stream.seekg(cursor, std::ios::beg);
    }

    void
    Read(uint64_t offset, uint64_t len, void* dest) override {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            offset <= size_ && len <= size_ - offset,
            "SINDI_V2 stream read is out of range");
        if (len == 0) {
            return;
        }
        CHECK_ARGUMENT(dest != nullptr, "SINDI_V2 stream read destination is null");
        std::memcpy(dest, data_.data() + static_cast<size_t>(offset), static_cast<size_t>(len));
    }

    void
    AsyncRead(uint64_t offset, uint64_t len, void* dest, CallBack callback) override {
        try {
            Read(offset, len, dest);
            callback(IOErrorCode::IO_SUCCESS, "success");
        } catch (const std::exception& error) {
            callback(IOErrorCode::IO_ERROR, error.what());
        }
    }

    [[nodiscard]] uint64_t
    Size() const override {
        return size_;
    }

private:
    std::vector<uint8_t> data_;
    uint64_t size_{0};
};

DatasetPtr
collect_results(const DistHeapPtr& results, Allocator* allocator) {
    auto [result, dists, ids] =
        create_fast_dataset(static_cast<int64_t>(results->Size()), allocator);
    if (results->Empty()) {
        result->Dim(0)->NumElements(1);
        return result;
    }

    for (auto j = static_cast<int64_t>(results->Size() - 1); j >= 0; --j) {
        dists[j] = results->Top().first;
        ids[j] = results->Top().second;
        results->Pop();
    }
    return result;
}

Vector<uint32_t>
collect_query_term_ids(const SparseTermComputerPtr& computer, Allocator* allocator) {
    Vector<uint32_t> query_term_ids(allocator);
    while (computer->HasNextTerm()) {
        auto it = computer->NextTermIter();
        query_term_ids.push_back(computer->GetTerm(it));
    }
    computer->ResetTerm();
    return query_term_ids;
}

uint64_t
block_memory_ceil(uint64_t memory) {
    const auto block_size = Options::Instance().block_size_limit();
    return ((memory + block_size - 1) / block_size) * block_size;
}

uint32_t
get_bits_for_term_id_limit(uint32_t term_id_limit) {
    if (term_id_limit <= 1) {
        return 1;
    }

    uint32_t bits = 0;
    do {
        ++bits;
        term_id_limit >>= 1;
    } while (term_id_limit > 0);
    return bits;
}

FlattenInterfacePtr
create_rerank_flat(const IndexCommonParam& common_param,
                   const IOParamPtr& io_param,
                   const std::string& rerank_type,
                   uint32_t term_id_limit,
                   uint32_t dmq_shared_codebook_threshold) {
    if (rerank_type == SPARSE_RERANK_TYPE_DMQ8) {
        return std::make_shared<SparseDmqDataCell>(
            term_id_limit, common_param, dmq_shared_codebook_threshold);
    }
    auto rerank_param = std::make_shared<SparseVectorDataCellParameter>();
    rerank_param->io_parameter = io_param;
    auto quantizer_param = std::make_shared<SparseQuantizerParameter>();
    if (rerank_type == SPARSE_RERANK_TYPE_FP16) {
        quantizer_param->value_type = SparseQuantizerValueType::FP16;
    }
    rerank_param->quantizer_parameter = quantizer_param;
    return FlattenInterface::MakeInstance(rerank_param, common_param);
}

std::vector<uint32_t>
make_top_terms_signature(const SparseVector& vector,
                         uint32_t top_terms,
                         DataTypes data_type = DataTypes::DATA_TYPE_FLOAT) {
    std::vector<std::pair<float, uint32_t>> weighted_terms;
    weighted_terms.reserve(vector.len_);
    bool need_convert =
        (data_type == DataTypes::DATA_TYPE_FP16 || data_type == DataTypes::DATA_TYPE_BF16);
    for (uint32_t i = 0; i < vector.len_; ++i) {
        float val = 0.0F;
        if (need_convert) {
            const auto* fp16_vals = reinterpret_cast<const uint16_t*>(vector.vals_);
            if (data_type == DataTypes::DATA_TYPE_FP16) {
                val = generic::FP16ToFloat(fp16_vals[i]);
            } else {
                val = generic::BF16ToFloat(fp16_vals[i]);
            }
        } else {
            val = vector.vals_[i];
        }
        weighted_terms.emplace_back(val, vector.ids_[i]);
    }
    auto compare_by_weight = [](const auto& lhs, const auto& rhs) {
        if (lhs.first != rhs.first) {
            return lhs.first > rhs.first;
        }
        return lhs.second < rhs.second;
    };
    if (weighted_terms.size() > top_terms) {
        std::partial_sort(weighted_terms.begin(),
                          weighted_terms.begin() + top_terms,
                          weighted_terms.end(),
                          compare_by_weight);
        weighted_terms.resize(top_terms);
    } else {
        std::sort(weighted_terms.begin(), weighted_terms.end(), compare_by_weight);
    }

    std::vector<uint32_t> signature;
    signature.reserve(weighted_terms.size());
    for (const auto& [_, term_id] : weighted_terms) {
        signature.push_back(term_id);
    }
    std::sort(signature.begin(), signature.end());
    return signature;
}

std::vector<uint64_t>
make_top_terms_signature_key(const SparseVector& vector,
                             uint32_t top_terms,
                             DataTypes data_type = DataTypes::DATA_TYPE_FLOAT) {
    auto signature = make_top_terms_signature(vector, top_terms, data_type);
    return {signature.begin(), signature.end()};
}

struct RerankLayoutRecord {
    const SparseVector* vector{nullptr};
    InnerIdType inner_id{0};
    std::vector<uint64_t> signature;
};

void
write_rerank_flat_with_layout(const FlattenInterfacePtr& rerank_flat,
                              std::vector<RerankLayoutRecord>& records,
                              uint32_t rerank_layout,
                              DataTypes data_type = DataTypes::DATA_TYPE_FLOAT) {
    if (rerank_layout > 0) {
        for (auto& record : records) {
            record.signature =
                make_top_terms_signature_key(*record.vector, rerank_layout, data_type);
        }
        std::sort(records.begin(), records.end(), [](const auto& lhs, const auto& rhs) {
            if (lhs.signature != rhs.signature) {
                return lhs.signature < rhs.signature;
            }
            return lhs.inner_id < rhs.inner_id;
        });
    }

    for (const auto& record : records) {
        rerank_flat->InsertVector(record.vector, record.inner_id);
    }
}

}  // namespace

ParamPtr
SINDIV2::CheckAndMappingExternalParam(const JsonType& external_param,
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
        SINDI_LEGACY_WINDOW_SIZE,
        SPARSE_DESERIALIZE_WITHOUT_FOOTER,
        SPARSE_DESERIALIZE_WITHOUT_BUFFER,
        SPARSE_REMAP_TERM_IDS,
        SPARSE_RERANK_TYPE,
        SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD,
        SPARSE_IMMUTABLE,
        "posting_cache_capacity_bytes",
        "rerank_layout",
        "term_io",
        "rerank_io",
    };
    for (const auto& [key, value] : external_param.GetInnerJson()->items()) {
        (void)value;
        CHECK_ARGUMENT(supported_keys.find(key) != supported_keys.end(),
                       fmt::format("invalid config param: {}", key));
    }
    auto ptr = std::make_shared<SINDIV2Parameter>();
    ptr->FromJson(external_param);
    ApplyDefaultExtraInfoParam(ptr, common_param);
    return ptr;
}

void
SINDIV2::ApplyDefaultExtraInfoParam(const SINDIV2ParameterPtr& param,
                                    const IndexCommonParam& common_param) {
    // The sparse parameters carry no extra-info block; give the index the same in-memory
    // default HGraph uses so the extra-info records have somewhere to live.
    if (common_param.extra_info_size_ > 0 and param->extra_info_param == nullptr) {
        param->extra_info_param = std::make_shared<ExtraInfoDataCellParameter>();
        param->extra_info_param->io_parameter =
            IOParameter::CreateDefault(IO_TYPE_VALUE_BLOCK_MEMORY_IO);
    }
}

void
SINDIV2::check_extra_infos(const DatasetPtr& base) const {
    // Each record is copied with the index's width, so a missing or narrower buffer would be read
    // past its end.
    if (this->extra_infos_ != nullptr) {
        CHECK_ARGUMENT(base->GetExtraInfos() != nullptr, "extra_infos is nullptr");
        CHECK_ARGUMENT(base->GetExtraInfoSize() == static_cast<int64_t>(this->extra_info_size_),
                       "extra_infos size mismatch");
    }
}

SINDIV2::SINDIV2(const SINDIV2ParameterPtr& param, const IndexCommonParam& common_param)
    : InnerIndexInterface(param, common_param),
      term_id_limit_(param->term_id_limit),
      window_size_(param->window_size),
      use_reorder_(param->use_reorder),
      sparse_value_quant_type_(param->sparse_value_quant_type),
      rerank_type_(param->rerank_type),
      dmq_shared_codebook_threshold_(param->dmq_shared_codebook_threshold),
      metadata_filter_(common_param.allocator_.get()),
      build_term_prune_ratio_(param->term_prune_ratio),
      build_term_retain_threshold_(param->term_retain_threshold),
      doc_prune_ratio_(param->doc_prune_ratio),
      quantization_params_(std::make_shared<QuantizationParams>()),
      avg_doc_term_length_(param->avg_doc_term_length),
      remap_term_ids_(param->remap_term_ids),
      immutable_enabled_(param->immutable),
      rerank_layout_(param->rerank_layout),
      param_(param),
      common_param_(common_param) {
    CHECK_ARGUMENT(window_size_ > 0, "window_size must be in (0, 65536]");
    CHECK_ARGUMENT(window_size_ <= 65536, "window_size must be in (0, 65536]");
    CHECK_ARGUMENT(term_id_limit_ > 0, "term_id_limit must be > 0");
    if (remap_term_ids_) {
        term_id_mapper_ =
            std::make_shared<TermIdMapper>(term_id_limit_, common_param.allocator_.get());
    }
    if (use_reorder_) {
        const uint32_t rerank_term_id_limit =
            remap_term_ids_ ? std::numeric_limits<uint32_t>::max() : term_id_limit_;
        rerank_flat_ = create_rerank_flat(common_param,
                                          param->rerank_io_parameter,
                                          rerank_type_,
                                          rerank_term_id_limit,
                                          dmq_shared_codebook_threshold_);
    }
    if (immutable_enabled_) {
        term_datacell_ = std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                                      window_size_,
                                                                      remap_term_ids_,
                                                                      sparse_value_quant_type_,
                                                                      quantization_params_,
                                                                      allocator_);
    } else {
        term_datacell_ = std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                                    window_size_,
                                                                    allocator_,
                                                                    sparse_value_quant_type_,
                                                                    quantization_params_);
    }
}

MutableSindiTermDataCellPtr
SINDIV2::get_mutable_term_datacell() const {
    auto mutable_datacell = std::dynamic_pointer_cast<MutableSindiTermDataCell>(term_datacell_);
    CHECK_ARGUMENT(mutable_datacell != nullptr,
                   "SINDIV2 mutable operation requires MutableSindiTermDataCell");
    return mutable_datacell;
}

std::unordered_map<std::string, uint64_t>
SINDIV2::GetMemoryUsageDetail() const {
    std::shared_lock rlock(this->global_mutex_);
    if (rerank_type_ != SPARSE_RERANK_TYPE_DMQ8 || rerank_flat_ == nullptr) {
        return {};
    }
    return {{"rerank_backend", rerank_flat_->GetMemoryUsage()}};
}

AnalyzerBasePtr
SINDIV2::CreateAnalyzer(const AnalyzerParam& param) const {
    return std::make_shared<SINDIAnalyzer>(this, param);
}

std::string
SINDIV2::GetStats() const {
    AnalyzerParam param(allocator_);
    auto stats = CreateAnalyzer(param)->GetStats();
    stats["window_size"].SetUint64(window_size_);
    stats["term_id_limit"].SetUint64(term_id_limit_);
    stats["doc_prune_ratio"].SetFloat(doc_prune_ratio_);
    stats["use_reorder"].SetBool(use_reorder_);
    stats["immutable"].SetBool(immutable_enabled_);
    if (GetNumElements() == 0) {
        stats["_analysis"]["skipped"]["structure"].SetString("index is empty");
    }
    AddAnalysisMetadata(stats, GetName(), "stats", "complete");
    return stats.Dump(4);
}

std::string
SINDIV2::AnalyzeIndexBySearch(const SearchRequest& request) {
    AnalyzerParam param(allocator_);
    param.search_params = request.params_str_;
    param.topk = request.topk_;
    auto analyzer = CreateAnalyzer(param);
    if (!request.query_) {
        auto stats = analyzer->GetStats();
        AddAnalysisMetadata(stats, GetName(), "stats", "complete");
        return stats.Dump(4);
    }
    const bool valid_topk = request.mode_ == SearchMode::RANGE_SEARCH || request.topk_ > 0;
    CHECK_ARGUMENT(valid_topk, "analysis topk must be greater than 0");
    CHECK_ARGUMENT(request.query_->GetNumElements() > 0, "analysis requires at least one query");
    auto stats = GetNumElements() == 0 ? JsonType() : analyzer->AnalyzeIndexBySearch(request);
    const bool empty = stats.GetInnerJson()->empty();
    if (empty) {
        stats["_analysis"]["skipped"]["search"].SetString("index is empty");
    }
    AddAnalysisMetadata(stats,
                        GetName(),
                        "search",
                        empty ? "not_applicable" : "complete",
                        request.query_->GetNumElements(),
                        request.topk_);
    return stats.Dump(4);
}

SparseVector
SINDIV2::sort_and_prune_sparse_vector_for_build(const SparseVector& input,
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

    sorted_terms.clear();
    sorted_terms.reserve(input.len_);
    for (uint32_t index = 0; index < input.len_; ++index) {
        float val = 0.0F;
        if (data_type_ == DataTypes::DATA_TYPE_FP16) {
            val = generic::FP16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[index]);
        } else if (data_type_ == DataTypes::DATA_TYPE_BF16) {
            val = generic::BF16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[index]);
        } else {
            val = input.vals_[index];
        }
        sorted_terms.emplace_back(input.ids_[index], val);
    }
    // Legacy dictionaries assign unpruned term IDs in input order.
    if (doc_prune_ratio_ != 0.F || GetIndexType() != IndexType::SINDI) {
        std::sort(sorted_terms.begin(), sorted_terms.end(), [](const auto& lhs, const auto& rhs) {
            if (lhs.second != rhs.second) {
                return lhs.second > rhs.second;
            }
            return lhs.first < rhs.first;
        });
    }

    auto retained_count = static_cast<uint32_t>(sorted_terms.size());
    if (sorted_terms.size() > 1 && doc_prune_ratio_ != 0.0F) {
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

Vector<uint8_t>
SINDIV2::init_quantization_params(const DatasetPtr& base) {
    float min_val = std::numeric_limits<float>::max();
    float max_val = std::numeric_limits<float>::lowest();
    bool has_value = false;
    Vector<std::pair<uint32_t, float>> sorted_terms(allocator_);
    Vector<uint32_t> pruned_ids(allocator_);
    Vector<float> pruned_vals(allocator_);
    const auto* sparse_vectors = base->GetSparseVectors();
    const auto* ids = base->GetIds();
    const auto data_num = base->GetNumElements();
    Vector<uint8_t> accepted_documents(static_cast<uint64_t>(data_num), 0, allocator_);
    bool labels_strictly_increasing = true;
    for (int64_t document = 1; document < data_num; ++document) {
        if (ids[document] <= ids[document - 1]) {
            labels_strictly_increasing = false;
            break;
        }
    }
    std::unordered_set<int64_t> accepted_labels;
    if (not labels_strictly_increasing) {
        accepted_labels.reserve(static_cast<uint64_t>(data_num));
    }
    for (int64_t document = 0; document < data_num; ++document) {
        const auto& sparse_vector = sparse_vectors[document];
        if (sparse_vector.len_ == 0 ||
            (not labels_strictly_increasing && accepted_labels.count(ids[document]) != 0)) {
            continue;
        }
        try {
            // Calibrate on the original weights like SINDI. Using only retained
            // weights can turn a surviving posting into a zero-code non-match.
            this->sort_and_prune_sparse_vector_for_build(
                sparse_vector, sorted_terms, pruned_ids, pruned_vals);
            // Unpruned legacy builds retain input order for vocabulary assignment.
            for (const auto& term : sorted_terms) {
                min_val = std::min(min_val, term.second);
                max_val = std::max(max_val, term.second);
            }
            has_value = true;
            accepted_documents[document] = 1;
            if (not labels_strictly_increasing) {
                accepted_labels.insert(ids[document]);
            }
        } catch (const VsagException&) {
            continue;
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
    return accepted_documents;
}

std::vector<int64_t>
SINDIV2::Add(const DatasetPtr& base) {
    std::lock_guard mutation(mutation_mutex_);
    std::scoped_lock wlock(this->global_mutex_);
    return add(base);
}

std::vector<int64_t>
SINDIV2::add(const DatasetPtr& base) {
    CHECK_ARGUMENT(not immutable_enabled_, "immutable SINDIV2 does not support Add");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        not use_reorder_ || param_->rerank_io_parameter->GetTypeName() != IO_TYPE_VALUE_READER_IO,
        "SINDIV2 reader_io is not writable and cannot be used for rerank builds");
    if (rerank_type_ == SPARSE_RERANK_TYPE_DMQ8 && cur_element_count_ != 0) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "SINDIV2 DMQ rerank does not support incremental Add");
    }

    const auto mutable_term_datacell = this->get_mutable_term_datacell();

    std::vector<int64_t> failed_ids;

    auto data_num = base->GetNumElements();
    CHECK_ARGUMENT(data_num > 0, "data_num is zero when add vectors");
    this->check_extra_infos(base);
    const auto current_element_count = cur_element_count_.load();
    auto metadata_build = metadata_filter_.PrepareBuild(base, current_element_count, window_size_);
    const auto first_inner_id = static_cast<uint32_t>(current_element_count);

    const auto* sparse_vectors = base->GetSparseVectors();
    const auto* ids = base->GetIds();
    const auto* extra_info = base->GetExtraInfos();
    const auto extra_info_size = base->GetExtraInfoSize();

    Vector<uint8_t> accepted_documents(allocator_);
    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8 && cur_element_count_ == 0) {
        accepted_documents = this->init_quantization_params(base);
    }

    Vector<std::pair<uint32_t, float>> sorted_terms(allocator_);
    Vector<uint32_t> pruned_ids(allocator_);
    Vector<float> pruned_vals(allocator_);
    Vector<uint32_t> remapped_ids(allocator_);
    const auto first_affected_window = cur_element_count_ / window_size_;
    int64_t last_affected_window = -1;
    std::vector<SparseVector> dmq_rerank_vectors;
    if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        dmq_rerank_vectors.reserve(data_num);
    }
    std::vector<RerankLayoutRecord> rerank_layout_records;
    if (use_reorder_ && rerank_layout_ > 0) {
        rerank_layout_records.reserve(data_num);
    }
    for (int64_t position = 0; position < data_num; ++position) {
        const auto i =
            metadata_build.Enabled()
                ? static_cast<int64_t>(metadata_build.SourceIndex(static_cast<uint32_t>(position)))
                : position;
        const auto& sparse_vector = sparse_vectors[i];
        if (not accepted_documents.empty() && accepted_documents[i] == 0) {
            failed_ids.push_back(ids[i]);
            continue;
        }
        if (accepted_documents.empty() && label_table_->CheckLabel(ids[i])) {
            failed_ids.push_back(ids[i]);
            logger::warn("id ({}) already exists", ids[i]);
            continue;
        }
        if (accepted_documents.empty() && sparse_vector.len_ <= 0) {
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
                mutable_term_datacell->InsertVector(remapped,
                                                    static_cast<uint32_t>(cur_element_count_));
            } else {
                mutable_term_datacell->InsertVector(pruned,
                                                    static_cast<uint32_t>(cur_element_count_));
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

        if (extra_infos_ != nullptr) {
            extra_infos_->InsertExtraInfo(extra_info + i * extra_info_size, cur_element_count_);
        }

        if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
            dmq_rerank_vectors.push_back(sparse_vectors[i]);
        } else if (use_reorder_ && rerank_layout_ == 0) {
            rerank_flat_->InsertVector(sparse_vectors + i, cur_element_count_);
        } else if (use_reorder_) {
            rerank_layout_records.push_back(
                {sparse_vectors + i, static_cast<InnerIdType>(cur_element_count_), {}});
        }

        metadata_build.RecordSuccess(static_cast<uint32_t>(position));
        last_affected_window = cur_element_count_ / window_size_;
        cur_element_count_++;
    }

    if (not dmq_rerank_vectors.empty()) {
        rerank_flat_->BatchInsertVector(dmq_rerank_vectors.data(),
                                        static_cast<InnerIdType>(dmq_rerank_vectors.size()));
    }
    if (use_reorder_ && rerank_layout_ > 0) {
        write_rerank_flat_with_layout(
            rerank_flat_, rerank_layout_records, rerank_layout_, data_type_);
    }
    metadata_filter_.CommitBuild(
        std::move(metadata_build), first_inner_id, static_cast<uint32_t>(cur_element_count_));

    for (int64_t window = first_affected_window; window <= last_affected_window; ++window) {
        mutable_term_datacell->SortByValue(static_cast<uint32_t>(window));
    }
    this->cal_memory_usage();
    return failed_ids;
}

std::vector<int64_t>
SINDIV2::Build(const DatasetPtr& base) {
    std::lock_guard mutation(mutation_mutex_);
    std::unique_lock lock(global_mutex_);
    // Mutable SINDI clients use repeated Build calls to append batches.
    const bool can_build =
        cur_element_count_ == 0 || (GetIndexType() == IndexType::SINDI && !immutable_enabled_);
    CHECK_ARGUMENT(can_build, "SINDIV2 has already been built");
    if (immutable_enabled_) {
        return this->build_immutable(base);
    }
    auto failed_ids = this->add(base);
    this->get_mutable_term_datacell()->PruneTerms(build_term_prune_ratio_,
                                                  build_term_retain_threshold_);
    this->get_mutable_term_datacell()->Finalize();
    this->cal_memory_usage();
    return failed_ids;
}

std::vector<int64_t>
SINDIV2::build_immutable(const DatasetPtr& base) {
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        not use_reorder_ || param_->rerank_io_parameter->GetTypeName() != IO_TYPE_VALUE_READER_IO,
        "SINDIV2 reader_io is not writable and cannot be used for rerank builds");
    const auto data_num = base->GetNumElements();
    CHECK_ARGUMENT(data_num > 0, "data_num is zero when build immutable SINDIV2");
    this->check_extra_infos(base);
    const auto* sparse_vectors = base->GetSparseVectors();
    const auto* ids = base->GetIds();
    const auto* extra_info = base->GetExtraInfos();
    const auto extra_info_size = base->GetExtraInfoSize();
    auto metadata_build = metadata_filter_.PrepareBuild(base, 0, window_size_);

    Vector<uint8_t> accepted_documents(allocator_);
    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        accepted_documents = this->init_quantization_params(base);
    }

    auto immutable = std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                                  window_size_,
                                                                  remap_term_ids_,
                                                                  sparse_value_quant_type_,
                                                                  quantization_params_,
                                                                  allocator_);
    immutable->Reserve(static_cast<uint32_t>(align_up(data_num, window_size_) / window_size_));
    MutableSindiTermDataCellPtr staging;
    const auto create_staging = [this]() {
        return std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                          window_size_,
                                                          allocator_,
                                                          sparse_value_quant_type_,
                                                          quantization_params_);
    };
    std::vector<int64_t> failed_ids;
    Vector<std::pair<uint32_t, float>> sorted_terms(allocator_);
    Vector<uint32_t> pruned_ids(allocator_);
    Vector<float> pruned_vals(allocator_);
    Vector<uint32_t> remapped_ids(allocator_);
    std::vector<SparseVector> dmq_rerank_vectors;
    if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        dmq_rerank_vectors.reserve(data_num);
    }
    std::vector<RerankLayoutRecord> rerank_layout_records;
    if (use_reorder_ && rerank_layout_ > 0) {
        rerank_layout_records.reserve(data_num);
    }
    for (int64_t position = 0; position < data_num; ++position) {
        const auto i =
            metadata_build.Enabled()
                ? static_cast<int64_t>(metadata_build.SourceIndex(static_cast<uint32_t>(position)))
                : position;
        const auto& sparse_vector = sparse_vectors[i];
        if ((not accepted_documents.empty() && accepted_documents[i] == 0) ||
            (accepted_documents.empty() &&
             (label_table_->CheckLabel(ids[i]) || sparse_vector.len_ == 0))) {
            failed_ids.push_back(ids[i]);
            continue;
        }
        if (staging == nullptr) {
            staging = create_staging();
        }
        try {
            const auto local_id = static_cast<uint32_t>(cur_element_count_ % window_size_);
            const auto pruned = this->sort_and_prune_sparse_vector_for_build(
                sparse_vector, sorted_terms, pruned_ids, pruned_vals);
            if (remap_term_ids_) {
                const auto remapped = remap_sparse_vector_for_build(pruned, remapped_ids);
                staging->InsertVector(remapped, local_id);
            } else {
                staging->InsertVector(pruned, local_id);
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
        if (extra_infos_ != nullptr) {
            extra_infos_->InsertExtraInfo(extra_info + i * extra_info_size, cur_element_count_);
        }
        if (use_reorder_ && rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
            dmq_rerank_vectors.push_back(sparse_vectors[i]);
        } else if (use_reorder_ && rerank_layout_ == 0) {
            rerank_flat_->InsertVector(sparse_vectors + i, cur_element_count_);
        } else if (use_reorder_) {
            rerank_layout_records.push_back(
                {sparse_vectors + i, static_cast<InnerIdType>(cur_element_count_), {}});
        }
        metadata_build.RecordSuccess(static_cast<uint32_t>(position));
        cur_element_count_++;
        if (cur_element_count_ % window_size_ == 0) {
            staging->PruneTerms(build_term_prune_ratio_,
                                build_term_retain_threshold_,
                                align_up(data_num, window_size_) / window_size_);
            staging->SortByValue(0);
            staging->Compact();
            immutable->AppendWindow(staging->GetWindow(0));
            staging.reset();
        }
    }
    if (staging != nullptr && staging->total_count_ > 0) {
        staging->PruneTerms(build_term_prune_ratio_,
                            build_term_retain_threshold_,
                            align_up(data_num, window_size_) / window_size_);
        staging->SortByValue(0);
        staging->Compact();
        immutable->AppendWindow(staging->GetWindow(0));
        staging.reset();
    }
    if (not dmq_rerank_vectors.empty()) {
        rerank_flat_->BatchInsertVector(dmq_rerank_vectors.data(),
                                        static_cast<InnerIdType>(dmq_rerank_vectors.size()));
    }
    if (use_reorder_ && rerank_layout_ > 0) {
        write_rerank_flat_with_layout(
            rerank_flat_, rerank_layout_records, rerank_layout_, data_type_);
    }
    metadata_filter_.CommitBuild(
        std::move(metadata_build), 0, static_cast<uint32_t>(cur_element_count_));
    term_datacell_ = std::move(immutable);
    this->cal_memory_usage();
    return failed_ids;
}

uint32_t
SINDIV2::Remove(const std::vector<int64_t>& ids, RemoveMode mode) {
    CHECK_ARGUMENT(mode == RemoveMode::MARK_REMOVE, "SINDI_V2 only supports MARK_REMOVE");
    std::lock_guard mutation(mutation_mutex_);
    std::scoped_lock lock(global_mutex_, label_lookup_mutex_);
    const auto removed = label_table_->MarkRemove(ids);
    delete_count_.fetch_add(removed);
    return removed;
}

DatasetPtr
SINDIV2::ExportIDs() const {
    std::shared_lock lock(global_mutex_);
    auto result = InnerIndexInterface::ExportIDs();
    if (GetNumberRemoved() > 0) {
        auto* ids = const_cast<int64_t*>(result->GetIds());
        int64_t live = 0;
        for (int64_t i = 0; i < result->GetNumElements(); ++i) {
            if (!label_table_->IsRemoved(i)) {
                ids[live++] = ids[i];
            }
        }
        result->NumElements(live);
    }
    return result;
}

bool
SINDIV2::UpdateId(int64_t old_id, int64_t new_id) {
    std::lock_guard mutation(mutation_mutex_);
    std::unique_lock lock(global_mutex_);
    return InnerIndexInterface::UpdateId(old_id, new_id);
}

bool
SINDIV2::UpdateVector(int64_t id, const DatasetPtr& new_base, bool /*force_update*/) {
    // Keep the label lookup and compatibility check on the same storage snapshot.
    std::lock_guard mutation(mutation_mutex_);
    std::shared_lock lock(global_mutex_);
    if (rerank_type_ == SPARSE_RERANK_TYPE_DMQ8) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                            "SINDI_V2 DMQ rerank does not support UpdateVector");
    }
    const bool valid_input =
        new_base && new_base->GetNumElements() == 1 && new_base->GetSparseVectors() != nullptr;
    CHECK_ARGUMENT(valid_input, "UpdateVector requires one sparse vector");
    const auto inner_id = label_table_->GetIdByLabel(id);
    auto candidate = new_base->GetSparseVectors()[0];
    const bool valid_vector =
        candidate.len_ == 0 || (candidate.ids_ != nullptr && candidate.vals_ != nullptr);
    CHECK_ARGUMENT(valid_vector, "invalid sparse vector");
    Vector<float> rounded(allocator_);
    if (rerank_type_ == SPARSE_RERANK_TYPE_FP16) {
        rounded.reserve(candidate.len_);
        for (uint32_t i = 0; i < candidate.len_; ++i) {
            rounded.push_back(generic::FP16ToFloat(generic::FloatToFP16(candidate.vals_[i])));
        }
        candidate.vals_ = rounded.data();
    }
    SparseVector stored{};
    get_sparse_vector_locked(inner_id, &stored, allocator_);
    auto release = [this](SparseVector* vector) {
        allocator_->Deallocate(vector->ids_);
        allocator_->Deallocate(vector->vals_);
    };
    std::unique_ptr<SparseVector, decltype(release)> guard(&stored, release);
    return is_subset_of_sparse_vector(stored, candidate);
}

DatasetPtr
SINDIV2::KnnSearch(const DatasetPtr& query,
                   int64_t k,
                   const std::string& parameters,
                   const FilterPtr& filter) const {
    return KnnSearch(query, k, parameters, filter, allocator_);
}

DatasetPtr
SINDIV2::KnnSearch(const DatasetPtr& query,
                   int64_t k,
                   const std::string& parameters,
                   const FilterPtr& filter,
                   vsag::Allocator* allocator) const {
    return knn_search(query, k, parameters, filter, allocator, SindiV2SearchProfile::Clock::now());
}

DatasetPtr
SINDIV2::knn_search(const DatasetPtr& query,
                    int64_t k,
                    const std::string& parameters,
                    const FilterPtr& filter,
                    Allocator* allocator,
                    SindiV2SearchProfile::Clock::time_point entry_time) const {
    std::shared_lock rlock(this->global_mutex_);
    auto* search_allocator = allocator != nullptr ? allocator : allocator_;
    const auto threshold = ParseSearchThreshold(parameters);

    const auto* sparse_vectors = query->GetSparseVectors();
    CHECK_ARGUMENT(query->GetNumElements() == 1, "num of query should be 1");
    CHECK_ARGUMENT(k > 0, "k must be greater than 0");
    auto sparse_query = sparse_vectors[0];
    CHECK_ARGUMENT(
        sparse_query.len_ > 0,
        fmt::format("query->GetSparseVectors()->len_ ({}) is invalid", sparse_query.len_));
    SearchStatistics statistics;
    SINDIV2SearchParameter search_param;
    search_param.FromJson(JsonType::Parse(parameters));
    auto execution = make_sindi_v2_profile(search_param, entry_time);
    SindiV2FailureDiagnostics failure_diagnostics(execution, statistics);
    SindiCpuTimer caller_cpu_timer(execution.profile_cpu, execution.caller_cpu);
    CHECK_ARGUMENT(k <= std::numeric_limits<int64_t>::max() / SPARSE_AMPLIFICATION_FACTOR,
                   "k is too large to derive the SINDI_V2 candidate limit");
    if (search_param.use_maxscore) {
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
    const auto max_candidate_count = SPARSE_AMPLIFICATION_FACTOR * k;
    CHECK_ARGUMENT(search_param.n_candidate <= static_cast<uint64_t>(max_candidate_count),
                   fmt::format("n_candidate ({}) should be less than {} * k ({})",
                               search_param.n_candidate,
                               SPARSE_AMPLIFICATION_FACTOR,
                               k));
    const auto candidate_count = !search_param.legacy_search && search_param.n_candidate == 0
                                     ? static_cast<uint64_t>(max_candidate_count)
                                     : static_cast<uint64_t>(search_param.n_candidate);
    InnerSearchParam inner_param;
    inner_param.ef = std::max(candidate_count, static_cast<uint64_t>(k));
    inner_param.topk = k;
    if (search_param.enable_time_record) {
        inner_param.time_cost = std::make_shared<Timer>();
        inner_param.time_cost->SetThreshold(search_param.timeout_ms);
    }
    inner_param.distance_threshold = threshold;
    inner_param.enable_reorder = use_reorder_;

    auto filter_callback_remaining =
        filter != nullptr and search_param.filter_callback_limit > 0
            ? std::make_shared<uint64_t>(search_param.filter_callback_limit)
            : nullptr;
    const uint64_t* filter_callback_remaining_ptr = filter_callback_remaining.get();
    SindiParallelStatistics partition_diagnostics;
    partition_diagnostics.profile_search = execution.enabled;
    SindiParallelState partition_state;
    partition_state.diagnostics = &partition_diagnostics;
    const bool can_partition =
        search_param.window_parallelism > 1 && search_resources_ && immutable_enabled_ &&
        std::dynamic_pointer_cast<ImmutableSindiTermDataCell>(term_datacell_) != nullptr;
    const bool supported_parallelism = !search_param.legacy_search ||
                                       search_param.window_parallelism == 1 || !search_resources_ ||
                                       can_partition;
    CHECK_ARGUMENT(supported_parallelism,
                   "SINDI parallel search requires an immutable in-memory datacell");
    partition_state.resources = search_resources_;
    partition_state.user_filter = filter;
    partition_state.requested = search_param.window_parallelism;
    partition_state.ratio = search_param.parallel_n_candidate_ratio;
    partition_state.planning_topk = threshold.has_value() ? inner_param.ef : inner_param.topk;
    partition_state.callback_limit = search_param.filter_callback_limit;
    partition_state.deadline = execution.deadline;
    partition_state.clear_window_scratch = true;
    const auto finish = [&](const DatasetPtr& result) {
        caller_cpu_timer.Stop();
        execution.DigestResults(result);
        if (GetIndexType() == IndexType::SINDI) {
            result->Statistics(SindiExecutionStatistics(statistics.ToJson(),
                                                        can_partition ? &partition_state : nullptr,
                                                        execution.caller_cpu,
                                                        search_param.profile_cpu,
                                                        search_param.window_parallelism));
        } else {
            result->Statistics(execution.Dump(statistics));
        }
        execution.CheckDeadline();
        return result;
    };
    const auto empty_result = [&] {
        if (can_partition) {
            partition_state.plan = SindiParallelPlan::Make(
                0, inner_param.ef, partition_state.ratio, partition_state.planning_topk);
            execution.parallel = true;
        }
        auto [result, distances, ids] = create_fast_dataset(0, search_allocator);
        return finish(result);
    };
    if (cur_element_count_ == 0) {
        return empty_result();
    }
    const auto metadata_route = metadata_filter_.Classify(query, window_size_);
    if (metadata_route.kind == SindiHostRouteKind::EMPTY) {
        execution.fallback = "empty_route";
        return empty_result();
    }

    SparseVector effective_query = sparse_query;
    Vector<uint32_t> tmp_ids(search_allocator);
    Vector<float> tmp_vals(search_allocator);
    if (remap_term_ids_) {
        effective_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
        if (search_param.legacy_search && (effective_query.len_ == 0U)) {
            return empty_result();
        }
    }

    auto computer = std::make_shared<SparseTermComputer>(
        effective_query, search_param, search_allocator, term_datacell_->GetWindowCount());
    const SparseVector* rerank_query = (remap_term_ids_ && use_reorder_) ? &sparse_query : nullptr;

    const bool partition_eligible = can_partition && !computer->sorted_query_.empty();
    execution.parallel = partition_eligible;
    if (partition_eligible and search_param.parallel_rerank_reads) {
        execution.rerank_execution.resources = search_resources_.get();
        if (search_resources_->reads != nullptr) {
            execution.rerank_execution.isolated = true;
            execution.rerank_execution.io_workers = search_resources_->reads->workers;
        }
        execution.rerank_execution.requested = search_param.window_parallelism;
        execution.rerank_execution.profile_search = execution.enabled;
        execution.rerank_execution.profile_cpu = execution.profile_cpu;
    }
    partition_state.profile_cpu = execution.profile_cpu;
    const auto map_filter = [&](const FilterPtr& evaluator) -> FilterPtr {
        auto mapped = create_search_filter(evaluator);
        metadata_filter_.ApplyFilter(metadata_route, mapped);
        return mapped;
    };
    partition_state.map_filter = map_filter;
    // Providers cannot be called directly. A serial fallback leases one evaluator
    // and keeps that lease alive until result processing has completed.
    std::unique_ptr<ConcurrentFilterLease> serial_lease;
    const auto serial_filter =
        partition_eligible ? filter : lease_serial_filter(filter, serial_lease, search_resources_);
    inner_param.is_inner_id_allowed =
        map_filter(partition_eligible
                       ? filter
                       : create_filter_callback_limiter(serial_filter, filter_callback_remaining));

    SindiQueryContext query_context(search_allocator);
    auto query_term_ids = collect_query_term_ids(computer, search_allocator);
    {
        QueryProfileTimer timer(execution.enabled ? &execution.prepare_ns : nullptr);
        query_context.query_term_buffers =
            term_datacell_->LoadQueryTermBuffers(query_term_ids, search_allocator);
    }
    execution.query_terms = query_term_ids.size();
    const bool use_term_lists_heap_insert =
        effective_query.len_ != 0 &&
        UseTermListsHeapInsert(search_param, inner_param.distance_threshold);

    auto result = search_impl<KNN_SEARCH>(computer,
                                          inner_param,
                                          search_allocator,
                                          use_term_lists_heap_insert,
                                          query_context,
                                          execution,
                                          rerank_query,
                                          &statistics,
                                          filter_callback_remaining_ptr,
                                          metadata_route,
                                          nullptr,
                                          partition_eligible ? &partition_state : nullptr,
                                          search_param.use_maxscore);
    return finish(result);
}

template <InnerSearchMode mode>
DatasetPtr
SINDIV2::search_impl(const SparseTermComputerPtr& computer,
                     const InnerSearchParam& inner_param,
                     Allocator* allocator,
                     bool use_term_lists_heap_insert,
                     SindiQueryContext& query_context,
                     SindiV2SearchProfile& profile,
                     const SparseVector* original_query,
                     SearchStatistics* statistics,
                     const uint64_t* filter_callback_remaining,
                     const SindiMetadataSearchRoute& metadata_route,
                     ReasoningContext* reasoning_ctx,
                     SindiParallelState* parallel,
                     bool use_maxscore) const {
    MaxHeap heap(CompareByFirst{use_maxscore}, allocator);
    int64_t k = 0;

    if constexpr (mode == KNN_SEARCH) {
        k = inner_param.topk;
    }

    Vector<float> dists(parallel == nullptr && !use_maxscore ? window_size_ : 0, 0.0F, allocator);
    auto filter = inner_param.is_inner_id_allowed;
    auto [min_window_id, max_window_id] = this->get_min_max_window_id(filter);
    SindiMetadataFilter::ApplyWindowRoute(
        metadata_route, window_size_, min_window_id, max_window_id);
    const bool has_effective_query_terms = not computer->sorted_query_.empty();
    Vector<BucketIdType> visited_windows(allocator);

    const auto consume_window = [&](uint32_t window_id,
                                    const SparseTermComputerPtr& computer,
                                    Vector<float>& dists,
                                    SindiQueryContext& query_context) {
        QueryProfileTimer consume_timer(profile.enabled ? &profile.consume_ns : nullptr);
        ++profile.consumed_windows;
        const auto window_start_id = window_id * window_size_;
        if (reasoning_ctx != nullptr) {
            visited_windows.push_back(static_cast<BucketIdType>(window_id));
            reasoning_ctx->AddSearchHop();
        }
        bool filter_callback_limit_reached = false;
        if (not has_effective_query_terms) {
            // No retained query terms: approximate IP is zero, hence public distance is 1.
            uint32_t valid_window_size = 0;
            if (window_start_id < static_cast<uint64_t>(cur_element_count_)) {
                const auto remaining_count =
                    static_cast<uint64_t>(cur_element_count_) - window_start_id;
                valid_window_size =
                    static_cast<uint32_t>(std::min<uint64_t>(window_size_, remaining_count));
            }
            for (uint32_t local_id = 0; local_id < valid_window_size; ++local_id) {
                const auto inner_id = window_start_id + local_id;
                if (reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordVisit(
                        inner_id, 1.0F, reasoning_ctx->CurrentHop());  // [reasoning]
                }
                if (filter != nullptr) {
                    const bool valid = filter->CheckValid(inner_id);
                    filter_callback_limit_reached =
                        filter_callback_remaining != nullptr && *filter_callback_remaining == 0;
                    if (not valid) {
                        if (reasoning_ctx != nullptr) {
                            reasoning_ctx->RecordFilterReject(inner_id);  // [reasoning]
                        }
                        if (filter_callback_limit_reached) {
                            break;
                        }
                        continue;
                    }
                }
                if (inner_param.distance_threshold.has_value() && not inner_param.enable_reorder &&
                    1.0F > inner_param.distance_threshold.value()) {
                    if (filter_callback_limit_reached) {
                        break;
                    }
                    continue;
                }
                if constexpr (mode == KNN_SEARCH) {
                    heap.emplace(0.0F, inner_id);
                    if (heap.size() > inner_param.ef) {
                        if (reasoning_ctx != nullptr) {
                            reasoning_ctx->RecordEviction(
                                heap.top().second,
                                reasoning_ctx->CurrentHop());  // [reasoning]
                        }
                        heap.pop();
                    }
                } else {
                    if (1.0F > inner_param.radius) {
                        if (filter_callback_limit_reached) {
                            break;
                        }
                        continue;
                    }
                    heap.emplace(0.0F, inner_id);
                    if (inner_param.range_search_limit_size != -1 &&
                        heap.size() > static_cast<uint64_t>(inner_param.range_search_limit_size)) {
                        if (reasoning_ctx != nullptr) {
                            reasoning_ctx->RecordEviction(
                                heap.top().second,
                                reasoning_ctx->CurrentHop());  // [reasoning]
                        }
                        heap.pop();
                    }
                }
                if (filter_callback_limit_reached) {
                    break;
                }
            }
        } else if (use_term_lists_heap_insert) {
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
            uint32_t valid_window_size = 0;
            if (window_start_id < static_cast<uint64_t>(cur_element_count_)) {
                auto remaining_count = static_cast<uint64_t>(cur_element_count_) - window_start_id;
                valid_window_size =
                    static_cast<uint32_t>(std::min<uint64_t>(window_size_, remaining_count));
            }
            filter_callback_limit_reached =
                term_datacell_->InsertHeapByDists(dists.data(),
                                                  valid_window_size,
                                                  heap,
                                                  inner_param,
                                                  window_start_id,
                                                  mode,
                                                  inner_param.is_inner_id_allowed != nullptr,
                                                  filter_callback_remaining);
        }
        if (filter_callback_limit_reached) {
            profile.stop = "callback_limit";
            return false;
        }
        if (inner_param.time_cost != nullptr && inner_param.time_cost->CheckOvertime()) {
            if (statistics != nullptr) {
                statistics->is_timeout.store(true, std::memory_order_relaxed);
            }
            profile.stop = "timeout";
            return false;
        }
        return true;
    };

    const bool memory_postings =
        std::dynamic_pointer_cast<ImmutableSindiTermDataCell>(term_datacell_) != nullptr;
    profile.scan_postings_available = memory_postings;
    profile.parallel = parallel != nullptr;
    profile.fallback = profile.parallel         ? "none"
                       : profile.requested == 1 ? "disabled"
                       : not search_resources_  ? "no_resources"
                                                : "unsupported_mode";
    if (use_maxscore) {
        const auto* mutable_data =
            dynamic_cast<const MutableSindiTermDataCell*>(term_datacell_.get());
        const auto* immutable_data =
            dynamic_cast<const ImmutableSindiTermDataCell*>(term_datacell_.get());
        const bool in_memory = mutable_data != nullptr || immutable_data != nullptr;
        CHECK_ARGUMENT(in_memory, "SINDI MaxScore requires in-memory postings");
        profile.scan_postings_available = false;
        SindiMaxScore scorer(window_size_, sparse_value_quant_type_, allocator);
        for (auto cur = min_window_id; cur <= max_window_id; ++cur) {
            cur = metadata_filter_.NextMatchingWindow(
                metadata_route, window_size_, cur, max_window_id);
            if (cur > max_window_id) {
                break;
            }
            ++profile.consumed_windows;
            if (scorer.SearchWindow(static_cast<uint32_t>(cur),
                                    mutable_data,
                                    immutable_data,
                                    computer->raw_query_,
                                    inner_param,
                                    heap,
                                    filter_callback_remaining)) {
                profile.stop = "callback_limit";
                break;
            }
            if (inner_param.time_cost != nullptr and inner_param.time_cost->CheckOvertime()) {
                profile.stop = "timeout";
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
        for (auto cursor = min_window_id; cursor <= max_window_id;) {
            cursor = metadata_filter_.NextMatchingWindow(
                metadata_route, window_size_, cursor, max_window_id);
            if (cursor > max_window_id) {
                break;
            }
            const auto window = static_cast<uint32_t>(cursor++);
            windows.push_back(window);
            if (profile.diagnose) {
                profile.route_digest = (profile.route_digest ^ window) * 1099511628211ULL;
            }
        }
        profile.routed_windows = windows.size();
        SindiPartitionSearchRequest request{windows,
                                            term_datacell_,
                                            computer,
                                            inner_param,
                                            [this, &metadata_route](uint32_t window) {
                                                return not metadata_filter_.RequiresFullTermScan(
                                                    metadata_route, window, window_size_);
                                            },
                                            allocator,
                                            window_size_,
                                            static_cast<uint64_t>(cur_element_count_),
                                            use_term_lists_heap_insert,
                                            statistics};
        try {
            {
                QueryProfileTimer timer(profile.enabled ? &profile.batch_ns : nullptr);
                SearchSindiPartitions(request, *parallel, heap);
            }
        } catch (...) {
            profile.CapturePartitions(*parallel);
            throw;
        }
        profile.CapturePartitions(*parallel);
        profile.scratch_bytes = uint64_t(profile.granted) * window_size_ * sizeof(float);
        profile.CheckDeadline();
    } else {
        for (auto cur = min_window_id; cur <= max_window_id; ++cur) {
            cur = metadata_filter_.NextMatchingWindow(
                metadata_route, window_size_, cur, max_window_id);
            if (cur > max_window_id) {
                break;
            }
            const auto window = static_cast<uint32_t>(cur);
            computer->SetTermPruneEnabled(
                !metadata_filter_.RequiresFullTermScan(metadata_route, window, window_size_));
            {
                uint64_t compute_ns = 0;
                query_context.profile_work = profile.enabled;
                query_context.scanned_postings = 0;
                {
                    QueryProfileTimer timer(profile.enabled ? &compute_ns : nullptr);
                    term_datacell_->QueryWindow(
                        dists.data(), window, computer, use_term_lists_heap_insert, query_context);
                }
                profile.batch_ns += compute_ns;
                profile.caller_compute_ns += compute_ns;
                profile.RecordCompute(window, compute_ns, query_context.scanned_postings);
            }
            profile.scan_postings += query_context.scanned_postings;
            ++profile.computed_windows;
            if (!consume_window(window, computer, dists, query_context)) {
                break;
            }
        }
    }
    profile.DigestCandidates(heap);

    if (reasoning_ctx != nullptr) {
        reasoning_ctx->RecordBucketSelection(visited_windows);  // [reasoning]
    }
    if (statistics != nullptr and query_context.has_untracked_approximate_evaluations) {
        statistics->complete.store(false, std::memory_order_relaxed);
    }

    // rerank
    if (use_reorder_) {
        float cur_heap_top = std::numeric_limits<float>::max();
        const uint64_t candidate_size = heap.size();
        auto high_precise_heap = std::make_shared<StandardHeap<true, false>>(allocator, -1);
        const auto& rerank_query = original_query ? *original_query : computer->raw_query_;

        if (candidate_size == 0) {
            profile.CheckDeadline();
            return collect_results(high_precise_heap, allocator);
        }

        const auto insert_result = [&](InnerIdType inner_id, float high_precise_distance) {
            auto label = label_table_->GetLabelById(inner_id);
            if constexpr (mode == KNN_SEARCH) {
                // Reject before the bounded heap so remaining candidates can backfill top-k.
                // Approximate scores must not threshold-prune candidates when reranking.
                if (inner_param.distance_threshold.has_value() &&
                    (not std::isfinite(high_precise_distance) ||
                     high_precise_distance > inner_param.distance_threshold.value())) {
                    if (reasoning_ctx != nullptr) {
                        reasoning_ctx->RecordReorderEviction(
                            inner_id, reasoning_ctx->CurrentHop());  // [reasoning]
                    }
                    return;
                }
                if (high_precise_distance < cur_heap_top or
                    high_precise_heap->Size() < static_cast<uint64_t>(k)) {
                    high_precise_heap->Push(high_precise_distance, label);
                } else if (reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordReorderEviction(
                        inner_id, reasoning_ctx->CurrentHop());  // [reasoning]
                }
                if (high_precise_heap->Size() > static_cast<uint64_t>(k)) {
                    if (reasoning_ctx != nullptr) {
                        const auto evicted_id =
                            label_table_->GetIdByLabel(high_precise_heap->Top().second);
                        reasoning_ctx->RecordReorderEviction(
                            evicted_id, reasoning_ctx->CurrentHop());  // [reasoning]
                    }
                    high_precise_heap->Pop();
                }
                cur_heap_top = high_precise_heap->Top().first;
            }
            if constexpr (mode == RANGE_SEARCH) {
                if (high_precise_distance <= inner_param.radius) {
                    high_precise_heap->Push(high_precise_distance, label);
                } else if (reasoning_ctx != nullptr) {
                    reasoning_ctx->RecordReorderEviction(
                        inner_id, reasoning_ctx->CurrentHop());  // [reasoning]
                }
                if (inner_param.range_search_limit_size != -1 and
                    high_precise_heap->Size() >
                        static_cast<uint64_t>(inner_param.range_search_limit_size)) {
                    if (reasoning_ctx != nullptr) {
                        reasoning_ctx->RecordReorderEviction(
                            label_table_->GetIdByLabel(high_precise_heap->Top().second),
                            reasoning_ctx->CurrentHop());  // [reasoning]
                    }
                    high_precise_heap->Pop();
                }
            }
        };

        Vector<InnerIdType> candidate_ids(candidate_size, allocator);
        Vector<float> candidate_distances(allocator);
        if (reasoning_ctx != nullptr) {
            candidate_distances.reserve(candidate_size);
        }
        for (uint64_t i = 0; i < candidate_size; ++i) {
            candidate_ids[i] = heap.top().second;
            if (reasoning_ctx != nullptr) {
                candidate_distances.push_back(1.0F + heap.top().first);
            }
            heap.pop();
        }

        auto rerank_dists = std::move(dists);
        rerank_dists.resize(candidate_size);
        auto rerank_computer = rerank_flat_->FactoryComputer(&rerank_query);
        QueryContext rerank_context{.alloc = allocator,
                                    .stats = statistics,
                                    .distance_phase = DistanceEvaluationPhase::RERANK};
        rerank_context.sparse_profile = profile.enabled ? &profile.rerank : nullptr;
        if (profile.rerank_execution.resources != nullptr) {
            rerank_context.sparse_read_execution = &profile.rerank_execution;
        }
        {
            QueryProfileTimer timer(profile.enabled ? &profile.rerank_ns : nullptr);
            rerank_flat_->Query(rerank_dists.data(),
                                rerank_computer,
                                candidate_ids.data(),
                                static_cast<InnerIdType>(candidate_size),
                                &rerank_context);
        }
        profile.CheckDeadline();
        QueryProfileTimer output_timer(profile.enabled ? &profile.output_ns : nullptr);
        for (uint64_t i = 0; i < candidate_size; ++i) {
            if (reasoning_ctx != nullptr) {
                reasoning_ctx->RecordVisit(candidate_ids[i],
                                           candidate_distances[i],
                                           reasoning_ctx->CurrentHop());  // [reasoning]
                reasoning_ctx->RecordReorder(candidate_ids[i],
                                             candidate_distances[i],
                                             rerank_dists[i]);  // [reasoning]
                reasoning_ctx->AddDistanceComputation();        // [reasoning]
            }
            insert_result(candidate_ids[i], rerank_dists[i]);
        }

        profile.CheckDeadline();
        return collect_results(high_precise_heap, allocator);
    }

    profile.CheckDeadline();
    QueryProfileTimer output_timer(profile.enabled ? &profile.output_ns : nullptr);
    // low precision
    if constexpr (mode == RANGE_SEARCH) {
        k = static_cast<int64_t>(heap.size());
        if (inner_param.range_search_limit_size != -1) {
            k = inner_param.range_search_limit_size;
        }
    }

    int64_t cur_size = std::min(static_cast<int64_t>(heap.size()), k);

    auto [results, ret_dists, ret_ids] = create_fast_dataset(cur_size, allocator);
    if (cur_size == 0) {
        return results;
    }

    while (heap.size() > k) {
        heap.pop();
    }

    for (auto j = cur_size - 1; j >= 0; j--) {
        ret_dists[j] = 1 + heap.top().first;
        if (reasoning_ctx != nullptr) {
            reasoning_ctx->RecordVisit(heap.top().second,
                                       ret_dists[j],
                                       reasoning_ctx->CurrentHop());  // [reasoning]
        }
        ret_ids[j] = label_table_->GetLabelById(heap.top().second);
        heap.pop();
    }

    return results;
}

DatasetPtr
SINDIV2::RangeSearch(const DatasetPtr& query,
                     float radius,
                     const std::string& parameters,
                     const FilterPtr& filter,
                     int64_t limited_size) const {
    const auto entry_time = SindiV2SearchProfile::Clock::now();
    std::shared_lock rlock(this->global_mutex_);
    // Sparse IP distance is 1 - dot and can be negative.
    CHECK_ARGUMENT(radius > -std::numeric_limits<float>::infinity(), "invalid radius");
    CHECK_ARGUMENT(query->GetNumElements() == 1, "num of query should be 1");
    auto sparse_query = query->GetSparseVectors()[0];
    CHECK_ARGUMENT(sparse_query.len_ > 0,
                   fmt::format("query sparse vector length {} is invalid", sparse_query.len_));
    SearchStatistics statistics;
    if (cur_element_count_ == 0) {
        auto [results, ret_dists, ret_ids] = create_fast_dataset(0, allocator_);
        results->Statistics(statistics.Dump());
        return results;
    }

    SINDIV2SearchParameter search_param;
    search_param.FromJson(JsonType::Parse(parameters));
    const bool supported_parallelism =
        !search_param.legacy_search || search_param.window_parallelism == 1;
    CHECK_ARGUMENT(!search_param.use_maxscore, "SINDI MaxScore only supports KNN");
    CHECK_ARGUMENT(supported_parallelism, "SINDI parallel range search is unsupported");
    auto execution = make_sindi_v2_profile(search_param, entry_time);
    SindiV2FailureDiagnostics failure_diagnostics(execution, statistics);
    SindiCpuTimer caller_cpu_timer(execution.profile_cpu, execution.caller_cpu);
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        limited_size >= -1 && limited_size <= std::numeric_limits<int>::max(),
        "SINDI_V2 range limit must be -1 or fit in int range");
    InnerSearchParam inner_param;
    inner_param.radius = radius;
    inner_param.range_search_limit_size = static_cast<int>(limited_size);
    if (search_param.enable_time_record) {
        inner_param.time_cost = std::make_shared<Timer>();
        inner_param.time_cost->SetThreshold(search_param.timeout_ms);
    }
    std::unique_ptr<ConcurrentFilterLease> serial_lease;
    const auto serial_filter = lease_serial_filter(filter, serial_lease, search_resources_);
    auto filter_callback_remaining =
        filter != nullptr and search_param.filter_callback_limit > 0
            ? std::make_shared<uint64_t>(search_param.filter_callback_limit)
            : nullptr;
    const uint64_t* filter_callback_remaining_ptr = filter_callback_remaining.get();
    inner_param.is_inner_id_allowed = create_search_filter(
        create_filter_callback_limiter(serial_filter, filter_callback_remaining));

    Vector<uint32_t> tmp_ids(allocator_);
    Vector<float> tmp_vals(allocator_);
    if (remap_term_ids_) {
        sparse_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
        if (search_param.legacy_search && (sparse_query.len_ == 0U)) {
            auto [result, distances, ids] = create_fast_dataset(0, allocator_);
            result->Statistics(execution.Dump(statistics));
            return result;
        }
    }
    auto computer = std::make_shared<SparseTermComputer>(
        sparse_query, search_param, allocator_, term_datacell_->GetWindowCount());
    const auto query_term_ids = collect_query_term_ids(computer, allocator_);
    SindiQueryContext query_context(allocator_);
    {
        QueryProfileTimer timer(execution.enabled ? &execution.prepare_ns : nullptr);
        query_context.query_term_buffers =
            term_datacell_->LoadQueryTermBuffers(query_term_ids, allocator_);
    }
    execution.query_terms = query_term_ids.size();
    const SparseVector* rerank_query =
        remap_term_ids_ && use_reorder_ ? &query->GetSparseVectors()[0] : nullptr;
    auto result =
        search_impl<RANGE_SEARCH>(computer,
                                  inner_param,
                                  allocator_,
                                  sparse_query.len_ != 0 && UseTermListsHeapInsert(search_param),
                                  query_context,
                                  execution,
                                  rerank_query,
                                  &statistics,
                                  filter_callback_remaining_ptr);
    caller_cpu_timer.Stop();
    execution.DigestResults(result);
    result->Statistics(execution.Dump(statistics));
    return result;
}

bool
SINDIV2::UseTermListsHeapInsert(const SINDIV2SearchParameter& search_param,
                                const std::optional<float>& threshold) const {
    if (threshold && (use_reorder_ || *threshold >= 1.0F)) {
        return false;
    }
    return doc_prune_ratio_ > K_TERM_LISTS_HEAP_INSERT_PRUNE_THRESHOLD ||
           search_param.query_prune_ratio > K_TERM_LISTS_HEAP_INSERT_PRUNE_THRESHOLD;
}

void
SINDIV2::ValidateSearchRequest(const SearchRequest& request, bool is_range) {
    CHECK_ARGUMENT(request.query_ != nullptr, "query must not be null");
    CHECK_ARGUMENT(request.query_->GetNumElements() == 1, "num of query should be 1");
    CHECK_ARGUMENT(request.query_->GetSparseVectors() != nullptr,
                   "sparse vectors must not be null");
    const auto& sparse_query = request.query_->GetSparseVectors()[0];
    CHECK_ARGUMENT(sparse_query.len_ > 0, "query sparse vector length must be positive");
    if (is_range) {
        CHECK_ARGUMENT(request.radius_ > -std::numeric_limits<float>::infinity(), "invalid radius");
        CHECK_ARGUMENT(request.limited_size_ >= -1, "SINDI_V2 range limit must be at least -1");
        CHECK_ARGUMENT(request.limited_size_ <= std::numeric_limits<int>::max(),
                       "SINDI_V2 range limit must fit in int range");
        return;
    }
    CHECK_ARGUMENT(request.topk_ > 0, "k must be greater than 0");
    CHECK_ARGUMENT(
        request.topk_ <= std::numeric_limits<int64_t>::max() / SPARSE_AMPLIFICATION_FACTOR,
        "k is too large to derive the SINDI_V2 candidate limit");
}

std::shared_ptr<ReasoningContext>
SINDIV2::PrepareReasoningContext(const SearchRequest& request,
                                 const SparseVector& sparse_query,
                                 Allocator* search_allocator,
                                 bool is_range,
                                 bool filter_enabled) const {
    if (request.expected_labels_.empty()) {
        return nullptr;
    }
    auto reasoning_ctx = std::make_shared<ReasoningContext>(search_allocator);
    reasoning_ctx->SetSearchParams(is_range ? -1 : request.topk_,
                                   GetIndexType() == IndexType::SINDI ? "SINDI" : "SINDI_V2",
                                   use_reorder_,
                                   filter_enabled,
                                   is_range);

    Vector<int64_t> expected_labels_vec(
        request.expected_labels_.begin(), request.expected_labels_.end(), search_allocator);
    UnorderedMap<int64_t, InnerIdType> label_to_inner_id(search_allocator);
    Vector<InnerIdType> expected_inner_ids(search_allocator);
    {
        std::shared_lock label_lock(this->label_lookup_mutex_);
        for (auto label : request.expected_labels_) {
            auto [found, inner_id] = label_table_->TryGetIdByLabel(label);
            if (found) {
                label_to_inner_id[label] = inner_id;
                expected_inner_ids.push_back(inner_id);
            }
        }
    }
    reasoning_ctx->InitializeExpectedTargets(expected_labels_vec,
                                             label_to_inner_id);  // [reasoning]

    if (!rerank_flat_) {
        return reasoning_ctx;
    }
    Vector<float> true_dists(expected_inner_ids.size(), search_allocator);
    QueryContext rerank_context{.alloc = search_allocator};
    auto rerank_computer = rerank_flat_->FactoryComputer(&sparse_query);
    rerank_flat_->Query(true_dists.data(),
                        rerank_computer,
                        expected_inner_ids.data(),
                        static_cast<InnerIdType>(expected_inner_ids.size()),
                        &rerank_context);
    for (uint64_t i = 0; i < expected_inner_ids.size(); ++i) {
        reasoning_ctx->SetTrueDistance(expected_inner_ids[i], true_dists[i]);  // [reasoning]
    }
    return reasoning_ctx;
}

bool
SINDIV2::ResolveSearchRoute(const SearchRequest& request,
                            bool filter_enabled,
                            SindiMetadataSearchRoute& metadata_route,
                            InnerSearchParam& inner_param) const {
    metadata_route = metadata_filter_.Classify(request.query_, window_size_);
    if (metadata_route.kind == SindiHostRouteKind::EMPTY) {
        return false;
    }
    inner_param.is_inner_id_allowed =
        create_search_filter(filter_enabled ? request.filter_ : nullptr);
    metadata_filter_.ApplyFilter(metadata_route, inner_param.is_inner_id_allowed);
    return true;
}

DatasetPtr
SINDIV2::SearchWithRequest(const SearchRequest& request) const {
    const auto entry_time = SindiV2SearchProfile::Clock::now();
    ValidateSearchThreshold(request.threshold_);
    Allocator* search_allocator =
        request.search_allocator_ != nullptr ? request.search_allocator_ : this->allocator_;
    const bool is_range = request.mode_ == SearchMode::RANGE_SEARCH;
    const bool filter_enabled = request.enable_filter_ && request.filter_ != nullptr;

    SINDIV2::ValidateSearchRequest(request, is_range);
    if (!is_range && request.expected_labels_.empty()) {
        SINDIV2SearchParameter requested;
        requested.FromJson(JsonType::Parse(request.params_str_));
        if (requested.window_parallelism > 1 || requested.use_maxscore ||
            GetIndexType() == IndexType::SINDI) {
            auto parameters = nlohmann::json::parse(request.params_str_);
            parameters.erase(SEARCH_THRESHOLD);
            if (request.threshold_.has_value()) {
                parameters[SEARCH_THRESHOLD] = request.threshold_.value();
            }
            return knn_search(request.query_,
                              request.topk_,
                              parameters.dump(),
                              filter_enabled ? request.filter_ : nullptr,
                              search_allocator,
                              entry_time);
        }
    }
    const auto sparse_query = request.query_->GetSparseVectors()[0];

    std::shared_lock swr_lock(this->global_mutex_);

    SearchStatistics statistics;
    SINDIV2SearchParameter search_param;
    search_param.FromJson(JsonType::Parse(request.params_str_));
    CHECK_ARGUMENT(!search_param.use_maxscore,
                   "SINDI MaxScore does not support range or reasoning");
    const bool supported_parallelism =
        !search_param.legacy_search || search_param.window_parallelism == 1;
    CHECK_ARGUMENT(supported_parallelism,
                   "SINDI parallel search does not support range or reasoning");
    auto execution = make_sindi_v2_profile(search_param, entry_time);
    SindiV2FailureDiagnostics failure_diagnostics(execution, statistics);
    SindiCpuTimer caller_cpu_timer(execution.profile_cpu, execution.caller_cpu);

    std::unique_ptr<ConcurrentFilterLease> serial_lease;
    auto serial_request = request;
    if (filter_enabled) {
        serial_request.filter_ =
            lease_serial_filter(request.filter_, serial_lease, search_resources_);
    }
    auto remaining = filter_enabled && search_param.filter_callback_limit > 0
                         ? std::make_shared<uint64_t>(search_param.filter_callback_limit)
                         : nullptr;
    if (remaining) {
        serial_request.filter_ = create_filter_callback_limiter(serial_request.filter_, remaining);
    }
    auto reasoning_ctx = this->PrepareReasoningContext(
        serial_request, sparse_query, search_allocator, is_range, filter_enabled);

    if (cur_element_count_ == 0) {
        auto [results, ret_dists, ret_ids] = create_fast_dataset(0, search_allocator);
        results->Statistics(statistics.Dump());
        if (reasoning_ctx != nullptr) {
            results->Reasoning(ReasoningContext::MakeStatusReport(
                ReasoningReportStatus::kEmptyIndex, "SINDI_V2"));  // [reasoning]
        }
        return results;
    }

    InnerSearchParam inner_param;
    if (search_param.enable_time_record) {
        inner_param.time_cost = std::make_shared<Timer>();
        inner_param.time_cost->SetThreshold(search_param.timeout_ms);
    }
    inner_param.reasoning_ctx = reasoning_ctx.get();
    if (is_range) {
        inner_param.radius = request.radius_;
        inner_param.range_search_limit_size = static_cast<int>(request.limited_size_);
    } else {
        inner_param.distance_threshold = request.threshold_;
        inner_param.enable_reorder = use_reorder_;
        inner_param.topk = request.topk_;
        int64_t max_candidate_count = SPARSE_AMPLIFICATION_FACTOR * request.topk_;
        CHECK_ARGUMENT(search_param.n_candidate <= static_cast<uint64_t>(max_candidate_count),
                       "n_candidate exceeds SINDI_V2 candidate limit");
        uint64_t candidate_count = !search_param.legacy_search && search_param.n_candidate == 0
                                       ? static_cast<uint64_t>(max_candidate_count)
                                       : static_cast<uint64_t>(search_param.n_candidate);
        inner_param.ef = std::max(candidate_count, static_cast<uint64_t>(request.topk_));
    }

    SindiMetadataSearchRoute metadata_route;
    if (!this->ResolveSearchRoute(serial_request, filter_enabled, metadata_route, inner_param)) {
        auto result = collect_results(
            std::make_shared<StandardHeap<true, false>>(search_allocator, -1), search_allocator);
        result->Statistics(statistics.Dump());
        this->AttachReasoningReport(result, reasoning_ctx.get());
        return result;
    }

    SparseVector effective_query = sparse_query;
    Vector<uint32_t> tmp_ids(search_allocator);
    Vector<float> tmp_vals(search_allocator);
    if (remap_term_ids_) {
        effective_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
        if (search_param.legacy_search && (effective_query.len_ == 0U)) {
            auto [result, distances, ids] = create_fast_dataset(0, search_allocator);
            result->Statistics(execution.Dump(statistics));
            this->AttachReasoningReport(result, reasoning_ctx.get());
            return result;
        }
    }

    auto computer = std::make_shared<SparseTermComputer>(
        effective_query, search_param, search_allocator, term_datacell_->GetWindowCount());
    const SparseVector* rerank_query = remap_term_ids_ && use_reorder_ ? &sparse_query : nullptr;

    SindiQueryContext query_context(search_allocator);
    auto query_term_ids = collect_query_term_ids(computer, search_allocator);
    {
        QueryProfileTimer timer(execution.enabled ? &execution.prepare_ns : nullptr);
        query_context.query_term_buffers =
            term_datacell_->LoadQueryTermBuffers(query_term_ids, search_allocator);
    }
    execution.query_terms = query_term_ids.size();
    const bool use_term_lists_heap_insert =
        effective_query.len_ != 0 &&
        UseTermListsHeapInsert(search_param, inner_param.distance_threshold);

    DatasetPtr result;
    if (is_range) {
        result = search_impl<RANGE_SEARCH>(computer,
                                           inner_param,
                                           search_allocator,
                                           use_term_lists_heap_insert,
                                           query_context,
                                           execution,
                                           rerank_query,
                                           &statistics,
                                           remaining.get(),
                                           metadata_route,
                                           reasoning_ctx.get());
    } else {
        result = search_impl<KNN_SEARCH>(computer,
                                         inner_param,
                                         search_allocator,
                                         use_term_lists_heap_insert,
                                         query_context,
                                         execution,
                                         rerank_query,
                                         &statistics,
                                         remaining.get(),
                                         metadata_route,
                                         reasoning_ctx.get());
    }

    caller_cpu_timer.Stop();
    execution.DigestResults(result);
    result->Statistics(execution.Dump(statistics));
    this->AttachReasoningReport(result, reasoning_ctx.get());
    return result;
}
void
SINDIV2::AttachReasoningReport(const DatasetPtr& dataset_results,
                               ReasoningContext* reasoning_ctx) const {
    if (reasoning_ctx == nullptr || dataset_results == nullptr) {
        return;
    }
    auto count = dataset_results->GetDim();
    if (count > 0 && dataset_results->GetIds() != nullptr) {
        std::shared_lock label_lock(this->label_lookup_mutex_);
        Vector<InnerIdType> result_inner_ids(static_cast<uint64_t>(count),
                                             reasoning_ctx->GetAllocator());
        for (int64_t i = 0; i < count; ++i) {
            result_inner_ids[i] = this->label_table_->GetIdByLabel(dataset_results->GetIds()[i]);
        }
        reasoning_ctx->MarkResult(result_inner_ids);  // [reasoning]
    }
    reasoning_ctx->DiagnoseExpectedTargets();                     // [reasoning]
    dataset_results->Reasoning(reasoning_ctx->GenerateReport());  // [reasoning]
}
void
SINDIV2::cal_memory_usage() {
    auto memory = sizeof(SINDIV2);
    if (term_datacell_ != nullptr) {
        memory += term_datacell_->GetMemoryUsage();
    }
    if (this->rerank_flat_ != nullptr) {
        memory += this->rerank_flat_->GetMemoryUsage();
    }
    memory += label_table_->GetMemoryUsage();
    if (extra_infos_ != nullptr) {
        memory += extra_infos_->GetMemoryUsage();
    }
    memory += sizeof(QuantizationParams);
    if (remap_term_ids_ && term_id_mapper_ != nullptr) {
        memory +=
            static_cast<uint64_t>(term_id_mapper_->Size()) * TERM_ID_MAPPER_ENTRY_MEMORY_BYTES;
    }
    memory += metadata_filter_.GetMemoryUsage();

    std::unique_lock lock(this->memory_usage_mutex_);
    this->current_memory_usage_.store(static_cast<int64_t>(memory));
}

uint32_t
SINDIV2::get_term_dict_count() const {
    if (remap_term_ids_) {
        return term_id_mapper_ == nullptr ? 0 : term_id_mapper_->Size();
    }
    return term_datacell_ == nullptr ? 0 : term_datacell_->GetTermDictCount();
}

void
SINDIV2::serialize_term_layout(StreamWriter& writer) const {
    const auto term_dict_count = this->get_term_dict_count();
    CHECK_ARGUMENT(term_datacell_ != nullptr, "SINDIV2 has no term data cell to serialize");
    term_datacell_->SerializeTermLayout(writer, term_dict_count);
}

BinarySet
SINDIV2::Serialize() const {
    std::lock_guard mutation(mutation_mutex_);
    auto bytes = InnerIndexInterface::Serialize();
    if (GetName() == INDEX_SINDI && (GetNumberRemoved() != 0)) {
        BinarySet upgraded;
        upgraded.Set(INDEX_SINDI_V2, bytes.Get(INDEX_SINDI));
        return upgraded;
    }
    return bytes;
}

void
SINDIV2::SerializeStreaming(std::ostream& out_stream) const {
    std::lock_guard mutation(mutation_mutex_);
    InnerIndexInterface::SerializeStreaming(out_stream);
}

void
SINDIV2::serialize_labels(StreamWriter& writer) const {
    label_table_->Serialize(writer);
    if (GetNumberRemoved() > 0) {
        StreamWriter::WriteVector(writer, label_table_->GetAllDeletedIds(allocator_));
    }
}

void
SINDIV2::deserialize_labels(StreamReader& reader, bool has_deletions) {
    label_table_->Deserialize(reader);
    const auto total = static_cast<uint64_t>(label_table_->GetTotalCount());
    Vector<InnerIdType> deleted(allocator_);
    if (has_deletions) {
        uint64_t count = 0;
        StreamReader::ReadObj(reader, count);
        const bool valid_count = count > 0 && count <= total;
        CHECK_ARGUMENT(valid_count, "invalid SINDI_V2 deletion count");
        deleted.resize(count);
        reader.Read(reinterpret_cast<char*>(deleted.data()), count * sizeof(InnerIdType));
        std::sort(deleted.begin(), deleted.end());
        CHECK_ARGUMENT(std::adjacent_find(deleted.begin(), deleted.end()) == deleted.end(),
                       "duplicate SINDI_V2 deletion");
    }
    if (has_deletions || GetNumberRemoved() != 0) {
        label_table_->RestoreDeletedIds(deleted, total);
    }
    delete_count_ = static_cast<int64_t>(deleted.size());
}

void
SINDIV2::Deserialize(const ReaderSet& readers) {
    const auto* const other = GetName() == INDEX_SINDI ? INDEX_SINDI_V2 : INDEX_SINDI;
    if (!readers.Contains(GetName()) && readers.Contains(other)) {
        auto mapped = readers;
        mapped.Set(GetName(), readers.Get(other));
        InnerIndexInterface::Deserialize(mapped);
        return;
    }
    InnerIndexInterface::Deserialize(readers);
}

MetadataPtr
SINDIV2::collect_streaming_header() const {
    auto metadata = std::make_shared<Metadata>();
    metadata->Set("format", "vsag_stream_v1");
    metadata->Set("index_name", std::string(INDEX_SINDI_V2));

    JsonType basic_info;
    basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    basic_info["dim"].SetInt(dim_);
    basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    basic_info["extra_info_size"].SetInt(static_cast<int64_t>(extra_info_size_));
    basic_info["cur_element_count"].SetInt(cur_element_count_);
    basic_info["use_reorder"].SetBool(use_reorder_);
    basic_info["remap_term_ids"].SetBool(remap_term_ids_);
    basic_info[SINDI_V2_TERM_LAYOUT_VERSION_KEY].SetInt(
        GetNumberRemoved() > 0 ? SINDI_V2_DELETION_LAYOUT_VERSION : SINDI_V2_TERM_LAYOUT_VERSION);
    basic_info[SINDI_V2_TERM_LAYOUT_KIND_KEY].SetString(SINDI_V2_TERM_LAYOUT_KIND);
    if (metadata_filter_.HasHostMetadata()) {
        basic_info[SINDI_HAS_HOST_METADATA_KEY].SetBool(true);
    }
    if (metadata_filter_.HasTimeMetadata()) {
        basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].SetInt(
            SINDI_TIME_METADATA_FORMAT_VERSION);
    }
    metadata->Set(BASIC_INFO, basic_info);

    JsonType manifest;
    const auto append_block = [&manifest](StreamSerializationTag stream_tag) {
        const auto tag = static_cast<uint32_t>(stream_tag);
        AppendStreamingManifestBlock(manifest,
                                     tag,
                                     StreamSerializationBlockCurrentVersion(tag),
                                     StreamSerializationTagCritical(tag));
    };
    append_block(StreamSerializationTag::SINDI_V2_TERM_LAYOUT);
    append_block(StreamSerializationTag::LABEL_TABLE);
    if (use_reorder_) {
        append_block(StreamSerializationTag::SINDI_RERANK_INDEX);
    }
    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        append_block(StreamSerializationTag::EXTRA_INFO);
    }
    if (remap_term_ids_ && term_id_mapper_ != nullptr) {
        append_block(StreamSerializationTag::SINDI_TERM_ID_MAPPER);
    }
    if (metadata_filter_.HasHostMetadata()) {
        append_block(StreamSerializationTag::SINDI_HOST_METADATA);
    }
    if (metadata_filter_.HasTimeMetadata()) {
        append_block(StreamSerializationTag::SINDI_TIME_METADATA);
    }
    metadata->Set("block_manifest", manifest);
    metadata->SetEmptyIndex(cur_element_count_ == 0);
    return metadata;
}

void
SINDIV2::serialize_streaming_term_layout(StreamWriter& writer) const {
    StreamWriter::WriteObj(writer, cur_element_count_.load());
    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamWriter::WriteObj(writer, quantization_params_->min_val);
        StreamWriter::WriteObj(writer, quantization_params_->max_val);
        StreamWriter::WriteObj(writer, quantization_params_->diff);
    }
    this->serialize_term_layout(writer);
}

void
SINDIV2::serialize_streaming_body(StreamWriter& writer) const {
    std::shared_lock lock(this->global_mutex_);
    const auto write_block = [&writer](StreamSerializationTag stream_tag, const auto& serialize) {
        const auto tag = static_cast<uint32_t>(stream_tag);
        WriteStreamingBlock(writer, tag, StreamSerializationTagCritical(tag), serialize);
    };
    write_block(StreamSerializationTag::SINDI_V2_TERM_LAYOUT,
                [this](StreamWriter& block) { this->serialize_streaming_term_layout(block); });
    write_block(StreamSerializationTag::LABEL_TABLE,
                [this](StreamWriter& block) { serialize_labels(block); });
    if (use_reorder_) {
        write_block(StreamSerializationTag::SINDI_RERANK_INDEX,
                    [this](StreamWriter& block) { rerank_flat_->Serialize(block); });
    }
    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        write_block(StreamSerializationTag::EXTRA_INFO,
                    [this](StreamWriter& block) { extra_infos_->Serialize(block); });
    }
    if (remap_term_ids_ && term_id_mapper_ != nullptr) {
        write_block(StreamSerializationTag::SINDI_TERM_ID_MAPPER,
                    [this](StreamWriter& block) { term_id_mapper_->Serialize(block); });
    }
    if (metadata_filter_.HasHostMetadata()) {
        write_block(StreamSerializationTag::SINDI_HOST_METADATA,
                    [this](StreamWriter& block) { metadata_filter_.SerializeHostMetadata(block); });
    }
    if (metadata_filter_.HasTimeMetadata()) {
        write_block(StreamSerializationTag::SINDI_TIME_METADATA,
                    [this](StreamWriter& block) { metadata_filter_.SerializeTimeMetadata(block); });
    }
}

void
SINDIV2::deserialize_streaming_term_layout(StreamReader& reader) {
    int64_t count = 0;
    StreamReader::ReadObj(reader, count);
    cur_element_count_ = count;
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        cur_element_count_ > 0 &&
            static_cast<uint64_t>(cur_element_count_) <= std::numeric_limits<InnerIdType>::max(),
        "SINDI_V2 streaming element count is invalid");
    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamReader::ReadObj(reader, quantization_params_->min_val);
        StreamReader::ReadObj(reader, quantization_params_->max_val);
        StreamReader::ReadObj(reader, quantization_params_->diff);
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            std::isfinite(quantization_params_->min_val) &&
                std::isfinite(quantization_params_->max_val) &&
                std::isfinite(quantization_params_->diff) &&
                quantization_params_->min_val <= quantization_params_->max_val &&
                quantization_params_->diff > 0.0F,
            "SINDI_V2 streaming SQ8 calibration is invalid");
    }

    const auto window_count =
        static_cast<uint32_t>(align_up(cur_element_count_, window_size_) / window_size_);
    if (immutable_enabled_) {
        auto immutable = std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                                      window_size_,
                                                                      remap_term_ids_,
                                                                      sparse_value_quant_type_,
                                                                      quantization_params_,
                                                                      allocator_);
        immutable->DeserializeTermLayout(reader, window_count, cur_element_count_);
        term_datacell_ = std::move(immutable);
    } else {
        auto mutable_datacell = std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                                           window_size_,
                                                                           allocator_,
                                                                           sparse_value_quant_type_,
                                                                           quantization_params_);
        mutable_datacell->DeserializeTermLayout(reader, window_count, cur_element_count_);
        term_datacell_ = std::move(mutable_datacell);
    }
}

void
SINDIV2::deserialize_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    this->read_streaming_body(reader, metadata);
}

void
SINDIV2::load_streaming_body(StreamReader& reader,
                             const MetadataPtr& metadata,
                             const LoadParameters& parameters) {
    (void)parameters;
    this->read_streaming_body(reader, metadata);
}

void
SINDIV2::read_streaming_body(StreamReader& reader, const MetadataPtr& metadata) {
    std::scoped_lock lock(this->global_mutex_);
    const auto basic_info = metadata->Get(BASIC_INFO);
    if (metadata->Get("index_name").IsString() &&
        metadata->Get("index_name").GetString() == INDEX_SINDI) {
        import_legacy(reader, metadata, true);
        return;
    }
    const bool has_deletions = has_deletion_layout(basic_info);
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        basic_info.Contains(SINDI_V2_TERM_LAYOUT_KIND_KEY) &&
            basic_info[SINDI_V2_TERM_LAYOUT_KIND_KEY].GetString() == SINDI_V2_TERM_LAYOUT_KIND,
        "invalid SINDI_V2 streaming term layout kind");
    if (basic_info.Contains(INDEX_PARAM)) {
        auto serialized_param = std::make_shared<SINDIV2Parameter>();
        serialized_param->FromString(basic_info[INDEX_PARAM].GetString());
        CHECK_ARGUMENT(this->create_param_ptr_->CheckCompatibility(serialized_param),
                       "SINDI_V2 streaming index parameter does not match runtime");
    }
    const bool expects_host_metadata = basic_info.Contains(SINDI_HAS_HOST_METADATA_KEY) &&
                                       basic_info[SINDI_HAS_HOST_METADATA_KEY].GetBool();
    const bool expects_time_metadata = basic_info.Contains(SINDI_TIME_METADATA_FORMAT_VERSION_KEY);
    if (expects_time_metadata) {
        CHECK_ARGUMENT(IsSupportedSindiTimeMetadataVersion(
                           basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].GetInt()),
                       "unsupported SINDI_V2 streaming time metadata version");
    }
    CHECK_ARGUMENT(not(expects_host_metadata and expects_time_metadata),
                   "SINDI_V2 streaming metadata cannot contain separate host and time blocks");

    bool loaded_term_layout = false;
    bool loaded_labels = false;
    bool loaded_rerank = false;
    bool loaded_extra_info = false;
    bool loaded_term_mapper = false;
    bool loaded_host_metadata = false;
    bool loaded_time_metadata = false;
    while (true) {
        const auto block_header = StreamBlockHeader::Read(reader);
        if (block_header.IsSectionEnd()) {
            break;
        }
        BoundedForwardReader block_reader(&reader, block_header.value_len);
        if (!StreamSerializationBlockVersionSupported(block_header.tag,
                                                      block_header.block_version)) {
            if (block_header.IsCritical()) {
                throw VsagException(
                    ErrorType::UNSUPPORTED_INDEX_OPERATION,
                    fmt::format("unsupported SINDI_V2 streaming block version: tag={}, "
                                "name={}, version={}",
                                block_header.tag,
                                StreamSerializationTagName(block_header.tag),
                                block_header.block_version));
            }
            block_reader.SkipRemaining();
            continue;
        }

        switch (static_cast<StreamSerializationTag>(block_header.tag)) {
            case StreamSerializationTag::SINDI_V2_TERM_LAYOUT:
                CHECK_ARGUMENT(!loaded_term_layout,
                               "duplicate SINDI_V2 streaming term layout block");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    this->deserialize_streaming_term_layout(block);
                });
                loaded_term_layout = true;
                break;
            case StreamSerializationTag::LABEL_TABLE:
                CHECK_ARGUMENT(!loaded_labels, "duplicate SINDI_V2 streaming label block");
                ReadSeekableBlockPayload(
                    block_reader, block_header, [this, has_deletions](StreamReader& block) {
                        deserialize_labels(block, has_deletions);
                    });
                loaded_labels = true;
                break;
            case StreamSerializationTag::SINDI_RERANK_INDEX:
                CHECK_ARGUMENT(use_reorder_, "unexpected SINDI_V2 streaming rerank block");
                CHECK_ARGUMENT(!loaded_rerank, "duplicate SINDI_V2 streaming rerank block");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    rerank_flat_->Deserialize(block);
                });
                loaded_rerank = true;
                break;
            case StreamSerializationTag::EXTRA_INFO:
                CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
                    extra_info_size_ > 0 && extra_infos_ != nullptr,
                    "unexpected SINDI_V2 streaming extra-info block");
                CHECK_ARGUMENT(!loaded_extra_info, "duplicate SINDI_V2 streaming extra-info block");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    extra_infos_->Deserialize(block);
                });
                loaded_extra_info = true;
                break;
            case StreamSerializationTag::SINDI_TERM_ID_MAPPER:
                CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
                    remap_term_ids_ && term_id_mapper_ != nullptr,
                    "unexpected SINDI_V2 streaming term mapper block");
                CHECK_ARGUMENT(!loaded_term_mapper,
                               "duplicate SINDI_V2 streaming term mapper block");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    term_id_mapper_->Deserialize(block);
                });
                loaded_term_mapper = true;
                break;
            case StreamSerializationTag::SINDI_HOST_METADATA:
                CHECK_ARGUMENT(expects_host_metadata,
                               "unexpected SINDI_V2 streaming host metadata block");
                CHECK_ARGUMENT(!loaded_host_metadata,
                               "duplicate SINDI_V2 streaming host metadata block");
                CHECK_ARGUMENT(loaded_term_layout,
                               "SINDI_V2 streaming host metadata must follow term layout");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    metadata_filter_.DeserializeHostMetadata(
                        block, static_cast<uint64_t>(cur_element_count_));
                });
                loaded_host_metadata = true;
                break;
            case StreamSerializationTag::SINDI_TIME_METADATA:
                CHECK_ARGUMENT(expects_time_metadata,
                               "unexpected SINDI_V2 streaming time metadata block");
                CHECK_ARGUMENT(!loaded_time_metadata,
                               "duplicate SINDI_V2 streaming time metadata block");
                CHECK_ARGUMENT(!loaded_host_metadata,
                               "SINDI_V2 streaming metadata cannot load host and time blocks");
                CHECK_ARGUMENT(loaded_term_layout,
                               "SINDI_V2 streaming time metadata must follow term layout");
                ReadSeekableBlockPayload(block_reader, block_header, [this](StreamReader& block) {
                    metadata_filter_.DeserializeTimeMetadata(
                        block, static_cast<uint64_t>(cur_element_count_));
                });
                loaded_time_metadata = true;
                break;
            default:
                if (block_header.IsCritical()) {
                    throw VsagException(
                        ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        fmt::format("unknown SINDI_V2 streaming serialization block: tag={}, "
                                    "name={}, version={}",
                                    block_header.tag,
                                    StreamSerializationTagName(block_header.tag),
                                    block_header.block_version));
                }
                break;
        }
        block_reader.SkipRemaining();
    }

    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        loaded_term_layout && loaded_labels,
        "SINDI_V2 streaming required block is missing");
    CHECK_ARGUMENT(label_table_->GetTotalCount() == cur_element_count_,
                   "SINDI_V2 streaming label count does not match element count");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        !use_reorder_ || loaded_rerank,
        "SINDI_V2 streaming rerank block is missing");
    if (use_reorder_) {
        CHECK_ARGUMENT(rerank_flat_->TotalCount() == static_cast<InnerIdType>(cur_element_count_),
                       "SINDI_V2 streaming rerank count does not match element count");
    }
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        extra_info_size_ == 0 || loaded_extra_info,
        "SINDI_V2 streaming extra-info block is missing");
    if (extra_info_size_ > 0) {
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            extra_infos_->TotalCount() == static_cast<InnerIdType>(cur_element_count_) &&
                extra_infos_->ExtraInfoSize() == extra_info_size_,
            "SINDI_V2 streaming extra-info does not match index configuration");
    }
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        !remap_term_ids_ || loaded_term_mapper,
        "SINDI_V2 streaming term mapper block is missing");
    if (remap_term_ids_) {
        CHECK_ARGUMENT(term_id_mapper_->Size() == term_datacell_->GetTermDictCount(),
                       "SINDI_V2 streaming term mapper size does not match term layout");
    }
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        !expects_host_metadata || loaded_host_metadata,
        "SINDI_V2 streaming host metadata block is missing");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        !expects_time_metadata || loaded_time_metadata,
        "SINDI_V2 streaming time metadata block is missing");
    if (!loaded_host_metadata && !loaded_time_metadata) {
        metadata_filter_.Clear();
    }
    this->cal_memory_usage();
}

void
SINDIV2::Serialize(StreamWriter& writer) const {
    std::unique_lock lock(this->global_mutex_);

    if (term_datacell_ != nullptr &&
        std::dynamic_pointer_cast<MutableSindiTermDataCell>(term_datacell_) != nullptr) {
        const auto mutable_datacell = this->get_mutable_term_datacell();
        for (uint32_t window = 0; window < mutable_datacell->GetWindowCount(); ++window) {
            mutable_datacell->SortByValue(window);
        }
    }

    StreamWriter::WriteObj(writer, cur_element_count_.load());
    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamWriter::WriteObj(writer, quantization_params_->min_val);
        StreamWriter::WriteObj(writer, quantization_params_->max_val);
        StreamWriter::WriteObj(writer, quantization_params_->diff);
    }

    this->serialize_term_layout(writer);

    if (use_reorder_) {
        rerank_flat_->Serialize(writer);
    }

    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        extra_infos_->Serialize(writer);
    }

    serialize_labels(writer);

    if (remap_term_ids_ && term_id_mapper_) {
        term_id_mapper_->Serialize(writer);
    }
    if (metadata_filter_.HasHostMetadata()) {
        metadata_filter_.SerializeHostMetadata(writer);
    } else if (metadata_filter_.HasTimeMetadata()) {
        metadata_filter_.SerializeTimeMetadata(writer);
    }

    // Footer
    JsonType jsonify_basic_info;
    auto metadata = std::make_shared<Metadata>();
    jsonify_basic_info[INDEX_PARAM].SetString(this->create_param_ptr_->ToString());
    jsonify_basic_info[EXTRA_INFO_SIZE].SetInt(static_cast<int64_t>(extra_info_size_));
    // Persist the common fields so the index can be rebuilt from the footer alone. Sparse
    // indexes also take float16/bfloat16 values, which change how inputs are read.
    jsonify_basic_info["data_type"].SetInt(static_cast<int64_t>(data_type_));
    jsonify_basic_info[DIM].SetInt(static_cast<int64_t>(dim_));
    jsonify_basic_info["metric"].SetInt(static_cast<int64_t>(metric_));
    jsonify_basic_info[SINDI_V2_TERM_LAYOUT_VERSION_KEY].SetInt(
        GetNumberRemoved() > 0 ? SINDI_V2_DELETION_LAYOUT_VERSION : SINDI_V2_TERM_LAYOUT_VERSION);
    jsonify_basic_info[SINDI_V2_TERM_LAYOUT_KIND_KEY].SetString(SINDI_V2_TERM_LAYOUT_KIND);
    if (metadata_filter_.HasHostMetadata()) {
        jsonify_basic_info[SINDI_HAS_HOST_METADATA_KEY].SetBool(true);
    } else if (metadata_filter_.HasTimeMetadata()) {
        jsonify_basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].SetInt(
            SINDI_TIME_METADATA_FORMAT_VERSION);
    }
    metadata->Set("basic_info", jsonify_basic_info);
    auto footer = std::make_shared<Footer>(metadata);
    footer->Write(writer);
}

void
SINDIV2::SetIO(const std::shared_ptr<Reader> reader) {
    auto reader_param = std::make_shared<ReaderIOParameter>();
    reader_param->reader = reader;
    const auto disk_datacell =
        std::dynamic_pointer_cast<DiskSindiTermDataCellInterface>(term_datacell_);
    if (disk_datacell != nullptr) {
        disk_datacell->SetIO(reader);
    }
    if (rerank_flat_ != nullptr && param_->rerank_io_parameter != nullptr &&
        param_->rerank_io_parameter->GetTypeName() == IO_TYPE_VALUE_READER_IO) {
        rerank_flat_->InitIO(reader_param);
    }
}

void
SINDIV2::Deserialize(const BinarySet& binary_set) {
    if (binary_set.Contains(SERIAL_META_KEY)) {
        auto metadata = std::make_shared<Metadata>(binary_set.Get(SERIAL_META_KEY));
        if (metadata->EmptyIndex()) {
            return;
        }
    } else if (binary_set.Contains(BLANK_INDEX)) {
        return;
    }

    const auto* const other = GetName() == INDEX_SINDI ? INDEX_SINDI_V2 : INDEX_SINDI;
    auto binary = binary_set.Get(binary_set.Contains(GetName()) ? GetName() : other);
    auto reader_holder = std::make_shared<BinaryReader>(binary);
    auto func = [reader_holder](uint64_t offset, uint64_t len, void* dest) {
        reader_holder->Read(offset, len, dest);
    };
    uint64_t cursor = 0;
    auto reader = ReadFuncStreamReader(func, cursor, reader_holder->Size());
    this->Deserialize(reader);
    this->SetIO(reader_holder);
}

void
SINDIV2::Deserialize(std::istream& in_stream) {
    auto reader_holder = std::make_shared<StreamBackedReader>(in_stream);
    auto func = [reader_holder](uint64_t offset, uint64_t len, void* dest) {
        reader_holder->Read(offset, len, dest);
    };
    uint64_t cursor = static_cast<uint64_t>(in_stream.tellg());
    auto reader = ReadFuncStreamReader(func, cursor, reader_holder->Size());

    this->Deserialize(reader);
    this->SetIO(reader_holder);
}

void
SINDIV2::Deserialize(StreamReader& reader) {
    std::scoped_lock wlock(this->global_mutex_);
    metadata_filter_.Clear();

    const auto serialized_base_offset = reader.GetCursor();
    auto footer = Footer::Parse(reader);
    if (!footer && !immutable_enabled_) {
        reader.Seek(serialized_base_offset);
        import_legacy(reader);
        return;
    }
    CHECK_ARGUMENT(footer != nullptr, "SINDI_V2 footer is required");
    auto metadata = footer->GetMetadata();
    if (metadata->EmptyIndex()) {
        return;
    }
    JsonType jsonify_basic_info = metadata->Get("basic_info");
    if (!jsonify_basic_info.Contains(SINDI_V2_TERM_LAYOUT_KIND_KEY) &&
        !jsonify_basic_info.Contains(SINDI_V2_TERM_LAYOUT_VERSION_KEY) &&
        (jsonify_basic_info.Contains(SINDI_POSTING_LIST_FORMAT_VERSION_KEY) ||
         jsonify_basic_info.Contains(SINDI_RERANK_FLAT_FORMAT_KEY) ||
         (jsonify_basic_info.Contains(INDEX_PARAM) &&
          is_legacy_window_parameter(jsonify_basic_info[INDEX_PARAM])))) {
        reader.Seek(serialized_base_offset);
        import_legacy(reader, metadata);
        return;
    }
    const bool has_deletions = has_deletion_layout(jsonify_basic_info);
    CHECK_ARGUMENT(jsonify_basic_info.Contains(SINDI_V2_TERM_LAYOUT_KIND_KEY) &&
                       jsonify_basic_info[SINDI_V2_TERM_LAYOUT_KIND_KEY].GetString() ==
                           SINDI_V2_TERM_LAYOUT_KIND,
                   "invalid SINDIV2 term layout kind");
    const bool has_time_metadata =
        jsonify_basic_info.Contains(SINDI_TIME_METADATA_FORMAT_VERSION_KEY);
    const bool has_host_metadata = jsonify_basic_info.Contains(SINDI_HAS_HOST_METADATA_KEY) &&
                                   jsonify_basic_info[SINDI_HAS_HOST_METADATA_KEY].GetBool();
    if (has_time_metadata) {
        CHECK_ARGUMENT(IsSupportedSindiTimeMetadataVersion(
                           jsonify_basic_info[SINDI_TIME_METADATA_FORMAT_VERSION_KEY].GetInt()),
                       "unsupported SINDI_V2 time metadata version");
    }
    CHECK_ARGUMENT(not(has_host_metadata and has_time_metadata),
                   "SINDI_V2 metadata cannot contain separate host and time payloads");
    auto param = jsonify_basic_info[INDEX_PARAM].GetString();
    SINDIV2ParameterPtr index_param = std::make_shared<SINDIV2Parameter>();
    index_param->FromString(param);
    if (not this->create_param_ptr_->CheckCompatibility(index_param)) {
        auto message = fmt::format("SINDI_V2 index parameter not match, current: {}, new: {}",
                                   this->create_param_ptr_->ToString(),
                                   index_param->ToString());
        logger::error(message);
        throw VsagException(ErrorType::INVALID_ARGUMENT, message);
    }

    reader.Seek(serialized_base_offset);
    int64_t count = 0;
    StreamReader::ReadObj(reader, count);
    cur_element_count_ = count;
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        cur_element_count_ >= 0 &&
            static_cast<uint64_t>(cur_element_count_) <= std::numeric_limits<InnerIdType>::max(),
        "SINDI_V2 serialized element count is invalid");

    if (sparse_value_quant_type_ == SparseValueQuantizationType::SQ8) {
        StreamReader::ReadObj(reader, quantization_params_->min_val);
        StreamReader::ReadObj(reader, quantization_params_->max_val);
        StreamReader::ReadObj(reader, quantization_params_->diff);
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            std::isfinite(quantization_params_->min_val) &&
                std::isfinite(quantization_params_->max_val) &&
                std::isfinite(quantization_params_->diff) &&
                quantization_params_->min_val <= quantization_params_->max_val &&
                quantization_params_->diff > 0.0F,
            "SINDI_V2 serialized SQ8 calibration is invalid");
    }

    auto window_count =
        static_cast<uint32_t>(align_up(cur_element_count_, window_size_) / window_size_);
    const auto use_memory_term_layout =
        param_->term_io_parameter != nullptr &&
        param_->term_io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO;
    if (use_memory_term_layout) {
        if (immutable_enabled_) {
            auto immutable_datacell =
                std::make_shared<ImmutableSindiTermDataCell>(term_id_limit_,
                                                             window_size_,
                                                             remap_term_ids_,
                                                             sparse_value_quant_type_,
                                                             quantization_params_,
                                                             allocator_);
            immutable_datacell->DeserializeTermLayout(reader, window_count, cur_element_count_);
            term_datacell_ = std::move(immutable_datacell);
        } else {
            auto mutable_datacell =
                std::make_shared<MutableSindiTermDataCell>(term_id_limit_,
                                                           window_size_,
                                                           allocator_,
                                                           sparse_value_quant_type_,
                                                           quantization_params_);
            mutable_datacell->DeserializeTermLayout(reader, window_count, cur_element_count_);
            term_datacell_ = std::move(mutable_datacell);
        }
    } else {
        auto disk_datacell = DiskSindiTermDataCellInterface::MakeInstance(term_id_limit_,
                                                                          allocator_,
                                                                          sparse_value_quant_type_,
                                                                          quantization_params_,
                                                                          window_size_,
                                                                          param_->term_io_parameter,
                                                                          common_param_);
        disk_datacell->SetCacheCapacity(param_->posting_cache_capacity_bytes);
        disk_datacell->DeserializeTermLayout(reader, window_count, cur_element_count_);
        term_datacell_ = std::move(disk_datacell);
    }

    if (use_reorder_) {
        rerank_flat_->Deserialize(reader);
        CHECK_ARGUMENT(rerank_flat_->TotalCount() == static_cast<InnerIdType>(cur_element_count_),
                       "SINDI_V2 rerank count does not match element count");
    }

    if (extra_info_size_ > 0 && extra_infos_ != nullptr) {
        extra_infos_->Deserialize(reader);
        CHECK_ARGUMENT(extra_infos_->TotalCount() == static_cast<InnerIdType>(cur_element_count_),
                       "SINDI_V2 extra-info count does not match element count");
        CHECK_ARGUMENT(extra_infos_->ExtraInfoSize() == extra_info_size_,
                       "SINDI_V2 extra-info width does not match index configuration");
    }

    deserialize_labels(reader, has_deletions);
    CHECK_ARGUMENT(label_table_->GetTotalCount() == cur_element_count_,
                   "SINDI_V2 label count does not match element count");

    if (remap_term_ids_ && term_id_mapper_) {
        term_id_mapper_->Deserialize(reader);
        CHECK_ARGUMENT(term_id_mapper_->Size() == term_datacell_->GetTermDictCount(),
                       "SINDIV2 remapped term dict count does not match mapper size");
    }

    if (has_host_metadata) {
        metadata_filter_.DeserializeHostMetadata(reader, static_cast<uint64_t>(cur_element_count_));
    } else if (has_time_metadata) {
        metadata_filter_.DeserializeTimeMetadata(reader, static_cast<uint64_t>(cur_element_count_));
    }
    this->cal_memory_usage();
}

std::pair<int64_t, int64_t>
SINDIV2::GetMinAndMaxId() const {
    int64_t min_id = INT64_MAX;
    int64_t max_id = INT64_MIN;
    std::shared_lock lock(global_mutex_);
    if (GetNumElements() == 0) {
        throw VsagException(ErrorType::INTERNAL_ERROR, "Label map size is zero");
    }
    for (int i = 0; i < this->cur_element_count_; ++i) {
        if (this->label_table_->IsRemoved(i)) {
            continue;
        }
        auto label = this->label_table_->GetLabelById(i);
        max_id = std::max(label, max_id);
        min_id = std::min(label, min_id);
    }
    return {min_id, max_id};
}

uint64_t
SINDIV2::EstimateMemory(uint64_t num_elements) const {
    uint64_t mem = 0;
    const bool legacy = GetIndexType() == IndexType::SINDI;
    if (legacy) {
        mem += sizeof(std::vector<float>) * 2 * term_id_limit_;
        if (remap_term_ids_) {
            mem += static_cast<uint64_t>(term_id_limit_) * TERM_ID_MAPPER_ENTRY_MEMORY_BYTES;
        }
    } else {
        mem += sizeof(SINDIV2);
        mem += (static_cast<uint64_t>(term_id_limit_) + 1) * sizeof(DiskTermEntry);
    }
    if (param_->term_io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO) {
        const auto postings = static_cast<uint64_t>(avg_doc_term_length_) * num_elements;
        mem += postings * (sizeof(uint16_t) +
                           sindi_datacell_utils::GetValueCodeSize(sparse_value_quant_type_));
    }
    mem += 2 * sizeof(int64_t) * num_elements;
    if (rerank_flat_ != nullptr) {
        const uint64_t total_sparse_values =
            static_cast<uint64_t>(avg_doc_term_length_) * num_elements;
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
            const auto rerank_payload_bytes = num_elements * rerank_code_size;
            const auto rerank_offset_bytes = num_elements * (sizeof(uint64_t) + sizeof(uint32_t));
            mem += block_memory_ceil(rerank_offset_bytes);
            if (param_->rerank_io_parameter != nullptr &&
                (param_->rerank_io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO ||
                 param_->rerank_io_parameter->GetTypeName() == IO_TYPE_VALUE_BLOCK_MEMORY_IO)) {
                mem += legacy ? rerank_payload_bytes : block_memory_ceil(rerank_payload_bytes);
            }
        }
    }
    if (extra_infos_ != nullptr) {
        // The default extra-info block keeps every record in block memory.
        mem += block_memory_ceil(static_cast<uint64_t>(extra_info_size_) * num_elements);
    }
    if (!legacy) {
        mem += sizeof(QuantizationParams);
    }
    return mem;
}

void
SINDIV2::GetSparseVectorByInnerId(InnerIdType inner_id,
                                  SparseVector* data,
                                  Allocator* specified_allocator) const {
    std::shared_lock rlock(this->global_mutex_);
    get_sparse_vector_locked(inner_id, data, specified_allocator);
}

void
SINDIV2::get_sparse_vector_locked(InnerIdType inner_id,
                                  SparseVector* data,
                                  Allocator* specified_allocator) const {
    if (use_reorder_) {
        this->rerank_flat_->GetSparseVectorByInnerId(inner_id, data, specified_allocator);
        return;
    }
    term_datacell_->GetSparseVector(inner_id, data, specified_allocator);

    if (remap_term_ids_ && term_id_mapper_) {
        for (uint32_t i = 0; i < data->len_; ++i) {
            data->ids_[i] = term_id_mapper_->ReverseMap(data->ids_[i]);
        }
    }
}

float
SINDIV2::CalcDistanceById(const DatasetPtr& vector,
                          int64_t id,
                          bool calculate_precise_distance) const {
    std::shared_lock rlock(this->global_mutex_);

    CHECK_ARGUMENT(vector != nullptr, "distance query must not be null");
    CHECK_ARGUMENT(vector->GetNumElements() == 1, "single-ID distance requires one query");
    CHECK_ARGUMENT(vector->GetSparseVectors() != nullptr, "query must contain sparse vectors");

    auto [success, inner_id] = this->label_table_->TryGetIdByLabel(id);
    if (not success) {
        ThrowLabelNotFound(id);
    }

    if (use_reorder_ && calculate_precise_distance) {
        auto computer = rerank_flat_->FactoryComputer(vector->GetSparseVectors());
        float distance = 0.0F;
        rerank_flat_->Query(&distance, computer, &inner_id, 1);
        return distance;
    }

    auto sparse_query = vector->GetSparseVectors()[0];
    Vector<uint32_t> tmp_ids(allocator_);
    Vector<float> tmp_vals(allocator_);
    if (remap_term_ids_) {
        sparse_query = remap_sparse_vector_for_query(sparse_query, tmp_ids, tmp_vals);
    }
    SINDIV2SearchParameter search_param;
    search_param.query_prune_ratio = 0;
    auto computer = std::make_shared<SparseTermComputer>(sparse_query, search_param, allocator_);
    auto query_term_ids = collect_query_term_ids(computer, allocator_);
    auto query_term_buffers = term_datacell_->LoadQueryTermBuffers(query_term_ids, allocator_);
    return term_datacell_->CalcDistanceByInnerId(
        computer, static_cast<uint32_t>(inner_id), query_term_buffers);
}

DatasetPtr
SINDIV2::CalcDistancesById(const DatasetPtr& query,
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
                            "Failed to allocate SINDIV2 multi-query distance buffer");
    }
    result->Distances(distances);

    std::shared_lock rlock(this->global_mutex_);
    std::vector<bool> validity(num_queries_size * count_size, false);
    for (int64_t query_index = 0; query_index < num_queries; ++query_index) {
        const auto& sparse_query = query->GetSparseVectors()[query_index];
        const auto* row_ids = ids + query_index * count;
        auto* row_distances = distances + query_index * count;
        const auto validity_offset = static_cast<uint64_t>(query_index) * count_size;

        if (use_reorder_ && calculate_precise_distance) {
            auto computer = rerank_flat_->FactoryComputer(&sparse_query);
            for (int64_t index = 0; index < count; ++index) {
                const auto [success, inner_id] =
                    this->label_table_->TryGetIdByLabel(row_ids[index]);
                if (not success) {
                    row_distances[index] = std::numeric_limits<float>::quiet_NaN();
                    continue;
                }
                validity[validity_offset + static_cast<uint64_t>(index)] = true;
                rerank_flat_->Query(row_distances + index, computer, &inner_id, 1);
            }
            continue;
        }

        auto mapped_query = sparse_query;
        Vector<uint32_t> tmp_ids(allocator_);
        Vector<float> tmp_vals(allocator_);
        if (remap_term_ids_) {
            mapped_query = remap_sparse_vector_for_query(mapped_query, tmp_ids, tmp_vals);
        }
        SINDIV2SearchParameter search_param;
        search_param.query_prune_ratio = 0;
        auto computer =
            std::make_shared<SparseTermComputer>(mapped_query, search_param, allocator_);
        const auto query_term_ids = collect_query_term_ids(computer, allocator_);
        const auto query_term_buffers =
            term_datacell_->LoadQueryTermBuffers(query_term_ids, allocator_);
        for (int64_t index = 0; index < count; ++index) {
            const auto [success, inner_id] = this->label_table_->TryGetIdByLabel(row_ids[index]);
            if (not success) {
                row_distances[index] = std::numeric_limits<float>::quiet_NaN();
                continue;
            }
            validity[validity_offset + static_cast<uint64_t>(index)] = true;
            row_distances[index] = term_datacell_->CalcDistanceByInnerId(
                computer, static_cast<uint32_t>(inner_id), query_term_buffers);
        }
    }

    if (topk == -1) {
        AttachValids(result, validity, allocator_);
        return result;
    }
    return ApplyTopkWithValidity(distances, ids, count, num_queries, topk, validity, allocator_);
}

void
SINDIV2::SetImmutable() {
    std::scoped_lock wlock(this->global_mutex_);
    this->immutable_ = true;
}

InnerIndexPtr
SINDIV2::Clone(const IndexCommonParam& param) {
    std::stringstream stream;
    IOStreamWriter writer(stream);
    this->Serialize(writer);
    stream.seekg(0, std::ios::beg);
    auto clone = std::make_shared<SINDIV2>(param_, param);
    clone->Deserialize(stream);
    return clone;
}

void
SINDIV2::InitFeatures() {
    this->index_feature_list_->SetFeatures({
        IndexFeature::SUPPORT_BUILD,
        IndexFeature::SUPPORT_BUILD_WITH_MULTI_THREAD,
        IndexFeature::SUPPORT_KNN_SEARCH,
        IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_RANGE_SEARCH,
        IndexFeature::SUPPORT_RANGE_SEARCH_WITH_ID_FILTER,
        IndexFeature::SUPPORT_SERIALIZE_FILE,
        IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_FILE,
        IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
        IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
        IndexFeature::SUPPORT_CLONE,
        IndexFeature::SUPPORT_ESTIMATE_MEMORY,
        IndexFeature::SUPPORT_CAL_DISTANCE_BY_ID,
        IndexFeature::SUPPORT_GET_RAW_VECTOR_BY_IDS,
        IndexFeature::SUPPORT_SEARCH_CONCURRENT,
        IndexFeature::SUPPORT_DELETE_BY_ID,
        IndexFeature::SUPPORT_UPDATE_ID_CONCURRENT,
        IndexFeature::SUPPORT_METRIC_TYPE_INNER_PRODUCT,
    });
    this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_BATCH_CALC_DISTANCE_BY_ID);
    if (this->extra_infos_ != nullptr) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_GET_EXTRA_INFO_BY_ID);
    }
    if (rerank_type_ != SPARSE_RERANK_TYPE_DMQ8) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_UPDATE_VECTOR_CONCURRENT);
    }
    if (not immutable_enabled_ && rerank_type_ != SPARSE_RERANK_TYPE_DMQ8 &&
        param_->term_io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO) {
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_AFTER_BUILD);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_CONCURRENT);
        this->index_feature_list_->SetFeature(IndexFeature::SUPPORT_ADD_SEARCH_CONCURRENT);
    }
}

std::pair<int64_t, int64_t>
SINDIV2::get_min_max_window_id(const FilterPtr& filter) const {
    int64_t min_window_id = 0;
    auto window_count =
        static_cast<uint32_t>(align_up(cur_element_count_, window_size_) / window_size_);
    int64_t max_window_id = static_cast<int64_t>(window_count) - 1;
    if (max_window_id < 0) {
        max_window_id = 0;
    }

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
SINDIV2::remap_sparse_vector_for_query(const SparseVector& input,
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
            float val = 0.0F;
            if (data_type_ == DataTypes::DATA_TYPE_FP16) {
                val = generic::FP16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[i]);
            } else if (data_type_ == DataTypes::DATA_TYPE_BF16) {
                val = generic::BF16ToFloat(reinterpret_cast<const uint16_t*>(input.vals_)[i]);
            } else {
                val = input.vals_[i];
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
SINDIV2::remap_sparse_vector_for_build(const SparseVector& input, Vector<uint32_t>& tmp_ids) {
    // Historical unpruned builds keep mappings made before a vocabulary overflow.
    if (doc_prune_ratio_ != 0.F || GetIndexType() != IndexType::SINDI) {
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

// Explicit template instantiations

}  // namespace vsag
