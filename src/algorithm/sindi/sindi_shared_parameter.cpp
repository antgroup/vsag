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

#include "sindi_shared_parameter.h"

#include <fmt/format.h>

#include <limits>

#include "common.h"
#include "impl/logger/logger.h"
#include "vsag/constants.h"

namespace vsag {

namespace {
uint64_t
ReadNonNegativeSparseOption(const JsonType& value, const char* key) {
    CHECK_ARGUMENT(value.IsNumberInteger(), fmt::format("{} must be a non-negative integer", key));
    if (value.IsNumberUnsigned()) {
        return value.GetUint64();
    }
    const auto signed_value = value.GetInt();
    CHECK_ARGUMENT(signed_value >= 0,
                   fmt::format("{} must be non-negative, got {}", key, signed_value));
    return static_cast<uint64_t>(signed_value);
}
}  // namespace

// ---------------------------------------------------------------------------
// SparseBuildParameters
// ---------------------------------------------------------------------------

void
SparseBuildParameters::FromJson(const JsonType& json) {
    term_prune_ratio = kDefaultTermPruneRatio;
    term_retain_threshold = kDefaultTermRetainThreshold;
    if (json.Contains(SPARSE_TERM_PRUNE_RATIO)) {
        term_prune_ratio = json[SPARSE_TERM_PRUNE_RATIO].GetFloat();
        CHECK_ARGUMENT((0.0F <= term_prune_ratio and term_prune_ratio < 1.0F),
                       fmt::format("term_prune_ratio must be in [0, 1), got {}", term_prune_ratio));
    }
    if (json.Contains(SPARSE_TERM_RETAIN_THRESHOLD)) {
        term_retain_threshold = ReadNonNegativeSparseOption(json[SPARSE_TERM_RETAIN_THRESHOLD],
                                                            SPARSE_TERM_RETAIN_THRESHOLD);
    }
}

void
SparseBuildParameters::ToJson(JsonType& json) const {
    json[SPARSE_TERM_PRUNE_RATIO].SetFloat(term_prune_ratio);
    json[SPARSE_TERM_RETAIN_THRESHOLD].SetUint64(term_retain_threshold);
}

bool
SparseBuildParameters::CheckCompatibility(const SparseBuildParameters& other) const {
    return term_prune_ratio == other.term_prune_ratio and
           term_retain_threshold == other.term_retain_threshold;
}

// ---------------------------------------------------------------------------
// SparseSearchParameters
// ---------------------------------------------------------------------------

namespace {

uint32_t
read_sparse_uint(const JsonType& value,
                 const char* key,
                 SparseIndexBuildParameters::UnsignedReader reader) {
    // SINDI historically converts first; SINDIv2 validates the input before narrowing.
    return reader == nullptr ? static_cast<uint32_t>(value.GetInt()) : reader(value, key);
}

}  // namespace

bool
SparseIndexBuildParameters::IsCommonSparseBuildKey(std::string_view key) {
    return key == SPARSE_TERM_ID_LIMIT || key == SPARSE_DOC_PRUNE_RATIO ||
           key == SPARSE_TERM_PRUNE_RATIO || key == SPARSE_TERM_RETAIN_THRESHOLD ||
           key == USE_REORDER_KEY || key == USE_QUANTIZATION || key == SPARSE_WINDOW_SIZE ||
           key == SPARSE_AVG_DOC_TERM_LENGTH || key == SPARSE_REMAP_TERM_IDS ||
           key == SPARSE_RERANK_TYPE || key == SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD ||
           key == SPARSE_IMMUTABLE;
}

void
SparseIndexBuildParameters::ReadTermIdLimit(const JsonType& json, UnsignedReader reader) {
    if (json.Contains(SPARSE_TERM_ID_LIMIT)) {
        term_id_limit = read_sparse_uint(json[SPARSE_TERM_ID_LIMIT], SPARSE_TERM_ID_LIMIT, reader);
        CHECK_ARGUMENT(
            0 < term_id_limit and term_id_limit <= 50'000'000,
            reader == nullptr
                ? fmt::format("term_id_limit must be in (0, 50'000'000], but got {}", term_id_limit)
                : fmt::format("term_id_limit must in (0, 50'000'000], but now is {}",
                              term_id_limit));
    } else {
        term_id_limit = DEFAULT_TERM_ID_LIMIT;
    }
}

void
SparseIndexBuildParameters::ReadWindowOptions(const JsonType& json, UnsignedReader reader) {
    if (json.Contains(SPARSE_WINDOW_SIZE)) {
        window_size = read_sparse_uint(json[SPARSE_WINDOW_SIZE], SPARSE_WINDOW_SIZE, reader);
        CHECK_ARGUMENT(
            10'000 <= window_size and window_size <= 60'000,
            fmt::format("window_size must in [10000, 60000], but now is {}", window_size));
    } else {
        window_size = DEFAULT_WINDOW_SIZE;
    }
    if (json.Contains(SPARSE_AVG_DOC_TERM_LENGTH)) {
        avg_doc_term_length =
            read_sparse_uint(json[SPARSE_AVG_DOC_TERM_LENGTH], SPARSE_AVG_DOC_TERM_LENGTH, reader);
        CHECK_ARGUMENT(0 < avg_doc_term_length,
                       fmt::format("avg_doc_term_length must be greater than 0, but now is {}",
                                   avg_doc_term_length));
    } else {
        avg_doc_term_length = DEFAULT_AVG_DOC_TERM_LENGTH;
    }
}

void
SparseIndexBuildParameters::ReadDocumentPruning(const JsonType& json) {
    if (json.Contains(SPARSE_DOC_PRUNE_RATIO)) {
        doc_prune_ratio = json[SPARSE_DOC_PRUNE_RATIO].GetFloat();
        CHECK_ARGUMENT((0.0F <= doc_prune_ratio and doc_prune_ratio < 1.0F),
                       fmt::format("doc_prune_ratio must be in [0, 1), got {}", doc_prune_ratio));
    } else {
        doc_prune_ratio = DEFAULT_DOC_PRUNE_RATIO;
    }
}

void
SparseIndexBuildParameters::ReadTermRemapping(const JsonType& json) {
    if (json.Contains(SPARSE_REMAP_TERM_IDS)) {
        remap_term_ids = json[SPARSE_REMAP_TERM_IDS].GetBool();
    }
}

void
SparseIndexBuildParameters::ReadValueQuantization(const JsonType& json, bool accept_legacy_names) {
    sparse_value_quant_type = SparseValueQuantizationType::FP32;
    if (not json.Contains(USE_QUANTIZATION)) {
        return;
    }
    const auto value = json[USE_QUANTIZATION];
    constexpr auto error = "use_quantization must be false, true, or fp16";
    if (value.IsString()) {
        const auto name = value.GetString();
        if (name == QUANTIZATION_TYPE_VALUE_FP16) {
            sparse_value_quant_type = SparseValueQuantizationType::FP16;
        } else if (accept_legacy_names && name == QUANTIZATION_TYPE_VALUE_SQ8) {
            sparse_value_quant_type = SparseValueQuantizationType::SQ8;
        } else if (not accept_legacy_names || name != QUANTIZATION_TYPE_VALUE_FP32) {
            CHECK_ARGUMENT(false,
                           accept_legacy_names ? fmt::format("{}, but got {}", error, name)
                                               : std::string(error));
        }
    } else {
        CHECK_ARGUMENT(value.IsBool(), error);
        if (value.GetBool()) {
            sparse_value_quant_type = SparseValueQuantizationType::SQ8;
        }
    }
}

void
SparseIndexBuildParameters::ReadDmqThreshold(const JsonType& json, bool legacy_diagnostic) {
    if (not json.Contains(SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD)) {
        dmq_shared_codebook_threshold = DEFAULT_SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD;
        return;
    }
    const auto value = json[SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD];
    CHECK_ARGUMENT(value.IsNumberInteger(), "dmq_shared_codebook_threshold must be an integer");
    constexpr auto maximum = std::numeric_limits<uint32_t>::max();
    if (value.IsNumberUnsigned()) {
        const auto threshold = value.GetUint64();
        CHECK_ARGUMENT(threshold <= maximum,
                       legacy_diagnostic
                           ? fmt::format("dmq_shared_codebook_threshold must be in [0, {}], got {}",
                                         maximum,
                                         threshold)
                           : "dmq_shared_codebook_threshold exceeds uint32 range");
        dmq_shared_codebook_threshold = static_cast<uint32_t>(threshold);
    } else {
        const auto threshold = value.GetInt();
        CHECK_ARGUMENT(threshold >= 0 && static_cast<uint64_t>(threshold) <= maximum,
                       legacy_diagnostic
                           ? fmt::format("dmq_shared_codebook_threshold must be in [0, {}], got {}",
                                         maximum,
                                         threshold)
                           : "dmq_shared_codebook_threshold must be in uint32 range");
        dmq_shared_codebook_threshold = static_cast<uint32_t>(threshold);
    }
}

void
SparseIndexBuildParameters::ReadRerankType(const JsonType& json, bool use_reorder) {
    if (json.Contains(SPARSE_RERANK_TYPE)) {
        rerank_type = json[SPARSE_RERANK_TYPE].GetString();
    } else {
        rerank_type = SPARSE_RERANK_TYPE_FP32;
    }
    CHECK_ARGUMENT(rerank_type == SPARSE_RERANK_TYPE_FP32 ||
                       rerank_type == SPARSE_RERANK_TYPE_FP16 ||
                       rerank_type == SPARSE_RERANK_TYPE_DMQ8,
                   fmt::format("rerank_type must be fp32, fp16, or dmq8, got {}", rerank_type));
    CHECK_ARGUMENT(use_reorder || rerank_type == SPARSE_RERANK_TYPE_FP32,
                   fmt::format("rerank_type={} requires use_reorder=true", rerank_type));
}

void
SparseIndexBuildParameters::ReadImmutable(const JsonType& json) {
    if (json.Contains(SPARSE_IMMUTABLE)) {
        immutable = json[SPARSE_IMMUTABLE].GetBool();
    }
}

void
SparseIndexBuildParameters::WriteBuildOptions(JsonType& json) const {
    json[SPARSE_TERM_ID_LIMIT].SetInt(term_id_limit);
    json[SPARSE_WINDOW_SIZE].SetInt(window_size);
    json[SPARSE_AVG_DOC_TERM_LENGTH].SetInt(avg_doc_term_length);
    json[SPARSE_DOC_PRUNE_RATIO].SetFloat(doc_prune_ratio);
    json[SPARSE_REMAP_TERM_IDS].SetBool(remap_term_ids);
    json[SPARSE_RERANK_TYPE].SetString(rerank_type);
    if (sparse_value_quant_type == SparseValueQuantizationType::FP16) {
        json[USE_QUANTIZATION].SetString(QUANTIZATION_TYPE_VALUE_FP16);
    } else {
        json[USE_QUANTIZATION].SetBool(sparse_value_quant_type == SparseValueQuantizationType::SQ8);
    }
    if (rerank_type == SPARSE_RERANK_TYPE_DMQ8) {
        json[SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD].SetInt(
            static_cast<int64_t>(dmq_shared_codebook_threshold));
    }
    if (immutable) {
        json[SPARSE_IMMUTABLE].SetBool(true);
    }
}

bool
SparseIndexBuildParameters::CheckBuildCompatibility(const SparseIndexBuildParameters& other,
                                                    bool use_reorder,
                                                    bool other_use_reorder,
                                                    bool log_mismatch) const {
    const auto matches = [log_mismatch](const auto& lhs, const auto& rhs, const char* field) {
        if (lhs == rhs) {
            return true;
        }
        if (log_mismatch) {
            logger::error("{} mismatch", field);
        }
        return false;
    };
    return matches(term_id_limit, other.term_id_limit, "term_id_limit") and
           matches(window_size, other.window_size, "window_size") and
           matches(doc_prune_ratio, other.doc_prune_ratio, "doc_prune_ratio") and
           matches(term_prune_ratio, other.term_prune_ratio, "term_prune_ratio") and
           matches(term_retain_threshold, other.term_retain_threshold, "term_retain_threshold") and
           matches(use_reorder, other_use_reorder, "use_reorder") and
           matches(sparse_value_quant_type,
                   other.sparse_value_quant_type,
                   "sparse_value_quant_type") and
           matches(avg_doc_term_length, other.avg_doc_term_length, "avg_doc_term_length") and
           matches(remap_term_ids, other.remap_term_ids, "remap_term_ids") and
           matches(immutable, other.immutable, "immutable") and
           matches(rerank_type, other.rerank_type, "rerank_type") and
           (rerank_type != SPARSE_RERANK_TYPE_DMQ8 || matches(dmq_shared_codebook_threshold,
                                                              other.dmq_shared_codebook_threshold,
                                                              "dmq_shared_codebook_threshold"));
}

namespace {
constexpr auto kLegacyHeapInsertKey = "use_term_lists_heap_insert";
}  // namespace

bool
SparseSearchParameters::IsSparseSearchKey(std::string_view key) {
    return key == SPARSE_QUERY_PRUNE_RATIO || key == SPARSE_TERM_PRUNE_RATIO ||
           key == SPARSE_TERM_RETAIN_THRESHOLD || key == SPARSE_N_CANDIDATE ||
           key == SPARSE_FILTER_CALLBACK_LIMIT || key == kLegacyHeapInsertKey ||
           key == "term_prune_threshold";  // Legacy key, accepted but not applied.
}

void
SparseSearchParameters::WarnOnIgnoredHeapInsert(const JsonType& json, const char* index_name) {
    if (json.Contains(kLegacyHeapInsertKey)) {
        logger::warn(
            "{} search parameter {} is ignored. "
            "Remove this key; heap insertion is derived from doc_prune_ratio "
            "and query_prune_ratio with the current SINDI prune-ratio threshold",
            index_name,
            kLegacyHeapInsertKey);
    }
}

void
SparseSearchParameters::FromJson(const JsonType& json,
                                 uint32_t (*parse_candidate)(const JsonType&, const char*)) {
    SparseBuildParameters::FromJson(json);
    filter_callback_limit = kDefaultFilterCallbackLimit;
    if (json.Contains(SPARSE_FILTER_CALLBACK_LIMIT)) {
        filter_callback_limit = ReadNonNegativeSparseOption(json[SPARSE_FILTER_CALLBACK_LIMIT],
                                                            SPARSE_FILTER_CALLBACK_LIMIT);
    }
    if (json.Contains(SPARSE_QUERY_PRUNE_RATIO)) {
        query_prune_ratio = json[SPARSE_QUERY_PRUNE_RATIO].GetFloat();
        CHECK_ARGUMENT(
            (0.0F <= query_prune_ratio and query_prune_ratio < 1.0F),
            fmt::format("query_prune_ratio must be in [0, 1), got {}", query_prune_ratio));
    } else {
        query_prune_ratio = kDefaultQueryPruneRatio;
    }
    if (json.Contains(SPARSE_N_CANDIDATE)) {
        const auto candidate = json[SPARSE_N_CANDIDATE];
        n_candidate = parse_candidate == nullptr ? static_cast<uint32_t>(candidate.GetInt())
                                                 : parse_candidate(candidate, SPARSE_N_CANDIDATE);
    } else {
        n_candidate = kDefaultCandidateCount;
    }
}

void
SparseSearchParameters::ToJson(JsonType& json) const {
    json[SPARSE_QUERY_PRUNE_RATIO].SetFloat(query_prune_ratio);
    SparseBuildParameters::ToJson(json);
    json[SPARSE_FILTER_CALLBACK_LIMIT].SetUint64(filter_callback_limit);
    json[SPARSE_N_CANDIDATE].SetInt(static_cast<int64_t>(n_candidate));
}

bool
SparseSearchParameters::CheckCompatibility(const SparseSearchParameters& other) const {
    return query_prune_ratio == other.query_prune_ratio and
           SparseBuildParameters::CheckCompatibility(other) and
           filter_callback_limit == other.filter_callback_limit and
           n_candidate == other.n_candidate;
}

}  // namespace vsag
