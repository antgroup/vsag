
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

#include "sindi_v2_parameter.h"

#include <fmt/format.h>

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>

#include "impl/logger/logger.h"
#include "inner_string_params.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "io/reader_io/reader_io_parameter.h"

namespace {

constexpr const char* SINDI_V2_TERM_IO_KEY = "term_io";
constexpr const char* SINDI_V2_RERANK_IO_KEY = "rerank_io";
constexpr const char* SINDI_V2_RERANK_LAYOUT_KEY = "rerank_layout";
constexpr const char* LEGACY_USE_TERM_LISTS_HEAP_INSERT_KEY = "use_term_lists_heap_insert";

}  // namespace

namespace vsag {

namespace {

bool
is_file_backed_io(const std::string& io_type_name) {
    return io_type_name == IO_TYPE_VALUE_MMAP_IO || io_type_name == IO_TYPE_VALUE_BUFFER_IO ||
           io_type_name == IO_TYPE_VALUE_ASYNC_IO;
}

uint32_t
parse_uint32(const JsonType& value, const char* name) {
    CHECK_ARGUMENT(value.IsNumberInteger(), fmt::format("{} must be an integer", name));
    uint64_t parsed = 0;
    if (value.IsNumberUnsigned()) {
        parsed = value.GetUint64();
    } else {
        const auto signed_value = value.GetInt();
        CHECK_ARGUMENT(signed_value >= 0, fmt::format("{} must be non-negative", name));
        parsed = static_cast<uint64_t>(signed_value);
    }
    CHECK_ARGUMENT(parsed <= std::numeric_limits<uint32_t>::max(),
                   fmt::format("{} exceeds uint32 range", name));
    return static_cast<uint32_t>(parsed);
}

bool
is_supported_term_io(const std::string& io_type_name) {
    return io_type_name == IO_TYPE_VALUE_MEMORY_IO || io_type_name == IO_TYPE_VALUE_READER_IO ||
           is_file_backed_io(io_type_name);
}

JsonType
get_rerank_io_json(const JsonType& json) {
    auto rerank_io_json = json[SINDI_V2_RERANK_IO_KEY];
    auto rerank_io_type = Parameter::TryToParseType(rerank_io_json);
    if (is_file_backed_io(rerank_io_type) && not rerank_io_json.Contains(IO_FILE_PATH_KEY)) {
        CHECK_ARGUMENT(
            json.Contains(SINDI_V2_TERM_IO_KEY) &&
                json[SINDI_V2_TERM_IO_KEY].Contains(IO_FILE_PATH_KEY),
            fmt::format("rerank_io type {} requires file_path when term_io.file_path is absent",
                        rerank_io_type));
        rerank_io_json[IO_FILE_PATH_KEY].SetString(
            json[SINDI_V2_TERM_IO_KEY][IO_FILE_PATH_KEY].GetString() + ".rerank");
    }
    return rerank_io_json;
}

}  // namespace

void
SINDIV2Parameter::FromJson(const JsonType& json) {
    if (json.Contains(SPARSE_TERM_ID_LIMIT)) {
        term_id_limit = parse_uint32(json[SPARSE_TERM_ID_LIMIT], SPARSE_TERM_ID_LIMIT);

        CHECK_ARGUMENT(
            (0 < term_id_limit and term_id_limit <= 50'000'000),
            fmt::format("term_id_limit must in (0, 50'000'000], but now is {}", term_id_limit));
    } else {
        term_id_limit = DEFAULT_TERM_ID_LIMIT;
    }

    if (json.Contains(SPARSE_DOC_PRUNE_RATIO)) {
        doc_prune_ratio = json[SPARSE_DOC_PRUNE_RATIO].GetFloat();
        CHECK_ARGUMENT((0.0F <= doc_prune_ratio and doc_prune_ratio < 1.0F),
                       fmt::format("doc_prune_ratio must be in [0, 1), got {}", doc_prune_ratio));
    } else {
        doc_prune_ratio = DEFAULT_DOC_PRUNE_RATIO;
    }

    term_prune_ratio = DEFAULT_TERM_PRUNE_RATIO;
    term_retain_threshold = DEFAULT_TERM_RETAIN_THRESHOLD;
    if (json.Contains(SPARSE_TERM_PRUNE_RATIO)) {
        term_prune_ratio = json[SPARSE_TERM_PRUNE_RATIO].GetFloat();
        CHECK_ARGUMENT((0.0F <= term_prune_ratio and term_prune_ratio < 1.0F),
                       fmt::format("term_prune_ratio must be in [0, 1), got {}", term_prune_ratio));
    }
    if (json.Contains(SPARSE_TERM_RETAIN_THRESHOLD)) {
        const auto threshold_json = json[SPARSE_TERM_RETAIN_THRESHOLD];
        CHECK_ARGUMENT(threshold_json.IsNumberInteger(),
                       "term_retain_threshold must be a non-negative integer");
        if (threshold_json.IsNumberUnsigned()) {
            term_retain_threshold = threshold_json.GetUint64();
        } else {
            const auto threshold = threshold_json.GetInt();
            CHECK_ARGUMENT(
                threshold >= 0,
                fmt::format("term_retain_threshold must be non-negative, got {}", threshold));
            term_retain_threshold = static_cast<uint64_t>(threshold);
        }
    }

    if (json.Contains(USE_REORDER_KEY)) {
        use_reorder = json[USE_REORDER_KEY].GetBool();
    } else {
        use_reorder = DEFAULT_USE_REORDER;
    }

    sparse_value_quant_type = SparseValueQuantizationType::FP32;
    if (json.Contains(USE_QUANTIZATION)) {
        const auto quantization = json[USE_QUANTIZATION];
        if (quantization.IsString()) {
            CHECK_ARGUMENT(quantization.GetString() == QUANTIZATION_TYPE_VALUE_FP16,
                           "use_quantization must be false, true, or fp16");
            sparse_value_quant_type = SparseValueQuantizationType::FP16;
        } else {
            CHECK_ARGUMENT(quantization.IsBool(), "use_quantization must be false, true, or fp16");
            if (quantization.GetBool()) {
                sparse_value_quant_type = SparseValueQuantizationType::SQ8;
            }
        }
    }
    use_quantization = sparse_value_quant_type != SparseValueQuantizationType::FP32;

    if (json.Contains(SPARSE_WINDOW_SIZE)) {
        window_size = parse_uint32(json[SPARSE_WINDOW_SIZE], SPARSE_WINDOW_SIZE);
        CHECK_ARGUMENT(
            (10'000 <= window_size and window_size <= 60'000),
            fmt::format("window_size must in [10000, 60000], but now is {}", window_size));
    } else {
        window_size = DEFAULT_WINDOW_SIZE;
    }

    if (json.Contains(SPARSE_AVG_DOC_TERM_LENGTH)) {
        avg_doc_term_length =
            parse_uint32(json[SPARSE_AVG_DOC_TERM_LENGTH], SPARSE_AVG_DOC_TERM_LENGTH);
        CHECK_ARGUMENT((0 < avg_doc_term_length),
                       fmt::format("avg_doc_term_length must be greater than 0, but now is {}",
                                   avg_doc_term_length));
    } else {
        avg_doc_term_length = DEFAULT_AVG_DOC_TERM_LENGTH;
    }

    if (json.Contains(SPARSE_REMAP_TERM_IDS)) {
        remap_term_ids = json[SPARSE_REMAP_TERM_IDS].GetBool();
    }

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

    if (json.Contains(SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD)) {
        const auto threshold_json = json[SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD];
        CHECK_ARGUMENT(threshold_json.IsNumberInteger(),
                       "dmq_shared_codebook_threshold must be an integer");
        if (threshold_json.IsNumberUnsigned()) {
            const auto threshold = threshold_json.GetUint64();
            CHECK_ARGUMENT(threshold <= std::numeric_limits<uint32_t>::max(),
                           "dmq_shared_codebook_threshold exceeds uint32 range");
            dmq_shared_codebook_threshold = static_cast<uint32_t>(threshold);
        } else {
            const auto threshold = threshold_json.GetInt();
            CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
                threshold >= 0 &&
                    static_cast<uint64_t>(threshold) <= std::numeric_limits<uint32_t>::max(),
                "dmq_shared_codebook_threshold must be in uint32 range");
            dmq_shared_codebook_threshold = static_cast<uint32_t>(threshold);
        }
    } else {
        dmq_shared_codebook_threshold = DEFAULT_SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD;
    }

    if (json.Contains(SPARSE_IMMUTABLE)) {
        immutable = json[SPARSE_IMMUTABLE].GetBool();
    }

    if (json.Contains(SINDI_V2_RERANK_LAYOUT_KEY)) {
        const auto layout_json = json[SINDI_V2_RERANK_LAYOUT_KEY];
        CHECK_ARGUMENT(layout_json.IsNumberInteger(),
                       "SINDIV2 rerank_layout must be a non-negative integer");
        if (layout_json.IsNumberUnsigned()) {
            const auto layout = layout_json.GetUint64();
            CHECK_ARGUMENT(layout <= std::numeric_limits<uint32_t>::max(),
                           "SINDIV2 rerank_layout exceeds uint32 range");
            rerank_layout = static_cast<uint32_t>(layout);
        } else {
            const auto layout = layout_json.GetInt();
            CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
                layout >= 0 &&
                    static_cast<uint64_t>(layout) <= std::numeric_limits<uint32_t>::max(),
                "SINDIV2 rerank_layout must be in uint32 range");
            rerank_layout = static_cast<uint32_t>(layout);
        }
    } else {
        rerank_layout = 0;
    }

    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        use_reorder || rerank_layout == 0,
        "SINDIV2 rerank_layout requires use_reorder=true");
    CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
        rerank_type != SPARSE_RERANK_TYPE_DMQ8 || rerank_layout == 0,
        "SINDIV2 rerank_type=dmq8 requires rerank_layout=0");

    posting_cache_capacity_bytes = 0;
    if (json.Contains("posting_cache_capacity_bytes")) {
        const auto value = json["posting_cache_capacity_bytes"];
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            value.IsNumberInteger() && (value.IsNumberUnsigned() || value.GetInt() >= 0),
            "posting_cache_capacity_bytes must be a non-negative integer");
        posting_cache_capacity_bytes = value.GetUint64();
    }

    skeleton_ratio = 0.0F;
    if (json.Contains("skeleton_ratio")) {
        CHECK_ARGUMENT(json["skeleton_ratio"].IsNumber(), "skeleton_ratio must be a number");
        skeleton_ratio = json["skeleton_ratio"].GetFloat();
        CHECK_ARGUMENT(std::isfinite(skeleton_ratio) && 0.0F <= skeleton_ratio &&
                           skeleton_ratio < 1.0F,
                       fmt::format("skeleton_ratio must be in [0, 1), got {}", skeleton_ratio));
    }
    tail_group_cap_bytes = 32768;
    if (json.Contains("tail_group_cap_bytes")) {
        tail_group_cap_bytes = parse_uint32(json["tail_group_cap_bytes"], "tail_group_cap_bytes");
        CHECK_ARGUMENT(
            tail_group_cap_bytes >= 4096 && tail_group_cap_bytes <= 65536 &&
                (tail_group_cap_bytes % 4096) == 0,
            fmt::format("tail_group_cap_bytes must be a 4096-byte multiple in [4096, 65536], got {}",
                        tail_group_cap_bytes));
    }

    if (json.Contains(SINDI_V2_TERM_IO_KEY)) {
        term_io_parameter = IOParameter::GetIOParameterByJson(json[SINDI_V2_TERM_IO_KEY]);
        CHECK_ARGUMENT(term_io_parameter != nullptr, "invalid term_io parameter");
    } else {
        term_io_parameter = std::make_shared<ReaderIOParameter>();
    }
    CHECK_ARGUMENT(
        is_supported_term_io(term_io_parameter->GetTypeName()),
        fmt::format("unsupported SINDIV2 term_io type: {}", term_io_parameter->GetTypeName()));

    if (json.Contains(SINDI_V2_RERANK_IO_KEY)) {
        rerank_io_parameter = IOParameter::GetIOParameterByJson(get_rerank_io_json(json));
        CHECK_ARGUMENT(rerank_io_parameter != nullptr, "invalid rerank_io parameter");
        if (rerank_io_parameter->GetTypeName() == IO_TYPE_VALUE_MEMORY_IO) {
            rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
        }
    } else {
        rerank_io_parameter = std::make_shared<MemoryBlockIOParameter>();
    }
    if (is_file_backed_io(term_io_parameter->GetTypeName()) &&
        is_file_backed_io(rerank_io_parameter->GetTypeName())) {
        const auto term_io_json = term_io_parameter->ToJson();
        const auto rerank_io_json = rerank_io_parameter->ToJson();
        CHECK_ARGUMENT(  // NOLINT(readability-simplify-boolean-expr)
            not term_io_json.Contains(IO_FILE_PATH_KEY) ||
                not rerank_io_json.Contains(IO_FILE_PATH_KEY) ||
                term_io_json[IO_FILE_PATH_KEY].GetString() !=
                    rerank_io_json[IO_FILE_PATH_KEY].GetString(),
            "SINDIV2 term_io and rerank_io must use different file_path values");
    }
    CHECK_ARGUMENT(rerank_type != SPARSE_RERANK_TYPE_DMQ8 ||
                       rerank_io_parameter->GetTypeName() == IO_TYPE_VALUE_BLOCK_MEMORY_IO,
                   "SINDIV2 rerank_type=dmq8 only supports block_memory_io");
    if (skeleton_ratio > 0.0F) {
        CHECK_ARGUMENT(sparse_value_quant_type == SparseValueQuantizationType::SQ8,
                       "SINDIV2 skeleton_ratio > 0 requires use_quantization=true (SQ8)");
        CHECK_ARGUMENT(term_io_parameter->GetTypeName() != IO_TYPE_VALUE_MEMORY_IO,
                       "SINDIV2 skeleton_ratio > 0 requires disk-backed term_io");
    }
}

JsonType
SINDIV2Parameter::ToJson() const {
    JsonType json;
    json[SPARSE_TERM_ID_LIMIT].SetInt(term_id_limit);
    json[SPARSE_DOC_PRUNE_RATIO].SetFloat(doc_prune_ratio);
    json[SPARSE_TERM_PRUNE_RATIO].SetFloat(term_prune_ratio);
    json[SPARSE_TERM_RETAIN_THRESHOLD].SetUint64(term_retain_threshold);
    json[USE_REORDER_KEY].SetBool(use_reorder);
    if (sparse_value_quant_type == SparseValueQuantizationType::FP16) {
        json[USE_QUANTIZATION].SetString(QUANTIZATION_TYPE_VALUE_FP16);
    } else {
        json[USE_QUANTIZATION].SetBool(sparse_value_quant_type == SparseValueQuantizationType::SQ8);
    }
    json[SPARSE_WINDOW_SIZE].SetInt(window_size);
    json[SPARSE_AVG_DOC_TERM_LENGTH].SetInt(avg_doc_term_length);
    json[SPARSE_REMAP_TERM_IDS].SetBool(remap_term_ids);
    json[SPARSE_RERANK_TYPE].SetString(rerank_type);
    if (rerank_type == SPARSE_RERANK_TYPE_DMQ8) {
        json[SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD].SetInt(
            static_cast<int64_t>(dmq_shared_codebook_threshold));
    }
    if (immutable) {
        json[SPARSE_IMMUTABLE].SetBool(true);
    }
    json["posting_cache_capacity_bytes"].SetUint64(posting_cache_capacity_bytes);
    if (skeleton_ratio > 0.0F) {
        json["skeleton_ratio"].SetFloat(skeleton_ratio);
        json["tail_group_cap_bytes"].SetInt(static_cast<int64_t>(tail_group_cap_bytes));
    }
    json[SINDI_V2_RERANK_LAYOUT_KEY].SetInt(rerank_layout);
    if (term_io_parameter != nullptr) {
        json[SINDI_V2_TERM_IO_KEY].SetJson(term_io_parameter->ToJson());
    }
    if (rerank_io_parameter != nullptr) {
        json[SINDI_V2_RERANK_IO_KEY].SetJson(rerank_io_parameter->ToJson());
    }
    return json;
}

bool
SINDIV2Parameter::CheckCompatibility(const vsag::ParamPtr& other) const {
    auto sindi_v2_param = std::dynamic_pointer_cast<SINDIV2Parameter>(other);
    if (sindi_v2_param == nullptr) {
        return false;
    }
    if (this->term_id_limit != sindi_v2_param->term_id_limit) {
        return false;
    }
    if (this->window_size != sindi_v2_param->window_size) {
        return false;
    }
    if (this->doc_prune_ratio != sindi_v2_param->doc_prune_ratio) {
        return false;
    }
    if (this->term_prune_ratio != sindi_v2_param->term_prune_ratio ||
        this->term_retain_threshold != sindi_v2_param->term_retain_threshold) {
        return false;
    }
    if (this->use_reorder != sindi_v2_param->use_reorder) {
        return false;
    }
    if (this->sparse_value_quant_type != sindi_v2_param->sparse_value_quant_type) {
        return false;
    }
    if (this->avg_doc_term_length != sindi_v2_param->avg_doc_term_length) {
        return false;
    }
    if (this->remap_term_ids != sindi_v2_param->remap_term_ids) {
        return false;
    }
    if (this->rerank_type != sindi_v2_param->rerank_type) {
        return false;
    }
    if (this->rerank_type == SPARSE_RERANK_TYPE_DMQ8 &&
        this->dmq_shared_codebook_threshold != sindi_v2_param->dmq_shared_codebook_threshold) {
        return false;
    }
    if (this->immutable != sindi_v2_param->immutable) {
        return false;
    }
    if (this->rerank_layout != sindi_v2_param->rerank_layout) {
        return false;
    }
    if (this->skeleton_ratio != sindi_v2_param->skeleton_ratio) {
        return false;
    }
    if (this->skeleton_ratio > 0.0F &&
        this->tail_group_cap_bytes != sindi_v2_param->tail_group_cap_bytes) {
        return false;
    }
    return true;
}

void
SINDIV2SearchParameter::FromJson(const JsonType& json) {
    CHECK_ARGUMENT(json.Contains(INDEX_SINDI_V2),
                   fmt::format("parameters must contain {}", INDEX_SINDI_V2));
    const auto search_json = json[INDEX_SINDI_V2];

    // Parse common search parameters (timeout_ms, factor, etc.)
    IndexSearchParameter::FromJson(search_json);

    window_parallelism = search_json.Contains("window_parallelism")
                             ? parse_uint32(search_json["window_parallelism"], "window_parallelism")
                             : 1;
    const bool valid_width = window_parallelism >= 1 && window_parallelism <= 16;
    CHECK_ARGUMENT(valid_width, "window_parallelism must be an integer in [1,16]");
    parallel_n_candidate_ratio = 2.0;
    if (search_json.Contains("parallel_n_candidate_ratio")) {
        CHECK_ARGUMENT(search_json["parallel_n_candidate_ratio"].IsNumber(),
                       "parallel_n_candidate_ratio must be a number");
        parallel_n_candidate_ratio =
            search_json["parallel_n_candidate_ratio"].GetInnerJson()->get<double>();
    }
    const bool valid_ratio =
        std::isfinite(parallel_n_candidate_ratio) and parallel_n_candidate_ratio >= 1;
    CHECK_ARGUMENT(valid_ratio, "parallel_n_candidate_ratio must be finite and >= 1");
    parallel_rerank_reads = search_json.Contains("parallel_rerank_reads") &&
                            search_json["parallel_rerank_reads"].GetBool();
    profile_search =
        search_json.Contains("profile_search") && search_json["profile_search"].GetBool();
    diagnose_search =
        search_json.Contains("diagnose_search") && search_json["diagnose_search"].GetBool();
    profile_cpu = search_json.Contains("profile_cpu") && search_json["profile_cpu"].GetBool();

    term_prune_ratio = DEFAULT_TERM_PRUNE_RATIO;
    term_retain_threshold = DEFAULT_TERM_RETAIN_THRESHOLD;
    filter_callback_limit = DEFAULT_FILTER_CALLBACK_LIMIT;
    if (search_json.Contains(SPARSE_TERM_PRUNE_RATIO)) {
        term_prune_ratio = search_json[SPARSE_TERM_PRUNE_RATIO].GetFloat();
        CHECK_ARGUMENT((0.0F <= term_prune_ratio and term_prune_ratio < 1.0F),
                       fmt::format("term_prune_ratio must be in [0, 1), got {}", term_prune_ratio));
    }
    if (search_json.Contains(SPARSE_TERM_RETAIN_THRESHOLD)) {
        const auto threshold_json = search_json[SPARSE_TERM_RETAIN_THRESHOLD];
        CHECK_ARGUMENT(threshold_json.IsNumberInteger(),
                       "term_retain_threshold must be a non-negative integer");
        if (threshold_json.IsNumberUnsigned()) {
            term_retain_threshold = threshold_json.GetUint64();
        } else {
            const auto threshold = threshold_json.GetInt();
            CHECK_ARGUMENT(
                threshold >= 0,
                fmt::format("term_retain_threshold must be non-negative, got {}", threshold));
            term_retain_threshold = static_cast<uint64_t>(threshold);
        }
    }
    if (search_json.Contains(SPARSE_FILTER_CALLBACK_LIMIT)) {
        const auto limit_json = search_json[SPARSE_FILTER_CALLBACK_LIMIT];
        CHECK_ARGUMENT(limit_json.IsNumberInteger(),
                       "filter_callback_limit must be a non-negative integer");
        if (limit_json.IsNumberUnsigned()) {
            filter_callback_limit = limit_json.GetUint64();
        } else {
            const auto limit = limit_json.GetInt();
            CHECK_ARGUMENT(
                limit >= 0,
                fmt::format("filter_callback_limit must be non-negative, got {}", limit));
            filter_callback_limit = static_cast<uint64_t>(limit);
        }
    }

    if (search_json.Contains(SPARSE_QUERY_PRUNE_RATIO)) {
        query_prune_ratio = search_json[SPARSE_QUERY_PRUNE_RATIO].GetFloat();
        CHECK_ARGUMENT(
            (0.0F <= query_prune_ratio and query_prune_ratio < 1.0F),
            fmt::format("query_prune_ratio must be in [0, 1), got {}", query_prune_ratio));
    } else {
        query_prune_ratio = DEFAULT_QUERY_PRUNE_RATIO;
    }
    if (search_json.Contains(SPARSE_N_CANDIDATE)) {
        n_candidate = parse_uint32(search_json[SPARSE_N_CANDIDATE], SPARSE_N_CANDIDATE);
    } else {
        n_candidate = DEFAULT_N_CANDIDATE;
    }

    skeleton_anchor_lambda = 0.06F;
    if (search_json.Contains("skeleton_anchor_lambda")) {
        CHECK_ARGUMENT(search_json["skeleton_anchor_lambda"].IsNumber(),
                       "skeleton_anchor_lambda must be a number");
        skeleton_anchor_lambda = search_json["skeleton_anchor_lambda"].GetFloat();
        CHECK_ARGUMENT(
            std::isfinite(skeleton_anchor_lambda) && skeleton_anchor_lambda >= 0.0F,
            fmt::format("skeleton_anchor_lambda must be finite and >= 0, got {}",
                        skeleton_anchor_lambda));
    }
    tail_io_budget_bytes = 0;
    if (search_json.Contains("tail_io_budget_bytes")) {
        const auto val = search_json["tail_io_budget_bytes"];
        CHECK_ARGUMENT(val.IsNumberInteger() && (val.IsNumberUnsigned() || val.GetInt() >= 0),
                       "tail_io_budget_bytes must be a non-negative integer");
        tail_io_budget_bytes = val.GetUint64();
        CHECK_ARGUMENT(tail_io_budget_bytes == 0 || (tail_io_budget_bytes % 4096) == 0,
                       "tail_io_budget_bytes must be 0 or a multiple of 4096");
    }
    skeleton_probe_terms = 0;
    if (search_json.Contains("skeleton_probe_terms")) {
        skeleton_probe_terms =
            parse_uint32(search_json["skeleton_probe_terms"], "skeleton_probe_terms");
    }

    if (search_json.Contains(LEGACY_USE_TERM_LISTS_HEAP_INSERT_KEY)) {
        logger::warn(
            "SINDI_V2 search parameter use_term_lists_heap_insert is ignored. "
            "Remove this key; heap insertion is derived from doc_prune_ratio "
            "and query_prune_ratio with the current SINDI prune-ratio threshold");
    }
}
JsonType
SINDIV2SearchParameter::ToJson() const {
    JsonType json;
    json[INDEX_SINDI_V2].SetJson(JsonType());
    json[INDEX_SINDI_V2][SPARSE_QUERY_PRUNE_RATIO].SetFloat(query_prune_ratio);
    json[INDEX_SINDI_V2][SPARSE_N_CANDIDATE].SetInt(n_candidate);
    json[INDEX_SINDI_V2][SPARSE_FILTER_CALLBACK_LIMIT].SetUint64(filter_callback_limit);
    json[INDEX_SINDI_V2][SPARSE_TERM_PRUNE_RATIO].SetFloat(term_prune_ratio);
    json[INDEX_SINDI_V2][SPARSE_TERM_RETAIN_THRESHOLD].SetUint64(term_retain_threshold);
    json[INDEX_SINDI_V2]["window_parallelism"].SetUint64(window_parallelism);
    json[INDEX_SINDI_V2]["parallel_n_candidate_ratio"].SetDouble(parallel_n_candidate_ratio);
    json[INDEX_SINDI_V2]["parallel_rerank_reads"].SetBool(parallel_rerank_reads);
    json[INDEX_SINDI_V2]["profile_search"].SetBool(profile_search);
    json[INDEX_SINDI_V2]["diagnose_search"].SetBool(diagnose_search);
    json[INDEX_SINDI_V2]["profile_cpu"].SetBool(profile_cpu);
    json[INDEX_SINDI_V2]["skeleton_anchor_lambda"].SetFloat(skeleton_anchor_lambda);
    json[INDEX_SINDI_V2]["tail_io_budget_bytes"].SetUint64(tail_io_budget_bytes);
    json[INDEX_SINDI_V2]["skeleton_probe_terms"].SetUint64(skeleton_probe_terms);
    return json;
}

}  // namespace vsag
