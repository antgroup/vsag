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

#include <string>
#include <string_view>

#include "inner_string_params.h"
#include "typing.h"

namespace vsag {

struct SparseBuildParameters {
    static constexpr float kDefaultTermPruneRatio = 0;
    float term_prune_ratio{kDefaultTermPruneRatio};
    static constexpr uint64_t kDefaultTermRetainThreshold = 0;
    uint64_t term_retain_threshold{kDefaultTermRetainThreshold};

    void
    FromJson(const JsonType& json);

    void
    ToJson(JsonType& json) const;

    bool
    CheckCompatibility(const SparseBuildParameters& other) const;
};

static constexpr const char* SPARSE_RERANK_TYPE = "rerank_type";
static constexpr const char* SPARSE_RERANK_TYPE_FP32 = "fp32";
static constexpr const char* SPARSE_RERANK_TYPE_FP16 = "fp16";
static constexpr const char* SPARSE_RERANK_TYPE_DMQ8 = "dmq8";

enum class SparseValueQuantizationType {
    FP32,
    SQ8,
    FP16,
};

static constexpr const char* SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD = "dmq_shared_codebook_threshold";
static constexpr uint32_t DEFAULT_SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD = 1024;

struct SparseIndexBuildParameters : public SparseBuildParameters {
    static bool
    IsCommonSparseBuildKey(std::string_view key);

    using UnsignedReader = uint32_t (*)(const JsonType&, const char*);

    uint32_t term_id_limit{0};
    uint32_t window_size{0};
    uint32_t avg_doc_term_length{100};

    void
    ReadTermIdLimit(const JsonType& json, UnsignedReader reader = nullptr);

    void
    ReadWindowOptions(const JsonType& json, UnsignedReader reader = nullptr);

    float doc_prune_ratio{0};
    bool remap_term_ids{false};
    bool immutable{false};
    std::string rerank_type{SPARSE_RERANK_TYPE_FP32};
    SparseValueQuantizationType sparse_value_quant_type{SparseValueQuantizationType::FP32};
    uint32_t dmq_shared_codebook_threshold{DEFAULT_SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD};

    void
    ReadDocumentPruning(const JsonType& json);

    void
    ReadTermRemapping(const JsonType& json);

    void
    ReadValueQuantization(const JsonType& json, bool accept_legacy_names);

    void
    ReadDmqThreshold(const JsonType& json, bool legacy_diagnostic);

    void
    ReadRerankType(const JsonType& json, bool use_reorder);

    void
    ReadImmutable(const JsonType& json);

    void
    WriteBuildOptions(JsonType& json) const;

    bool
    CheckBuildCompatibility(const SparseIndexBuildParameters& other,
                            bool use_reorder,
                            bool other_use_reorder,
                            bool log_mismatch) const;
};

struct SparseSearchParameters : public SparseBuildParameters {
    static bool
    IsSparseSearchKey(std::string_view key);

    static void
    WarnOnIgnoredHeapInsert(const JsonType& json, const char* index_name);

    static constexpr float kDefaultQueryPruneRatio = 0;
    float query_prune_ratio{kDefaultQueryPruneRatio};
    static constexpr uint32_t kDefaultCandidateCount = 0;
    uint32_t n_candidate{kDefaultCandidateCount};
    static constexpr uint64_t kDefaultFilterCallbackLimit = 0;
    uint64_t filter_callback_limit{kDefaultFilterCallbackLimit};

    void
    FromJson(const JsonType& json,
             uint32_t (*parse_candidate)(const JsonType&, const char*) = nullptr);

    void
    ToJson(JsonType& json) const;

    bool
    CheckCompatibility(const SparseSearchParameters& other) const;
};

}  // namespace vsag
