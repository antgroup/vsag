// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include "sindi_tiered.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <new>
#include <nlohmann/json.hpp>
#include <string_view>
#include <type_traits>
#include <unordered_set>

#include "algorithm/sindi/sindi_parameter.h"
#include "common.h"
#include "datacell/sparse_dmq_datacell.h"
#include "index_feature_list.h"
#include "inner_string_params.h"
#include "storage/parallel_deserialize_utils.h"
#include "tiered_snapshot.h"
#include "utils/search_threshold.h"
#include "utils/sparse_vector_transform.h"
#include "utils/util_functions.h"
#include "vsag/filter.h"

namespace vsag {
namespace tiered {
// The numeric values are part of the snapshot format.
enum class Precision : uint32_t { NONE = 0, DMQ8 = 8, FP16 = 16, FP32 = 32 };

struct Parameters final : InnerIndexParameter {
    Config layout;
    bool low_memory_build{false};
    Precision precision{Precision::NONE};
    std::string path;
    std::string dmq_encoding{"native"};
    std::string dmq_model_path;
    uint32_t shared_codebook_threshold{SparseDmqQuantizer::DEFAULT_SHARED_CODEBOOK_THRESHOLD};

    [[nodiscard]] bool
    SupportsSnapshot() const {
        return layout.adaptive || use_reorder;
    }
};

struct IndexData {
    struct Block {
        uint32_t first;
        Postings postings;
    };
    std::vector<int64_t> labels;
    std::vector<Block> blocks;
    std::unique_ptr<SparseDmqDataCell> dmq;
    std::unique_ptr<FloatReranker> floats;

    void
    InitRerank(const Parameters& params, const IndexCommonParam& common) {
        if (params.precision == Precision::DMQ8) {
            dmq = std::make_unique<SparseDmqDataCell>(
                UINT32_MAX, common, params.shared_codebook_threshold);
        } else if (params.use_reorder) {
            floats = std::make_unique<FloatReranker>(
                params.path, params.precision == Precision::FP16, common);
        }
    }

    [[nodiscard]] uint64_t
    RerankBytes() const {
        return dmq ? dmq->GetMemoryUsage() : (floats ? floats->Bytes() : 0);
    }

    [[nodiscard]] uint64_t
    Bytes() const {
        uint64_t bytes = labels.capacity() * sizeof(int64_t) + RerankBytes();
        for (const auto& block : blocks) {
            bytes += block.postings.Bytes();
        }
        return bytes;
    }

    void
    Rerank(const SparseVector& query, std::vector<Hit>& hits, uint32_t k, Scratch& work) const;
};
}  // namespace tiered

using tiered::IndexData;
using tiered::Postings;
using tiered::Precision;
using tiered::Term;
using tiered::WeightProfile;

namespace {
void
require_argument(bool valid, std::string_view message) {
    CHECK_ARGUMENT(valid, std::string(message));
}

void
check_keys(const JsonType& json, std::initializer_list<std::string_view> keys) {
    for (const auto& item : json.GetInnerJson()->items()) {
        CHECK_ARGUMENT(std::find(keys.begin(), keys.end(), item.key()) != keys.end(),
                       "invalid sindi_tiered parameter: " + item.key());
    }
}

uint64_t
read_unsigned(const JsonType& value, const char* key) {
    const bool valid = value.IsNumberUnsigned() || (value.IsNumberInteger() && value.GetInt() >= 0);
    CHECK_ARGUMENT(valid, fmt::format("{} must be a non-negative integer", key));
    return value.GetUint64();
}

uint32_t
read_count(const JsonType& json, const char* key, uint32_t fallback) {
    if (!json.Contains(key)) {
        return fallback;
    }
    const auto count = read_unsigned(json[key], key);
    CHECK_ARGUMENT(count <= UINT32_MAX, fmt::format("{} exceeds uint32", key));
    return static_cast<uint32_t>(count);
}

bool
read_flag(const JsonType& json, const char* key) {
    if (!json.Contains(key)) {
        return false;
    }
    CHECK_ARGUMENT(json[key].IsBool(), fmt::format("{} must be a boolean", key));
    return json[key].GetBool();
}

void
read_rerank(const JsonType& json, tiered::Parameters& params) {
    params.use_reorder = read_flag(json, USE_REORDER_KEY);
    if (json.Contains("dmq_encoding") || json.Contains("dmq_model_path")) {
        require_argument(params.use_reorder && json.Contains(SPARSE_RERANK_TYPE) &&
                             json[SPARSE_RERANK_TYPE].IsString() &&
                             json[SPARSE_RERANK_TYPE].GetString() == SPARSE_RERANK_TYPE_DMQ8,
                         "dmq_encoding and dmq_model_path require dmq8 reranking");
        require_argument(json.Contains("dmq_encoding") && json["dmq_encoding"].IsString(),
                         "dmq_encoding must be a string");
        params.dmq_encoding = json["dmq_encoding"].GetString();
        const auto& enc = params.dmq_encoding;
        const bool calibrated = enc == "strict" || enc == "dual";
        require_argument(calibrated || enc == "uniform" || enc == "native", "unknown dmq_encoding");
        require_argument(json.Contains("dmq_model_path") == calibrated,
                         "only strict and dual require dmq_model_path");
        if (calibrated) {
            require_argument(json["dmq_model_path"].IsString(), "expected dmq_model_path string");
            params.dmq_model_path = json["dmq_model_path"].GetString();
            require_argument(!params.dmq_model_path.empty() &&
                                 params.dmq_model_path.find('\0') == std::string::npos,
                             "invalid dmq_model_path");
        }
        if (enc != "native") {
            require_argument(
                read_count(json, SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD, UINT32_MAX) == UINT32_MAX,
                "calibrated and uniform DMQ require one shared codebook");
            params.shared_codebook_threshold = UINT32_MAX;
        }
    }
    if (!params.use_reorder) {
        require_argument(!json.Contains(SPARSE_RERANK_TYPE) && !json.Contains("rerank_io") &&
                             !json.Contains(SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD),
                         "rerank options require use_reorder");
        return;
    }
    require_argument(!json.Contains(SPARSE_RERANK_TYPE) || json[SPARSE_RERANK_TYPE].IsString(),
                     "rerank_type must be a string");
    const auto type = json.Contains(SPARSE_RERANK_TYPE) ? json[SPARSE_RERANK_TYPE].GetString()
                                                        : SPARSE_RERANK_TYPE_FP16;
    const bool dmq = type == SPARSE_RERANK_TYPE_DMQ8;
    if (json.Contains("rerank_io")) {
        const auto io = json["rerank_io"];
        require_argument(io.IsObject() && io.Contains(TYPE_KEY) && io[TYPE_KEY].IsString(),
                         "expected rerank_io.type");
        const auto backend = Parameter::TryToParseType(io);
        if (backend == IO_TYPE_VALUE_MEMORY_IO) {
            require_argument(io.GetInnerJson()->size() == 1, "memory_io takes no file path");
        } else {
            require_argument(!dmq && backend == IO_TYPE_VALUE_ASYNC_IO &&
                                 io.Contains(IO_FILE_PATH_KEY) && io[IO_FILE_PATH_KEY].IsString() &&
                                 io.GetInnerJson()->size() == 2,
                             "expected memory_io or async_io with file_path for fp16/fp32");
            params.path = io[IO_FILE_PATH_KEY].GetString();
            require_argument(!params.path.empty() && params.path.find('\0') == std::string::npos,
                             "invalid file_path");
        }
    }
    if (dmq) {
        params.precision = Precision::DMQ8;
        params.shared_codebook_threshold = read_count(
            json, SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD, params.shared_codebook_threshold);
        return;
    }
    require_argument(!json.Contains(SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD),
                     "dmq_shared_codebook_threshold requires dmq8");
    require_argument(type == SPARSE_RERANK_TYPE_FP16 || type == SPARSE_RERANK_TYPE_FP32,
                     "expected fp16, fp32 or dmq8");
    params.precision = type == SPARSE_RERANK_TYPE_FP16 ? Precision::FP16 : Precision::FP32;
    require_argument(json.Contains("rerank_io"), "fp16 and fp32 require rerank_io");
}

float
read_weight(const JsonType& json, const char* key, float fallback, float upper = 16.0F) {
    if (!json.Contains(key)) {
        return fallback;
    }
    CHECK_ARGUMENT(json[key].IsNumber(), fmt::format("{} must be numeric", key));
    const float value = json[key].GetFloat();
    const bool valid = value >= 0 && value < upper;
    CHECK_ARGUMENT(valid, fmt::format("{} must be in [0, {})", key, upper));
    return value;
}

struct QueryOptions {
    std::optional<float> threshold;
    uint32_t candidates;
    uint32_t rerank;
    uint32_t callback_limit;
    float prune;
};

QueryOptions
read_query_options(const std::string& parameters, bool reorder, tiered::Scratch& work) {
    // A query batch often repeats one parameter string. Keep only its validated
    // options, never any query data or index-owned references. Default rerank
    // depth and validation depend on use_reorder, even for identical JSON.
    struct Cache {
        std::string key;
        QueryOptions options{};
        bool reorder{false};
        bool valid{false};
    };
    thread_local Cache cache;
    if (cache.valid && cache.reorder == reorder && cache.key == parameters) {
        return cache.options;
    }
    auto json = JsonType::Parse(parameters.empty() ? "{}" : parameters);
    require_argument(json.IsObject(), "expected a search object");
    const auto threshold = ParseSearchThresholdFromJson(json);
    if (threshold) {
        json.Erase(SEARCH_THRESHOLD);
    }
    const auto search = json.Contains(SindiTiered::NAME) ? json[SindiTiered::NAME] : json;
    require_argument(search.IsObject(), "expected sindi_tiered search object");
    check_keys(search,
               {SPARSE_N_CANDIDATE,
                SPARSE_FILTER_CALLBACK_LIMIT,
                "rerank_candidates",
                SPARSE_QUERY_PRUNE_RATIO,
                SEARCH_MAX_TIME_COST_MS});
    QueryOptions result;
    result.threshold = threshold;
    if (search.Contains(SEARCH_MAX_TIME_COST_MS)) {
        const auto value = search[SEARCH_MAX_TIME_COST_MS];
        require_argument(value.IsNumber(), "timeout_ms must be numeric");
        const double ms = value.GetInnerJson()->get<double>();
        require_argument(std::isfinite(ms) && ms >= 0, "invalid timeout_ms");
        work.timer.emplace().SetThreshold(ms);
    }
    result.prune = read_weight(search, SPARSE_QUERY_PRUNE_RATIO, 0, 1.0F);
    result.candidates = read_count(search, SPARSE_N_CANDIDATE, 1800);
    require_argument(result.candidates > 0, "n_candidate must be positive");
    result.callback_limit = read_count(search, SPARSE_FILTER_CALLBACK_LIMIT, 0);
    result.rerank = read_count(search, "rerank_candidates", reorder ? result.candidates : 0);
    require_argument(result.rerank == 0 || reorder, "rerank_candidates requires use_reorder");
    if (parameters.size() <= 512 && !work.timer) {
        cache = {parameters, result, reorder, true};
    }
    return result;
}

void
check_row(const SparseVector& v, std::vector<uint32_t>& tmp, float max_weight) {
    if (v.len_ == 0) {
        return;
    }
    require_argument(v.ids_ != nullptr && v.vals_ != nullptr, "missing sparse IDs or weights");
    bool sorted = true;
    for (uint32_t i = 0; i < v.len_; ++i) {
        const auto w = v.vals_[i];
        require_argument(std::isfinite(w) && w >= 0, "expected non-negative finite weights");
        require_argument(w <= max_weight, "weight exceeds encoding range");
        if (i != 0 && v.ids_[i] <= v.ids_[i - 1]) {
            sorted = false;
        }
    }
    if (!sorted) {
        tmp.assign(v.ids_, v.ids_ + v.len_);
        std::sort(tmp.begin(), tmp.end());
        require_argument(std::adjacent_find(tmp.begin(), tmp.end()) == tmp.end(),
                         "duplicate sparse term");
    }
}
}  // namespace

ParamPtr
SindiTiered::CheckAndMappingExternalParam(const JsonType& json, const IndexCommonParam& common) {
    require_argument(common.data_type_ == DataTypes::DATA_TYPE_SPARSE &&
                         common.metric_ == MetricType::METRIC_TYPE_IP,
                     "sindi_tiered requires sparse inner product");
    require_argument(common.extra_info_size_ == 0, "extra info is unsupported");
    auto param = std::make_shared<tiered::Parameters>();
    auto& c = param->layout;
    require_argument(json.IsObject() || json.GetInnerJson()->is_null(),
                     "expected index_param object");
    check_keys(json,
               {SPARSE_WINDOW_SIZE,
                "head_size",
                "middle_end",
                "min_weight",
                "tail_threshold",
                "adaptive",
                "memory_budget",
                "low_memory_build",
                USE_REORDER_KEY,
                SPARSE_RERANK_TYPE,
                "rerank_io",
                "dmq_encoding",
                "dmq_model_path",
                SPARSE_DMQ_SHARED_CODEBOOK_THRESHOLD,
                BUILD_THREAD_COUNT_KEY});
    param->build_thread_count = read_count(json, BUILD_THREAD_COUNT_KEY, 1);
    require_argument(
        param->build_thread_count > 0 && param->build_thread_count <= tiered::Term::RADIX,
        "invalid build_thread_count");
    c.adaptive = read_flag(json, "adaptive");
    param->low_memory_build = read_flag(json, "low_memory_build");
    if (c.adaptive) {
        for (const auto* name : {"head_size", "middle_end", "min_weight", "tail_threshold"}) {
            require_argument(!json.Contains(name),
                             "adaptive and manual layout settings are exclusive");
        }
    }
    if (json.Contains("memory_budget")) {
        c.memory_budget = read_unsigned(json["memory_budget"], "memory_budget");
        require_argument(c.adaptive && c.memory_budget > 0,
                         "memory_budget must be positive bytes in adaptive mode");
    }
    read_rerank(json, *param);
    c.window_size = read_count(json, SPARSE_WINDOW_SIZE, c.window_size);
    c.head_size = read_count(json, "head_size", c.head_size);
    c.middle_end = read_count(json, "middle_end", c.middle_end);
    c.min_weight = read_weight(json, "min_weight", c.min_weight);
    c.tail_threshold = read_weight(json, "tail_threshold", c.tail_threshold);
    require_argument(c.window_size == 4096 || c.window_size == 8192,
                     "window_size must be 4096 or 8192");
    if (c.adaptive && !json.Contains(SPARSE_WINDOW_SIZE)) {
        c.window_size = 0;  // Let the planner choose independently for each block.
    }
    require_argument(c.head_size > 0 && c.head_size < c.middle_end,
                     "require 0 < head_size < middle_end");
    require_argument(c.min_weight <= c.tail_threshold, "min_weight exceeds tail_threshold");
    return param;
}

SindiTiered::SindiTiered(const ParamPtr& param, const IndexCommonParam& common)
    : InnerIndexInterface(std::static_pointer_cast<tiered::Parameters>(param), common),
      common_(common),
      params_(std::static_pointer_cast<tiered::Parameters>(param)),
      data_(std::make_unique<IndexData>()) {
}

SindiTiered::~SindiTiered() = default;

int64_t
SindiTiered::GetNumElements() const {
    return static_cast<int64_t>(data_->labels.size());
}

void
SindiTiered::InitFeatures() {
    index_feature_list_->SetFeature(IndexFeature::SUPPORT_EXPORT_IDS, false);
    if (params_->SupportsSnapshot()) {
        index_feature_list_->SetFeatures({IndexFeature::SUPPORT_DESERIALIZE_BINARY_SET,
                                          IndexFeature::SUPPORT_DESERIALIZE_READER_SET,
                                          IndexFeature::SUPPORT_DESERIALIZE_FILE,
                                          IndexFeature::SUPPORT_SERIALIZE_BINARY_SET,
                                          IndexFeature::SUPPORT_SERIALIZE_FILE});
    }
    index_feature_list_->SetFeatures({IndexFeature::SUPPORT_BUILD,
                                      IndexFeature::SUPPORT_GET_STATS,
                                      IndexFeature::SUPPORT_KNN_SEARCH,
                                      IndexFeature::SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
                                      IndexFeature::SUPPORT_SEARCH_CONCURRENT,
                                      IndexFeature::SUPPORT_METRIC_TYPE_INNER_PRODUCT});
}

namespace {
template <typename List>
Postings
encode_buckets(std::vector<std::vector<uint64_t>>& buckets,
               uint32_t rows,
               const tiered::Config& config,
               uint64_t budget,
               const std::shared_ptr<SafeThreadPool>& pool,
               uint32_t threads) {
    std::vector<List> terms;
    std::vector<std::vector<tiered::CompactPosting>> compact;
    if constexpr (std::is_same_v<List, tiered::CompactTerm>) {
        compact.resize(Term::RADIX);
    }
    if (threads <= 1 || !pool || pool->RequiresInlineExecution()) {
        for (uint32_t b = 0; b < Term::RADIX; ++b) {
            List::Unpack(b, buckets[b], terms, compact);
        }
    } else {
        std::vector<std::vector<List>> lists(Term::RADIX);
        std::atomic<uint32_t> next{0};
        auto work = [&]() {
            for (auto i = next.fetch_add(1); i < Term::RADIX; i = next.fetch_add(1)) {
                List::Unpack(i, buckets[i], lists[i], compact);
            }
        };
        TaskBatch batch(*pool, threads - 1);
        for (uint32_t i = 1; i < threads; ++i) {
            batch.Submit(work);
        }
        work();
        batch.Run();
        uint64_t count = 0;
        for (const auto& list : lists) {
            count += list.size();
        }
        terms.reserve(count);
        for (auto& list : lists) {
            terms.insert(terms.end(), list.begin(), list.end());
            std::vector<List>().swap(list);
        }
    }
    std::sort(terms.begin(), terms.end(), [](const List& x, const List& y) { return x.id < y.id; });
    Postings postings;
    postings.Construct(terms, rows, config, budget);
    return postings;
}

Postings
make_postings(const SparseVector* vectors,
              uint32_t rows,
              const tiered::Config& config,
              uint64_t budget,
              const std::shared_ptr<SafeThreadPool>& pool,
              uint32_t threads,
              bool low_memory) {
    std::vector<std::vector<uint64_t>> buckets(Term::RADIX);
    // Count an upper bound before pruning. Adaptive builds already scan the
    // weights to choose a cutoff. Keep row validation ahead of rerank setup.
    auto prepare = [&](WeightProfile* profile) {
        std::vector<uint64_t> capacity(low_memory ? Term::RADIX : 0);
        for (uint32_t i = 0; i < rows; ++i) {
            const auto& v = vectors[i];
            for (uint32_t j = 0; j < v.len_; ++j) {
                if (low_memory) {
                    ++capacity[Term::Bucket(v.ids_[j])];
                }
                if (profile != nullptr) {
                    profile->Count(v.vals_[j]);
                }
            }
        }
        for (uint32_t i = 0; i < capacity.size(); ++i) {
            buckets[i].reserve(capacity[i]);
        }
    };
    if (config.adaptive) {
        WeightProfile profile;
        prepare(&profile);
        if (config.memory_budget == 0) {
            // The soft target leaves room for up to 64 complete head entries
            // per row. Discarding even one match can dominate a short vector.
            constexpr uint64_t short_row_bytes = 64 * sizeof(uint32_t);
            budget = std::max(rows * short_row_bytes, profile.nonzero * 8 / 5);
        }
        const bool fits = config.memory_budget == 0 && profile.nonzero <= budget / 4;
        const auto cutoff = fits ? 1U : profile.Threshold(budget, config.memory_budget != 0, rows);
        for (uint32_t i = 0; i < rows; ++i) {
            const auto& doc = vectors[i];
            uint32_t best = 0;
            bool kept = false;
            auto add = [&](uint32_t j, uint32_t code) {
                const auto term = doc.ids_[j];
                buckets[Term::Bucket(term)].push_back(Term::PackCode(term, i, code));
            };
            for (uint32_t j = 0; j < doc.len_; ++j) {
                const float w = doc.vals_[j];
                if (w == 0) {
                    continue;
                }
                if (w > doc.vals_[best] || (w == doc.vals_[best] && doc.ids_[j] < doc.ids_[best])) {
                    best = j;
                }
                const auto code = WeightProfile::Encode(w);
                if (code >= cutoff) {
                    add(j, code);
                    kept = true;
                }
            }
            if (!kept && doc.len_ > 0 && doc.vals_[best] > 0) {
                add(best, WeightProfile::Encode(doc.vals_[best]));
            }
        }
    } else {
        if (low_memory) {
            prepare(nullptr);
        }
        for (uint32_t i = 0; i < rows; ++i) {
            const auto& doc = vectors[i];
            for (uint32_t j = 0; j < doc.len_; ++j) {
                const auto w = doc.vals_[j];
                if (w < config.min_weight || w < 0.5F / Term::SCALE) {
                    continue;
                }
                const auto term = doc.ids_[j];
                buckets[Term::Bucket(term)].push_back(Term::Pack(term, i, w));
            }
        }
    }
    if (low_memory) {
        return encode_buckets<tiered::CompactTerm>(buckets, rows, config, budget, pool, threads);
    }
    return encode_buckets<Term>(buckets, rows, config, budget, pool, threads);
}

}  // namespace

std::unordered_map<std::string, uint64_t>
SindiTiered::GetMemoryUsageDetail() const {
    return {{"rerank_backend", data_->RerankBytes()}};
}

uint64_t
SindiTiered::GetMemoryUsage() const {
    return data_->Bytes();
}

nlohmann::json
tiered::Postings::Stats(uint32_t first) const {
    return {{"first_row", first},
            {"window_size", window_},
            {"head_bits", head_bits_},
            {"middle_bits", window_ == 8192 ? 3 : 4},
            {"tail_bits", tail_bits_},
            {"head_cap", head_cap_},
            {"middle_cap", middle_cap_},
            {"head", heads_.size()},
            {"outliers", outliers_.size()},
            {"middle", middle_.size()},
            {"tail", tail_.size()}};
}

std::string
SindiTiered::GetStats() const {
    auto layouts = nlohmann::json::array();
    for (const auto& b : data_->blocks) {
        layouts.push_back(b.postings.Stats(b.first));
    }
    return nlohmann::json({{"adaptive", params_->layout.adaptive},
                           {"blocks", std::move(layouts)},
                           {"memory_bytes", GetMemoryUsage()},
                           {"rerank_memory_bytes", data_->RerankBytes()},
                           {"rerank_disk_bytes", data_->floats ? data_->floats->DiskBytes() : 0}})
        .dump();
}

void
SindiTiered::publish(std::unique_ptr<IndexData> data) {
    const auto budget = params_->layout.memory_budget;
    require_argument(budget == 0 || data->Bytes() <= budget, "index exceeds memory_budget");
    data_ = std::move(data);
}

std::vector<int64_t>
SindiTiered::Build(const DatasetPtr& base) {
    require_argument(data_->labels.empty(), "sindi_tiered supports a single build");
    require_argument(base && base->GetNumElements() > 0 && base->GetNumElements() <= UINT32_MAX,
                     "expected 1 to UINT32_MAX sparse documents");
    const auto n = static_cast<uint32_t>(base->GetNumElements());
    const auto* vectors = base->GetSparseVectors();
    const auto* ids = base->GetIds();
    require_argument(ids != nullptr && vectors != nullptr, "missing sparse documents or labels");
    auto next = std::make_unique<IndexData>();
    next->labels.assign(ids, ids + n);
    {
        std::unordered_set<int64_t> seen;
        std::vector<uint32_t> tmp;
        const float limit =
            params_->precision == Precision::FP16 ? 65504.0F : std::numeric_limits<float>::max();
        for (uint32_t i = 0; i < n; ++i) {
            require_argument(seen.insert(ids[i]).second, "duplicate document label");
            check_row(vectors[i], tmp, limit);
        }
    }
    next->InitRerank(*params_, common_);
    // Reserve resident rerank storage before planning the postings. Encode floating
    // point rows only once the layout fits, regardless of the target backend.
    uint64_t reserved = next->labels.capacity() * sizeof(int64_t);
    if (next->dmq) {
        if (params_->dmq_encoding == "native") {
            next->dmq->BatchInsertVector(vectors, n);
        } else {
            next->dmq->BatchInsertDmq(vectors,
                                      n,
                                      nullptr,
                                      params_->dmq_encoding,
                                      params_->dmq_model_path,
                                      thread_pool_.get(),
                                      static_cast<uint32_t>(build_thread_count_));
        }
        reserved += next->dmq->GetMemoryUsage();
    } else if (next->floats) {
        reserved += next->floats->Plan(vectors, n);
    }
    const auto& config = params_->layout;
    require_argument(config.memory_budget == 0 || reserved < config.memory_budget,
                     "memory_budget too small for labels and rerank storage");
    const auto room = config.memory_budget > 0 ? config.memory_budget - reserved : 0;
    auto build = [&](auto& self, uint32_t start, uint32_t count) -> void {
        if (count <= Postings::MAX_ROWS) {
            try {
                const auto budget = room / n * count + ((room % n) * count) / n;
                auto p = make_postings(vectors + start,
                                       count,
                                       config,
                                       budget,
                                       thread_pool_,
                                       static_cast<uint32_t>(build_thread_count_),
                                       params_->low_memory_build);
                next->blocks.push_back({start, std::move(p)});
                return;
            } catch (const std::overflow_error&) {
                if (count == 1) {
                    throw;
                }
            }
        }
        // The row and posting offsets inside a block stay 32-bit.
        self(self, start, count / 2);
        self(self, start + count / 2, count - count / 2);
    };
    build(build, 0, n);
    if (next->floats) {
        next->floats->Build(vectors, n);
    }
    publish(std::move(next));
    return {};
}

void
tiered::IndexData::Rerank(const SparseVector& query,
                          std::vector<Hit>& hits,
                          uint32_t k,
                          Scratch& work) const {
    if (hits.empty()) {
        return;
    }
    if (dmq) {
        auto computer = dmq->FactoryComputer(&query);
        std::array<InnerIdType, RERANK_BATCH> ids;
        std::array<float, RERANK_BATCH> distances;
        score_batches(hits, work, [&](std::span<Hit> batch) {
            const auto n = static_cast<uint32_t>(batch.size());
            for (uint32_t j = 0; j < n; ++j) {
                ids[j] = batch[j].row;
            }
            dmq->Query(distances.data(), computer, ids.data(), n);
            for (uint32_t j = 0; j < n; ++j) {
                batch[j].score = -distances[j];
            }
        });
    } else {
        floats->Score(query, hits, work);
    }
    work.DropNonFinite(hits);
    const auto count = std::min<uint64_t>(k, hits.size());
    std::partial_sort(hits.begin(),
                      hits.begin() + static_cast<int64_t>(count),
                      hits.end(),
                      [&](const Hit& a, const Hit& b) {
                          if (a.score == b.score) {
                              return labels[a.row] < labels[b.row];
                          }
                          return a.score > b.score;
                      });
    hits.resize(count);
}

DatasetPtr
SindiTiered::KnnSearch(const DatasetPtr& query,
                       int64_t k,
                       const std::string& parameters,
                       const FilterPtr& filter,
                       Allocator* allocator) const {
    require_argument(query && query->GetSparseVectors() != nullptr, "missing sparse query");
    validate_knn_args(query, k);
    const auto& v = query->GetSparseVectors()[0];
    std::vector<uint32_t> tmp;
    check_row(v, tmp, std::numeric_limits<float>::max());
    tiered::Scratch work;
    const auto options = read_query_options(parameters, params_->use_reorder, work);
    const auto threshold = options.threshold;
    work.finite_only = threshold.has_value();
    // Only the in-memory tiers see the pruned query. Reranking uses the original query.
    auto coarse = v;
    std::vector<float> weights;
    const auto prune = options.prune;
    if (prune > 0 && v.len_ > 1) {
        Vector<std::pair<uint32_t, float>> ranked(allocator_);
        sort_sparse_vector(v, ranked);
        const auto keep = static_cast<uint64_t>((1.0F - prune) * static_cast<float>(v.len_));
        const auto count = static_cast<uint32_t>(std::clamp<uint64_t>(keep, 1, v.len_));
        tmp.resize(count);
        weights.resize(count);
        for (uint32_t i = 0; i < count; ++i) {
            tmp[i] = ranked[i].first;
            weights[i] = ranked[i].second;
        }
        coarse = {count, tmp.data(), weights.data()};
    }
    const auto candidates = options.candidates;
    uint64_t limit = options.callback_limit;
    if (!filter || limit == 0) {
        limit = std::numeric_limits<uint64_t>::max();
    }
    const auto rerank = options.rerank;
    const auto count = static_cast<uint32_t>(std::min(k, GetNumElements()));
    const uint32_t depth =
        std::min(std::max(count, rerank), static_cast<uint32_t>(data_->labels.size()));
    // With one block and no intermediate cut, DMQ overwrites every shortlisted score.
    // Threshold searches still require the coarse nonfinite checks after tail scoring.
    work.final_dmq =
        data_->dmq && data_->blocks.size() == 1 && rerank != 0 && !threshold && !work.timer;
    work.direct_dmq = work.final_dmq && candidates <= depth;
    std::vector<tiered::Hit> merged;
    for (const auto& b : data_->blocks) {
        if (limit == 0) {
            break;
        }
        auto allow = [&](uint32_t row) {
            return !filter || filter->CheckValid(data_->labels[row + b.first]);
        };
        b.postings.Search(coarse, depth, candidates, limit, allow, work);
        if (data_->blocks.size() > 1) {
            for (const auto& h : work.hits) {
                merged.push_back({h.score, h.row + b.first});
            }
            const auto take = std::min<uint64_t>(depth, merged.size());
            std::partial_sort(
                merged.begin(), merged.begin() + static_cast<int64_t>(take), merged.end());
            merged.resize(take);
        }
    }
    auto& hits = data_->blocks.size() == 1 ? work.hits : merged;
    if (rerank != 0) {
        data_->Rerank(v, hits, count, work);
    }
    work.CheckDeadline();
    auto* alloc = allocator != nullptr ? allocator : allocator_;
    auto [result, distances, ids] = create_fast_dataset(static_cast<int64_t>(hits.size()), alloc);
    if (!hits.empty() && (ids == nullptr || distances == nullptr)) {
        throw std::bad_alloc();
    }
    for (uint64_t i = 0; i < hits.size(); ++i) {
        const auto& hit = hits[i];
        ids[i] = data_->labels[hit.row];
        distances[i] = rerank != 0 ? -hit.score : 1.0F - hit.score;
    }
    result = FilterDatasetByThreshold(result, threshold, alloc, k);
    // DatasetImpl borrows its allocator. Keep the index-owned one alive
    // if the caller holds a result across an index reload.
    if (allocator == nullptr || allocator == allocator_) {
        struct OwnedResult {
            std::shared_ptr<Allocator> owner;
            DatasetPtr data;
        };
        auto storage = std::make_shared<OwnedResult>(OwnedResult{common_.allocator_, result});
        return {storage, result.get()};
    }
    return result;
}

std::vector<int64_t>
SindiTiered::Add(const DatasetPtr& /*base*/) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered is build-only");
}
DatasetPtr
SindiTiered::RangeSearch(const DatasetPtr& /*query*/,
                         float /*radius*/,
                         const std::string& /*parameters*/,
                         const FilterPtr& /*filter*/,
                         int64_t /*limit*/) const {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "sindi_tiered supports k-NN only");
}
void
SindiTiered::Serialize(StreamWriter& writer) const {
    if (!params_->SupportsSnapshot()) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "manual in-memory layout");
    }
    require_argument(!data_->labels.empty(), "cannot serialize an unbuilt tiered index");
    using tiered::Snapshot;
    Snapshot::Writer out{writer};
    const auto& blocks = data_->blocks;
    const bool extended = std::any_of(blocks.begin(), blocks.end(), [](const auto& block) {
        return block.postings.HasOutliers();
    });
    out(extended ? Snapshot::WITH_OUTLIERS : Snapshot::MAGIC);
    out(dim_);
    out(static_cast<uint32_t>(params_->layout.adaptive));
    out(params_->precision);
    out(data_->labels);
    out(static_cast<uint32_t>(blocks.size()));
    for (uint64_t b = 0; b < blocks.size(); ++b) {
        const auto end = b + 1 < blocks.size() ? blocks[b + 1].first
                                               : static_cast<uint32_t>(data_->labels.size());
        out(end);
        Snapshot::Visit(out, blocks[b].postings, extended);
    }
    if (data_->dmq) {
        data_->dmq->Serialize(writer);
    } else if (data_->floats) {
        Snapshot::SaveFloats(out, *data_->floats);
    }
}

void
SindiTiered::Deserialize(StreamReader& reader) {
    if (!params_->SupportsSnapshot()) {
        throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "manual in-memory layout");
    }
    require_argument(data_->labels.empty(), "tiered index is already initialized");
    using tiered::Snapshot;
    Snapshot::Reader in{reader, reader.Length()};
    const auto& config = params_->layout;
    uint64_t magic = 0;
    in(magic);
    const bool extended = magic == Snapshot::WITH_OUTLIERS;
    Snapshot::Require(magic == Snapshot::MAGIC || (extended && config.adaptive));
    in.Expect(dim_);
    in.Expect(static_cast<uint32_t>(config.adaptive));
    in.Expect(params_->precision);
    auto next = std::make_unique<IndexData>();
    in(next->labels);
    const auto n = next->labels.size();
    Snapshot::Require(n > 0 && n <= UINT32_MAX);
    uint32_t count = 0;
    in(count);
    Snapshot::Require(count > 0 && count <= n);
    uint32_t start = 0;
    for (uint32_t b = 0; b < count; ++b) {
        uint32_t end = 0;
        in(end);
        Snapshot::Require(end > start && end <= n);
        next->blocks.push_back({start, {}});
        auto& p = next->blocks.back().postings;
        Snapshot::Visit(in, p, extended);
        Snapshot::Restore(p, end - start, config);
        start = end;
    }
    Snapshot::Require(start == n);
    next->InitRerank(*params_, common_);
    if (next->dmq) {
        next->dmq->Deserialize(reader);
        Snapshot::Require(next->dmq->TotalCount() == n);
    } else if (next->floats) {
        const auto budget = config.memory_budget == 0 ? UINT64_MAX : config.memory_budget;
        const auto used = next->Bytes();
        require_argument(used <= budget, "index exceeds memory_budget");
        Snapshot::LoadFloats(in, *next->floats, n, budget - used);
    }
    publish(std::move(next));
}
}  // namespace vsag
