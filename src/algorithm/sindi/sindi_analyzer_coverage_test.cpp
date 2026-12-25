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

#include <fmt/format.h>

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "algorithm/bruteforce/bruteforce.h"
#include "algorithm/hgraph/hgraph.h"
#include "algorithm/ivf/ivf.h"
#include "algorithm/pyramid/pyramid.h"
#include "algorithm/simq/simq.h"
#include "algorithm/sindi/sindi.h"
#include "analyzer/analyzer.h"
#include "analyzer/hgraph_analyzer.h"
#include "analyzer/pyramid_analyzer.h"
#include "analyzer/simq_analyzer.h"
#include "analyzer/sindi_analyzer.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "io/memory_block_io/memory_block_io_parameter.h"
#include "io/memory_io/memory_io_parameter.h"
#include "unittest.h"
#include "vsag_exception.h"

namespace {

struct SparseDataHolder {
    std::vector<std::vector<uint32_t>> ids;
    std::vector<std::vector<float>> vals;
    std::vector<vsag::SparseVector> vecs;
    std::vector<int64_t> labels;

    vsag::DatasetPtr
    MakeDataset(bool with_labels = true) const {
        auto ds = vsag::Dataset::Make();
        ds->NumElements(static_cast<int64_t>(vecs.size()))
            ->SparseVectors(vecs.data())
            ->Owner(false);
        if (with_labels) {
            ds->Ids(labels.data());
        }
        return ds;
    }
};

SparseDataHolder
MakeSparseDocs(uint64_t count, int64_t label_base = 0) {
    SparseDataHolder holder;
    holder.ids.resize(count);
    holder.vals.resize(count);
    holder.vecs.resize(count);
    holder.labels.resize(count);
    for (uint64_t i = 0; i < count; ++i) {
        holder.labels[i] = label_base + static_cast<int64_t>(i);
        // 5 sorted unique term IDs per document, spread across [0, 64)
        const uint32_t base_term = static_cast<uint32_t>((i * 3) % 40);
        holder.ids[i] = {
            base_term,
            base_term + 4,
            base_term + 9,
            base_term + 15,
            base_term + 20,
        };
        holder.vals[i] = {
            0.25F + static_cast<float>((i % 7) + 1) * 0.12F,
            0.85F + static_cast<float>((i % 5) + 1) * 0.15F,
            0.40F + static_cast<float>((i % 6) + 1) * 0.10F,
            1.10F + static_cast<float>((i % 4) + 1) * 0.18F,
            0.15F + static_cast<float>((i % 3) + 1) * 0.08F,
        };
        holder.vecs[i].len_ = static_cast<uint32_t>(holder.ids[i].size());
        holder.vecs[i].ids_ = holder.ids[i].data();
        holder.vecs[i].vals_ = holder.vals[i].data();
    }
    return holder;
}

SparseDataHolder
MakeSparseQueries() {
    SparseDataHolder holder;
    holder.ids = {
        {0, 4, 9, 15, 20},     // strong match
        {3, 7, 12, 18, 999},   // includes unknown term 999
        {6, 10, 15, 21, 26},   // multi-doc overlap
        {12, 16, 21, 27, 32},  // second window overlap
        {888, 999},            // all unknown terms
    };
    holder.vals = {
        {0.5F, 1.0F, 0.7F, 1.2F, 0.3F},
        {0.6F, 0.9F, 0.4F, 1.1F, 0.8F},
        {0.8F, 0.5F, 1.3F, 0.7F, 0.2F},
        {0.4F, 1.0F, 0.9F, 0.6F, 0.5F},
        {0.7F, 0.9F},
    };
    holder.vecs.resize(holder.ids.size());
    for (uint64_t i = 0; i < holder.ids.size(); ++i) {
        holder.vecs[i].len_ = static_cast<uint32_t>(holder.ids[i].size());
        holder.vecs[i].ids_ = holder.ids[i].data();
        holder.vecs[i].vals_ = holder.vals[i].data();
    }
    return holder;
}

vsag::InnerIndexPtr
MakeSindiIndex(const std::shared_ptr<vsag::Allocator>& allocator,
               bool immutable,
               vsag::SparseValueQuantizationType quant_type,
               bool use_reorder,
               bool remap_term_ids,
               float doc_prune_ratio,
               float term_prune_ratio,
               bool v2 = false,
               const std::string& rerank_type = "fp32") {
    vsag::IndexCommonParam common;
    common.allocator_ = allocator;
    common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
    common.dim_ = 1024;

    auto configure = [&](auto param) {
        param->term_id_limit = 1024;
        param->window_size = 16;
        param->avg_doc_term_length = 5;
        param->immutable = immutable;
        param->sparse_value_quant_type = quant_type;
        param->use_reorder = use_reorder;
        param->remap_term_ids = remap_term_ids;
        param->doc_prune_ratio = doc_prune_ratio;
        param->term_prune_ratio = term_prune_ratio;

        param->rerank_type = rerank_type;
        return param;
    };
    vsag::InnerIndexPtr index;
    if (v2) {
        auto v2_param = configure(std::make_shared<vsag::SINDIV2Parameter>());
        v2_param->term_io_parameter = std::make_shared<vsag::MemoryIOParameter>();
        v2_param->rerank_io_parameter = std::make_shared<vsag::MemoryBlockIOParameter>();
        index = std::make_shared<vsag::SINDIV2>(v2_param, common);
    } else {
        index = std::make_shared<vsag::SINDI>(configure(std::make_shared<vsag::SINDIParameter>()),
                                              common);
    }
    index->InitFeatures();
    return index;
}

void
WriteValidCsrFile(const std::string& path, const SparseDataHolder& docs, int64_t cols) {
    const auto rows = static_cast<int64_t>(docs.vecs.size());
    std::vector<int64_t> indptr(static_cast<uint64_t>(rows) + 1, 0);
    std::vector<int32_t> indices;
    std::vector<float> values;
    for (int64_t r = 0; r < rows; ++r) {
        const auto& v = docs.vecs[static_cast<uint64_t>(r)];
        indptr[static_cast<uint64_t>(r) + 1] =
            indptr[static_cast<uint64_t>(r)] + static_cast<int64_t>(v.len_);
        for (uint32_t j = 0; j < v.len_; ++j) {
            indices.push_back(static_cast<int32_t>(v.ids_[j]));
            values.push_back(v.vals_[j]);
        }
    }
    const auto nnz = static_cast<int64_t>(indices.size());
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    REQUIRE(out.is_open());
    out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
    out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
    out.write(reinterpret_cast<const char*>(&nnz), sizeof(nnz));
    out.write(reinterpret_cast<const char*>(indptr.data()),
              static_cast<std::streamsize>(indptr.size() * sizeof(int64_t)));
    out.write(reinterpret_cast<const char*>(indices.data()),
              static_cast<std::streamsize>(indices.size() * sizeof(int32_t)));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    REQUIRE(out.good());
}

class FallbackTestInnerIndex : public vsag::InnerIndexInterface {
public:
    explicit FallbackTestInnerIndex(bool return_null_on_search, bool throw_invalid_arg)
        : return_null_on_search_(return_null_on_search), throw_invalid_arg_(throw_invalid_arg) {
    }

    std::string
    GetName() const override {
        return "fallback_mock";
    }

    vsag::IndexType
    GetIndexType() const override {
        return vsag::IndexType::BRUTEFORCE;
    }

    void
    InitFeatures() override {
    }

    std::vector<int64_t>
    Add(const vsag::DatasetPtr& /*base*/) override {
        return {};
    }

    vsag::DatasetPtr
    KnnSearch(const vsag::DatasetPtr& /*query*/,
              int64_t /*k*/,
              const std::string& /*parameters*/,
              const vsag::FilterPtr& /*filter*/) const override {
        if (return_null_on_search_) {
            return nullptr;
        }
        auto res = vsag::Dataset::Make();
        res->NumElements(1)->Dim(2)->Owner(false);
        return res;
    }

    vsag::DatasetPtr
    SearchWithRequest(const vsag::SearchRequest& request) const override {
        if (throw_invalid_arg_) {
            throw vsag::VsagException(vsag::ErrorType::INVALID_ARGUMENT, "bad search request");
        }
        return vsag::InnerIndexInterface::SearchWithRequest(request);
    }

    vsag::DatasetPtr
    RangeSearch(const vsag::DatasetPtr& /*query*/,
                float /*radius*/,
                const std::string& /*parameters*/,
                const vsag::FilterPtr& /*filter*/,
                int64_t /*limited_size*/) const override {
        return nullptr;
    }

    void
    Serialize(vsag::StreamWriter& /*writer*/) const override {
    }

    void
    Deserialize(vsag::StreamReader& /*reader*/) override {
    }

    int64_t
    GetNumElements() const override {
        return 4;
    }

private:
    bool return_null_on_search_{false};
    bool throw_invalid_arg_{false};
};

}  // namespace

TEST_CASE("SINDIAnalyzer Parameter Matrix Stats and Search", "[ut][analyzer][sindi]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    const auto docs = MakeSparseDocs(32);
    const auto queries = MakeSparseQueries();

    const bool immutable = GENERATE(false, true);
    const auto quant_type = GENERATE(vsag::SparseValueQuantizationType::FP32,
                                     vsag::SparseValueQuantizationType::FP16,
                                     vsag::SparseValueQuantizationType::SQ8);
    const bool use_reorder = GENERATE(false, true);
    const bool v2 = GENERATE(false, true);
    CAPTURE(immutable, static_cast<int>(quant_type), use_reorder);

    // Vary remap, doc_prune_ratio, and term_prune_ratio across combinations so both
    // heap-insert paths and remap/no-remap paths are thoroughly covered while staying fast.
    const bool remap_term_ids = (quant_type != vsag::SparseValueQuantizationType::FP32);
    const float doc_prune_ratio = use_reorder ? 0.5F : 0.0F;
    const float term_prune_ratio = immutable ? 0.25F : 0.0F;

    auto index = MakeSindiIndex(allocator,
                                immutable,
                                quant_type,
                                use_reorder,
                                remap_term_ids,
                                doc_prune_ratio,
                                term_prune_ratio,
                                v2);
    REQUIRE(index->Build(docs.MakeDataset()).empty());

    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["total_count"].GetUint64() == 32);
    REQUIRE(stats["window_count"].GetUint64() == 2);
    REQUIRE(stats["active_term_count"].Contains("mean"));
    REQUIRE(stats["active_term_count"].Contains("avg_count"));
    REQUIRE(stats["posting_length_distribution"].Contains("p99"));
    REQUIRE(stats["posting_length_distribution"].Contains("long_tail_threshold"));

    if (quant_type == vsag::SparseValueQuantizationType::SQ8) {
        REQUIRE(stats["quantization_range"].Contains("min_val"));
        REQUIRE(stats["quantization_range"].Contains("max_val"));
        REQUIRE(stats["quantization_range"].Contains("diff"));
    } else {
        REQUIRE_FALSE(stats.Contains("quantization_range"));
    }

    if (use_reorder) {
        REQUIRE(stats["mean_doc_retained"].Contains("mean"));
        REQUIRE(stats["recall_base"].IsNumber());
        REQUIRE(stats["doc_prune_recall"].IsNumber());
        REQUIRE(stats["doc_prune_bias_mean"].IsNumber());
        REQUIRE(stats["doc_prune_inversion_count_rate"].IsNumber());
        if (quant_type == vsag::SparseValueQuantizationType::SQ8) {
            REQUIRE(stats["quantization_recall"].IsNumber());
            REQUIRE(stats["quantization_bias_ratio"].IsNumber());
            REQUIRE(stats["quantization_inversion_count_rate"].IsNumber());
        } else {
            REQUIRE(stats["quantization_recall"].Contains("skipped_reason"));
        }
    } else {
        REQUIRE(stats["mean_doc_retained"].Contains("skipped_reason"));
        REQUIRE(stats["recall_base"].Contains("skipped_reason"));
        REQUIRE(stats["doc_prune_recall"].Contains("skipped_reason"));
        REQUIRE(stats["quantization_bias_ratio"].Contains("skipped_reason"));
    }

    // Exercise AnalyzeIndexBySearch with query_prune_ratio = 0.0 and 0.95 (forces pruned_len = 1)
    for (const float q_prune : {0.0F, 0.95F}) {
        vsag::SearchRequest request;
        request.query_ = queries.MakeDataset(false);
        request.topk_ = 5;
        request.params_str_ = fmt::format(
            R"({{"sindi":{{"n_candidate":12,"query_prune_ratio":{},"term_prune_ratio":{}}}}})",
            q_prune,
            term_prune_ratio);

        auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
        REQUIRE(analysis["postings_scanned"].Contains("query_term_count_after_prune_mean"));
        REQUIRE(analysis["postings_scanned"].Contains("query_term_with_posting_mean"));
        REQUIRE(analysis["postings_scanned"].Contains("posting_hit_mean"));

        if (use_reorder) {
            REQUIRE(analysis["recall_query"].IsNumber());
            REQUIRE(analysis["time_cost_query"].IsNumber());
            REQUIRE(analysis["doc_prune_recall"].IsNumber());
            REQUIRE(analysis["reorder_recall"].Contains("before_reorder_recall_k_at_k"));
            REQUIRE(analysis["reorder_recall"].Contains("after_reorder_recall_k_at_k"));
            REQUIRE(analysis["last_topk_rank_in_heap"].Contains("p95"));
            if (quant_type == vsag::SparseValueQuantizationType::SQ8) {
                REQUIRE(analysis["quantization_recall"].IsNumber());
                REQUIRE(analysis["quantization_bias_ratio"].IsNumber());
            } else {
                REQUIRE(analysis["quantization_recall"].Contains("skipped_reason"));
            }
        } else {
            REQUIRE(analysis["recall_query"].Contains("skipped_reason"));
            REQUIRE(analysis["time_cost_query"].IsNumber());
            REQUIRE(analysis["result_count"].IsNumber());
            REQUIRE(analysis["doc_prune_bias_mean"].Contains("skipped_reason"));
            if (quant_type == vsag::SparseValueQuantizationType::SQ8) {
                REQUIRE(analysis["quantization_bias_ratio"].Contains("skipped_reason"));
                REQUIRE(analysis["quantization_inversion_count_rate"].Contains("skipped_reason"));
            }
        }
    }
}

TEST_CASE("SINDIAnalyzer File IO BasePath and GroundTruth", "[ut][analyzer][sindi]") {
    const bool v2 = GENERATE(false, true);
    CAPTURE(v2);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    fixtures::TempDir dir("sindi_analyzer_io");

    const auto docs = MakeSparseDocs(32);
    const auto queries = MakeSparseQueries();
    const std::string csr_path = dir.GenerateRandomFile(false);
    const std::string gt_path = dir.GenerateRandomFile(false);
    WriteValidCsrFile(csr_path, docs, 1024);

    // Build without reorder, with SQ8 + remap + doc pruning.
    auto index = MakeSindiIndex(
        allocator, false, vsag::SparseValueQuantizationType::SQ8, false, true, 0.4F, 0.2F, v2);
    REQUIRE(index->Build(docs.MakeDataset()).empty());

    // 1. GetStats with base_path via null-query AnalyzeIndexBySearch fallback.
    {
        vsag::SearchRequest req;
        req.query_ = nullptr;
        req.params_str_ = fmt::format(R"({{"analyze":{{"base_path":"{}"}}}})", csr_path);
        auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(stats["mean_doc_retained"].Contains("mean"));
        REQUIRE(stats["recall_base"].IsNumber());
        REQUIRE(stats["doc_prune_recall"].IsNumber());
        REQUIRE(stats["quantization_recall"].IsNumber());
        REQUIRE(stats["doc_prune_bias_mean"].IsNumber());
        REQUIRE(stats["quantization_bias_ratio"].IsNumber());
    }

    // 2. AnalyzeIndexBySearch with base_path + save_groundtruth_path.
    {
        vsag::SearchRequest req;
        req.query_ = queries.MakeDataset(false);
        req.topk_ = 5;
        req.params_str_ = fmt::format(
            R"({{"sindi":{{"n_candidate":16,"query_prune_ratio":0.0,"term_prune_ratio":0.0}},)"
            R"("analyze":{{"base_path":"{}","save_groundtruth_path":"{}"}}}})",
            csr_path,
            gt_path);
        auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(analysis["recall_query"].IsNumber());
        REQUIRE(analysis["doc_prune_recall"].IsNumber());
        REQUIRE(analysis["quantization_recall"].IsNumber());
        REQUIRE(analysis["doc_prune_bias_mean"].IsNumber());
        REQUIRE(analysis["quantization_bias_ratio"].IsNumber());
    }

    // 3. Reload saved groundtruth_path (both with and without base_path).
    {
        vsag::SearchRequest req;
        req.query_ = queries.MakeDataset(false);
        req.topk_ = 5;
        req.params_str_ = fmt::format(
            R"({{"sindi":{{"n_candidate":16,"query_prune_ratio":0.2,"term_prune_ratio":0.1}},)"
            R"("analyze":{{"groundtruth_path":"{}"}}}})",
            gt_path);
        auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        REQUIRE(analysis["recall_query"].IsNumber());
        REQUIRE(analysis["doc_prune_recall"].IsNumber());
        // Without base_path and without reorder, distance quality metrics are skipped.
        REQUIRE(analysis["doc_prune_bias_mean"].Contains("skipped_reason"));
        REQUIRE(analysis["quantization_bias_ratio"].Contains("skipped_reason"));
    }

    // 4. Empty search_params / "default" search_params and reorder index with missing groundtruth.
    {
        auto reorder_index = MakeSindiIndex(
            allocator, false, vsag::SparseValueQuantizationType::FP32, true, false, 0.2F, 0.0F, v2);
        REQUIRE(reorder_index->Build(docs.MakeDataset()).empty());

        vsag::AnalyzerParam ap(allocator.get());
        ap.topk = 5;
        ap.base_sample_size = 4;
        ap.search_params = "default";
        auto analyzer = vsag::CreateAnalyzer(reorder_index.get(), ap);
        auto stats = analyzer->GetStats();
        REQUIRE(stats["recall_base"].IsNumber());

        // Passing a missing explicit groundtruth_path triggers reorder_recall skip branch.
        vsag::SearchRequest req;
        req.query_ = queries.MakeDataset(false);
        req.topk_ = 5;
        req.params_str_ =
            fmt::format(R"({{"analyze":{{"groundtruth_path":"{}/missing.gt"}}}})", dir.path);
        auto analysis = analyzer->AnalyzeIndexBySearch(req);
        REQUIRE(analysis["reorder_recall"].Contains("skipped_reason"));
        REQUIRE(analysis["last_topk_rank_in_heap"].Contains("skipped_reason"));

        // Also test empty params_str_.
        req.params_str_.clear();
        auto default_analysis = analyzer->AnalyzeIndexBySearch(req);
        REQUIRE(default_analysis["recall_query"].IsNumber());
    }

    // 5. Empty SINDI index: direct SINDIAnalyzer & SINDI::GetStats / AnalyzeIndexBySearch.
    {
        auto empty_index = MakeSindiIndex(
            allocator, false, vsag::SparseValueQuantizationType::FP32, true, false, 0.0F, 0.0F, v2);
        auto empty_stats = vsag::JsonType::Parse(empty_index->GetStats());
        REQUIRE(empty_stats["total_count"].GetInt() == 0);
        REQUIRE(empty_stats["_analysis"]["status"].GetString() == "partial");

        vsag::SearchRequest req;
        req.query_ = queries.MakeDataset(false);
        req.topk_ = 5;
        auto empty_search = vsag::JsonType::Parse(empty_index->AnalyzeIndexBySearch(req));
        REQUIRE(empty_search["_analysis"]["status"].GetString() == "not_applicable");

        // Direct SINDIAnalyzer on empty index covers empty internal branches.
        vsag::AnalyzerParam ap(allocator.get());
        ap.topk = 5;
        auto direct = empty_index->CreateAnalyzer(ap);
        auto direct_stats = direct->GetStats();
        REQUIRE(direct_stats["total_count"].GetUint64() == 0);
        REQUIRE(direct_stats["posting_length_distribution"].Contains("skipped_reason"));
        REQUIRE(direct_stats["recall_base"].Contains("skipped_reason"));
        REQUIRE(direct_stats["mean_doc_retained"]["mean"].GetFloat() == 0.0F);
        REQUIRE(direct_stats["active_term_count"]["mean"].GetFloat() == 0.0F);

        auto direct_search = direct->AnalyzeIndexBySearch(req);
        REQUIRE(direct_search.GetInnerJson()->empty());

        // Validation guards: null query and non-sparse query throw.
        vsag::SearchRequest null_req;
        null_req.query_ = nullptr;
        null_req.topk_ = 5;
        REQUIRE_THROWS_AS(direct->AnalyzeIndexBySearch(null_req), vsag::VsagException);

        float dense_vec[4] = {1.0F, 2.0F, 3.0F, 4.0F};
        auto dense_ds =
            vsag::Dataset::Make()->NumElements(1)->Dim(4)->Float32Vectors(dense_vec)->Owner(false);
        vsag::SearchRequest dense_req;
        dense_req.query_ = dense_ds;
        dense_req.topk_ = 5;
        REQUIRE_THROWS_AS(direct->AnalyzeIndexBySearch(dense_req), vsag::VsagException);
    }
}

TEST_CASE("SINDIAnalyzer Malformed CSR and GroundTruth Guards", "[ut][analyzer][sindi]") {
    const bool v2 = GENERATE(false, true);
    CAPTURE(v2);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    fixtures::TempDir dir("sindi_analyzer_malformed");

    const auto docs = MakeSparseDocs(8);
    const auto queries = MakeSparseQueries();
    auto index = MakeSindiIndex(
        allocator, false, vsag::SparseValueQuantizationType::FP32, false, false, 0.0F, 0.0F, v2);
    REQUIRE(index->Build(docs.MakeDataset()).empty());

    auto run_with_base_path = [&](const std::string& path) {
        vsag::SearchRequest req;
        req.query_ = queries.MakeDataset(false);
        req.topk_ = 3;
        req.params_str_ = fmt::format(R"({{"analyze":{{"base_path":"{}"}}}})", path);
        return index->AnalyzeIndexBySearch(req);
    };

    SECTION("Missing CSR file throws") {
        REQUIRE_THROWS_AS(run_with_base_path(dir.path + "/does_not_exist.csr"),
                          vsag::VsagException);
    }

    SECTION("Negative header in CSR file throws") {
        const std::string p = dir.GenerateRandomFile(false);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        const int64_t hdr[3] = {-1, 16, 0};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        out.close();
        REQUIRE_THROWS_AS(run_with_base_path(p), vsag::VsagException);
    }

    SECTION("Truncated CSR arrays throw") {
        const std::string p = dir.GenerateRandomFile(false);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        const int64_t hdr[3] = {8, 64, 10};
        out.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        out.close();
        REQUIRE_THROWS_AS(run_with_base_path(p), vsag::VsagException);
    }

    SECTION("Invalid indptr bounds throw") {
        const std::string p = dir.GenerateRandomFile(false);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        const int64_t rows = 2;
        const int64_t cols = 16;
        const int64_t nnz = 2;
        const int64_t indptr[3] = {1, 1, 2};  // indptr[0] != 0
        const int32_t indices[2] = {0, 1};
        const float values[2] = {1.0F, 1.0F};
        out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        out.write(reinterpret_cast<const char*>(&nnz), sizeof(nnz));
        out.write(reinterpret_cast<const char*>(indptr), sizeof(indptr));
        out.write(reinterpret_cast<const char*>(indices), sizeof(indices));
        out.write(reinterpret_cast<const char*>(values), sizeof(values));
        out.close();
        REQUIRE_THROWS_AS(run_with_base_path(p), vsag::VsagException);
    }

    SECTION("Non-monotonic indptr throws") {
        const std::string p = dir.GenerateRandomFile(false);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        const int64_t rows = 2;
        const int64_t cols = 16;
        const int64_t nnz = 2;
        const int64_t indptr[3] = {0, 3, 2};  // non-monotonic
        const int32_t indices[2] = {0, 1};
        const float values[2] = {1.0F, 1.0F};
        out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        out.write(reinterpret_cast<const char*>(&nnz), sizeof(nnz));
        out.write(reinterpret_cast<const char*>(indptr), sizeof(indptr));
        out.write(reinterpret_cast<const char*>(indices), sizeof(indices));
        out.write(reinterpret_cast<const char*>(values), sizeof(values));
        out.close();
        REQUIRE_THROWS_AS(run_with_base_path(p), vsag::VsagException);
    }

    SECTION("Out-of-range column index throws") {
        const std::string p = dir.GenerateRandomFile(false);
        std::ofstream out(p, std::ios::binary | std::ios::trunc);
        const int64_t rows = 2;
        const int64_t cols = 16;
        const int64_t nnz = 2;
        const int64_t indptr[3] = {0, 1, 2};
        const int32_t indices[2] = {0, 16};  // >= cols
        const float values[2] = {1.0F, 1.0F};
        out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
        out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
        out.write(reinterpret_cast<const char*>(&nnz), sizeof(nnz));
        out.write(reinterpret_cast<const char*>(indptr), sizeof(indptr));
        out.write(reinterpret_cast<const char*>(indices), sizeof(indices));
        out.write(reinterpret_cast<const char*>(values), sizeof(values));
        out.close();
        REQUIRE_THROWS_AS(run_with_base_path(p), vsag::VsagException);
    }

    SECTION("Row count mismatch with index throws") {
        const auto small_docs = MakeSparseDocs(4);
        const std::string p = dir.GenerateRandomFile(false);
        WriteValidCsrFile(p, small_docs, 1024);
        REQUIRE_THROWS_AS(run_with_base_path(p), vsag::VsagException);
    }

    SECTION("Malformed groundtruth files produce skipped metrics") {
        const auto run_gt = [&](const std::string& gt_file) {
            vsag::SearchRequest req;
            req.query_ = queries.MakeDataset(false);
            req.topk_ = 3;
            req.params_str_ = fmt::format(R"({{"analyze":{{"groundtruth_path":"{}"}}}})", gt_file);
            return vsag::JsonType::Parse(index->AnalyzeIndexBySearch(req));
        };

        // Missing file
        auto res_missing = run_gt(dir.path + "/no_such.gt");
        REQUIRE(res_missing["recall_query"].Contains("skipped_reason"));

        // Empty file (truncated header)
        const std::string empty_gt = dir.GenerateRandomFile(true);
        auto res_empty = run_gt(empty_gt);
        REQUIRE(res_empty["recall_query"].Contains("skipped_reason"));

        // Truncated payload
        const std::string trunc_gt = dir.GenerateRandomFile(false);
        {
            std::ofstream out(trunc_gt, std::ios::binary | std::ios::trunc);
            const auto rows = static_cast<uint32_t>(queries.vecs.size());
            const uint32_t dim = 3;
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
        }
        auto res_trunc = run_gt(trunc_gt);
        REQUIRE(res_trunc["recall_query"].Contains("skipped_reason"));

        // Valid format but dim < topk (shape mismatch)
        const std::string small_gt = dir.GenerateRandomFile(false);
        {
            std::ofstream out(small_gt, std::ios::binary | std::ios::trunc);
            const auto rows = static_cast<uint32_t>(queries.vecs.size());
            const uint32_t dim = 1;
            const std::vector<int32_t> ids(rows * dim, 0);
            const std::vector<float> dists(rows * dim, 0.5F);
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&dim), sizeof(dim));
            out.write(reinterpret_cast<const char*>(ids.data()),
                      static_cast<std::streamsize>(ids.size() * sizeof(int32_t)));
            out.write(reinterpret_cast<const char*>(dists.data()),
                      static_cast<std::streamsize>(dists.size() * sizeof(float)));
        }
        auto res_mismatch = run_gt(small_gt);
        REQUIRE(res_mismatch["recall_query"].Contains("skipped_reason"));
    }

    SECTION("save_ground_truth error guards: unwritable path and int32 overflow label") {
        // Unwritable directory path
        const auto large_label_docs = MakeSparseDocs(8, int64_t{1} << 35);
        auto large_idx = MakeSindiIndex(
            allocator, false, vsag::SparseValueQuantizationType::FP32, true, false, 0.0F, 0.0F, v2);
        REQUIRE(large_idx->Build(large_label_docs.MakeDataset()).empty());

        vsag::SearchRequest req;
        req.query_ = queries.MakeDataset(false);
        req.topk_ = 3;
        req.params_str_ = fmt::format(
            R"({{"analyze":{{"save_groundtruth_path":"{}/no_dir/out.gt"}}}})", dir.path);
        auto res_unwritable = vsag::JsonType::Parse(large_idx->AnalyzeIndexBySearch(req));
        REQUIRE(res_unwritable["recall_query"].IsNumber());

        // Valid path but label > INT32_MAX triggers int32 range guard in save_ground_truth.
        const std::string gt_out = dir.GenerateRandomFile(false);
        req.params_str_ = fmt::format(R"({{"analyze":{{"save_groundtruth_path":"{}"}}}})", gt_out);
        auto res_overflow = vsag::JsonType::Parse(large_idx->AnalyzeIndexBySearch(req));
        REQUIRE(res_overflow["recall_query"].IsNumber());
    }
}

TEST_CASE("SINDIAnalyzer reference follows the rerank storage", "[ut][analyzer][sindi]") {
    const bool v2 = GENERATE(false, true);
    CAPTURE(v2);
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    const auto docs = MakeSparseDocs(32);
    const auto queries = MakeSparseQueries();
    const std::string rerank_type = GENERATE(std::string("fp32"), std::string("fp16"));
    CAPTURE(rerank_type);

    auto index = MakeSindiIndex(allocator,
                                false,
                                vsag::SparseValueQuantizationType::FP32,
                                true,
                                false,
                                0.F,
                                0.F,
                                v2,
                                rerank_type);
    REQUIRE(index->Build(docs.MakeDataset()).empty());

    // fp16 rerank codes are lossy, so a reference decoded from them is only approximate.
    const std::string generated = rerank_type == "fp32" ? "exact" : "approximate";

    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["recall_base"].IsNumber());
    REQUIRE(stats["_analysis"]["reference"].GetString() == generated);

    vsag::SearchRequest request;
    request.query_ = queries.MakeDataset(false);
    request.topk_ = 5;
    request.params_str_ = R"({"sindi":{"n_candidate":12}})";
    auto analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(analysis["recall_query"].IsNumber());
    REQUIRE(analysis["_analysis"]["reference"].GetString() == generated);

    // Original base vectors make the generated reference exact again.
    fixtures::TempDir dir("sindi_reference");
    const auto base_path = dir.GenerateRandomFile(false);
    WriteValidCsrFile(base_path, docs, 1024);
    request.params_str_ = fmt::format(
        R"({{"sindi":{{"n_candidate":12}},"analyze":{{"base_path":"{}"}}}})", base_path);
    analysis = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(analysis["recall_query"].IsNumber());
    REQUIRE(analysis["_analysis"]["reference"].GetString() == "exact");
}

TEST_CASE("CreateAnalyzer BasicIndexAnalyzer and SIMQAnalyzer", "[ut][analyzer]") {
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    vsag::AnalyzerParam ap(allocator.get());
    ap.topk = 3;
    ap.base_sample_size = 4;

    // 1. Null index pointer throws.
    REQUIRE_THROWS_AS(vsag::CreateAnalyzer(nullptr, ap), vsag::VsagException);

    // Common dense setup
    constexpr int64_t dim = 8;
    constexpr int64_t count = 16;
    std::vector<float> vecs(static_cast<uint64_t>(count * dim));
    std::vector<int64_t> ids(static_cast<uint64_t>(count));
    for (int64_t i = 0; i < count; ++i) {
        ids[static_cast<uint64_t>(i)] = i;
        for (int64_t d = 0; d < dim; ++d) {
            vecs[static_cast<uint64_t>(i * dim + d)] =
                static_cast<float>((i + d) % 7) * 0.2F + 0.1F;
        }
    }
    auto base_ds = vsag::Dataset::Make()
                       ->NumElements(count)
                       ->Dim(dim)
                       ->Ids(ids.data())
                       ->Float32Vectors(vecs.data())
                       ->Owner(false);
    auto query_ds =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(vecs.data())->Owner(false);

    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = allocator;

    // 2. CreateAnalyzer dispatch for HGraph, Pyramid, SINDI, SIMQ, and unsupported BruteForce.
    {
        auto hg_param = vsag::HGraph::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(R"({"base_quantization_type":"fp32","max_degree":16,)"
                                  R"("ef_construction":32,"build_thread_count":1})"),
            common);
        auto hgraph = std::make_shared<vsag::HGraph>(hg_param, common);
        hgraph->InitFeatures();
        REQUIRE(hgraph->Build(base_ds).empty());
        auto hg_analyzer = vsag::CreateAnalyzer(hgraph.get(), ap);
        REQUIRE(std::dynamic_pointer_cast<vsag::HGraphAnalyzer>(hg_analyzer) != nullptr);

        auto pyr_param = vsag::Pyramid::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(
                R"({"base_quantization_type":"fp32","max_degree":8,)"
                R"("ef_construction":16,"no_build_levels":[],"index_min_size":4})"),
            common);
        auto pyramid = std::make_shared<vsag::Pyramid>(pyr_param, common);
        pyramid->InitFeatures();
        auto pyr_analyzer = vsag::CreateAnalyzer(pyramid.get(), ap);
        REQUIRE(std::dynamic_pointer_cast<vsag::PyramidAnalyzer>(pyr_analyzer) != nullptr);

        auto sindi = MakeSindiIndex(
            allocator, false, vsag::SparseValueQuantizationType::FP32, false, false, 0.0F, 0.0F);
        auto sindi_analyzer = vsag::CreateAnalyzer(sindi.get(), ap);
        REQUIRE(std::dynamic_pointer_cast<vsag::SINDIAnalyzer>(sindi_analyzer) != nullptr);

        auto bf_param = vsag::BruteForce::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(R"({"base_quantization_type":"fp32"})"), common);
        auto bf = std::make_shared<vsag::BruteForce>(bf_param, common);
        bf->InitFeatures();
        REQUIRE_THROWS_AS(vsag::CreateAnalyzer(bf.get(), ap), vsag::VsagException);

        // 3. BasicIndexAnalyzer on empty and populated BruteForce.
        vsag::BasicIndexAnalyzer bf_analyzer(bf.get(), ap);
        auto empty_stats = bf_analyzer.GetStats();
        REQUIRE(empty_stats["total_count"].GetInt() == 0);
        REQUIRE(empty_stats["_analysis"]["status"].GetString() == "complete");

        vsag::SearchRequest req;
        req.query_ = query_ds;
        req.topk_ = 3;
        req.params_str_ = "{}";
        auto empty_search = bf_analyzer.AnalyzeIndexBySearch(req);
        REQUIRE(empty_search["_analysis"]["status"].GetString() == "not_applicable");
        REQUIRE(empty_search["_analysis"]["skipped"].Contains("search"));

        // Invalid request guards
        vsag::SearchRequest bad_req;
        bad_req.query_ = nullptr;
        bad_req.topk_ = 3;
        REQUIRE_THROWS_AS(bf_analyzer.AnalyzeIndexBySearch(bad_req), vsag::VsagException);
        bad_req.query_ = query_ds;
        bad_req.topk_ = 0;
        REQUIRE_THROWS_AS(bf_analyzer.AnalyzeIndexBySearch(bad_req), vsag::VsagException);
        auto zero_query = vsag::Dataset::Make()
                              ->NumElements(0)
                              ->Dim(dim)
                              ->Float32Vectors(vecs.data())
                              ->Owner(false);
        bad_req.query_ = zero_query;
        bad_req.topk_ = 3;
        REQUIRE_THROWS_AS(bf_analyzer.AnalyzeIndexBySearch(bad_req), vsag::VsagException);

        // Populated BruteForce with 1 soft-removed element
        REQUIRE(bf->Build(base_ds).empty());
        REQUIRE(bf->Remove({ids[0]}, vsag::RemoveMode::MARK_REMOVE) == 1);
        auto pop_stats = bf_analyzer.GetStats();
        REQUIRE(pop_stats["live_count"].GetInt() == count - 1);
        REQUIRE(pop_stats["deleted_count"].GetInt() == 1);
        REQUIRE(pop_stats["total_count"].GetInt() == count);

        auto pop_search = bf_analyzer.AnalyzeIndexBySearch(req);
        REQUIRE(pop_search["result_count"].GetInt() == 3);
        REQUIRE(pop_search["time_cost_query"].IsNumber());
        REQUIRE(pop_search["_analysis"]["status"].GetString() == "partial");
        REQUIRE(pop_search["_analysis"]["skipped"].Contains("recall_query"));
    }

    // 4. BasicIndexAnalyzer on IVF.
    {
        auto ivf_param = vsag::IVF::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(R"({"buckets_count":4,"base_quantization_type":"fp32"})"),
            common);
        auto ivf = std::make_shared<vsag::IVF>(ivf_param, common);
        ivf->InitFeatures();
        REQUIRE(ivf->Build(base_ds).empty());

        vsag::BasicIndexAnalyzer ivf_analyzer(ivf.get(), ap);
        auto ivf_stats = ivf_analyzer.GetStats();
        REQUIRE(ivf_stats["total_count"].GetInt() == count);
        vsag::SearchRequest req;
        req.query_ = query_ds;
        req.topk_ = 3;
        req.params_str_ = R"({"ivf":{"scan_buckets_count":4}})";
        auto ivf_search = ivf_analyzer.AnalyzeIndexBySearch(req);
        REQUIRE(ivf_search["result_count"].GetInt() == 3);
    }

    // 5. BasicIndexAnalyzer fallback branches (unsupported GetNumberRemoved & SearchWithRequest).
    {
        FallbackTestInnerIndex mock_non_null(false, false);
        vsag::BasicIndexAnalyzer mock_analyzer(&mock_non_null, ap);
        auto stats = mock_analyzer.GetStats();
        REQUIRE(stats["_analysis"]["status"].GetString() == "partial");
        REQUIRE(stats["_analysis"]["skipped"].Contains("deleted_count"));

        vsag::SearchRequest req;
        req.query_ = query_ds;
        req.topk_ = 2;
        auto search_res = mock_analyzer.AnalyzeIndexBySearch(req);
        REQUIRE(search_res["result_count"].GetInt() == 2);

        FallbackTestInnerIndex mock_null(true, false);
        vsag::BasicIndexAnalyzer null_analyzer(&mock_null, ap);
        auto null_res = null_analyzer.AnalyzeIndexBySearch(req);
        REQUIRE(null_res["result_count"].GetInt() == 0);

        FallbackTestInnerIndex mock_throw(false, true);
        vsag::BasicIndexAnalyzer throw_analyzer(&mock_throw, ap);
        REQUIRE_THROWS_AS(throw_analyzer.AnalyzeIndexBySearch(req), vsag::VsagException);
    }

    // 6. SIMQAnalyzer via CreateAnalyzer: GetStats() and AnalyzeIndexBySearch().
    {
        vsag::IndexCommonParam simq_common;
        simq_common.dim_ = dim;
        simq_common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
        simq_common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
        simq_common.allocator_ = allocator;

        auto simq_param = vsag::SIMQ::CheckAndMappingExternalParam(
            vsag::JsonType::Parse(
                R"({"base_io_type":"memory_io","init_cluster_ratio":0.5,"max_cluster_size":8,)"
                R"("split_start_idx":4,"coarse_k":2,"rerank_k":4,"build_thread_count":1})"),
            simq_common);
        auto simq = std::make_shared<vsag::SIMQ>(simq_param, simq_common);
        simq->InitFeatures();

        constexpr uint64_t num_docs = 8;
        constexpr uint32_t tokens_per_doc = 2;
        std::vector<float> mv_storage(num_docs * tokens_per_doc * static_cast<uint64_t>(dim));
        std::vector<vsag::MultiVector> mvs(num_docs);
        std::vector<int64_t> doc_ids(num_docs);
        for (uint64_t i = 0; i < num_docs; ++i) {
            doc_ids[i] = static_cast<int64_t>(i);
            for (uint32_t t = 0; t < tokens_per_doc; ++t) {
                float* ptr = mv_storage.data() + (i * tokens_per_doc + t) * dim;
                float norm_sq = 0.0F;
                for (int64_t d = 0; d < dim; ++d) {
                    ptr[d] =
                        static_cast<float>((i * 3 + t * 5 + static_cast<uint64_t>(d)) % 11) + 0.5F;
                    norm_sq += ptr[d] * ptr[d];
                }
                const float inv_norm = 1.0F / std::sqrt(norm_sq);
                for (int64_t d = 0; d < dim; ++d) {
                    ptr[d] *= inv_norm;
                }
            }
            mvs[i].len_ = tokens_per_doc;
            mvs[i].vectors_ = mv_storage.data() + i * tokens_per_doc * dim;
        }
        auto mv_ds = vsag::Dataset::Make()
                         ->NumElements(static_cast<int64_t>(num_docs))
                         ->Dim(dim)
                         ->Ids(doc_ids.data())
                         ->MultiVectors(mvs.data())
                         ->MultiVectorDim(dim)
                         ->Owner(false);
        REQUIRE(simq->Build(mv_ds).empty());

        auto simq_analyzer = vsag::CreateAnalyzer(simq.get(), ap);
        REQUIRE(std::dynamic_pointer_cast<vsag::SIMQAnalyzer>(simq_analyzer) != nullptr);
        auto simq_stats = simq_analyzer->GetStats();
        REQUIRE(simq_stats["total_count"].GetUint64() == num_docs);
        REQUIRE(simq_stats["num_clusters"].GetInt() > 0);
        REQUIRE(simq_stats.Contains("rep_hgraph"));

        // SIMQ searches one query at a time.
        auto single_query = vsag::Dataset::Make()
                                ->NumElements(1)
                                ->Dim(dim)
                                ->MultiVectors(mvs.data())
                                ->MultiVectorDim(dim)
                                ->Owner(false);
        vsag::SearchRequest simq_req;
        simq_req.query_ = single_query;
        simq_req.topk_ = 2;
        auto simq_search_stats = simq_analyzer->AnalyzeIndexBySearch(simq_req);
        // SIMQ query analysis times the search like the generic analyzer but computes no
        // recall reference.
        REQUIRE(simq_search_stats["_analysis"]["schema_version"].GetInt() == 1);
        REQUIRE(simq_search_stats["_analysis"]["index_type"].GetString() == "simq");
        REQUIRE(simq_search_stats["_analysis"]["analysis_type"].GetString() == "search");
        REQUIRE(simq_search_stats["_analysis"]["status"].GetString() == "partial");
        REQUIRE(simq_search_stats["_analysis"]["reference"].GetString() == "none");
        REQUIRE(simq_search_stats["time_cost_query"].IsNumber());
        REQUIRE(simq_search_stats["result_count"].GetInt() > 0);
    }
}
