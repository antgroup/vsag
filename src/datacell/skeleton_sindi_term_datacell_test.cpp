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

#include "skeleton_sindi_term_datacell.h"

#include <fmt/format.h>

#include <algorithm>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <random>
#include <sstream>
#include <unordered_set>
#include <vector>

#include "algorithm/sindi_v2/sindi_v2_parameter.h"
#include "impl/allocator/safe_allocator.h"
#include "index_common_param.h"
#include "inner_string_params.h"
#include "unittest.h"
#include "vsag/factory.h"

using namespace vsag;

namespace {

struct SyntheticCorpus {
    std::vector<int64_t> ids;
    std::vector<std::vector<uint32_t>> term_ids;
    std::vector<std::vector<float>> term_vals;
    std::vector<SparseVector> vecs;

    static SyntheticCorpus
    Make(uint32_t num_docs, uint32_t vocab_size, uint32_t seed = 42) {
        SyntheticCorpus c;
        c.ids.resize(num_docs);
        c.term_ids.resize(num_docs);
        c.term_vals.resize(num_docs);
        c.vecs.resize(num_docs);

        std::mt19937 rng(seed);
        std::uniform_int_distribution<uint32_t> len_dist(6, 16);
        std::uniform_int_distribution<uint32_t> term_dist(0, vocab_size - 1);
        std::uniform_real_distribution<float> val_dist(0.05F, 5.0F);

        for (uint32_t d = 0; d < num_docs; ++d) {
            c.ids[d] = static_cast<int64_t>(1000 + d);
            const uint32_t len = len_dist(rng);
            std::unordered_set<uint32_t> seen;
            while (seen.size() < len) {
                seen.insert(term_dist(rng));
            }
            c.term_ids[d].assign(seen.begin(), seen.end());
            std::sort(c.term_ids[d].begin(), c.term_ids[d].end());
            c.term_vals[d].resize(c.term_ids[d].size());
            for (size_t i = 0; i < c.term_ids[d].size(); ++i) {
                c.term_vals[d][i] = val_dist(rng);
            }
            c.vecs[d] = {static_cast<uint32_t>(c.term_ids[d].size()),
                         c.term_ids[d].data(),
                         c.term_vals[d].data()};
        }
        return c;
    }

    std::vector<int64_t>
    ExactTopK(const SparseVector& q, size_t k) const {
        std::vector<std::pair<float, int64_t>> scored;
        scored.reserve(ids.size());
        for (size_t d = 0; d < ids.size(); ++d) {
            float ip = 0.0F;
            size_t i = 0;
            size_t j = 0;
            while (i < q.len_ && j < term_ids[d].size()) {
                if (q.ids_[i] == term_ids[d][j]) {
                    ip += q.vals_[i] * term_vals[d][j];
                    ++i;
                    ++j;
                } else if (q.ids_[i] < term_ids[d][j]) {
                    ++i;
                } else {
                    ++j;
                }
            }
            if (ip > 0.0F) {
                scored.emplace_back(ip, ids[d]);
            }
        }
        std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
            return a.first != b.first ? a.first > b.first : a.second < b.second;
        });
        std::vector<int64_t> out;
        for (size_t i = 0; i < std::min(k, scored.size()); ++i) {
            out.push_back(scored[i].second);
        }
        return out;
    }
};

}  // namespace

TEST_CASE("SINDIV2 skeleton parameter validation", "[ut][SkeletonDiskSindiTermDataCell]") {
    SINDIV2Parameter param;
    REQUIRE_NOTHROW(param.FromJson(JsonType::Parse(R"({
        "term_id_limit": 1000,
        "window_size": 10000,
        "use_quantization": true,
        "skeleton_ratio": 0.05,
        "tail_group_cap_bytes": 32768,
        "term_io": {"type": "reader_io"}
    })")));
    REQUIRE(param.skeleton_ratio == 0.05F);
    REQUIRE(param.tail_group_cap_bytes == 32768);
    const auto json = param.ToJson();
    REQUIRE(json.Contains("skeleton_ratio"));
    REQUIRE(json["tail_group_cap_bytes"].GetInt() == 32768);

    // Requires SQ8 quantization
    REQUIRE_THROWS(param.FromJson(JsonType::Parse(R"({
        "use_quantization": false,
        "skeleton_ratio": 0.05,
        "term_io": {"type": "reader_io"}
    })")));
    // Requires disk-backed term_io
    REQUIRE_THROWS(param.FromJson(JsonType::Parse(R"({
        "use_quantization": true,
        "skeleton_ratio": 0.05,
        "term_io": {"type": "memory_io"}
    })")));
    // Invalid cap alignment
    REQUIRE_THROWS(param.FromJson(JsonType::Parse(R"({
        "use_quantization": true,
        "skeleton_ratio": 0.05,
        "tail_group_cap_bytes": 5000,
        "term_io": {"type": "reader_io"}
    })")));

    // Search parameters
    SINDIV2SearchParameter sp;
    REQUIRE_NOTHROW(sp.FromJson(JsonType::Parse(R"({
        "sindi_v2": {
            "n_candidate": 50,
            "skeleton_anchor_lambda": 0.06,
            "tail_io_budget_bytes": 1048576,
            "skeleton_probe_terms": 10
        }
    })")));
    REQUIRE(sp.skeleton_anchor_lambda == 0.06F);
    REQUIRE(sp.tail_io_budget_bytes == 1048576);
    REQUIRE(sp.skeleton_probe_terms == 10);

    REQUIRE_THROWS(sp.FromJson(JsonType::Parse(R"({"sindi_v2": {"skeleton_anchor_lambda": -0.1}})")));
    REQUIRE_THROWS(sp.FromJson(JsonType::Parse(R"({"sindi_v2": {"tail_io_budget_bytes": 100}})")));
}

TEST_CASE("SINDIV2 skeleton-anchored end-to-end build, serialize, deserialize, and search",
          "[ut][SkeletonDiskSindiTermDataCell]") {
    fixtures::TempDir dir("skeleton_sindi_v2_e2e");
    auto io_type = GENERATE(IO_TYPE_VALUE_BUFFER_IO, IO_TYPE_VALUE_MMAP_IO, IO_TYPE_VALUE_ASYNC_IO);
    auto terms_path = dir.GenerateRandomFile(true);

    constexpr uint32_t kNumDocs = 400;
    constexpr uint32_t kVocab = 40;
    auto corpus = SyntheticCorpus::Make(kNumDocs, kVocab, 123);

    const std::string build_params = fmt::format(
        R"({{
            "dtype": "sparse",
            "metric_type": "ip",
            "index_param": {{
                "term_id_limit": {},
                "window_size": 10000,
                "use_quantization": true,
                "use_reorder": true,
                "rerank_type": "fp16",
                "skeleton_ratio": 0.05,
                "tail_group_cap_bytes": 4096,
                "term_io": {{"type": "{}", "file_path": "{}"}}
            }}
        }})",
        kVocab,
        io_type,
        terms_path);

    auto build_idx = Factory::CreateIndex("sindi_v2", build_params).value();
    auto ds = Dataset::Make();
    ds->NumElements(kNumDocs)->Ids(corpus.ids.data())->SparseVectors(corpus.vecs.data())->Owner(false);
    REQUIRE(build_idx->Build(ds).has_value());

    std::stringstream ss;
    REQUIRE(build_idx->Serialize(ss).has_value());

    auto search_idx = Factory::CreateIndex("sindi_v2", build_params).value();
    ss.seekg(0, std::ios::beg);
    REQUIRE(search_idx->Deserialize(ss).has_value());
    REQUIRE(search_idx->GetNumElements() == kNumDocs);
    REQUIRE(search_idx->GetMemoryUsage() > 0);

    // Query with multiple terms
    std::vector<uint32_t> q_ids = {1, 5, 11, 17, 23, 31};
    std::vector<float> q_vals = {2.5F, 1.8F, 1.2F, 0.9F, 0.7F, 0.4F};
    SparseVector qvec{static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data()};
    auto qds = Dataset::Make()->NumElements(1)->SparseVectors(&qvec)->Owner(false);

    const auto exact_top10 = corpus.ExactTopK(qvec, 10);
    REQUIRE(exact_top10.size() == 10);

    // 1. Full tail read (lambda = 0) with FP16 rerank must match exact Top-10
    const auto res_full =
        search_idx->KnnSearch(qds, 10, R"({"sindi_v2":{"n_candidate":100,"skeleton_anchor_lambda":0.0}})")
            .value();
    REQUIRE(res_full->GetDim() == 10);
    int hits_full = 0;
    for (int64_t i = 0; i < res_full->GetDim(); ++i) {
        if (std::find(exact_top10.begin(), exact_top10.end(), res_full->GetIds()[i]) !=
            exact_top10.end()) {
            ++hits_full;
        }
    }
    REQUIRE(hits_full == 10);

    // 2. Scale invariance (Proposition 1, eps = 0): scaling query by 10x gives identical Top-10 IDs
    const std::string c4_params =
        R"({"sindi_v2":{"n_candidate":100,"skeleton_anchor_lambda":0.06}})";
    const auto res_c4 = search_idx->KnnSearch(qds, 10, c4_params).value();
    REQUIRE(res_c4->GetDim() == 10);

    std::vector<float> q_vals_10x(q_vals.size());
    for (size_t i = 0; i < q_vals.size(); ++i) {
        q_vals_10x[i] = q_vals[i] * 10.0F;
    }
    SparseVector qvec_10x{static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals_10x.data()};
    auto qds_10x = Dataset::Make()->NumElements(1)->SparseVectors(&qvec_10x)->Owner(false);
    const auto res_c4_10x = search_idx->KnnSearch(qds_10x, 10, c4_params).value();
    REQUIRE(res_c4_10x->GetDim() == res_c4->GetDim());
    for (int64_t i = 0; i < res_c4->GetDim(); ++i) {
        REQUIRE(res_c4_10x->GetIds()[i] == res_c4->GetIds()[i]);
    }

    // 3. Budget cap (Exact C4 + Cap) and two-phase Top-k probe (FastTop10T) execute cleanly
    const auto res_cap =
        search_idx
            ->KnnSearch(
                qds,
                10,
                R"({"sindi_v2":{"n_candidate":100,"skeleton_anchor_lambda":0.02,"tail_io_budget_bytes":8192}})")
            .value();
    REQUIRE(res_cap->GetDim() == 10);

    const auto res_fast =
        search_idx
            ->KnnSearch(
                qds,
                10,
                R"({"sindi_v2":{"n_candidate":100,"skeleton_anchor_lambda":0.06,"skeleton_probe_terms":3}})")
            .value();
    REQUIRE(res_fast->GetDim() == 10);

    // 4. Re-serialization round-trip from SkeletonDiskSindiTermDataCell
    std::stringstream ss2;
    REQUIRE(search_idx->Serialize(ss2).has_value());
    auto terms_path2 = dir.GenerateRandomFile(true);
    const std::string reload_params = fmt::format(
        R"({{
            "dtype": "sparse",
            "metric_type": "ip",
            "index_param": {{
                "term_id_limit": {},
                "window_size": 10000,
                "use_quantization": true,
                "use_reorder": true,
                "rerank_type": "fp16",
                "skeleton_ratio": 0.05,
                "tail_group_cap_bytes": 4096,
                "term_io": {{"type": "{}", "file_path": "{}"}}
            }}
        }})",
        kVocab,
        io_type,
        terms_path2);
    auto reloaded_idx = Factory::CreateIndex("sindi_v2", reload_params).value();
    ss2.seekg(0, std::ios::beg);
    REQUIRE(reloaded_idx->Deserialize(ss2).has_value());
    const auto res_reloaded = reloaded_idx->KnnSearch(qds, 10, c4_params).value();
    REQUIRE(res_reloaded->GetDim() == res_c4->GetDim());
    for (int64_t i = 0; i < res_c4->GetDim(); ++i) {
        REQUIRE(res_reloaded->GetIds()[i] == res_c4->GetIds()[i]);
    }
}
