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
#include <atomic>
#include <catch2/matchers/catch_matchers.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <unordered_set>
#include <vector>

#include "algorithm/sindi_metadata_filter.h"
#include "algorithm/sindi_v2/sindi_v2.h"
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

TEST_CASE("SINDIV2 skeleton parameter validation", "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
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

    REQUIRE_THROWS(
        sp.FromJson(JsonType::Parse(R"({"sindi_v2": {"skeleton_anchor_lambda": -0.1}})")));
    REQUIRE_THROWS(sp.FromJson(JsonType::Parse(R"({"sindi_v2": {"tail_io_budget_bytes": 100}})")));
}

TEST_CASE("SINDIV2 skeleton-anchored end-to-end build, serialize, deserialize, and search",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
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
    ds->NumElements(kNumDocs)
        ->Ids(corpus.ids.data())
        ->SparseVectors(corpus.vecs.data())
        ->Owner(false);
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
        search_idx
            ->KnnSearch(qds, 10, R"({"sindi_v2":{"n_candidate":100,"skeleton_anchor_lambda":0.0}})")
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

TEST_CASE("SINDIV2 skeleton-anchored immutable build with and without term remapping",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    fixtures::TempDir dir("skeleton_sindi_v2_immutable");
    auto remap = GENERATE(false, true);
    auto terms_path = dir.GenerateRandomFile(true);

    constexpr uint32_t kNumDocs = 300;
    constexpr uint32_t kVocab = 32;
    auto corpus = SyntheticCorpus::Make(kNumDocs, kVocab, 777);

    const std::string params = fmt::format(
        R"({{
            "dtype": "sparse",
            "metric_type": "ip",
            "index_param": {{
                "term_id_limit": {},
                "window_size": 10000,
                "use_quantization": true,
                "use_reorder": true,
                "rerank_type": "fp16",
                "immutable": true,
                "remap_term_ids": {},
                "skeleton_ratio": 0.05,
                "tail_group_cap_bytes": 4096,
                "term_io": {{"type": "buffer_io", "file_path": "{}"}}
            }}
        }})",
        kVocab,
        remap ? "true" : "false",
        terms_path);

    auto idx = Factory::CreateIndex("sindi_v2", params).value();
    auto ds = Dataset::Make();
    ds->NumElements(kNumDocs)
        ->Ids(corpus.ids.data())
        ->SparseVectors(corpus.vecs.data())
        ->Owner(false);
    REQUIRE(idx->Build(ds).has_value());

    std::stringstream ss;
    REQUIRE(idx->Serialize(ss).has_value());

    auto loaded = Factory::CreateIndex("sindi_v2", params).value();
    ss.seekg(0, std::ios::beg);
    REQUIRE(loaded->Deserialize(ss).has_value());

    std::vector<uint32_t> q_ids = {2, 7, 13, 19, 25};
    std::vector<float> q_vals = {2.0F, 1.5F, 1.0F, 0.8F, 0.5F};
    SparseVector qvec{static_cast<uint32_t>(q_ids.size()), q_ids.data(), q_vals.data()};
    auto qds = Dataset::Make()->NumElements(1)->SparseVectors(&qvec)->Owner(false);

    const auto exact_top10 = corpus.ExactTopK(qvec, 10);
    const auto res =
        loaded
            ->KnnSearch(qds, 10, R"({"sindi_v2":{"n_candidate":100,"skeleton_anchor_lambda":0.0}})")
            .value();
    REQUIRE(res->GetDim() == 10);
    int hits = 0;
    for (int64_t i = 0; i < res->GetDim(); ++i) {
        if (std::find(exact_top10.begin(), exact_top10.end(), res->GetIds()[i]) !=
            exact_top10.end()) {
            ++hits;
        }
    }
    REQUIRE(hits == 10);
}

TEST_CASE("SINDIV2 skeleton rejects invalid metadata counts before resizing",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"reader_io"})"));
    auto check = [&](const std::string& bytes,
                     uint32_t windows,
                     const std::string& error,
                     uint64_t loaded_bytes) {
        auto cell = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
            std::numeric_limits<uint32_t>::max(),
            common.allocator_.get(),
            std::make_shared<QuantizationParams>(),
            10000,
            io,
            common);
        const auto initial = cell->GetMemoryUsage();
        std::stringstream stream(bytes);
        IOStreamReader reader(stream);
        REQUIRE_THROWS_WITH(cell->DeserializeTermLayout(reader, windows, 10),
                            Catch::Matchers::ContainsSubstring(error));
        // Only the complete vectors preceding the malformed one may have been resized.
        REQUIRE(cell->GetMemoryUsage() == initial + loaded_bytes);
    };
    auto header = [](uint32_t terms) {
        std::stringstream stream;
        IOStreamWriter writer(stream);
        StreamWriter::WriteObj(writer, sindi_skeleton_utils::kSkeletonTailFormatVersion);
        StreamWriter::WriteObj(writer, terms);
        StreamWriter::WriteObj(writer, uint32_t{4096});
        return stream.str();
    };
    std::stringstream stream(header(2));
    stream.seekp(0, std::ios::end);
    IOStreamWriter writer(stream);
    uint64_t loaded = 0;
    auto test_vector = [&](const std::string& name, const auto& values) {
        CAPTURE(name);
        const auto prefix = stream.str();
        check(prefix, 1, name + " count", loaded);
        for (uint64_t count :
             {uint64_t{0}, uint64_t{1} << 32, std::numeric_limits<uint64_t>::max()}) {
            CAPTURE(count);
            auto bad = prefix;
            bad.append(reinterpret_cast<const char*>(&count), sizeof(count));
            check(bad, 1, "invalid SINDI_V2 skeleton " + name + " count", loaded);
        }
        StreamWriter::WriteVector(writer, values);
        auto truncated = stream.str();
        truncated.pop_back();
        check(truncated, 1, name + " exceeds stream length", loaded);
        loaded += values.size() * sizeof(values[0]);
    };
    test_vector("skel_head", std::vector<uint32_t>{0, 1, 1});
    test_vector("skel_ids", std::vector<uint16_t>{1});
    test_vector("skel_values", std::vector<uint8_t>{200});
    test_vector("term_first_group", std::vector<uint32_t>{0, 1, 1});
    test_vector("groups", std::vector<TailPageGroup>{{0, 10, 100, 1}});

    // Even matching dimensions may imply more bytes than the stream or vector can hold.
    const auto max_dim = std::numeric_limits<uint32_t>::max();
    for (uint32_t terms : {uint32_t{1}, max_dim}) {
        auto bytes = header(terms);
        const uint64_t count = static_cast<uint64_t>(max_dim) * terms + 1;
        bytes.append(reinterpret_cast<const char*>(&count), sizeof(count));
        check(bytes, max_dim, terms == 1 ? "exceeds stream length" : "size overflow", 0);
    }
}

TEST_CASE("SINDIV2 skeleton-anchored rejects corrupted out-of-range posting local_id",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    fixtures::TempDir dir("skeleton_sindi_v2_corrupt");
    auto terms_path = dir.GenerateRandomFile(true);
    IndexCommonParam common_param;
    common_param.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto io_param = IOParameter::GetIOParameterByJson(
        JsonType::Parse(fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})", terms_path)));

    auto qparams = std::make_shared<QuantizationParams>();
    qparams->min_val = 0.0F;
    qparams->max_val = 10.0F;
    qparams->diff = 10.0F;

    // Craft a serialized skeleton stream with an out-of-range skeleton local_id (>= total_count)
    std::stringstream ss;
    IOStreamWriter writer(ss);
    StreamWriter::WriteObj(writer, sindi_skeleton_utils::kSkeletonTailFormatVersion);
    StreamWriter::WriteObj(writer, uint32_t{2});     // term_dict_count
    StreamWriter::WriteObj(writer, uint32_t{4096});  // tail_group_cap_bytes
    std::vector<uint32_t> skel_head = {0, 1, 1};
    std::vector<uint16_t> skel_ids = {999};  // out of range for total_count = 10
    std::vector<uint8_t> skel_values = {200};
    std::vector<uint32_t> first_group = {0, 0, 0};
    std::vector<TailPageGroup> groups;
    StreamWriter::WriteVector(writer, skel_head);
    StreamWriter::WriteVector(writer, skel_ids);
    StreamWriter::WriteVector(writer, skel_values);
    StreamWriter::WriteVector(writer, first_group);
    StreamWriter::WriteVector(writer, groups);
    StreamWriter::WriteObj(writer, uint64_t{0});

    ss.seekg(0, std::ios::beg);
    IOStreamReader reader(ss);
    auto dc = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
        2, common_param.allocator_.get(), qparams, 10000, io_param, common_param);
    REQUIRE_THROWS_WITH(dc->DeserializeTermLayout(reader, 1, 10),
                        Catch::Matchers::ContainsSubstring("out of range"));

    // Craft a serialized stream with a valid skeleton but an out-of-range tail local_id (>= total_count)
    auto terms_path2 = dir.GenerateRandomFile(true);
    auto io_param2 = IOParameter::GetIOParameterByJson(
        JsonType::Parse(fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})", terms_path2)));
    std::stringstream ss_tail;
    IOStreamWriter writer2(ss_tail);
    StreamWriter::WriteObj(writer2, sindi_skeleton_utils::kSkeletonTailFormatVersion);
    StreamWriter::WriteObj(writer2, uint32_t{2});
    StreamWriter::WriteObj(writer2, uint32_t{4096});
    std::vector<uint32_t> skel_head2 = {0, 1, 1};
    std::vector<uint16_t> skel_ids2 = {1};  // valid (< 10)
    std::vector<uint8_t> skel_vals2 = {200};
    std::vector<uint32_t> first_group2 = {0, 1, 1};
    // 6B header + 1 posting (3B) + 1B alignment pad = 10B
    std::vector<TailPageGroup> groups2 = {{0, 10, 150, 1}};
    std::vector<uint8_t> tail_page(4096, 0);
    const uint32_t win0 = 0;
    const uint16_t cnt1 = 1;
    const uint16_t bad_lid = 777;  // out of range for total_count = 10
    std::memcpy(tail_page.data(), &win0, 4);
    std::memcpy(tail_page.data() + 4, &cnt1, 2);
    std::memcpy(tail_page.data() + 6, &bad_lid, 2);
    tail_page[8] = 150;
    StreamWriter::WriteVector(writer2, skel_head2);
    StreamWriter::WriteVector(writer2, skel_ids2);
    StreamWriter::WriteVector(writer2, skel_vals2);
    StreamWriter::WriteVector(writer2, first_group2);
    StreamWriter::WriteVector(writer2, groups2);
    StreamWriter::WriteObj(writer2, uint64_t{4096});
    writer2.Write(reinterpret_cast<const char*>(tail_page.data()), 4096);

    ss_tail.seekg(0, std::ios::beg);
    IOStreamReader reader2(ss_tail);
    auto dc2 = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
        2, common_param.allocator_.get(), qparams, 10000, io_param2, common_param);
    REQUIRE_THROWS_WITH(dc2->DeserializeTermLayout(reader2, 1, 10),
                        Catch::Matchers::ContainsSubstring("out of range"));

    auto make_stream = [](const std::vector<uint32_t>& skel_head,
                          const std::vector<uint16_t>& skel_ids,
                          const std::vector<uint8_t>& skel_vals,
                          const std::vector<uint32_t>& first_group,
                          const std::vector<TailPageGroup>& groups,
                          const std::vector<uint8_t>& tail_bytes) {
        std::stringstream stream;
        IOStreamWriter w(stream);
        StreamWriter::WriteObj(w, sindi_skeleton_utils::kSkeletonTailFormatVersion);
        StreamWriter::WriteObj(w, uint32_t{2});
        StreamWriter::WriteObj(w, uint32_t{4096});
        StreamWriter::WriteVector(w, skel_head);
        StreamWriter::WriteVector(w, skel_ids);
        StreamWriter::WriteVector(w, skel_vals);
        StreamWriter::WriteVector(w, first_group);
        StreamWriter::WriteVector(w, groups);
        StreamWriter::WriteObj(w, static_cast<uint64_t>(tail_bytes.size()));
        if (not tail_bytes.empty()) {
            w.Write(reinterpret_cast<const char*>(tail_bytes.data()), tail_bytes.size());
        }
        stream.seekg(0, std::ios::beg);
        return stream;
    };

    auto load_with_buffer = [&](std::stringstream& stream, const char* expected_substr) {
        auto p = dir.GenerateRandomFile(true);
        auto iop = IOParameter::GetIOParameterByJson(
            JsonType::Parse(fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})", p)));
        IOStreamReader r(stream);
        auto cell = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
            2, common_param.allocator_.get(), qparams, 10000, iop, common_param);
        REQUIRE_THROWS_WITH(cell->DeserializeTermLayout(r, 1, 10),
                            Catch::Matchers::ContainsSubstring(expected_substr));
    };

    // 1. Non-monotonic skeleton head offsets
    {
        auto s = make_stream({0, 2, 1}, {1}, {200}, {0, 0, 0}, {}, {});
        load_with_buffer(s, "monotonic");
    }

    // 2. Duplicate local_id inside a skeleton cell
    {
        auto s = make_stream({0, 2, 2}, {3, 3}, {200, 150}, {0, 0, 0}, {}, {});
        load_with_buffer(s, "duplicate");
    }

    // 3. Duplicate (window, local_id) across skeleton and tail
    {
        std::vector<uint8_t> page(4096, 0);
        const uint32_t w0 = 0;
        const uint16_t c1 = 1;
        const uint16_t dup_lid = 1;
        std::memcpy(page.data(), &w0, 4);
        std::memcpy(page.data() + 4, &c1, 2);
        std::memcpy(page.data() + 6, &dup_lid, 2);
        page[8] = 100;
        auto s = make_stream({0, 1, 1}, {1}, {200}, {0, 1, 1}, {{0, 10, 100, 1}}, page);
        load_with_buffer(s, "duplicate");
    }

    // 4. Truncated tail window header (bytes < 6)
    {
        std::vector<uint8_t> page(4096, 0);
        auto s = make_stream({0, 1, 1}, {1}, {200}, {0, 1, 1}, {{0, 4, 100, 1}}, page);
        load_with_buffer(s, "truncated");
    }

    // 5. Out-of-range window_id in tail run
    {
        std::vector<uint8_t> page(4096, 0);
        const uint32_t bad_w = 5;
        const uint16_t c1 = 1;
        const uint16_t lid = 2;
        std::memcpy(page.data(), &bad_w, 4);
        std::memcpy(page.data() + 4, &c1, 2);
        std::memcpy(page.data() + 6, &lid, 2);
        page[8] = 100;
        auto s = make_stream({0, 1, 1}, {1}, {200}, {0, 1, 1}, {{0, 10, 100, 1}}, page);
        load_with_buffer(s, "corrupted");
    }

    // 6. Short tail run (declared count exceeds remaining group bytes)
    {
        std::vector<uint8_t> page(4096, 0);
        const uint32_t w0 = 0;
        const uint16_t big_cnt = 5;
        std::memcpy(page.data(), &w0, 4);
        std::memcpy(page.data() + 4, &big_cnt, 2);
        auto s = make_stream({0, 1, 1}, {1}, {200}, {0, 1, 1}, {{0, 10, 100, 1}}, page);
        load_with_buffer(s, "corrupted");
    }

    // 7. ReaderIO payloads_validated_ gate before SetIO is called
    {
        std::vector<uint8_t> page(4096, 0);
        const uint32_t w0 = 0;
        const uint16_t c1 = 1;
        const uint16_t lid = 2;
        std::memcpy(page.data(), &w0, 4);
        std::memcpy(page.data() + 4, &c1, 2);
        std::memcpy(page.data() + 6, &lid, 2);
        page[8] = 100;
        auto s = make_stream({0, 1, 1}, {1}, {200}, {0, 1, 1}, {{0, 10, 100, 1}}, page);
        auto reader_io_param =
            IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"reader_io"})"));
        IOStreamReader r(s);
        auto cell = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
            2, common_param.allocator_.get(), qparams, 10000, reader_io_param, common_param);
        REQUIRE_NOTHROW(cell->DeserializeTermLayout(r, 1, 10));

        uint32_t qid = 0;
        float qval = 1.0F;
        SparseVector qv{1, &qid, &qval};
        SINDIV2SearchParameter sp;
        auto comp = std::make_shared<SparseTermComputer>(qv, sp, common_param.allocator_.get(), 1);
        Vector<uint32_t> qterms(common_param.allocator_.get());
        qterms.push_back(0);
        SindiQueryContext qctx(common_param.allocator_.get());
        REQUIRE_THROWS_WITH(
            cell->PrepareQueryContext(comp, qterms, sp, qctx, common_param.allocator_.get()),
            Catch::Matchers::ContainsSubstring("not been validated"));
        QueryTermBuffers empty_qtb(common_param.allocator_.get());
        REQUIRE_THROWS_WITH(cell->CalcDistanceByInnerId(comp, 2, empty_qtb),
                            Catch::Matchers::ContainsSubstring("not been validated"));
        SparseVector out_sv{};
        REQUIRE_THROWS_WITH(cell->GetSparseVector(2, &out_sv, common_param.allocator_.get()),
                            Catch::Matchers::ContainsSubstring("not been validated"));
        auto* alloc = common_param.allocator_.get();
        const auto good = s.str();
        auto bad = good;
        bad[bad.size() - page.size() + 6] = 42;  // Outside the ten-document window.
        auto bind = [&](const std::string& bytes) {
            cell->SetIO(Factory::CreateReadFuncReader(
                [&bytes](uint64_t off, uint64_t len, void* dst) {
                    std::memcpy(dst, bytes.data() + off, len);
                },
                bytes.size()));
        };
        std::vector<float> scores(10000);
        sp.skeleton_anchor_lambda = 0.0F;
        auto check_good = [&]() {
            bind(good);
            cell->PrepareQueryContext(comp, qterms, sp, qctx, alloc);
            std::fill(scores.begin(), scores.end(), 0.0F);
            cell->QueryWindow(scores.data(), 0, comp, false, qctx);
            // QueryWindow accumulates raw SQ8 codes, while ID distance decodes them.
            REQUIRE(scores[2] == -100.0F);
            REQUIRE(cell->CalcDistanceByInnerId(comp, 2, empty_qtb) ==
                    1.0F - 100.0F / 255.0F * qparams->diff);
        };
        check_good();
        qterms.push_back(0);
        qterms.push_back(100);
        auto cached = cell->LoadQueryTermBuffers(qterms, alloc);
        REQUIRE(cached.size() == 1);
        REQUIRE(cached.at(0).ids.size() == 1);
        REQUIRE_THROWS(bind(bad));
        const auto rejected = Catch::Matchers::ContainsSubstring("not been validated");
        REQUIRE_THROWS_WITH(cell->QueryWindow(scores.data(), 0, comp, false, qctx), rejected);
        REQUIRE_THROWS_WITH(cell->PrepareQueryContext(comp, qterms, sp, qctx, alloc), rejected);
        REQUIRE_THROWS_WITH(cell->LoadQueryTermBuffers(qterms, alloc), rejected);
        REQUIRE_THROWS_WITH(cell->CalcDistanceByInnerId(comp, 2, cached), rejected);
        REQUIRE_THROWS_WITH(cell->CalcDistanceByInnerId(comp, 2, empty_qtb), rejected);
        REQUIRE_THROWS_WITH(cell->GetSparseVector(2, &out_sv, alloc), rejected);
        std::stringstream output;
        IOStreamWriter writer(output);
        REQUIRE_THROWS_WITH(cell->SerializeTermLayout(writer, 2), rejected);
        check_good();
    }

    // 8. Multi-window odd-count tail runs remain 2B-aligned across BufferIO and MMapIO
    {
        std::vector<uint16_t> w0_ids = {0, 1, 2, 3};  // 1 skeleton + 3 tail (odd)
        std::vector<uint8_t> w0_vals = {250, 180, 140, 100};
        std::vector<uint16_t> w1_ids = {0, 1};  // 1 skeleton + 1 tail (odd)
        std::vector<uint8_t> w1_vals = {240, 160};
        std::vector<uint16_t> w2_ids = {0, 1, 2, 3, 4, 5};  // 1 skeleton + 5 tail (odd)
        std::vector<uint8_t> w2_vals = {230, 170, 150, 130, 110, 90};
        std::vector<sindi_datacell_utils::TermPostingRecord> recs = {
            {0, 0, {w0_ids.data(), w0_vals.data(), static_cast<uint32_t>(w0_ids.size())}},
            {0, 1, {w1_ids.data(), w1_vals.data(), static_cast<uint32_t>(w1_ids.size())}},
            {0, 2, {w2_ids.data(), w2_vals.data(), static_cast<uint32_t>(w2_ids.size())}},
        };
        std::stringstream packed;
        IOStreamWriter pw(packed);
        sindi_skeleton_utils::BuildAndSerializeSkeletonTailLayout(
            pw, 1, 3, 100, 0.05F, 4096, std::move(recs));

        for (const char* io_kind : {IO_TYPE_VALUE_BUFFER_IO, IO_TYPE_VALUE_MMAP_IO}) {
            auto p = dir.GenerateRandomFile(true);
            auto iop = IOParameter::GetIOParameterByJson(
                JsonType::Parse(fmt::format(R"({{"type":"{}","file_path":"{}"}})", io_kind, p)));
            std::stringstream in_s(packed.str());
            IOStreamReader r(in_s);
            auto cell = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
                1, common_param.allocator_.get(), qparams, 100, iop, common_param);
            REQUIRE_NOTHROW(cell->DeserializeTermLayout(r, 3, 210));

            uint32_t qid = 0;
            float qval = 1.0F;
            SparseVector qv{1, &qid, &qval};
            SINDIV2SearchParameter sp;
            sp.skeleton_anchor_lambda = 0.0F;
            auto comp =
                std::make_shared<SparseTermComputer>(qv, sp, common_param.allocator_.get(), 3);
            Vector<uint32_t> qterms(common_param.allocator_.get());
            qterms.push_back(0);
            SindiQueryContext qctx(common_param.allocator_.get());
            REQUIRE_NOTHROW(
                cell->PrepareQueryContext(comp, qterms, sp, qctx, common_param.allocator_.get()));

            std::vector<float> dists(100, 0.0F);
            cell->QueryWindow(dists.data(), 1, comp, false, qctx);
            REQUIRE(dists[1] < -0.1F);
            std::fill(dists.begin(), dists.end(), 0.0F);
            cell->QueryWindow(dists.data(), 2, comp, false, qctx);
            REQUIRE(dists[5] < -0.1F);

            QueryTermBuffers empty_qtb(common_param.allocator_.get());
            REQUIRE(cell->CalcDistanceByInnerId(comp, 101, empty_qtb) < 0.9F);
            REQUIRE(cell->CalcDistanceByInnerId(comp, 205, empty_qtb) < 0.9F);

            SparseVector out_sv{};
            cell->GetSparseVector(205, &out_sv, common_param.allocator_.get());
            REQUIRE(out_sv.len_ == 1);
            REQUIRE(out_sv.ids_[0] == 0);
            common_param.allocator_->Deallocate(out_sv.ids_);
            common_param.allocator_->Deallocate(out_sv.vals_);
        }
    }
}

TEST_CASE("SINDIV2 skeleton inclusive term_id_limit and time-filtered full scan",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    fixtures::TempDir dir("skeleton_sindi_p1_regressions");

    // 1. Inclusive maximum term_id == term_id_limit without remapping round-trips cleanly
    {
        auto terms_path = dir.GenerateRandomFile(true);
        constexpr uint32_t kLimit = 64;
        const std::string params = fmt::format(
            R"({{
                "dtype": "sparse",
                "metric_type": "ip",
                "index_param": {{
                    "term_id_limit": {},
                    "window_size": 10000,
                    "remap_term_ids": false,
                    "use_quantization": true,
                    "use_reorder": false,
                    "skeleton_ratio": 0.05,
                    "tail_group_cap_bytes": 4096,
                    "term_io": {{"type": "buffer_io", "file_path": "{}"}}
                }}
            }})",
            kLimit,
            terms_path);

        uint32_t floor_term = 0;
        uint32_t max_term = kLimit;
        float floor_val = 0.01F;
        float val1 = 3.5F;
        float val2 = 1.5F;
        std::vector<int64_t> ids = {100, 101, 102};
        std::vector<SparseVector> vecs = {
            {1, &floor_term, &floor_val},
            {1, &max_term, &val1},
            {1, &max_term, &val2},
        };
        auto ds = Dataset::Make()
                      ->NumElements(3)
                      ->Ids(ids.data())
                      ->SparseVectors(vecs.data())
                      ->Owner(false);
        auto idx = Factory::CreateIndex("sindi_v2", params).value();
        REQUIRE(idx->Build(ds).has_value());

        std::stringstream ss;
        REQUIRE(idx->Serialize(ss).has_value());
        ss.seekg(0, std::ios::beg);
        auto restored = Factory::CreateIndex("sindi_v2", params).value();
        REQUIRE(restored->Deserialize(ss).has_value());

        float qval = 1.0F;
        SparseVector qv{1, &max_term, &qval};
        auto qds = Dataset::Make()->NumElements(1)->SparseVectors(&qv)->Owner(false);
        auto res = restored->KnnSearch(qds, 2, R"({"sindi_v2":{"n_candidate":10}})").value();
        REQUIRE(res->GetDim() == 2);
        REQUIRE(res->GetIds()[0] == 101);
    }

    // 2. Time-filtered queries disable tail pruning so low-impact tail docs are never omitted
    {
        auto allocator = SafeAllocator::FactoryDefaultAllocator();
        IndexCommonParam common_param;
        common_param.allocator_ = allocator;
        common_param.metric_ = MetricType::METRIC_TYPE_IP;

        constexpr int64_t kDay = SINDI_SECONDS_PER_DAY;
        constexpr size_t kDay0Docs = 1434;
        constexpr size_t kTotalDocs = kDay0Docs + 3;
        uint32_t term = 1;
        uint32_t min_term = 2;
        std::vector<float> vals(kTotalDocs, 10.0F);
        std::vector<int64_t> labels(kTotalDocs);
        std::vector<int64_t> timestamps(kTotalDocs, 0);
        std::vector<SparseVector> vecs(kTotalDocs);
        for (size_t i = 0; i < kDay0Docs; ++i) {
            labels[i] = static_cast<int64_t>(i);
            vecs[i] = SparseVector{1, &term, &vals[i]};
        }
        // Anchor the SQ8 quantization floor below 0.5F so low-impact docs quantize to non-zero codes
        vals[kDay0Docs] = 0.01F;
        labels[kDay0Docs] = 9990;
        timestamps[kDay0Docs] = 0;
        vecs[kDay0Docs] = SparseVector{1, &min_term, &vals[kDay0Docs]};

        // Two low-impact docs on day 10: at least doc 9999 sits in tail group 1 (peak 0.5F << 5.0F)
        vals[kDay0Docs + 1] = 1.0F;
        labels[kDay0Docs + 1] = 9998;
        timestamps[kDay0Docs + 1] = 10 * kDay + 1;
        vecs[kDay0Docs + 1] = SparseVector{1, &term, &vals[kDay0Docs + 1]};

        vals[kDay0Docs + 2] = 0.5F;
        labels[kDay0Docs + 2] = 9999;
        timestamps[kDay0Docs + 2] = 10 * kDay + 2;
        vecs[kDay0Docs + 2] = SparseVector{1, &term, &vals[kDay0Docs + 2]};

        auto base = Dataset::Make()
                        ->NumElements(kTotalDocs)
                        ->SparseVectors(vecs.data())
                        ->Ids(labels.data())
                        ->Int64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME, timestamps.data())
                        ->Owner(false);

        auto terms_path = dir.GenerateRandomFile(true);
        auto param = std::make_shared<SINDIV2Parameter>();
        param->term_id_limit = 16;
        param->window_size = 10000;
        param->use_quantization = true;
        param->sparse_value_quant_type = SparseValueQuantizationType::SQ8;
        param->use_reorder = false;
        param->skeleton_ratio = 0.05F;
        param->tail_group_cap_bytes = 4096;
        param->term_io_parameter = IOParameter::GetIOParameterByJson(
            JsonType::Parse(fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})", terms_path)));
        param->rerank_io_parameter =
            IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"block_memory_io"})"));

        SINDIV2 build_index(param, common_param);
        REQUIRE(build_index.Build(base).empty());
        std::stringstream ss;
        IOStreamWriter writer(ss);
        build_index.Serialize(writer);
        ss.seekg(0, std::ios::beg);

        SINDIV2 disk_index(param, common_param);
        disk_index.Deserialize(ss);

        float qval = 1.0F;
        SparseVector qv{1, &term, &qval};
        int64_t qday = 10 * kDay + 100;
        auto qds = Dataset::Make()
                       ->NumElements(1)
                       ->SparseVectors(&qv)
                       ->Int64Metadata(SINDI_PUBLISH_TIME_METADATA_NAME, &qday)
                       ->Owner(false);
        const std::string aggressive_params =
            R"({"sindi_v2":{"n_candidate":10,"skeleton_anchor_lambda":0.5,)"
            R"("tail_io_budget_bytes":4096}})";

        auto knn_res = disk_index.KnnSearch(qds, 2, aggressive_params, nullptr);
        REQUIRE(knn_res->GetDim() == 2);
        std::unordered_set<int64_t> knn_ids(knn_res->GetIds(),
                                            knn_res->GetIds() + knn_res->GetDim());
        REQUIRE(knn_ids.count(9998) == 1);
        REQUIRE(knn_ids.count(9999) == 1);

        SearchRequest req;
        req.mode_ = SearchMode::KNN_SEARCH;
        req.query_ = qds;
        req.topk_ = 2;
        req.params_str_ = aggressive_params;
        auto req_res = disk_index.SearchWithRequest(req);
        REQUIRE(req_res->GetDim() == 2);
        std::unordered_set<int64_t> req_ids(req_res->GetIds(),
                                            req_res->GetIds() + req_res->GetDim());
        REQUIRE(req_ids.count(9998) == 1);
        REQUIRE(req_ids.count(9999) == 1);
    }
}

TEST_CASE("SINDIV2 skeleton round-trips a 64 KiB group at the uint16 length boundary",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    // After retaining 5%, 22,992 postings leave a run of 21,843. Its header,
    // payload and padding would occupy exactly 65,536 logical bytes.
    const auto count = GENERATE(22991U, 22992U, 22993U);
    CAPTURE(count);
    fixtures::TempDir dir("skeleton_sindi_64k");
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto* alloc = common.allocator_.get();
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(
        fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})", dir.GenerateRandomFile())));
    std::vector<uint16_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<uint8_t> codes(count, 125);
    std::stringstream stream;
    IOStreamWriter writer(stream);
    sindi_skeleton_utils::BuildAndSerializeSkeletonTailLayout(
        writer, 1, 1, 50000, 0.05F, 65536, {{0, 0, {ids.data(), codes.data(), count}}});

    stream.seekg(0);
    IOStreamReader reader(stream);
    auto cell = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
        1, alloc, std::make_shared<QuantizationParams>(), 50000, io, common);
    cell->DeserializeTermLayout(reader, 1, count);
    uint32_t term = 0;
    float weight = 1.0F;
    SparseVector query{1, &term, &weight};
    SINDIV2SearchParameter params;
    params.skeleton_anchor_lambda = 0.0F;
    auto computer = std::make_shared<SparseTermComputer>(query, params, alloc);
    Vector<uint32_t> terms(alloc);
    terms.push_back(term);
    SindiQueryContext ctx(alloc);
    cell->PrepareQueryContext(computer, terms, params, ctx, alloc);
    std::vector<float> scores(count, 0.0F);
    cell->QueryWindow(scores.data(), 0, computer, false, ctx);
    REQUIRE(std::count(scores.begin(), scores.end(), -125.0F) == count);
}

namespace {

IndexPtr
BuildDiskIndex(const DatasetPtr& base, const std::string& path, float ratio, bool reorder) {
    const auto params = fmt::format(
        R"({{"dtype":"sparse","metric_type":"ip","index_param":{{
            "term_id_limit":64,"window_size":10000,"remap_term_ids":false,
            "use_quantization":true,"use_reorder":{},"skeleton_ratio":{},
            "term_io":{{"type":"buffer_io","file_path":"{}"}}
        }}}})",
        reorder,
        ratio,
        path);
    auto index = Factory::CreateIndex("sindi_v2", params).value();
    REQUIRE(index->Build(base).has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    stream.seekg(0);
    auto loaded = Factory::CreateIndex("sindi_v2", params).value();
    REQUIRE(loaded->Deserialize(stream).has_value());
    return loaded;
}

}  // namespace

TEST_CASE("SINDIV2 signed queries retain negative tail contributions even with a page budget",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    fixtures::TempDir dir("skeleton_sindi_signed");
    const bool reorder = GENERATE(false, true);
    CAPTURE(reorder);
    uint32_t terms[] = {1, 2, 3, 4};
    float values[] = {10, 9, 10, 9, 10, 6, 0.01F};
    int64_t ids[] = {100, 101, 102, 103};
    // Term 2 is in the tail for 100. Omitting its penalty changes the winner to 100.
    SparseVector docs[] = {{3, terms, values},
                           {2, terms, values + 3},
                           {1, terms, values + 5},
                           {1, terms + 3, values + 6}};
    auto base = Dataset::Make()->NumElements(4)->Ids(ids)->SparseVectors(docs)->Owner(false);
    auto ordinary = BuildDiskIndex(base, dir.GenerateRandomFile(), 0.0F, reorder);
    auto skeleton = BuildDiskIndex(base, dir.GenerateRandomFile(), 0.05F, reorder);
    float weights[] = {1.0F, -0.8F};
    SparseVector q{2, terms, weights};
    auto query = Dataset::Make()->NumElements(1)->SparseVectors(&q)->Owner(false);
    auto ref = ordinary->KnnSearch(query, 3, R"({"sindi_v2":{"n_candidate":10}})").value();
    REQUIRE(ref->GetDim() == 3);
    REQUIRE(ref->GetIds()[0] == 102);
    // Each term has a separate page. A single-page cap cannot cover both tails.
    for (
        const auto* params :
        {R"({"sindi_v2":{"n_candidate":10,"skeleton_anchor_lambda":0}})",
         R"({"sindi_v2":{"n_candidate":10,"skeleton_anchor_lambda":0.5,"tail_io_budget_bytes":4096}})",
         R"({"sindi_v2":{"n_candidate":10,"skeleton_anchor_lambda":100,"skeleton_probe_terms":1}})"}) {
        CAPTURE(params);
        auto result = skeleton->KnnSearch(query, 3, params).value();
        REQUIRE(result->GetDim() == ref->GetDim());
        for (int64_t i = 0; i < ref->GetDim(); ++i) {
            REQUIRE(result->GetIds()[i] == ref->GetIds()[i]);
            REQUIRE(result->GetDistances()[i] == ref->GetDistances()[i]);
        }
    }
    auto batch = skeleton->CalcDistancesById(query, ids, 3, false).value();
    REQUIRE(batch->GetDim() == 3);
    for (int i = 0; i < 3; ++i) {
        const auto expected = ordinary->CalcDistanceById(query, ids[i], false).value();
        REQUIRE(skeleton->CalcDistanceById(query, ids[i], false).value() == expected);
        REQUIRE(batch->GetDistances()[i] == expected);
    }

    // On doc 100, two skeleton contributions cancel around a smaller tail contribution.
    // Scanning the entire skeleton first would change the rounding of the SQ8 score.
    float cancellation[] = {1.0F, 0.1F, -1.0F};
    SparseVector mixed{3, terms, cancellation};
    auto mixed_query = Dataset::Make()->NumElements(1)->SparseVectors(&mixed)->Owner(false);
    const auto* search = R"({"sindi_v2":{"n_candidate":10}})";
    auto expected = ordinary->KnnSearch(mixed_query, 3, search).value();
    auto actual = skeleton->KnnSearch(mixed_query, 3, search).value();
    REQUIRE(expected->GetDim() == 3);
    REQUIRE(actual->GetDim() == expected->GetDim());
    for (int64_t i = 0; i < expected->GetDim(); ++i) {
        REQUIRE(actual->GetIds()[i] == expected->GetIds()[i]);
        REQUIRE(actual->GetDistances()[i] == expected->GetDistances()[i]);
    }
}

TEST_CASE("SINDIV2 skeleton rejects per-window search pruning even without tail groups",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    fixtures::TempDir dir("skeleton_sindi_pruning");
    uint32_t term = 1;
    float weight = 1.0F;
    int64_t id = 100;
    SparseVector vec{1, &term, &weight};
    auto base = Dataset::Make()->NumElements(1)->Ids(&id)->SparseVectors(&vec)->Owner(false);
    auto skeleton = BuildDiskIndex(base, dir.GenerateRandomFile(), 0.05F, false);
    for (const auto* params : {R"({"sindi_v2":{"term_prune_ratio":0.1}})",
                               R"({"sindi_v2":{"term_retain_threshold":1}})"}) {
        CAPTURE(params);
        const auto result = skeleton->KnnSearch(base, 1, params);
        REQUIRE_FALSE(result.has_value());
        REQUIRE(result.error().type == ErrorType::INVALID_ARGUMENT);
        REQUIRE_THAT(result.error().message,
                     Catch::Matchers::ContainsSubstring("skeleton_anchor_lambda"));
        REQUIRE_THAT(result.error().message,
                     Catch::Matchers::ContainsSubstring("tail_io_budget_bytes"));
    }
}

TEST_CASE("SINDIV2 batch distances read each full skeleton tail once across windows",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    fixtures::TempDir dir("skeleton_sindi_distances");
    constexpr uint32_t n = 13000;
    uint32_t terms[] = {1, 2};
    std::vector<int64_t> labels(n);
    std::iota(labels.begin(), labels.end(), 0);
    std::vector<float> values(2 * n);
    std::vector<SparseVector> docs(n);
    for (uint32_t i = 0; i < n; ++i) {
        values[2 * i] = 10.0F - static_cast<float>(i % 10000) / 1200.0F;
        values[2 * i + 1] = i == 0 ? 10.0F : 1.0F + static_cast<float>(i % 10000) / 1200.0F;
        docs[i] = {2, terms, values.data() + 2 * i};
    }
    auto base = Dataset::Make()
                    ->NumElements(n)
                    ->Ids(labels.data())
                    ->SparseVectors(docs.data())
                    ->Owner(false);
    auto params = [](const std::string& io) {
        return fmt::format(R"({{"dtype":"sparse","metric_type":"ip","index_param":{{
            "term_id_limit":64,"window_size":10000,"remap_term_ids":false,
            "use_quantization":true,"use_reorder":false,"skeleton_ratio":0.05,
            "tail_group_cap_bytes":4096,"term_io":{} }}}})",
                           io);
    };
    auto index =
        Factory::CreateIndex("sindi_v2",
                             params(fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})",
                                                dir.GenerateRandomFile())))
            .value();
    REQUIRE(index->Build(base).has_value());
    std::stringstream stream;
    REQUIRE(index->Serialize(stream).has_value());
    const auto bytes = stream.str();
    std::atomic<uint64_t> reads{0};
    ReaderSet readers;
    readers.Set("sindi_v2",
                Factory::CreateReadFuncReader(
                    [&](uint64_t offset, uint64_t len, void* dst) {
                        ++reads;
                        std::memcpy(dst, bytes.data() + offset, len);
                    },
                    bytes.size()));
    auto loaded = Factory::CreateIndex("sindi_v2", params(R"({"type":"reader_io"})")).value();
    REQUIRE(loaded->Deserialize(readers).has_value());
    int64_t ids[] = {0, 10, 1750, 5300, 9999, 10000, 11999, 12999, 5300};
    float weights[] = {1.0F, -0.8F};
    for (uint32_t len : {2U, 0U}) {
        SparseVector q{len, terms, weights};
        auto query = Dataset::Make()->NumElements(1)->SparseVectors(&q)->Owner(false);
        reads = 0;
        REQUIRE(loaded->CalcDistanceById(query, 0, false).has_value());
        REQUIRE(reads.load() == 0);
        auto batch = loaded->CalcDistancesById(query, ids, std::size(ids), false).value();
        REQUIRE(reads.load() == len);
        for (size_t i = 0; i < std::size(ids); ++i) {
            CAPTURE(len, i);
            REQUIRE(batch->GetDistances()[i] ==
                    loaded->CalcDistanceById(query, ids[i], false).value());
        }
    }
}

TEST_CASE("SINDIV2 skeleton batch rejection matches scalar KNN selection across windows",
          "[ut][SkeletonDiskSindiTermDataCell][SINDIV2]") {
    // An allow-all filter forces the scalar path without changing eligibility.
    struct AllowAll final : Filter {
        bool
        CheckValid(int64_t) const override {
            return true;
        }
    };

    fixtures::TempDir dir("skeleton_sindi_batch");
    IndexCommonParam common;
    common.allocator_ = SafeAllocator::FactoryDefaultAllocator();
    auto* alloc = common.allocator_.get();
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(
        fmt::format(R"({{"type":"buffer_io","file_path":"{}"}})", dir.GenerateRandomFile())));
    auto cell = SkeletonDiskSindiTermDataCellInterface::MakeInstance(
        1, alloc, std::make_shared<QuantizationParams>(), 50000, io, common);

    const auto capacity = GENERATE(1U, 4U, 37U, 400U);
    CAPTURE(capacity);
    InnerSearchParam param;
    param.ef = capacity;
    auto scalar_param = param;
    scalar_param.is_inner_id_allowed = std::make_shared<AllowAll>();
    MaxHeap batch(alloc);
    MaxHeap scalar(alloc);
    uint32_t offset = 0;
    auto compare_window = [&](std::vector<float> scores) {
        const auto size = static_cast<uint32_t>(scores.size());
        CAPTURE(offset, size);
        auto reference = scores;
        REQUIRE_FALSE(cell->InsertHeapByDists(
            scores.data(), size, batch, param, offset, InnerSearchMode::KNN_SEARCH, false));
        REQUIRE_FALSE(cell->InsertHeapByDists(reference.data(),
                                              size,
                                              scalar,
                                              scalar_param,
                                              offset,
                                              InnerSearchMode::KNN_SEARCH,
                                              true));
        REQUIRE(std::all_of(scores.begin(), scores.end(), [](float d) { return d == 0.0F; }));
        REQUIRE(scores == reference);
        auto actual = batch;
        auto expected = scalar;
        REQUIRE(actual.size() == expected.size());
        while (not expected.empty()) {
            REQUIRE(actual.top().second == expected.top().second);
            REQUIRE(std::memcmp(&actual.top().first, &expected.top().first, sizeof(float)) == 0);
            actual.pop();
            expected.pop();
        }
        offset += size;
    };

    if (capacity == 37) {
        for (bool full : {false, true}) {
            for (uint32_t size : {15U, 16U, 17U}) {
                for (uint32_t pos : {0U, 8U, std::min(15U, size - 1)}) {
                    for (float special : {std::nanf(""), INFINITY, -INFINITY, -1.0F}) {
                        CAPTURE(full, pos, special);
                        batch = MaxHeap(alloc);
                        scalar = MaxHeap(alloc);
                        if (full) {
                            compare_window(std::vector<float>(capacity, -1.0F));
                        }
                        std::vector<float> scores(size, -0.5F);
                        scores[pos] = special;
                        compare_window(scores);
                    }
                }
            }
        }
        batch = MaxHeap(alloc);
        scalar = MaxHeap(alloc);
    }

    compare_window({0.0F, -1.0F, 1.0F});
    compare_window(std::vector<float>(capacity, -1.0F));
    REQUIRE(batch.size() == capacity);
    compare_window(std::vector<float>(16, -0.5F));
    compare_window(std::vector<float>(16, -1.0F));
    std::vector<float> mixed(49, 0.0F);
    mixed[15] = -2.0F;
    mixed[16] = -3.0F;
    mixed[48] = -4.0F;
    compare_window(mixed);
    std::mt19937 rng(3817);
    for (uint32_t size : {15U, 16U, 17U, 50000U}) {
        std::vector<float> scores(size);
        for (auto& score : scores) {
            score = 2.0F - static_cast<float>(rng() % 32);
        }
        compare_window(scores);
    }
}
