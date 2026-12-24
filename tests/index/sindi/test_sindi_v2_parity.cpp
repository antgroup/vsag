// Copyright 2024-present the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <vsag/vsag.h>

#include <catch2/catch_test_macros.hpp>
#include <cstring>
#include <future>
#include <sstream>

#include "framework/test_reader.h"
#include "json_types.h"

namespace {
using namespace vsag;

struct SparseFixture {
    int64_t ids[3]{10, 20, 30};
    uint32_t terms[2]{1, 3};
    float weights[6]{0.8F, 0.01F, 0.801F, 0.01F, 1.F, 0.01F};
    SparseVector docs[3]{{2, terms, weights}, {2, terms, weights + 2}, {2, terms, weights + 4}};
    DatasetPtr base = Dataset::Make()->NumElements(3)->Ids(ids)->SparseVectors(docs)->Owner(false);
    DatasetPtr query = Dataset::Make()->NumElements(1)->SparseVectors(docs + 2)->Owner(false);
    std::string search = R"({"sindi":{"n_candidate":5}})";

    IndexPtr
    make(const std::string& name = "sindi_v2",
         std::string options = "",
         std::string io = "memory_io") const {
        std::string config = R"({"dtype":"sparse","metric_type":"ip","dim":128,"index_param":{
            "term_id_limit":100,"window_size":10000,"doc_prune_ratio":0.2)";
        if (name == "sindi_v2") {
            config += R"(,"term_io":{"type":")" + io + R"("})";
        }
        return Factory::CreateIndex(name, config + options + "}}").value();
    }
};

TEST_CASE_METHOD(SparseFixture, "SINDIV2 parity pruned SQ8 candidates", "[ft][sindi_v2]") {
    for (bool reorder : {true, false}) {
        for (bool immutable : {true, false}) {
            std::string options = R"(,"use_quantization":"sq8","use_reorder":)";
            options += reorder ? "true" : "false";
            options += immutable ? R"(,"immutable":true)" : "";
            for (auto name : {"sindi", "sindi_v2"}) {
                CAPTURE(name, reorder, immutable);
                auto index = make(name, options);
                REQUIRE(index->Build(base).value().empty());
                auto result = index->KnnSearch(query, 3, search).value();
                REQUIRE(result->GetDim() == 3);
                REQUIRE(result->GetIds()[0] == 30);
            }
        }
    }
}

TEST_CASE_METHOD(SparseFixture, "SINDIV2 parity removal and analysis", "[ft][sindi_v2]") {
    auto index = make("sindi_v2", R"(,"use_reorder":true)");
    REQUIRE(index->Build(base).value().empty());
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_DELETE_BY_ID));
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_ADD_CONCURRENT));
    REQUIRE(index->CheckFeature(IndexFeature::SUPPORT_UPDATE_ID_CONCURRENT));
    REQUIRE(index->UpdateVector(30, query).value());
    REQUIRE_FALSE(index->UpdateVector(20, query).value());
    REQUIRE(index->UpdateId(30, 31).value());
    REQUIRE_FALSE(index->Remove(31, RemoveMode::FORCE_REMOVE).has_value());
    REQUIRE(index->Remove(std::vector<int64_t>{31, 31, 99}).value() == 1);
    REQUIRE(index->Remove(31).value() == 0);
    auto check = [&](const IndexPtr& candidate) {
        REQUIRE(candidate->GetNumberRemoved() == 1);
        REQUIRE(candidate->GetNumElements() == 2);
        REQUIRE_FALSE(candidate->CheckIdExist(31));
        auto knn = candidate->KnnSearch(query, 3, search).value();
        REQUIRE(knn->GetDim() == 2);
        REQUIRE(knn->GetIds()[0] == 20);
        REQUIRE(candidate->RangeSearch(query, 2.F, search).value()->GetDim() == 2);
        auto stats = JsonType::Parse(candidate->GetStats());
        REQUIRE(stats["live_count"].GetInt() == 2);
        REQUIRE(stats["deleted_count"].GetInt() == 1);
        REQUIRE(stats.Contains("posting_length_distribution"));
        SearchRequest request;
        request.query_ = query;
        request.params_str_ = R"({"sindi_v2":{"n_candidate":5}})";
        request.topk_ = 3;
        REQUIRE(candidate->SearchWithRequest(request).value()->GetDim() == 2);
        auto analysis = JsonType::Parse(candidate->AnalyzeIndexBySearch(request));
        REQUIRE(analysis["recall_query"].GetFloat() == 1.F);
        REQUIRE(analysis["postings_scanned"]["posting_count_mean"].GetFloat() == 3.F);
        REQUIRE(analysis["result_count"].GetInt() == 2);
        auto ids = candidate->ExportIDs().value();
        REQUIRE(ids->GetNumElements() == 2);
        REQUIRE(ids->GetIds()[0] == 10);
        REQUIRE(ids->GetIds()[1] == 20);
        request.threshold_ = 0.1995F;
        auto filtered = JsonType::Parse(candidate->AnalyzeIndexBySearch(request));
        REQUIRE(filtered["result_count"].GetInt() == 1);
        REQUIRE(filtered["recall_query"].Contains("skipped_reason"));
        REQUIRE(filtered["_analysis"]["reference"].GetString() == "none");
        request.threshold_.reset();
        request.params_str_ = R"({"sindi_v2":{"n_candidate":5},"threshold":0.1995})";
        auto threshold = JsonType::Parse(candidate->AnalyzeIndexBySearch(request));
        REQUIRE(threshold["result_count"].GetInt() == 1);
        request.params_str_ = search;
        request.mode_ = SearchMode::RANGE_SEARCH;
        request.radius_ = 0.1995F;
        request.topk_ = 0;
        auto range = JsonType::Parse(candidate->AnalyzeIndexBySearch(request));
        REQUIRE(range["result_count"].GetInt() == 1);
        REQUIRE(range["_analysis"]["status"].GetString() == "partial");
        REQUIRE(analysis["_analysis"]["index_type"].GetString() == "sindi_v2");
    };
    check(index);
    check(index->Clone().value());
    auto bytes = index->Serialize().value();
    for (auto io : {"memory_io", "reader_io"}) {
        auto loaded = make("sindi_v2", R"(,"use_reorder":true)", io);
        REQUIRE(loaded->Deserialize(bytes).has_value());
        check(loaded);
    }
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    check(Index::Load(stream).value());
}

TEST_CASE_METHOD(SparseFixture, "SINDIV2 parity legacy migration", "[ft][sindi_v2]") {
    for (auto options : {R"(,"use_reorder":true,"remap_term_ids":true)",
                         R"(,"use_reorder":false,"immutable":true,"use_quantization":true)"}) {
        auto old = make("sindi", options);
        REQUIRE(old->Build(base).value().empty());
        auto original = old->KnnSearch(query, 3, search).value();
        auto check = [&](const IndexPtr& loaded) {
            REQUIRE(loaded->GetIndexType() == IndexType::SINDI_V2);
            auto result = loaded->KnnSearch(query, 3, search).value();
            REQUIRE(result->GetDim() == original->GetDim());
            for (int64_t i = 0; i < result->GetDim(); ++i) {
                REQUIRE(result->GetIds()[i] == original->GetIds()[i]);
                REQUIRE(result->GetDistances()[i] == original->GetDistances()[i]);
            }
            REQUIRE(loaded->Serialize().value().Contains("sindi_v2"));
        };
        auto migrated = make("sindi_v2", options);
        REQUIRE(migrated->Deserialize(old->Serialize().value()).has_value());
        check(migrated);
        auto binary = old->Serialize().value();
        ReaderSet readers;
        readers.Set("sindi", std::make_shared<fixtures::TestReader>(binary.Get("sindi")));
        auto from_reader = make("sindi_v2", options);
        REQUIRE(from_reader->Deserialize(readers).has_value());
        check(from_reader);
        std::stringstream file;
        REQUIRE(old->Serialize(file).has_value());
        auto from_file = make("sindi_v2", options);
        REQUIRE(from_file->Deserialize(file).has_value());
        check(from_file);
        auto incompatible = make("sindi_v2");
        REQUIRE_FALSE(incompatible->Deserialize(binary).has_value());
        auto saved = migrated->Serialize().value();
        auto restored = make("sindi_v2", options);
        REQUIRE(restored->Deserialize(saved).has_value());
        check(restored);
        std::stringstream stream;
        REQUIRE(old->SerializeStreaming(stream).has_value());
        auto streaming = make("sindi_v2", options);
        REQUIRE(streaming->DeserializeStreaming(stream).has_value());
        check(streaming);
    }
}
TEST_CASE_METHOD(SparseFixture, "SINDIV2 parity delete all and reuse labels", "[ft][sindi_v2]") {
    auto index = make();
    REQUIRE(index->Build(base).value().empty());
    REQUIRE(index->Remove(std::vector<int64_t>{10, 20, 30}).value() == 3);
    REQUIRE(index->GetNumElements() == 0);
    REQUIRE(index->KnnSearch(query, 3, search).value()->GetDim() == 0);
    auto serialized = index->Serialize().value();
    auto restored = make();
    REQUIRE(restored->Deserialize(serialized).has_value());
    REQUIRE(restored->GetNumberRemoved() == 3);
    REQUIRE(restored->Add(base).value().empty());
    auto cloned = restored->Clone().value();
    REQUIRE(cloned->GetNumElements() == 3);
    REQUIRE(cloned->GetNumberRemoved() == 3);
    REQUIRE(cloned->CheckIdExist(30));
    REQUIRE(cloned->KnnSearch(query, 6, search).value()->GetDim() == 3);
    REQUIRE(cloned->Remove(30).value() == 1);
    REQUIRE_FALSE(cloned->CheckIdExist(30));
}

TEST_CASE_METHOD(SparseFixture, "SINDIV2 parity analyze rerank references", "[ft][sindi_v2]") {
    for (auto type : {"fp32", "fp16", "dmq8"}) {
        CAPTURE(type);
        std::string options =
            R"(,"immutable":true,"remap_term_ids":true,"use_quantization":true,"use_reorder":true,"rerank_type":")";
        options += type;
        options += '"';
        auto index = make("sindi_v2", options);
        REQUIRE(index->Build(base).value().empty());
        SearchRequest request;
        request.query_ = base;
        request.topk_ = 2;
        request.params_str_ = R"({"sindi_v2":{"n_candidate":3}})";
        auto analysis = JsonType::Parse(index->AnalyzeIndexBySearch(request));
        REQUIRE(analysis["result_count"].GetInt() == 6);
        REQUIRE(analysis["recall_query"].IsNumber());
        REQUIRE(analysis["doc_prune_recall"].IsNumber());
        REQUIRE(analysis["quantization_recall"].IsNumber());
        REQUIRE(analysis["reorder_recall"].Contains("after_reorder_recall_k_at_k"));
        REQUIRE(analysis["_analysis"]["reference"].GetString() ==
                (std::string(type) == "fp32" ? "exact" : "approximate"));
        auto old = make("sindi", options);
        REQUIRE(old->Build(base).value().empty());
        auto migrated = make("sindi_v2", options);
        REQUIRE(migrated->Deserialize(old->Serialize().value()).has_value());
        REQUIRE(migrated->KnnSearch(query, 3, search).value()->GetDim() == 3);
    }
}

TEST_CASE_METHOD(SparseFixture,
                 "SINDIV2 parity concurrent relabel remove and search",
                 "[ft][sindi_v2]") {
    auto index = make("sindi_v2", R"(,"use_reorder":true)");
    REQUIRE(index->Build(base).value().empty());
    auto searcher = std::async(std::launch::async, [&] {
        for (int i = 0; i < 100; ++i) {
            auto res = index->KnnSearch(query, 3, search).value();
            if (res->GetDim() < 2 || res->GetDim() > 3) {
                return false;
            }
        }
        return true;
    });
    for (int i = 0; i < 30; ++i) {
        REQUIRE(index->UpdateId(30, 31).value());
        REQUIRE(index->UpdateVector(31, query).value());
        REQUIRE(index->UpdateId(31, 30).value());
    }
    REQUIRE(index->Remove(10).value() == 1);
    REQUIRE(searcher.get());
    REQUIRE(index->GetNumElements() == 2);
}

TEST_CASE_METHOD(SparseFixture, "SINDIV2 parity historical footerless windows", "[ft][sindi_v2]") {
    // Hand-encode the pre-footer FP32 layout, independently of both current writers.
    std::string raw;
    auto put = [&raw](auto value) {
        raw.append(reinterpret_cast<const char*>(&value), sizeof(value));
    };
    put(uint64_t{2});  // documents
    put(uint32_t{1});  // windows
    put(uint32_t{2});  // term capacity
    put(uint64_t{0});  // term 0 ids
    put(uint64_t{0});  // term 0 weights
    put(uint64_t{2});  // term 1 ids
    put(uint32_t{0});
    put(uint32_t{1});
    put(uint64_t{2});
    put(0.5F);
    put(1.F);
    put(uint64_t{2});  // term sizes
    put(uint32_t{0});
    put(uint32_t{2});
    const auto labels_offset = raw.size();
    put(uint64_t{2});  // labels
    put(int64_t{10});
    put(int64_t{20});

    auto verify = [&](const IndexPtr& index) {
        REQUIRE(index->GetNumElements() == 2);
        auto result = index->KnnSearch(query, 2, search).value();
        REQUIRE(result->GetDim() == 2);
        REQUIRE(result->GetIds()[0] == 20);
        REQUIRE(result->GetDistances()[0] == 0.F);
        REQUIRE(result->GetIds()[1] == 10);
        REQUIRE(result->GetDistances()[1] == 0.5F);
        REQUIRE(index->RangeSearch(query, 0.25F, search).value()->GetDim() == 1);
    };
    Binary image{std::shared_ptr<int8_t[]>(new int8_t[raw.size()]), raw.size()};
    std::memcpy(image.data.get(), raw.data(), raw.size());
    BinarySet bytes;
    bytes.Set("sindi", image);
    ReaderSet readers;
    readers.Set("sindi", std::make_shared<fixtures::TestReader>(image));
    for (auto name : {"sindi", "sindi_v2"}) {
        CAPTURE(name);
        auto binary = make(name);
        REQUIRE(binary->Deserialize(bytes).has_value());
        verify(binary);
        auto reader = make(name);
        REQUIRE(reader->Deserialize(readers).has_value());
        verify(reader);
        std::istringstream file(raw);
        auto direct =
            make(name, R"(,"deserialize_without_buffer":true,"deserialize_without_footer":true)");
        REQUIRE(direct->Deserialize(file).has_value());
        verify(direct);
        std::istringstream truncated(raw.substr(0, raw.size() - 1));
        REQUIRE_FALSE(make(name)->Deserialize(truncated).has_value());
        auto corrupt = raw;
        corrupt.replace(16, 8, 8, static_cast<char>(0xff));
        std::istringstream invalid(corrupt);
        REQUIRE_FALSE(make(name)->Deserialize(invalid).has_value());
        REQUIRE_FALSE(make(name, R"(,"immutable":true)")->Deserialize(bytes).has_value());
    }
    // ec0a7039 serialized per-term scan limits as a second vector before the labels.
    const auto labels = raw.substr(labels_offset);
    raw.resize(labels_offset);
    put(uint64_t{2});
    put(uint32_t{0});
    put(uint32_t{1});
    raw += labels;
    std::istringstream earliest(raw);
    auto scanned = make();
    REQUIRE(scanned->Deserialize(earliest).has_value());
    auto limited = scanned->KnnSearch(query, 2, search).value();
    REQUIRE(limited->GetDim() == 1);
    REQUIRE(limited->GetIds()[0] == 10);
    REQUIRE(limited->GetDistances()[0] == 0.5F);
    raw.resize(labels_offset);
    raw += labels;

    // The original forward store predates the sparse datacell. It ends with its own labels.
    put(int64_t{2});
    for (float weight : {0.875F, 0.25F}) {
        put(uint32_t{1});
        put(uint32_t{1});
        put(weight);
    }
    put(uint64_t{2});
    put(int64_t{10});
    put(int64_t{20});
    std::istringstream rerank(raw);
    auto with_forward = make("sindi_v2", R"(,"use_reorder":true)");
    REQUIRE(with_forward->Deserialize(rerank).has_value());
    auto result = with_forward->KnnSearch(query, 2, search).value();
    REQUIRE(result->GetDim() == 2);
    REQUIRE(result->GetIds()[0] == 10);
    REQUIRE(result->GetDistances()[0] == 0.125F);
    REQUIRE(result->GetIds()[1] == 20);
    REQUIRE(result->GetDistances()[1] == 0.75F);
}

TEST_CASE_METHOD(SparseFixture,
                 "SINDIV2 parity legacy factory upgrades deletions",
                 "[ft][sindi_v2]") {
    auto original = make("sindi");
    REQUIRE(original->Build(base).value().empty());
    REQUIRE(original->Serialize().value().Contains("sindi"));
    std::stringstream legacy;
    REQUIRE(original->SerializeStreaming(legacy).has_value());
    auto loaded = Index::Load(legacy).value();
    REQUIRE(loaded->GetIndexType() == IndexType::SINDI);
    REQUIRE(loaded->Remove(30).value() == 1);
    auto verify = [&](const IndexPtr& index) {
        REQUIRE(index->GetNumElements() == 2);
        REQUIRE(index->GetNumberRemoved() == 1);
        REQUIRE_FALSE(index->CheckIdExist(30));
        REQUIRE(index->KnnSearch(query, 3, search).value()->GetIds()[0] == 20);
        REQUIRE(JsonType::Parse(index->GetStats())["deleted_count"].GetInt() == 1);
    };
    verify(loaded->Clone().value());
    auto upgraded = loaded->Serialize().value();
    REQUIRE(upgraded.Contains("sindi_v2"));
    for (auto name : {"sindi", "sindi_v2"}) {
        auto restored = make(name);
        REQUIRE(restored->Deserialize(upgraded).has_value());
        verify(restored);
        std::stringstream file;
        REQUIRE(loaded->Serialize(file).has_value());
        auto from_file = make(name);
        REQUIRE(from_file->Deserialize(file).has_value());
        verify(from_file);
    }
    std::stringstream streaming;
    REQUIRE(loaded->SerializeStreaming(streaming).has_value());
    auto v2 = Index::Load(streaming).value();
    REQUIRE(v2->GetIndexType() == IndexType::SINDI_V2);
    verify(v2);
}

TEST_CASE_METHOD(SparseFixture, "SINDIV2 parity negative IP distances", "[ft][sindi_v2]") {
    weights[4] = 2.F;
    for (auto name : {"sindi", "sindi_v2"}) {
        CAPTURE(name);
        auto index = make(name);
        REQUIRE(index->Build(base).value().empty());
        auto result = index->RangeSearch(query, -1.F, search).value();
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == 30);
        REQUIRE(result->GetDistances()[0] == -3.F);
        SearchRequest request;
        request.mode_ = SearchMode::RANGE_SEARCH;
        request.query_ = query;
        request.params_str_ = search;
        request.radius_ = -1.F;
        auto via_request = index->SearchWithRequest(request).value();
        REQUIRE(via_request->GetDim() == 1);
        REQUIRE(via_request->GetIds()[0] == 30);
    }
}

}  // namespace
