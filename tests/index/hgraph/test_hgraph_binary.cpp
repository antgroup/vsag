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

// HGraph with bit-packed binary vectors and the Hamming distance.

#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cmath>
#include <cstdint>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <string>
#include <tuple>
#include <vector>

#include "binary_vectors.h"
#include "vsag/vsag.h"

using namespace fixtures::binary;

TEST_CASE("Binary HGraph build, add, remove, search and serialization", "[ft][binary][hgraph]") {
    const int64_t dim = GENERATE(65, 256);
    const int64_t count = 4000;
    const int64_t k = 10;
    auto data = make_data(dim, count, 2872 + static_cast<uint64_t>(dim), 64, 0.12);
    nlohmann::json index_param;
    index_param["max_degree"] = 32;
    index_param["ef_construction"] = 200;
    index_param["support_force_remove"] = true;
    index_param["use_reverse_edges"] = true;  // force removal repairs in-edges through them
    index_param["build_thread_count"] = 4;
    const auto parameters = create_parameters(dim, index_param);
    auto index = create_index("hgraph", parameters);
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_METRIC_TYPE_HAMMING));
    REQUIRE(index->Build(base_dataset(data, 0, count / 2)).has_value());
    REQUIRE(index->Add(base_dataset(data, count / 2, count)).has_value());
    REQUIRE(index->GetNumElements() == count);

    std::set<int64_t> removed;
    for (int64_t i = 5; i < count; i += 23) {
        REQUIRE(index->Remove(data.ids[i], vsag::RemoveMode::FORCE_REMOVE).has_value());
        removed.insert(data.ids[i]);
    }

    auto restored = serialize_round_trip(index, "hgraph", parameters);
    REQUIRE(restored->GetNumElements() == count - static_cast<int64_t>(removed.size()));
    for (int64_t i = 11; i < count; i += 31) {
        if (removed.insert(data.ids[i]).second) {
            REQUIRE(index->Remove(data.ids[i]).has_value());
            REQUIRE(restored->Remove(data.ids[i]).has_value());
        }
    }
    const auto search_parameters = R"({"hgraph": {"ef_search": 200}})";
    std::mt19937_64 rng(dim);
    std::vector<uint8_t> query(row_bytes(dim));
    for (const auto& candidate : {index, restored}) {
        double hits = 0;
        double total = 0;
        double pathseer_hits = 0;
        for (int q = 0; q < 50; ++q) {
            // Queries perturb stored vectors so that close neighbors exist.
            const auto* row = data.row(static_cast<int64_t>(rng() % count));
            for (uint64_t b = 0; b < row_bytes(dim); ++b) {
                query[b] =
                    static_cast<uint8_t>(row[b] ^ ((rng() % 7 == 0) ? (1U << (rng() % 8)) : 0U));
            }
            const auto exact = exact_distances(data, query.data(), removed);
            const float kth = kth_distance(exact, k);
            auto knn = candidate->KnnSearch(query_dataset(query.data(), dim), k, search_parameters);
            REQUIRE(knn.has_value());
            const auto& result = knn.value();
            REQUIRE(result->GetDim() == k);
            for (int64_t r = 0; r < result->GetDim(); ++r) {
                const auto id = result->GetIds()[r];
                REQUIRE(removed.count(id) == 0);
                // Graph search is approximate, but every reported distance is exact.
                REQUIRE(result->GetDistances()[r] == exact.at(id));
                // Ties are common with integer distances: any id within the exact k-th
                // distance counts as a true neighbor.
                hits += result->GetDistances()[r] <= kth ? 1 : 0;
            }
            total += static_cast<double>(k);

            auto exclude_odd = [](int64_t id) { return id % 2 != 0; };
            auto filtered = candidate->KnnSearch(
                query_dataset(query.data(), dim), k, search_parameters, exclude_odd);
            REQUIRE(filtered.has_value());
            for (int64_t r = 0; r < filtered.value()->GetDim(); ++r) {
                const auto id = filtered.value()->GetIds()[r];
                REQUIRE(id % 2 == 0);
                REQUIRE(filtered.value()->GetDistances()[r] == exact.at(id));
            }

            // brute_force_threshold 1.0 makes the filtered search scan the binary codes of the
            // kept ids (the streamed scan of #3256), so the result is the exact top k of the even
            // ids that are not removed.
            std::set<int64_t> excluded = removed;
            for (int64_t i = 0; i < count; ++i) {
                if (data.ids[i] % 2 != 0) {
                    excluded.insert(data.ids[i]);
                }
            }
            auto scanned = candidate->KnnSearch(
                query_dataset(query.data(), dim),
                k,
                R"({"hgraph": {"ef_search": 200, "brute_force_threshold": 1.0}})",
                exclude_odd);
            REQUIRE(scanned.has_value());
            const auto kept = exact_distances(data, query.data(), excluded);
            check_exact_knn(scanned.value(), kept, k);

            // PathSeer expands the filtered graph search by two hops and scores the candidates
            // with the binary codes, so it returns kept ids at their exact distances.
            auto traversed =
                candidate->KnnSearch(query_dataset(query.data(), dim),
                                     k,
                                     R"({"hgraph": {"ef_search": 200, "use_pathseer": true}})",
                                     exclude_odd);
            REQUIRE(traversed.has_value());
            REQUIRE(traversed.value()->GetStatistics({"mci_hybrid_route"})[0] == R"("pathseer")");
            const float kept_kth = kth_distance(kept, k);
            for (int64_t r = 0; r < traversed.value()->GetDim(); ++r) {
                const auto id = traversed.value()->GetIds()[r];
                REQUIRE(kept.count(id) == 1);
                REQUIRE(traversed.value()->GetDistances()[r] == kept.at(id));
                pathseer_hits += traversed.value()->GetDistances()[r] <= kept_kth ? 1 : 0;
            }

            auto range =
                candidate->RangeSearch(query_dataset(query.data(), dim), kth, search_parameters);
            REQUIRE(range.has_value());
            for (int64_t r = 0; r < range.value()->GetDim(); ++r) {
                const auto id = range.value()->GetIds()[r];
                REQUIRE(removed.count(id) == 0);
                REQUIRE(range.value()->GetDistances()[r] == exact.at(id));
                REQUIRE(range.value()->GetDistances()[r] <= kth);
            }
        }
        const double recall = hits / total;
        INFO("recall@" << k << " = " << recall);
        REQUIRE(recall >= 0.95);
        const double pathseer_recall = pathseer_hits / total;
        INFO("filtered PathSeer recall@" << k << " = " << pathseer_recall);
        REQUIRE(pathseer_recall >= 0.9);
    }
    for (const auto& candidate : {index, restored}) {
        check_removed_distance(candidate, data, query.data(), removed);
    }

    const auto& probe_id = data.ids[1];
    auto distance = restored->CalcDistanceById(query_dataset(data.row(1), dim), probe_id);
    REQUIRE(distance.has_value());
    REQUIRE(distance.value() == 0.0F);
    std::vector<int64_t> wanted = {data.ids[2], data.ids[count - 1]};
    auto raw = restored->GetRawVectorByIds(wanted.data(), 2);
    REQUIRE(raw.has_value());
    REQUIRE(reference_hamming(raw.value()->GetBinaryVectors(), data.row(2), dim) == 0.0F);
    check_float32_export(restored, dim, wanted, {}, false);  // no store_raw_vector
}

TEST_CASE("Binary HGraph answers batched queries", "[ft][binary][hgraph]") {
    // The rows of a batched query are ceil(dim / 8) bytes apart; dim is no multiple of eight.
    const int64_t dim = 65;
    const int64_t queries = 7;
    const int64_t k = 10;
    auto data = make_data(dim, 1000, 1685);
    auto index = create_index(
        "hgraph", create_parameters(dim, {{"max_degree", 32}, {"ef_construction", 200}}));
    REQUIRE(index->Build(base_dataset(data)).has_value());
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_BATCH_SEARCH));

    vsag::SearchRequest request;
    request.mode_ = vsag::SearchMode::KNN_SEARCH;
    request.topk_ = k;
    request.params_str_ = R"({"hgraph": {"ef_search": 100}})";
    request.query_ = vsag::Dataset::Make();
    request.query_->NumElements(queries)->Dim(dim)->BinaryVectors(data.row(0))->Owner(false);
    auto batch = index->SearchWithRequest(request);
    REQUIRE(batch.has_value());
    REQUIRE(batch.value()->GetNumElements() == queries);
    REQUIRE(batch.value()->GetDim() == k);
    for (int64_t q = 0; q < queries; ++q) {
        const auto exact = exact_distances(data, data.row(q), {});
        request.query_ = query_dataset(data.row(q), dim);
        auto single = index->SearchWithRequest(request);
        REQUIRE(single.has_value());
        REQUIRE(single.value()->GetDim() == k);
        REQUIRE(single.value()->GetDistances()[0] == 0.0F);
        for (int64_t r = 0; r < k; ++r) {
            const auto id = batch.value()->GetIds()[q * k + r];
            REQUIRE(id == single.value()->GetIds()[r]);
            REQUIRE(batch.value()->GetDistances()[q * k + r] == exact.at(id));
            REQUIRE(single.value()->GetDistances()[r] == exact.at(id));
        }
    }
}

TEST_CASE("Binary HGraph merges indexes", "[ft][binary][hgraph]") {
    const int64_t dim = 100;
    const int64_t count = 2000;
    const int64_t k = 10;
    // Uniform bits: Merge rebuilds the graph by neighbor refinement, which does not link separated
    // clusters, whatever the dtype.
    auto data = make_data(dim, count, 755, 1, 0.5);
    const auto parameters = create_parameters(dim, {{"max_degree", 32}, {"ef_construction", 200}});
    std::vector<vsag::MergeUnit> units;
    for (const int64_t begin : {int64_t{0}, count / 2}) {
        auto part = create_index("hgraph", parameters);
        REQUIRE(part->Build(base_dataset(data, begin, begin + count / 2)).has_value());
        units.push_back({part, [](int64_t id) { return std::make_tuple(true, id); }});
    }
    auto merged = create_index("hgraph", parameters);
    REQUIRE(merged->Merge(units).has_value());
    REQUIRE(merged->GetNumElements() == count);

    double hits = 0;
    const int64_t queries = 50;
    for (int64_t q = 0; q < queries; ++q) {
        const auto* query = data.row(q * (count / queries));  // rows of both parts
        const auto exact = exact_distances(data, query, {});
        const float kth = kth_distance(exact, k);
        auto result =
            merged->KnnSearch(query_dataset(query, dim), k, R"({"hgraph": {"ef_search": 200}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == k);
        for (int64_t r = 0; r < k; ++r) {
            const auto id = result.value()->GetIds()[r];
            REQUIRE(result.value()->GetDistances()[r] == exact.at(id));
            hits += result.value()->GetDistances()[r] <= kth ? 1 : 0;
        }
    }
    const double recall = hits / static_cast<double>(queries * k);
    INFO("recall@" << k << " = " << recall);
    REQUIRE(recall >= 0.95);
}

TEST_CASE("Binary HGraph learns from feedback", "[ft][binary][hgraph]") {
    // A sparse graph misses some nearest neighbors. Feedback finds the missed one by an exact scan
    // of the binary codes and links it to the result of the plain search in the conjugate graph,
    // through which the enhanced search then reaches it.
    const int64_t dim = 100;
    const int64_t count = 3000;
    auto data = make_data(dim, count, 304, 64, 0.2);
    auto index = create_index("hgraph",
                              create_parameters(dim,
                                                {{"max_degree", 4},
                                                 {"ef_construction", 8},
                                                 {"build_thread_count", 1},
                                                 {"use_conjugate_graph", true}}));
    REQUIRE(index->Build(base_dataset(data)).has_value());
    const auto* plain = R"({"hgraph": {"ef_search": 20, "use_conjugate_graph_search": false}})";
    const auto* enhanced = R"({"hgraph": {"ef_search": 20, "use_conjugate_graph_search": true}})";
    std::mt19937_64 rng(304);
    std::vector<uint8_t> query(row_bytes(dim));
    const auto nearest_found = [&](const char* parameters) {
        auto result = index->KnnSearch(query_dataset(query.data(), dim), 1, parameters);
        REQUIRE(result.has_value());
        const auto distance = result.value()->GetDistances()[0];
        const auto row = (result.value()->GetIds()[0] - data.ids[0]) / (data.ids[1] - data.ids[0]);
        REQUIRE(distance == reference_hamming(query.data(), data.row(row), dim));
        return distance;
    };
    int64_t missed = 0;
    for (int q = 0; q < 100; ++q) {
        for (auto& value : query) {
            value = static_cast<uint8_t>(rng());
        }
        const float nearest = kth_distance(exact_distances(data, query.data(), {}), 1);
        const float before = nearest_found(plain);
        if (before == nearest) {
            continue;
        }
        ++missed;
        REQUIRE(index->Feedback(query_dataset(query.data(), dim), 1, plain).has_value());
        REQUIRE(nearest_found(enhanced) == nearest);
        REQUIRE(nearest_found(plain) == before);
    }
    REQUIRE(missed > 0);
}

TEST_CASE("Binary HGraph statistics and search analysis", "[ft][binary][hgraph]") {
    const bool reorder = GENERATE(false, true);
    INFO("use_reorder=" << reorder);
    const int64_t dim = 100;
    const int64_t count = 1500;
    auto data = make_data(dim, count, 404);
    nlohmann::json index_param = {{"max_degree", 16}, {"ef_construction", 100}};
    if (reorder) {
        index_param["use_reorder"] = true;  // precise codes are binary as well
    }
    auto index = create_index("hgraph", create_parameters(dim, index_param));
    REQUIRE(index->Build(base_dataset(data)).has_value());

    // Base-sample statistics search with the stored packed rows as queries. The ten samples are
    // random and Hamming distances often tie at the 100th neighbor, so recall is only bounded.
    std::string stats;
    REQUIRE_NOTHROW(stats = index->GetStats());
    const auto parsed = nlohmann::json::parse(stats);
    REQUIRE(parsed["total_count"].get<int64_t>() == count);
    REQUIRE(parsed["recall_base"].get<double>() >= 0.8);
    // Base and precise codes hold the same bits, so their distances agree exactly.
    REQUIRE(parsed["quantization_bias_ratio"].get<double>() == 0.0);
    REQUIRE(parsed["quantization_inversion_count_rate"].get<double>() == 0.0);
    // The codes keep the input bits, so the statistics use an exact reference.
    REQUIRE(parsed["_analysis"]["reference"].get<std::string>() == "exact");

    // Search analysis with binary queries in a Dataset. The queries are base rows whose 10th and
    // 11th nearest distances differ, so each exact top 10 is unique and recall does not depend on
    // how ties are broken. The mean ground-truth distance is checked exactly.
    const int64_t topk = 10;
    const uint64_t queries = 8;
    std::vector<uint8_t> query_rows;
    double expected_avg_distance = 0.0;
    std::vector<float> distances(static_cast<uint64_t>(count));
    for (int64_t row = 0; row < count and query_rows.size() < queries * row_bytes(dim); ++row) {
        for (int64_t other = 0; other < count; ++other) {
            distances[static_cast<uint64_t>(other)] =
                reference_hamming(data.row(row), data.row(other), dim);
        }
        std::partial_sort(distances.begin(), distances.begin() + topk + 1, distances.end());
        if (distances[topk - 1] == distances[topk]) {
            continue;
        }
        query_rows.insert(query_rows.end(), data.row(row), data.row(row) + row_bytes(dim));
        for (int64_t i = 0; i < topk; ++i) {
            expected_avg_distance += distances[static_cast<uint64_t>(i)];
        }
    }
    REQUIRE(query_rows.size() == queries * row_bytes(dim));
    expected_avg_distance /= static_cast<double>(queries) * static_cast<double>(topk);

    vsag::SearchRequest request;
    request.query_ = vsag::Dataset::Make();
    request.query_->NumElements(static_cast<int64_t>(queries))
        ->Dim(dim)
        ->BinaryVectors(query_rows.data())
        ->Owner(false);
    request.topk_ = topk;
    request.params_str_ = R"({"hgraph": {"ef_search": 100}})";
    std::string analysis;
    REQUIRE_NOTHROW(analysis = index->AnalyzeIndexBySearch(request));
    const auto parsed_analysis = nlohmann::json::parse(analysis);
    const auto avg_distance = parsed_analysis["avg_distance_query"].get<double>();
    REQUIRE(std::abs(avg_distance - expected_avg_distance) < 1e-4);
    REQUIRE(parsed_analysis["recall_query"].get<double>() >= 0.9);
    REQUIRE(parsed_analysis["quantization_bias_ratio_query"].get<double>() == 0.0);
    REQUIRE(parsed_analysis["_analysis"]["reference"].get<std::string>() == "exact");

    // A base file holds float32 rows, which cannot stand in for the packed bits: the analysis
    // reports base_path as skipped, never opens it and keeps its exact reference from the codes.
    // Missed-recall attribution still runs, from that reference; the codes are lossless, so it
    // never blames quantization.
    request.params_str_ = R"({"hgraph": {"ef_search": 100},
        "analyze": {"base_path": "/nonexistent/base.fbin", "missed_recall": {"enable": true}}})";
    std::string skipped;
    REQUIRE_NOTHROW(skipped = index->AnalyzeIndexBySearch(request));
    const auto parsed_skipped = nlohmann::json::parse(skipped);
    REQUIRE(parsed_skipped["_analysis"]["skipped"].contains("base_path"));
    REQUIRE_FALSE(parsed_skipped["_analysis"]["skipped"].contains("missed_recall"));
    REQUIRE(parsed_skipped["_analysis"]["reference"].get<std::string>() == "exact");
    REQUIRE(std::abs(parsed_skipped["avg_distance_query"].get<double>() - expected_avg_distance) <
            1e-4);
    REQUIRE(parsed_skipped.contains("missed_recall"));
    const auto& missed = parsed_skipped["missed_recall"];
    REQUIRE(missed["reference"]["type"].get<std::string>() == "exact");
    REQUIRE(missed["reference"]["source"].get<std::string>() == "index");
    REQUIRE(missed["queries_analyzed"].get<uint64_t>() == queries);
    const auto expected_total = queries * static_cast<uint64_t>(topk);
    REQUIRE(missed["expected_total"].get<uint64_t>() == expected_total);
    // Hits and misses follow the measured search behind recall_query.
    const auto missed_total = missed["missed_total"].get<uint64_t>();
    REQUIRE(std::abs(static_cast<double>(expected_total - missed_total) /
                         static_cast<double>(expected_total) -
                     parsed_skipped["recall_query"].get<double>()) < 1e-4);
    uint64_t attributed = 0;
    for (const auto& cause : missed["summary"].items()) {
        attributed += cause.value()["count"].get<uint64_t>();
    }
    REQUIRE(attributed == missed_total);
    REQUIRE_FALSE(missed["quantization"]["evaluated"].get<bool>());
    REQUIRE(missed["quantization"]["contributor_count"].get<uint64_t>() == 0);
    if (reorder) {
        // The precise codes are binary as well, so they are a lossless copy, but so are the
        // codes the search ranks with.
        REQUIRE(missed["quantization"]["reason"].get<std::string>() ==
                "the search codes are lossless");
    }
}

TEST_CASE("Binary HGraph pages results with an iterator", "[ft][binary][hgraph]") {
    // Each iterator call continues the previous one. With an ef_search that covers the whole
    // index, the pages return the nearest neighbors in order and never repeat an id.
    const int64_t dim = 65;
    const int64_t page = 5;
    const int64_t pages = 4;
    auto data = make_data(dim, 1000, 3291);
    auto index = create_index(
        "hgraph", create_parameters(dim, {{"max_degree", 32}, {"ef_construction", 200}}));
    REQUIRE(index->Build(base_dataset(data)).has_value());
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_KNN_ITERATOR_FILTER_SEARCH));

    const std::string search = R"({"hgraph": {"ef_search": 1000}})";
    for (const int64_t q : {0, 17, 501}) {
        const auto query = query_dataset(data.row(q), dim);
        const auto exact = exact_distances(data, data.row(q), {});
        vsag::IteratorContext* context = nullptr;
        std::set<int64_t> seen;
        std::vector<float> distances;
        for (int64_t p = 0; p < pages; ++p) {
            auto result = index->KnnSearch(
                query, page, search, vsag::FilterPtr(nullptr), context, p + 1 == pages);
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == page);
            for (int64_t r = 0; r < page; ++r) {
                const auto id = result.value()->GetIds()[r];
                REQUIRE(seen.insert(id).second);
                REQUIRE(result.value()->GetDistances()[r] == exact.at(id));
                distances.push_back(result.value()->GetDistances()[r]);
            }
        }
        delete context;
        // Ties are frequent among integer distances, so compare distances rather than ids.
        std::vector<float> nearest;
        for (const auto& [id, distance] : exact) {
            nearest.push_back(distance);
        }
        std::sort(nearest.begin(), nearest.end());
        nearest.resize(page * pages);
        REQUIRE(distances == nearest);
    }
}

TEST_CASE("Binary HGraph continues a search session", "[ft][binary][hgraph]") {
    // Each Next continues the previous one. With an ef_search that covers the whole index, the
    // batches return the nearest neighbors in order and never repeat an id.
    const int64_t dim = 65;
    const int64_t batch = 5;
    const int64_t batches = 4;
    auto data = make_data(dim, 1000, 3756);
    auto index = create_index(
        "hgraph", create_parameters(dim, {{"max_degree", 32}, {"ef_construction", 200}}));
    REQUIRE(index->Build(base_dataset(data)).has_value());
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_CONTINUE_SEARCH_SESSION));

    const std::string search = R"({"hgraph": {"ef_search": 1000}})";
    for (const int64_t q : {0, 17, 501}) {
        const auto exact = exact_distances(data, data.row(q), {});
        auto opened = index->OpenSearchSession(query_dataset(data.row(q), dim), batch, search);
        REQUIRE(opened.has_value());
        auto& session = opened.value();
        std::set<int64_t> seen;
        std::vector<float> distances;
        for (int64_t b = 0; b < batches; ++b) {
            REQUIRE(session->HasMore());
            auto result = session->Next(static_cast<uint64_t>(batch));
            REQUIRE(result.has_value());
            REQUIRE(result.value()->GetDim() == batch);
            for (int64_t r = 0; r < batch; ++r) {
                const auto id = result.value()->GetIds()[r];
                REQUIRE(seen.insert(id).second);
                REQUIRE(result.value()->GetDistances()[r] == exact.at(id));
                distances.push_back(result.value()->GetDistances()[r]);
            }
        }
        session->Close();
        REQUIRE_FALSE(session->HasMore());
        // Ties are frequent among integer distances, so compare distances rather than ids.
        std::vector<float> nearest;
        for (const auto& [id, distance] : exact) {
            nearest.push_back(distance);
        }
        std::sort(nearest.begin(), nearest.end());
        nearest.resize(batch * batches);
        REQUIRE(distances == nearest);
    }
}
