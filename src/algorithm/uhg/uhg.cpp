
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

#include "uhg.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <nlohmann/json.hpp>
#include <numeric>
#include <optional>
#include <queue>
#include <type_traits>
#include <unordered_set>

#include "algorithm/hgraph/hgraph.h"
#include "algorithm/sindi/sindi.h"
#include "datacell/flatten_datacell_parameter.h"
#include "datacell/sparse_vector_datacell.h"
#include "datacell/sparse_vector_datacell_parameter.h"
#include "index_feature_list.h"
#include "uhg_dense_scoring.h"
#include "uhg_grid_scan.h"
#include "utils/float_utils.h"
#include "utils/search_threshold.h"

namespace vsag {
namespace {
uint64_t
positive_integer(const JsonType& json, const char* key, uint64_t fallback) {
    if (!json.Contains(key)) {
        return fallback;
    }
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(json[key].IsNumberInteger(), std::string(key) + " must be an integer");
    auto value = json[key].GetInt();
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(value > 0 && value <= 1000000, std::string(key) + " must be in [1, 1000000]");
    return static_cast<uint64_t>(value);
}

uint64_t
nonnegative_integer(const JsonType& json, const char* key, uint64_t fallback) {
    if (!json.Contains(key)) {
        return fallback;
    }
    const auto& value = json.GetInnerJson()->at(key);
    const bool valid =
        value.is_number_unsigned() || (value.is_number_integer() && value.get<int64_t>() >= 0);
    CHECK_ARGUMENT(valid, std::string(key) + " must be a non-negative integer");
    return value.get<uint64_t>();
}

double
unit_float(const JsonType& json, const char* key, float fallback, bool full_precision = false) {
    if (!json.Contains(key)) {
        return fallback;
    }
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(json[key].IsNumber(), std::string(key) + " must be a number");
    auto value = full_precision ? json[key].GetInnerJson()->get<double>() : json[key].GetFloat();
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(std::isfinite(value) && value >= 0 && value <= 1,
                   std::string(key) + " must be finite and in [0, 1]");
    return value;
}

std::vector<uint32_t>
read_cng_coefficients(const JsonType& json, const char* key, uint64_t min, uint64_t max) {
    const auto& array = json.GetInnerJson()->at(key);
    CHECK_ARGUMENT(array.is_array() && array.size() >= min && array.size() <= max,
                   std::string("invalid number of coefficients for ") + key);
    std::vector<uint32_t> result;
    result.reserve(array.size());
    for (const auto& entry : array) {
        CHECK_ARGUMENT(entry.is_number(), std::string(key) + " requires numeric coefficients");
        const double r = entry.get<double>();
        CHECK_ARGUMENT(r >= 1 && r < 2, std::string(key) + " coefficients must be in [1, 2)");
        const double scaled = r * uhg_detail::kCngScale;
        const double rounded = std::round(scaled);
        // Allow one last-place rounding from the JSON double and its scaling.
        CHECK_ARGUMENT(std::abs(scaled - rounded) <= 1e-9,
                       std::string(key) + " accepts at most six fractional digits");
        result.push_back(static_cast<uint32_t>(rounded));
    }
    return result;
}

void
write_cng_coefficients(JsonType& json, const char* key, const std::vector<uint32_t>& values) {
    auto& array = (*json.GetInnerJson())[key];
    for (const auto ppm : values) {
        array.push_back(static_cast<double>(ppm) / uhg_detail::kCngScale);
    }
}

std::string
dense_search_parameters(uint64_t beam) {
    JsonType json;
    json["hgraph"]["ef_search"].SetUint64(beam);
    return json.Dump();
}

std::string
sparse_search_parameters(uint64_t count,
                         float query_prune_ratio = 0.0F,
                         uint64_t term_retain_threshold = 0) {
    JsonType json;
    json["sindi"]["n_candidate"].SetUint64(count);
    json["sindi"]["query_prune_ratio"].SetFloat(query_prune_ratio);
    json["sindi"]["term_prune_ratio"].SetFloat(0);
    if (term_retain_threshold != 0) {
        json["sindi"]["term_retain_threshold"].SetUint64(term_retain_threshold);
    }
    return json.Dump();
}

double
sparse_norm(const SparseVector& vector) {
    double squared = 0;
    for (uint32_t i = 0; i < vector.len_; ++i) {
        squared += static_cast<double>(vector.vals_[i]) * vector.vals_[i];
    }
    return std::sqrt(squared);
}

template <typename T>
uint64_t
read_count(StreamReader& reader, uint64_t maximum) {
    uint64_t count = 0;
    StreamReader::ReadObj(reader, count);
    auto cursor = reader.GetCursor();
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(count <= maximum && cursor <= reader.Length() &&
                       count <= (reader.Length() - cursor) / sizeof(T),
                   "invalid UHG serialized vector length");
    return count;
}

template <typename T>
void
read_vector(StreamReader& reader, std::vector<T>& values, uint64_t maximum) {
    const auto count = read_count<T>(reader, maximum);
    values.resize(count);
    if (count > 0) {
        reader.Read(reinterpret_cast<char*>(values.data()), count * sizeof(T));
    }
}

// Component serializers see a cursor starting at zero, just as in a standalone index.
class GuideStreamWriter : public StreamWriter {
public:
    explicit GuideStreamWriter(StreamWriter& parent) : parent_(parent) {
    }
    void
    Write(const char* data, uint64_t size) override {
        parent_.Write(data, size);
        bytes_written_ += size;
    }

private:
    StreamWriter& parent_;
};

void
write_guide(StreamWriter& writer, const InnerIndexPtr& guide) {
    CountingStreamWriter counter;
    guide->Serialize(counter);
    StreamWriter::WriteObj(writer, counter.GetCursor());
    GuideStreamWriter guide_writer(writer);
    guide->Serialize(guide_writer);
}

void
read_guide(StreamReader& reader, const InnerIndexPtr& guide) {
    uint64_t length = 0;
    StreamReader::ReadObj(reader, length);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(
        reader.GetCursor() <= reader.Length() && length <= reader.Length() - reader.GetCursor(),
        "invalid UHG guide length");
    auto begin = reader.GetCursor();
    auto slice = reader.Slice(begin, length);
    guide->Deserialize(slice);
    reader.Seek(begin + length);
}
}  // namespace

namespace uhg_detail {

GridCng8Row
PackGridCng8Row(const GridRngRow& row) {
    GridCng8Row packed;
    packed.nodes.reserve(row.size());
    packed.masks.reserve(row.size());
    for (const auto& edge : row) {
        CHECK_ARGUMENT(edge.mask != 0 && edge.mask <= UINT8_MAX, "invalid UHG 8-slot mask");
        packed.nodes.push_back(edge.node);
        packed.masks.push_back(static_cast<uint8_t>(edge.mask));
    }
    return packed;
}

void
WriteGridCng8Row(StreamWriter& writer, const GridCng8Row& row) {
    CHECK_ARGUMENT(row.nodes.size() == row.masks.size(), "inconsistent UHG 8-slot row");
    StreamWriter::WriteVector(writer, row.nodes);
    if (!row.masks.empty()) {
        writer.Write(reinterpret_cast<const char*>(row.masks.data()), row.masks.size());
    }
}

GridCng8Row
ReadGridCng8Row(StreamReader& reader, uint32_t center, uint32_t count, uint64_t max_candidates) {
    CHECK_ARGUMENT(center < count, "invalid UHG 8-slot center");
    // Validate the combined payload before allocating either array.
    const auto n = read_count<uint8_t[5]>(reader, std::min<uint64_t>(count - 1, max_candidates));
    GridCng8Row row;
    if (n != 0) {
        row.nodes.resize(n);
        row.masks.resize(n);
        reader.Read(reinterpret_cast<char*>(row.nodes.data()), n * sizeof(uint32_t));
        reader.Read(reinterpret_cast<char*>(row.masks.data()), n);
    }
    for (uint64_t i = 0; i < n; ++i) {
        const auto node = row.nodes[i];
        CHECK_ARGUMENT(node < count && node != center && (i == 0 || row.nodes[i - 1] < node),
                       "invalid UHG 8-slot neighbor");
        CHECK_ARGUMENT(row.masks[i] != 0, "invalid UHG 8-slot mask");
    }
    return row;
}

void
WriteGridRngRow(StreamWriter& writer, const GridRngRow& row) {
    static_assert(std::is_trivially_copyable_v<GridRngEdge> &&
                  sizeof(GridRngEdge) == 2 * sizeof(uint32_t) && offsetof(GridRngEdge, node) == 0 &&
                  offsetof(GridRngEdge, mask) == sizeof(uint32_t));
    StreamWriter::WriteVector(writer, row);
}

GridRngRow
ReadGridRngRow(StreamReader& reader, uint32_t center, uint32_t count, uint64_t max_candidates) {
    CHECK_ARGUMENT(center < count, "invalid UHG grid RNG center");
    GridRngRow row;
    read_vector(reader, row, std::min<uint64_t>(count - 1, max_candidates));
    for (uint64_t i = 0; i < row.size(); ++i) {
        const auto& edge = row[i];
        CHECK_ARGUMENT(
            edge.node < count && edge.node != center && (i == 0 || row[i - 1].node < edge.node),
            "invalid UHG grid RNG neighbor");
        CHECK_ARGUMENT(edge.mask != 0 && (edge.mask & ~kGridRngAll) == 0,
                       "invalid UHG grid RNG mask");
    }
    return row;
}

void
WriteExactRngRow(StreamWriter& writer, const RngRow& row) {
    static_assert(std::is_trivially_copyable_v<RngCut> && sizeof(RngCut) == 4 * sizeof(double));
    static_assert(std::is_trivially_copyable_v<RngSpan> && sizeof(RngSpan) == 2 * sizeof(uint32_t));
    StreamWriter::WriteVector(writer, row.cuts);
    StreamWriter::WriteObj(writer, static_cast<uint64_t>(row.edges.size()));
    for (const auto& edge : row.edges) {
        StreamWriter::WriteObj(writer, edge.node);
        StreamWriter::WriteVector(writer, edge.spans);
    }
}

RngRow
ReadExactRngRow(StreamReader& reader, uint32_t center, uint32_t count, uint64_t max_candidates) {
    RngRow row;
    CHECK_ARGUMENT(center < count, "invalid UHG exact RNG center");
    const uint64_t candidates = std::min<uint64_t>(count - 1, max_candidates);
    const uint64_t pairs = candidates > 1 ? candidates * (candidates - 1) / 2 : 0;
    constexpr uint64_t atom_limit = static_cast<uint64_t>(UINT32_MAX) / 2 + 1;
    // A candidate pair supplies three affine comparisons, each with at most one isolated root.
    const auto max_cuts = std::min(atom_limit, 2 + 3 * std::min(pairs, atom_limit));
    const auto cut_count = read_count<RngCut>(reader, max_cuts);
    CHECK_ARGUMENT(cut_count >= 2, "invalid UHG exact RNG cut table");
    // Validate batches before growing the table further. A corrupt count in a large index
    // must not allocate the size of an entire guide before checking the first boundary.
    while (row.cuts.size() < cut_count) {
        const size_t first = row.cuts.size();
        const size_t n = std::min<uint64_t>(256, cut_count - first);
        row.cuts.resize(first + n);
        reader.Read(reinterpret_cast<char*>(row.cuts.data() + first), n * sizeof(RngCut));
        for (size_t i = first; i < first + n; ++i) {
            CHECK_ARGUMENT(ValidRngCut(row.cuts[i]) &&
                               (i == 0 ? CompareRngCuts(row.cuts[i], RngCut{0, 0, 1, 0}) == 0
                                       : CompareRngCuts(row.cuts[i - 1], row.cuts[i]) < 0),
                           "invalid or unsorted UHG exact RNG cut");
        }
    }
    CHECK_ARGUMENT(CompareRngCuts(row.cuts.back(), RngCut{1, 0, 0, 0}) == 0,
                   "UHG exact RNG cuts must cover [0,1]");
    uint64_t degree = 0;
    StreamReader::ReadObj(reader, degree);
    const uint64_t cursor = reader.GetCursor();
    constexpr auto min_edge_bytes = sizeof(uint32_t) + sizeof(uint64_t) + sizeof(RngSpan);
    CHECK_ARGUMENT(degree <= candidates && cursor <= reader.Length() &&
                       degree <= (reader.Length() - cursor) / min_edge_bytes,
                   "invalid UHG exact RNG edge count");
    row.edges.reserve(std::min<uint64_t>(degree, 256));
    const uint64_t last_cell = 2 * static_cast<uint64_t>(row.cuts.size() - 1);
    for (uint64_t j = 0; j < degree; ++j) {
        uint32_t node = 0;
        StreamReader::ReadObj(reader, node);
        CHECK_ARGUMENT(
            node < count && node != center && (row.edges.empty() || row.edges.back().node < node),
            "invalid UHG exact RNG neighbor");
        RngEdge edge{node, {}};
        read_vector(reader, edge.spans, row.cuts.size());
        CHECK_ARGUMENT(!edge.spans.empty(), "missing UHG exact RNG active range");
        for (size_t k = 0; k < edge.spans.size(); ++k) {
            const auto& span = edge.spans[k];
            CHECK_ARGUMENT(span.first <= span.last && span.last <= last_cell &&
                               (k == 0 || edge.spans[k - 1].last + 1 < span.first),
                           "invalid UHG exact RNG active range");
        }
        row.edges.push_back(std::move(edge));
    }
    return row;
}

}  // namespace uhg_detail

void
UHGParameter::FromJson(const JsonType& json) {
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(json.IsObject(), "UHG parameters must be an object");
    const std::unordered_set<std::string> allowed{"type",
                                                  "max_degree",
                                                  "neighbors_per_alpha",
                                                  "construction_candidates",
                                                  "alpha_intervals",
                                                  "alpha_sampling",
                                                  "candidate_search",
                                                  "grid_rng_candidates_per_alpha",
                                                  "cng_alpha_slots",
                                                  "cng_alpha_r",
                                                  "cng_target_degree",
                                                  "cng_tau",
                                                  "cng_alpha_r_by_slot",
                                                  "hgraph",
                                                  "sindi"};
    for (const auto& item : json.GetInnerJson()->items()) {
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(allowed.count(item.key()) != 0,
                       "unsupported UHG build parameter: " + item.key());
    }
    max_degree = positive_integer(json, "max_degree", 64);
    neighbors_per_alpha = positive_integer(json, "neighbors_per_alpha", 32);
    construction_candidates = positive_integer(json, "construction_candidates", 200);
    alpha_intervals = positive_integer(json, "alpha_intervals", 10);
    using uhg_detail::AlphaSampling;
    alpha_sampling = AlphaSampling::UNIFORM;
    if (json.Contains("alpha_sampling")) {
        auto mode = json["alpha_sampling"];
        CHECK_ARGUMENT(mode.IsString(), "UHG alpha_sampling must be a string");
        auto name = mode.GetString();
        if (name == "legal_interval") {
            alpha_sampling = AlphaSampling::LEGAL_INTERVAL;
        } else if (name == "legal_positions") {
            alpha_sampling = AlphaSampling::LEGAL_POSITIONS;
        } else if (name == "legal_weighted") {
            alpha_sampling = AlphaSampling::LEGAL_WEIGHTED;
        } else if (name == "exact_rng") {
            alpha_sampling = AlphaSampling::EXACT_RNG;
        } else if (name == "grid_rng") {
            alpha_sampling = AlphaSampling::GRID_RNG;
        } else if (name == "grid_cng") {
            alpha_sampling = AlphaSampling::GRID_CNG;
        } else {
            CHECK_ARGUMENT(name == "uniform",
                           "UHG alpha_sampling must be uniform, legal_interval, legal_positions, "
                           "legal_weighted, exact_rng, grid_rng, or grid_cng");
        }
    }
    grid_cng.reset();
    if (alpha_sampling == AlphaSampling::GRID_CNG) {
        auto& options = grid_cng.emplace();
        const auto slots = nonnegative_integer(json, "cng_alpha_slots", options.alpha_slots);
        CHECK_ARGUMENT(
            slots == uhg_detail::kGridCng8Slots || slots == uhg_detail::kGridRngSteps + 1,
            "cng_alpha_slots must be 8 or 21");
        options.alpha_slots = static_cast<uint32_t>(slots);
        if (json.Contains("cng_alpha_r")) {
            options.alpha_r_ppm = read_cng_coefficients(json, "cng_alpha_r", 1, 32);
        }
        if (json.Contains("cng_alpha_r_by_slot")) {
            options.by_slot_ppm = read_cng_coefficients(json, "cng_alpha_r_by_slot", slots, slots);
        }
        if (json.Contains("cng_tau")) {
            CHECK_ARGUMENT(json["cng_tau"].IsNumber(), "cng_tau must be numeric");
            options.tau = json.GetInnerJson()->at("cng_tau").get<double>();
        }
        const auto target = nonnegative_integer(json, "cng_target_degree", options.target_degree);
        CHECK_ARGUMENT(target > 0 && target <= UINT32_MAX,
                       "cng_target_degree must be a positive uint32");
        options.target_degree = static_cast<uint32_t>(target);
        CHECK_ARGUMENT(options.IsValid(),
                       "grid_cng needs increasing cng_alpha_r, finite non-negative cng_tau "
                       "and per-slot coefficients from cng_alpha_r");
    } else {
        CHECK_ARGUMENT(!json.Contains("cng_alpha_slots") && !json.Contains("cng_alpha_r") &&
                           !json.Contains("cng_target_degree") && !json.Contains("cng_tau") &&
                           !json.Contains("cng_alpha_r_by_slot"),
                       "cng parameters require alpha_sampling=grid_cng");
    }
    const auto grid_limit = nonnegative_integer(json, "grid_rng_candidates_per_alpha", 0);
    CHECK_ARGUMENT(
        grid_limit <= 3000000 && (grid_limit == 0 || uhg_detail::UsesGridEdges(alpha_sampling)),
        "grid_rng_candidates_per_alpha must be 0 or in [1, 3000000] for a grid");
    grid_rng_candidates_per_alpha = static_cast<uint32_t>(grid_limit);
    pareto_candidate_search = false;
    reverse_candidate_search = false;
    if (json.Contains("candidate_search")) {
        const auto mode = json["candidate_search"];
        CHECK_ARGUMENT(mode.IsString(), "UHG candidate_search must be a string");
        const auto name = mode.GetString();
        CHECK_ARGUMENT(name == "dual_guide" || name == "pareto" || name == "reverse",
                       "UHG candidate_search must be dual_guide, pareto or reverse");
        reverse_candidate_search = name == "reverse";
        CHECK_ARGUMENT(!reverse_candidate_search || uhg_detail::UsesGridEdges(alpha_sampling),
                       "UHG reverse candidate search requires grid_rng or grid_cng");
        pareto_candidate_search = name == "pareto";
        CHECK_ARGUMENT(!pareto_candidate_search || alpha_sampling == AlphaSampling::LEGAL_WEIGHTED,
                       "UHG Pareto candidate search requires alpha_sampling=legal_weighted");
    }
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(alpha_intervals <= 1000, "alpha_intervals must not exceed 1000");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(
        uhg_detail::UsesRngEdges(alpha_sampling) || construction_candidates >= neighbors_per_alpha,
        "construction_candidates must be at least neighbors_per_alpha");
    hgraph = json.Contains("hgraph") ? json["hgraph"] : JsonType::Parse("{}");
    sindi = json.Contains("sindi") ? json["sindi"] : JsonType::Parse("{}");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(hgraph.IsObject() && sindi.IsObject(), "guide parameters must be objects");
    const std::unordered_set<std::string> allowed_hgraph{"max_degree",
                                                         "ef_construction",
                                                         "build_thread_count",
                                                         "base_quantization_type",
                                                         "use_reorder"};
    for (const auto& item : hgraph.GetInnerJson()->items()) {
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(allowed_hgraph.count(item.key()) != 0,
                       "unsupported UHG hgraph parameter: " + item.key());
    }
    const std::unordered_set<std::string> allowed_sindi{"term_id_limit",
                                                        "window_size",
                                                        "remap_term_ids",
                                                        "use_quantization",
                                                        "doc_prune_ratio",
                                                        "use_reorder"};
    for (const auto& item : sindi.GetInnerJson()->items()) {
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(allowed_sindi.count(item.key()) != 0,
                       "unsupported UHG sindi parameter: " + item.key());
    }
    // Keep exact component distances and the norms used by the pruning bound consistent.
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(!hgraph.Contains("base_quantization_type") ||
                       hgraph["base_quantization_type"].GetString() == "fp32",
                   "UHG requires fp32 hgraph base quantization");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(!hgraph.Contains("use_reorder") || !hgraph["use_reorder"].GetBool(),
                   "UHG uses the fp32 hgraph base without reorder");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(!sindi.Contains("use_quantization") ||
                       (sindi["use_quantization"].IsBool() && !sindi["use_quantization"].GetBool()),
                   "UHG requires unquantized SINDI values");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(!sindi.Contains("doc_prune_ratio") || sindi["doc_prune_ratio"].GetFloat() == 0,
                   "UHG requires doc_prune_ratio=0");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(!sindi.Contains("use_reorder") || !sindi["use_reorder"].GetBool(),
                   "UHG uses exact SINDI term values without reorder");
    hgraph["base_quantization_type"].SetString("fp32");
    hgraph["use_reorder"].SetBool(false);
    if (!sindi.Contains("window_size")) {
        sindi["window_size"].SetUint64(50000);
    }
    sindi["use_quantization"].SetBool(false);
    sindi["doc_prune_ratio"].SetFloat(0);
    sindi["use_reorder"].SetBool(false);
}

JsonType
UHGParameter::ToJson() const {
    auto json = JsonType::Parse("{}");
    json["type"].SetString("uhg");
    json["max_degree"].SetUint64(max_degree);
    json["neighbors_per_alpha"].SetUint64(neighbors_per_alpha);
    json["construction_candidates"].SetUint64(construction_candidates);
    json["alpha_intervals"].SetUint64(alpha_intervals);
    // Omit the historical default to preserve the parameter header of uniform archives.
    if (alpha_sampling == uhg_detail::AlphaSampling::LEGAL_INTERVAL) {
        json["alpha_sampling"].SetString("legal_interval");
    } else if (alpha_sampling == uhg_detail::AlphaSampling::LEGAL_POSITIONS) {
        json["alpha_sampling"].SetString("legal_positions");
    } else if (alpha_sampling == uhg_detail::AlphaSampling::LEGAL_WEIGHTED) {
        json["alpha_sampling"].SetString("legal_weighted");
    } else if (alpha_sampling == uhg_detail::AlphaSampling::EXACT_RNG) {
        json["alpha_sampling"].SetString("exact_rng");
    } else if (alpha_sampling == uhg_detail::AlphaSampling::GRID_RNG) {
        json["alpha_sampling"].SetString("grid_rng");
    } else if (alpha_sampling == uhg_detail::AlphaSampling::GRID_CNG) {
        const auto& options = grid_cng.value();
        json["alpha_sampling"].SetString("grid_cng");
        if (UsesGridCng8()) {
            json["cng_alpha_slots"].SetUint64(options.alpha_slots);
        }
        write_cng_coefficients(json, "cng_alpha_r", options.alpha_r_ppm);
        json["cng_target_degree"].SetUint64(options.target_degree);
        json["cng_tau"].SetDouble(options.tau);
        if (!options.by_slot_ppm.empty()) {
            write_cng_coefficients(json, "cng_alpha_r_by_slot", options.by_slot_ppm);
        }
    }
    if (pareto_candidate_search) {
        json["candidate_search"].SetString("pareto");
    } else if (reverse_candidate_search) {
        json["candidate_search"].SetString("reverse");
    }
    if (grid_rng_candidates_per_alpha != 0) {
        json["grid_rng_candidates_per_alpha"].SetUint64(grid_rng_candidates_per_alpha);
    }
    json["hgraph"].SetJson(hgraph);
    json["sindi"].SetJson(sindi);
    return json;
}

ParamPtr
UHG::CheckAndMappingExternalParam(const JsonType& external, const IndexCommonParam& common) {
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(common.metric_ == MetricType::METRIC_TYPE_IP, "UHG supports metric_type=ip");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(common.data_type_ == DataTypes::DATA_TYPE_FLOAT &&
                       common.repr_ == RecordRepr::DENSE && common.dim_ > 0,
                   "UHG requires float32 dense vectors with a positive dimension");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(common.extra_info_size_ == 0, "UHG does not support extra info");
    auto param = std::make_shared<UHGParameter>();
    param->FromJson(external.GetInnerJson()->is_null() ? JsonType::Parse("{}") : external);
    // Validate both guides at creation time, before constructing the index.
    HGraph::CheckAndMappingExternalParam(param->hgraph, common);
    auto sparse_common = common;
    sparse_common.repr_ = RecordRepr::SPARSE;
    SINDI::CheckAndMappingExternalParam(param->sindi, sparse_common);
    return param;
}

UHG::UHG(const ParamPtr& param, const IndexCommonParam& common)
    : InnerIndexInterface(std::dynamic_pointer_cast<UHGParameter>(param), common),
      param_(std::dynamic_pointer_cast<UHGParameter>(param)),
      common_(common) {
    auto guides = make_guides();
    dense_ = std::move(guides.first);
    sparse_ = std::move(guides.second);
    UHG::InitFeatures();
}

std::pair<InnerIndexPtr, InnerIndexPtr>
UHG::make_guides() const {
    auto dense = std::make_shared<HGraph>(
        HGraph::CheckAndMappingExternalParam(param_->hgraph, common_), common_);
    auto sparse_common = common_;
    sparse_common.repr_ = RecordRepr::SPARSE;
    auto sparse = std::make_shared<SINDI>(
        SINDI::CheckAndMappingExternalParam(param_->sindi, sparse_common), sparse_common);
    return {dense, sparse};
}

void
UHG::InitFeatures() {
    index_feature_list_->SetFeatures({SUPPORT_BUILD,
                                      SUPPORT_KNN_SEARCH,
                                      SUPPORT_KNN_SEARCH_WITH_ID_FILTER,
                                      SUPPORT_SEARCH_CONCURRENT,
                                      SUPPORT_CHECK_ID_EXIST,
                                      SUPPORT_GET_MEMORY_USAGE,
                                      SUPPORT_SERIALIZE_BINARY_SET,
                                      SUPPORT_SERIALIZE_FILE,
                                      SUPPORT_SERIALIZE_WRITE_FUNC,
                                      SUPPORT_DESERIALIZE_BINARY_SET,
                                      SUPPORT_DESERIALIZE_FILE,
                                      SUPPORT_DESERIALIZE_READER_SET});
}

std::pair<FlattenInterfacePtr, FlattenInterfacePtr>
UHG::make_distance_cells() const {
    auto dense = FlattenDataCellParameter::CreateDefault("fp32", "memory_io");
    auto sparse = std::make_shared<SparseVectorDataCellParameter>();
    sparse->FromJson(JsonType::Parse(
        R"({"io_params":{"type":"memory_io"},"quantization_params":{"type":"sparse"}})"));
    return {FlattenInterface::MakeInstance(dense, common_),
            FlattenInterface::MakeInstance(sparse, common_)};
}

int64_t
UHG::GetNumElements() const {
    std::shared_lock lock(mutex_);
    return static_cast<int64_t>(ids_.size());
}

bool
UHG::CheckIdExist(int64_t id) const {
    std::shared_lock lock(mutex_);
    return positions_.count(id) != 0;
}

const FlattenInterface*
UHG::match_dense_guide(const InnerIndexPtr& guide,
                       const FlattenInterfacePtr& forward,
                       const std::vector<int64_t>& ids) const {
    auto hg = std::dynamic_pointer_cast<HGraph>(guide);
    const auto base = hg ? hg->GetDirectBaseForDenseGuide() : nullptr;
    if (!base || !forward || ids.empty() || !base->InMemory() || base->TotalCount() != ids.size() ||
        base->GetMetricType() != MetricType::METRIC_TYPE_IP ||
        base->GetQuantizerName() != QUANTIZATION_TYPE_VALUE_FP32 ||
        base->GetQuantizerCodeSize() != uint64_t(dim_) * sizeof(float))
        return nullptr;
    uint64_t stride = 0;
    const float* matrix = forward->TryGetContiguousRawFloatData(&stride);
    if (!matrix || stride != uint64_t(dim_))
        return nullptr;
    // The guide and the forward vectors are independent archive sections.
    // Prove both the ID mapping and the bytes once, before publishing the index.
    for (size_t i = 0; i < ids.size(); ++i) {
        if (guide->label_table_->GetLabelById(i) != ids[i])
            return nullptr;
        auto lease = base->AcquireCodesById(i);
        if (!lease || std::memcmp(lease.Data(), matrix + i * stride, dim_ * sizeof(float)))
            return nullptr;
    }
    return base.get();
}

uint64_t
UHG::GetMemoryUsage() const {
    std::shared_lock lock(mutex_);
    uint64_t memory = dense_->GetMemoryUsage() + sparse_->GetMemoryUsage();
    memory += ids_.capacity() * sizeof(int64_t) + norms_.capacity() * sizeof(double);
    memory += graph_.capacity() * sizeof(std::vector<uint32_t>);
    memory += rng_graph_.capacity() * sizeof(uhg_detail::RngRow);
    memory += grid_graph_.capacity() * sizeof(uhg_detail::GridRngRow);
    for (const auto& row : grid_graph_) {
        memory += row.capacity() * sizeof(uhg_detail::GridRngEdge);
    }
    memory += grid8_graph_.capacity() * sizeof(uhg_detail::GridCng8Row);
    for (const auto& row : grid8_graph_) {
        memory += row.nodes.capacity() * sizeof(uint32_t) + row.masks.capacity() * sizeof(uint8_t);
    }
    memory += positions_.size() * (sizeof(int64_t) + sizeof(uint32_t) + 2 * sizeof(void*));
    for (const auto& edges : graph_) {
        memory += edges.capacity() * sizeof(uint32_t);
    }
    for (const auto& row : rng_graph_) {
        memory += row.cuts.capacity() * sizeof(uhg_detail::RngCut);
        memory += row.edges.capacity() * sizeof(uhg_detail::RngEdge);
        for (const auto& edge : row.edges) {
            memory += edge.spans.capacity() * sizeof(uhg_detail::RngSpan);
        }
    }
    if (dense_codes_) {
        memory += dense_codes_->GetMemoryUsage() + sparse_codes_->GetMemoryUsage();
    }
    if (visited_pool_) {
        memory += visited_pool_->GetMemoryUsage();
    }
    return memory;
}

void
UHG::validate(const DatasetPtr& data, bool base) const {
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(data != nullptr, "UHG dataset must not be null");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(data->GetNumElements() > 0 && (!base || data->GetIds() != nullptr),
                   "UHG requires nonempty data and IDs for base vectors");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(base || data->GetNumElements() == 1, "UHG requires one query");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(data->GetDim() == dim_ && data->GetFloat32Vectors() != nullptr &&
                       data->GetSparseVectors() != nullptr,
                   "UHG requires matching dense dimensions and paired dense/sparse vectors");
    for (int64_t i = 0; i < data->GetNumElements(); ++i) {
        const auto& sparse = data->GetSparseVectors()[i];
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(
            (!base || sparse.len_ > 0) &&
                (sparse.len_ == 0 || (sparse.ids_ != nullptr && sparse.vals_ != nullptr)),
            "UHG sparse buffers must not be null");
        for (uint32_t t = 0; t < sparse.len_; ++t) {
            // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
            CHECK_ARGUMENT(IsFiniteFloatBits(sparse.vals_[t]) && sparse.vals_[t] >= 0,
                           "UHG sparse values must be finite and nonnegative");
            // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
            CHECK_ARGUMENT(t == 0 || sparse.ids_[t - 1] < sparse.ids_[t],
                           "UHG sparse term IDs must be sorted and unique");
        }
        for (int64_t d = 0; d < dim_; ++d) {
            // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
            CHECK_ARGUMENT(IsFiniteFloatBits(data->GetFloat32Vectors()[i * dim_ + d]),
                           "UHG dense values must be finite");
        }
    }
}

bool
UHG::UpdateId(int64_t /*old_id*/, int64_t /*new_id*/) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "UHG has a fixed topology and does not support UpdateId");
}

std::vector<int64_t>
UHG::Add(const DatasetPtr& /*base*/) {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION,
                        "UHG has a fixed topology; use Build on an empty index");
}

std::vector<int64_t>
UHG::Build(const DatasetPtr& base) {
    std::unique_lock lock(mutex_);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(ids_.empty(), "UHG Build requires an empty index");
    validate(base, true);
    auto count = static_cast<uint64_t>(base->GetNumElements());
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(count < std::numeric_limits<uint32_t>::max(), "too many UHG vectors");
    std::vector<int64_t> ids(base->GetIds(), base->GetIds() + count);
    std::unordered_map<int64_t, uint32_t> positions;
    std::vector<double> norms(count);
    for (uint32_t i = 0; i < count; ++i) {
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(ids[i] != -1 && positions.emplace(ids[i], i).second,
                       "UHG base IDs must be unique and must not be -1");
        norms[i] = sparse_norm(base->GetSparseVectors()[i]);
    }
    auto [dense, sparse] = make_guides();
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(dense->Build(base).empty() && sparse->Build(base).empty(),
                   "UHG guide build rejected base IDs");
    const bool exact_rng = param_->alpha_sampling == uhg_detail::AlphaSampling::EXACT_RNG;
    const bool grid_rng = uhg_detail::UsesGridEdges(param_->alpha_sampling);
    std::vector<std::vector<uint32_t>> graph(exact_rng || grid_rng ? 0 : count);
    std::vector<uhg_detail::RngRow> rng_graph(exact_rng ? count : 0);
    const bool grid8 = param_->UsesGridCng8();
    std::vector<uhg_detail::GridRngRow> grid_graph(grid_rng && !grid8 ? count : 0);
    std::vector<uhg_detail::GridCng8Row> grid8_graph(grid8 ? count : 0);
    const auto* cng = param_->grid_cng ? &*param_->grid_cng : nullptr;
    std::vector<std::vector<uint32_t>> proposals(param_->reverse_candidate_search ? count : 0);
    auto route_count = std::min(count, param_->construction_candidates + 1);
    const auto pair_distance = [&](uint32_t x, uint32_t y) {
        return uhg_detail::RawBuildDistance(base->GetFloat32Vectors() + uint64_t(x) * dim_,
                                            base->GetFloat32Vectors() + uint64_t(y) * dim_,
                                            dim_,
                                            base->GetSparseVectors()[x],
                                            base->GetSparseVectors()[y]);
    };
    auto build_grid = [&](uint32_t i, const std::vector<uhg_detail::BuildCandidate>& candidates) {
        auto row = uhg_detail::BuildGridRngRow(
            candidates, pair_distance, param_->grid_rng_candidates_per_alpha, cng);
        if (grid8) {
            grid8_graph[i] = uhg_detail::PackGridCng8Row(row);
        } else {
            grid_graph[i] = std::move(row);
        }
    };
    auto select_neighbors = [&](const std::vector<uhg_detail::BuildCandidate>& candidates) {
        return uhg_detail::SelectBuildNeighbors(candidates,
                                                param_->alpha_sampling,
                                                param_->alpha_intervals,
                                                param_->neighbors_per_alpha,
                                                param_->max_degree,
                                                pair_distance);
    };
    for (uint32_t i = 0; i < count; ++i) {
        auto query = Dataset::Make()
                         ->Owner(false)
                         ->NumElements(1)
                         ->Dim(dim_)
                         ->Float32Vectors(base->GetFloat32Vectors() + i * dim_)
                         ->SparseVectors(base->GetSparseVectors() + i);
        std::unordered_set<uint32_t> pool;
        auto collect = [&](const DatasetPtr& result) {
            uint64_t retained = 0;
            for (int64_t j = 0; j < result->GetDim(); ++j) {
                auto found = positions.find(result->GetIds()[j]);
                if (found != positions.end() && found->second != i) {
                    pool.insert(found->second);
                    if ((exact_rng || grid_rng) && ++retained == param_->construction_candidates) {
                        break;
                    }
                }
            }
        };
        collect(dense->KnnSearch(query,
                                 static_cast<int64_t>(route_count),
                                 dense_search_parameters(route_count),
                                 FilterPtr{}));
        if (query->GetSparseVectors()->len_ > 0) {
            collect(sparse->KnnSearch(query,
                                      static_cast<int64_t>(route_count),
                                      sparse_search_parameters(route_count),
                                      FilterPtr{}));
        }
        if (param_->reverse_candidate_search) {
            proposals[i].assign(pool.begin(), pool.end());
            continue;
        }
        std::vector<uhg_detail::BuildCandidate> candidates;
        candidates.reserve(pool.size());
        for (auto node : pool) {
            if (exact_rng || grid_rng || uhg_detail::UsesLegalVotes(param_->alpha_sampling)) {
                auto [dd, ds] = pair_distance(i, node);
                candidates.push_back({node, ids[node], dd, ds});
            } else {
                candidates.push_back({node,
                                      ids[node],
                                      dense->CalcDistanceById(query, ids[node]),
                                      sparse->CalcDistanceById(query, ids[node])});
            }
        }
        if (exact_rng) {
            rng_graph[i] = uhg_detail::BuildExactRngRow(candidates, pair_distance);
        } else if (grid_rng) {
            build_grid(i, candidates);
        } else {
            graph[i] = select_neighbors(candidates);
        }
    }
    if (param_->reverse_candidate_search) {
        uhg_detail::ExpandGridCandidates(proposals, param_->construction_candidates);
        for (uint32_t i = 0; i < count; ++i) {
            std::vector<uhg_detail::BuildCandidate> candidates;
            candidates.reserve(proposals[i].size());
            for (const auto node : proposals[i]) {
                const auto [dd, ds] = pair_distance(i, node);
                candidates.push_back({node, ids[node], dd, ds});
            }
            build_grid(i, candidates);
            std::vector<uint32_t>().swap(proposals[i]);
        }
    }
    if (param_->pareto_candidate_search && count > 1) {
        // Every center traverses the same initial topology, independent of build order.
        const auto routing_graph = std::move(graph);
        graph.resize(count);
        const uint64_t budget = std::min(count - 1, 2 * param_->construction_candidates);
        for (uint32_t i = 0; i < count; ++i) {
            graph[i] = select_neighbors(
                uhg_detail::SearchParetoCandidates(i, routing_graph, ids, budget, pair_distance));
        }
    }
    auto [dense_codes, sparse_codes] = make_distance_cells();
    dense_codes->Train(base->GetFloat32Vectors(), count);
    sparse_codes->Train(base->GetSparseVectors(), count);
    dense_codes->BatchInsertVector(base->GetFloat32Vectors(), count);
    sparse_codes->BatchInsertVector(base->GetSparseVectors(), count);
    auto visited_pool = std::make_shared<VisitedListPool>(1, allocator_, count, allocator_);
    // Publish only after both guides and the entire graph have been built successfully.
    reusable_dense_guide_ = match_dense_guide(dense, dense_codes, ids);
    dense_codes_ = std::move(dense_codes);
    sparse_codes_ = std::move(sparse_codes);
    visited_pool_ = std::move(visited_pool);
    dense_ = std::move(dense);
    sparse_ = std::move(sparse);
    ids_ = std::move(ids);
    positions_ = std::move(positions);
    norms_ = std::move(norms);
    graph_ = std::move(graph);
    rng_graph_ = std::move(rng_graph);
    grid_graph_ = std::move(grid_graph);
    grid8_graph_ = std::move(grid8_graph);
    label_table_ = dense_->label_table_;
    return {};
}

DatasetPtr
UHG::KnnSearch(const DatasetPtr& query,
               int64_t k,
               const std::string& parameters,
               const FilterPtr& filter) const {
    std::shared_lock lock(mutex_);
    validate(query, false);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(k > 0, "UHG k must be positive");
    const auto root = parameters.empty() ? JsonType::Parse("{}") : JsonType::Parse(parameters);
    auto json = root.Contains("uhg") ? root["uhg"] : root;
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(json.IsObject(), "UHG search parameters must be an object");
    const bool exact_rng = param_->alpha_sampling == uhg_detail::AlphaSampling::EXACT_RNG;
    const bool grid_rng = uhg_detail::UsesGridEdges(param_->alpha_sampling);
    double alpha = unit_float(json, "alpha", 0.5F, exact_rng || grid_rng);
    const bool grid8 = param_->UsesGridCng8();
    const auto slots = grid8 ? uhg_detail::kGridCng8Slots : uhg_detail::kGridRngSteps + 1;
    const uint32_t grid_bit = grid_rng ? (uint32_t{1} << uhg_detail::GridRngSlot(alpha, slots)) : 0;
    const auto scan_grid8 = grid8 ? uhg_detail::SelectGridCng8Scan() : nullptr;
    double gamma = unit_float(json, "pruning_scale", 1.0F);
    auto ef = positive_integer(json, "ef_search", 100);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(ef >= static_cast<uint64_t>(k), "UHG ef_search must be at least k");
    auto entry_count = positive_integer(json, "entry_points", 8);
    auto guide_ef = positive_integer(json, "guide_ef_search", 100);
    const auto dense_guide_ef = positive_integer(json, "dense_guide_ef_search", 0);
    const auto query_prune =
        static_cast<float>(unit_float(json, "sindi_query_prune_ratio", 0.0F, true));
    CHECK_ARGUMENT(query_prune < 1.0F, "sindi_query_prune_ratio must be in [0, 1)");
    CHECK_ARGUMENT(!json.Contains("rerank_entries") || json["rerank_entries"].IsBool(),
                   "rerank_entries must be boolean");
    const auto term_retain_threshold = nonnegative_integer(json, "sindi_term_retain_threshold", 0);
    const auto max_expansions = nonnegative_integer(json, "max_graph_expansions", UINT64_MAX);
    const bool rerank = json.Contains("rerank_entries") && json["rerank_entries"].GetBool();
    const bool explicit_entries = json.Contains("sparse_entry_points");
    uint64_t sparse_quota = alpha <= 0.5 ? entry_count : 0;
    if (explicit_entries) {
        const auto& quota = json.GetInnerJson()->at("sparse_entry_points");
        CHECK_ARGUMENT(quota.is_number_integer() && quota.get<uint64_t>() <= entry_count,
                       "sparse_entry_points must be an integer in [0, entry_points]");
        sparse_quota = quota.get<uint64_t>();
    }
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(!json.Contains("use_pruning") || json["use_pruning"].IsBool(),
                   "use_pruning must be boolean");
    bool pruning = !json.Contains("use_pruning") || json["use_pruning"].GetBool();
    if (ids_.empty()) {
        return make_empty_result();
    }
    ef = std::min(ef, uint64_t(ids_.size()));
    // An explicit split makes the seed budget independent of the graph beam.
    // Keep the original cap for callers that use automatic guide selection.
    const auto requested = entry_count;
    entry_count = std::min(entry_count, explicit_entries ? uint64_t(ids_.size()) : ef);
    sparse_quota = (sparse_quota * entry_count + requested / 2) / requested;
    if (query->GetSparseVectors()->len_ == 0) {
        sparse_quota = 0;
    }
    std::optional<GuideDistanceCache> guide_cache;
    uhg_detail::DenseMisses misses;
    DatasetPtr sparse_entries;
    DatasetPtr dense_entries;
    const auto sparse_ef = std::max(entry_count, guide_ef);
    const auto dense_ef = dense_guide_ef == 0
                              ? std::max(entry_count, guide_ef)
                              : std::max(entry_count - sparse_quota, dense_guide_ef);
    // HGraph raises ef to k. Reduce both together, leaving room for duplicate IDs.
    const auto dense_count = std::min(entry_count, dense_ef);
    auto search_sparse = [&](float ratio, uint64_t term_limit) {
        return sparse_->KnnSearch(query,
                                  static_cast<int64_t>(entry_count),
                                  sparse_search_parameters(sparse_ef, ratio, term_limit),
                                  FilterPtr{});
    };
    auto search_dense = [&](uint64_t count, uint64_t width) {
        GuideDistanceCache::Capture capture(guide_cache ? &*guide_cache : nullptr,
                                            reusable_dense_guide_,
                                            query->GetFloat32Vectors());
        return dense_->KnnSearch(
            query, static_cast<int64_t>(count), dense_search_parameters(width), FilterPtr{});
    };
    if (sparse_quota > 0) {
        sparse_entries = search_sparse(query_prune, term_retain_threshold);
    }
    if (sparse_quota < entry_count) {
        if (reusable_dense_guide_ && alpha != 0) {
            guide_cache.emplace(dense_ef, &dense_codes_);
        }
        dense_entries = search_dense(dense_count, dense_ef);
    }
    using Node = std::pair<double, uint32_t>;
    std::priority_queue<Node, std::vector<Node>, std::greater<>> pending;
    std::priority_queue<Node> beam;
    std::priority_queue<Node> output;
    auto visited = visited_pool_->TakeOne();
    struct ReturnVisited {
        std::shared_ptr<VisitedListPool> pool;
        VisitedListPtr visited;
        ~ReturnVisited() {
            pool->ReturnOne(visited);
        }
    } return_visited{visited_pool_, visited};
    auto dense_computer = dense_codes_ && alpha != 0
                              ? dense_codes_->FactoryComputer(query->GetFloat32Vectors())
                              : nullptr;
    auto sparse_computer = sparse_codes_ && alpha != 1
                               ? sparse_codes_->FactoryComputer(query->GetSparseVectors())
                               : nullptr;
    CHECK_ARGUMENT(!json.Contains("sparse_prefetch") || json["sparse_prefetch"].IsBool(),
                   "sparse_prefetch must be boolean");
    const bool prefetch = !json.Contains("sparse_prefetch") || json["sparse_prefetch"].GetBool();
    auto* sparse_prefetch = prefetch && dense_computer && sparse_computer
                                ? dynamic_cast<MemorySparseVectorDataCell*>(sparse_codes_.get())
                                : nullptr;
    std::vector<uint32_t> batch;
    std::vector<uint32_t> selected;
    std::vector<uint64_t> selected_positions;
    std::vector<float> dense_distances;
    std::vector<float> sparse_distances;
    batch.reserve(exact_rng || grid_rng ? entry_count : std::max(entry_count, param_->max_degree));
    selected.reserve(batch.capacity());
    selected_positions.reserve(batch.capacity());
    double query_norm = sparse_norm(*query->GetSparseVectors());
    uint64_t stride = 0;
    const float* dense_rows =
        dense_computer ? dense_codes_->TryGetContiguousRawFloatData(&stride) : nullptr;
    if (stride != static_cast<uint64_t>(dim_))
        dense_rows = nullptr;

    auto score_batch = [&](auto&& emit) {
        if (batch.empty()) {
            return;
        }
        if (sparse_prefetch) {
            sparse_prefetch->PrefetchLocations(batch.data(),
                                               static_cast<InnerIdType>(batch.size()));
        }
        dense_distances.assign(batch.size(), 0);
        if (alpha != 0) {
            if (dense_rows && guide_cache) {
                uhg_detail::score_with_guide_cache(*guide_cache,
                                                   misses,
                                                   dense_rows,
                                                   stride,
                                                   query->GetFloat32Vectors(),
                                                   dim_,
                                                   batch,
                                                   dense_distances.data());
            } else if (dense_rows) {
                uhg_detail::score_dense_rows(dense_rows,
                                             stride,
                                             query->GetFloat32Vectors(),
                                             dim_,
                                             batch,
                                             dense_distances.data());
            } else if (dense_codes_) {
                dense_codes_->Query(
                    dense_distances.data(), dense_computer, batch.data(), batch.size());
            } else {
                // Legacy archives remain readable without duplicating/reconstructing vectors.
                for (uint64_t i = 0; i < batch.size(); ++i) {
                    dense_distances[i] = dense_->CalcDistanceById(query, ids_[batch[i]]);
                }
            }
        }
        selected.clear();
        selected_positions.clear();
        const bool bounded = pruning && beam.size() == ef;
        const double worst = bounded ? beam.top().first : 0;
        for (uint64_t i = 0; i < batch.size(); ++i) {
            auto node = batch[i];
            if (bounded) {
                double bound = alpha * dense_distances[i] +
                               (1 - alpha) * (1 - gamma * query_norm * norms_[node]);
                double margin = 1e-5 * (1 + std::abs(bound) + query_norm * norms_[node]);
                if (bound > worst + margin) {
                    continue;
                }
            }
            selected.push_back(node);
            selected_positions.push_back(i);
        }
        sparse_distances.assign(selected.size(), 0);
        if (alpha != 1 && !selected.empty()) {
            if (sparse_prefetch) {
                sparse_prefetch->QueryPrefetched(sparse_distances.data(),
                                                 sparse_computer,
                                                 selected.data(),
                                                 static_cast<InnerIdType>(selected.size()));
            } else if (sparse_codes_) {
                sparse_codes_->Query(
                    sparse_distances.data(), sparse_computer, selected.data(), selected.size());
            } else {
                for (uint64_t i = 0; i < selected.size(); ++i) {
                    sparse_distances[i] = sparse_->CalcDistanceById(query, ids_[selected[i]]);
                }
            }
        }
        for (uint64_t i = 0; i < selected.size(); ++i) {
            auto node = selected[i];
            Node value{
                alpha * dense_distances[selected_positions[i]] + (1 - alpha) * sparse_distances[i],
                node};
            emit(value);
        }
        batch.clear();
    };
    auto offer = [&](const Node& value) {
        const auto node = value.second;
        // Only filtered searches need a separate result heap: excluded nodes remain bridges.
        if (filter && filter->CheckValid(ids_[node])) {
            output.push(value);
            if (output.size() > static_cast<uint64_t>(k)) {
                output.pop();
            }
        }
        if (beam.size() < ef || value < beam.top()) {
            beam.push(value);
            pending.push(value);
            if (beam.size() > ef) {
                beam.pop();
            }
        }
    };
    auto evaluate = [&]() { score_batch(offer); };

    // Reuse the full-query scores of selected seeds. Scoring a guide shortlist
    // must never mark the discarded candidates visited or alter the graph beam.
    std::vector<Node> sparse_rank, dense_rank, ranked_seeds;
    auto rank_guide = [&](const DatasetPtr& list, std::vector<Node>& ranked) {
        if (!rerank || !list) {
            return;
        }
        ranked.clear();
        ranked.reserve(list->GetDim());
        for (int64_t i = 0; i < list->GetDim(); ++i) {
            const auto found = positions_.find(list->GetIds()[i]);
            if (found != positions_.end()) {
                batch.push_back(found->second);
            }
        }
        score_batch([&](const Node& value) { ranked.push_back(value); });
        std::sort(ranked.begin(), ranked.end());
    };
    rank_guide(sparse_entries, sparse_rank);
    rank_guide(dense_entries, dense_rank);
    if (rerank) {
        ranked_seeds.reserve(entry_count);
    }
    // Interleave the ranked lists proportionally. A shared ID consumes one slot only.
    // Skip duplicates on the same route and borrow from the other only on exhaustion.
    auto take_next = [&](const DatasetPtr& list, int64_t& cursor) {
        if (rerank) {
            const auto& ranked = list == sparse_entries ? sparse_rank : dense_rank;
            while (static_cast<size_t>(cursor) < ranked.size()) {
                const auto& value = ranked[cursor++];
                if (!visited->TestAndSet(value.second)) {
                    ranked_seeds.push_back(value);
                    return true;
                }
            }
            return false;
        }
        while (list && cursor < list->GetDim()) {
            const auto found = positions_.find(list->GetIds()[cursor++]);
            if (found != positions_.end() && !visited->TestAndSet(found->second)) {
                batch.push_back(found->second);
                return true;
            }
        }
        return false;
    };
    int64_t sparse_pos = 0;
    int64_t dense_pos = 0;
    // On exhaustion retry only the affected route once. An expanded ANN list need
    // not share a prefix with the first one. Re-scan it against the same visited set.
    // Retry without either limit only when a truncated list cannot fill its quota.
    bool retry_sparse = sparse_quota > 0 && (query_prune > 0.0F || term_retain_threshold > 0);
    bool retry_dense = sparse_quota < entry_count && dense_count < entry_count;
    auto take_sparse = [&]() {
        if (take_next(sparse_entries, sparse_pos)) {
            return true;
        }
        if (!retry_sparse) {
            return false;
        }
        retry_sparse = false;
        sparse_entries = search_sparse(0.0F, 0);
        rank_guide(sparse_entries, sparse_rank);
        sparse_pos = 0;
        return take_next(sparse_entries, sparse_pos);
    };
    auto take_dense = [&]() {
        if (take_next(dense_entries, dense_pos)) {
            return true;
        }
        if (!retry_dense) {
            return false;
        }
        retry_dense = false;
        dense_entries = search_dense(entry_count, entry_count);
        rank_guide(dense_entries, dense_rank);
        dense_pos = 0;
        return take_next(dense_entries, dense_pos);
    };
    uint64_t credit = entry_count / 2;
    for (uint64_t i = 0; i < entry_count; ++i) {
        credit += sparse_quota;
        if (credit >= entry_count) {
            credit -= entry_count;
            if (!take_sparse() && !take_dense()) {
                break;
            }
        } else if (!take_dense() && !take_sparse()) {
            break;
        }
    }
    if (rerank) {
        for (const auto& seed : ranked_seeds) {
            offer(seed);
        }
    } else {
        evaluate();
    }
    if (pending.empty()) {
        visited->Set(0);
        batch.push_back(0);
        evaluate();
    }
    uint64_t expansions = 0;
    while (!pending.empty()) {
        // A small exploration budget must not cause a short result. Filtered
        // searches still need to traverse excluded nodes to reach valid hits.
        if (!filter && expansions >= max_expansions && beam.size() >= static_cast<uint64_t>(k)) {
            break;
        }
        auto current = pending.top();
        pending.pop();
        if (beam.size() == ef && current.first > beam.top().first) {
            break;
        }
        ++expansions;
        auto enqueue_neighbor = [&](uint32_t neighbor) {
            if (!visited->TestAndSet(neighbor)) {
                batch.push_back(neighbor);
            }
        };
        if (exact_rng) {
            const auto& row = rng_graph_[current.second];
            const auto cell = uhg_detail::LocateRngCell(row.cuts, alpha);
            for (const auto& edge : row.edges) {
                if (uhg_detail::RngEdgeActive(edge.spans, cell)) {
                    enqueue_neighbor(edge.node);
                }
            }
        } else if (grid8) {
            // The heap head is a likely next expansion. New scores can still change it.
            if (!pending.empty()) {
                const auto& next = grid8_graph_[pending.top().second];
                if (!next.masks.empty()) {
                    __builtin_prefetch(next.masks.data(), 0, 1);
                    __builtin_prefetch(next.nodes.data(), 0, 1);
                }
            }
            const auto& row = grid8_graph_[current.second];
            uhg_detail::VisitGridCng8(row.nodes.data(),
                                      row.masks.data(),
                                      row.nodes.size(),
                                      static_cast<uint8_t>(grid_bit),
                                      scan_grid8,
                                      enqueue_neighbor);
        } else if (grid_rng) {
            for (const auto& edge : grid_graph_[current.second]) {
                if (edge.mask & grid_bit) {
                    enqueue_neighbor(edge.node);
                }
            }
        } else {
            for (auto neighbor : graph_[current.second]) {
                enqueue_neighbor(neighbor);
            }
        }
        evaluate();
    }
    if (!filter) {
        while (beam.size() > static_cast<uint64_t>(k)) {
            beam.pop();
        }
        output = std::move(beam);
    }
    if (output.empty()) {
        return make_empty_result();
    }
    auto result = Dataset::Make()
                      ->Owner(true, allocator_)
                      ->NumElements(1)
                      ->Dim(static_cast<int64_t>(output.size()));
    auto* result_ids = AllocateThresholdArray<int64_t>(output.size(), allocator_);
    result->Ids(result_ids);
    auto* distances = AllocateThresholdArray<float>(output.size(), allocator_);
    result->Distances(distances);
    for (uint64_t j = output.size(); j > 0; --j) {
        result_ids[j - 1] = ids_[output.top().second];
        distances[j - 1] = static_cast<float>(output.top().first);
        output.pop();
    }
    return FilterDatasetByThreshold(result, ParseSearchThreshold(parameters), allocator_);
}

DatasetPtr
UHG::RangeSearch(const DatasetPtr& /*query*/,
                 float /*radius*/,
                 const std::string& /*parameters*/,
                 const FilterPtr& /*filter*/,
                 int64_t /*limited_size*/) const {
    throw VsagException(ErrorType::UNSUPPORTED_INDEX_OPERATION, "UHG supports KNN search only");
}

void
UHG::Serialize(StreamWriter& writer) const {
    std::shared_lock lock(mutex_);
    const bool exact_rng = param_->alpha_sampling == uhg_detail::AlphaSampling::EXACT_RNG;
    const bool grid_rng = uhg_detail::UsesGridEdges(param_->alpha_sampling);
    uint32_t magic = 0x55484702;
    if (exact_rng) {
        magic = uhg_detail::kExactRngMagic;
    } else if (grid_rng) {
        magic = param_->UsesGridCng8() ? uhg_detail::kGridCng8Magic : uhg_detail::kGridRngMagic;
    }
    StreamWriter::WriteObj(writer, magic);
    StreamWriter::WriteString(writer, param_->ToString());
    StreamWriter::WriteObj(writer, dim_);
    StreamWriter::WriteVector(writer, ids_);
    StreamWriter::WriteVector(writer, norms_);
    if (exact_rng) {
        for (const auto& row : rng_graph_) {
            uhg_detail::WriteExactRngRow(writer, row);
        }
    } else if (magic == uhg_detail::kGridCng8Magic) {
        for (const auto& row : grid8_graph_) {
            uhg_detail::WriteGridCng8Row(writer, row);
        }
    } else if (grid_rng) {
        for (const auto& row : grid_graph_) {
            uhg_detail::WriteGridRngRow(writer, row);
        }
    } else {
        for (const auto& edges : graph_) {
            StreamWriter::WriteVector(writer, edges);
        }
    }
    write_guide(writer, dense_);
    write_guide(writer, sparse_);
    const bool forward_vectors = dense_codes_ != nullptr;
    StreamWriter::WriteObj(writer, forward_vectors);
    if (forward_vectors) {
        dense_codes_->Serialize(writer);
        sparse_codes_->Serialize(writer);
    }
}

void
UHG::Deserialize(StreamReader& reader) {
    std::unique_lock lock(mutex_);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(ids_.empty(), "UHG Deserialize requires an empty index");
    uint32_t magic = 0;
    StreamReader::ReadObj(reader, magic);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    const bool exact_rng = magic == uhg_detail::kExactRngMagic;
    const bool grid8 = magic == uhg_detail::kGridCng8Magic;
    const bool grid_rng = grid8 || magic == uhg_detail::kGridRngMagic;
    CHECK_ARGUMENT(magic == 0x55484701 || magic == 0x55484702 || exact_rng || grid_rng,
                   "invalid UHG serialization version");
    auto stored = std::make_shared<UHGParameter>();
    std::vector<char> parameter_bytes;
    read_vector(reader, parameter_bytes, uint64_t{1024} * 1024);
    stored->FromString(std::string(parameter_bytes.begin(), parameter_bytes.end()));
    CHECK_ARGUMENT(exact_rng == (stored->alpha_sampling == uhg_detail::AlphaSampling::EXACT_RNG) &&
                       grid_rng == uhg_detail::UsesGridEdges(stored->alpha_sampling) &&
                       grid8 == stored->UsesGridCng8(),
                   "incompatible UHG graph layout for alpha_sampling");
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(param_->alpha_sampling == stored->alpha_sampling,
                   "incompatible UHG alpha_sampling");
    CHECK_ARGUMENT(param_->pareto_candidate_search == stored->pareto_candidate_search &&
                       param_->reverse_candidate_search == stored->reverse_candidate_search,
                   "incompatible UHG candidate_search");
    CHECK_ARGUMENT(param_->grid_rng_candidates_per_alpha == stored->grid_rng_candidates_per_alpha,
                   "incompatible UHG grid_rng_candidates_per_alpha");
    CHECK_ARGUMENT(param_->grid_cng == stored->grid_cng, "incompatible UHG grid_cng options");
    CHECK_ARGUMENT(param_->CheckCompatibility(stored), "incompatible UHG build parameters");
    int64_t dim = 0;
    StreamReader::ReadObj(reader, dim);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(dim == dim_, "incompatible UHG dimension");
    std::vector<int64_t> ids;
    std::vector<double> norms;
    read_vector(reader, ids, UINT32_MAX - 1);
    read_vector(reader, norms, ids.size());
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(ids.size() == norms.size() && ids.size() < UINT32_MAX,
                   "invalid UHG vector count");
    std::vector<std::vector<uint32_t>> graph(exact_rng || grid_rng ? 0 : ids.size());
    std::vector<uhg_detail::RngRow> rng_graph(exact_rng ? ids.size() : 0);
    std::vector<uhg_detail::GridRngRow> grid_graph(grid_rng && !grid8 ? ids.size() : 0);
    std::vector<uhg_detail::GridCng8Row> grid8_graph(grid8 ? ids.size() : 0);
    std::unordered_map<int64_t, uint32_t> positions;
    for (uint32_t i = 0; i < ids.size(); ++i) {
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(ids[i] != -1 && positions.emplace(ids[i], i).second &&
                           std::isfinite(norms[i]) && norms[i] >= 0,
                       "invalid UHG ID or sparse norm");
        if (exact_rng) {
            rng_graph[i] = uhg_detail::ReadExactRngRow(
                reader, i, static_cast<uint32_t>(ids.size()), 2 * stored->construction_candidates);
            continue;
        }
        if (grid_rng) {
            const auto bound =
                (stored->reverse_candidate_search ? 3 : 2) * stored->construction_candidates;
            const auto count = static_cast<uint32_t>(ids.size());
            if (grid8) {
                grid8_graph[i] = uhg_detail::ReadGridCng8Row(reader, i, count, bound);
            } else {
                grid_graph[i] = uhg_detail::ReadGridRngRow(reader, i, count, bound);
            }
            continue;
        }
        read_vector(reader, graph[i], param_->max_degree);
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(graph[i].size() <= param_->max_degree, "invalid UHG degree");
        std::unordered_set<uint32_t> unique;
        for (auto neighbor : graph[i]) {
            // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
            CHECK_ARGUMENT(neighbor < ids.size() && neighbor != i && unique.insert(neighbor).second,
                           "invalid UHG edge");
        }
    }
    auto [dense, sparse] = make_guides();
    read_guide(reader, dense);
    read_guide(reader, sparse);
    // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
    CHECK_ARGUMENT(dense->GetNumElements() == static_cast<int64_t>(ids.size()) &&
                       sparse->GetNumElements() == static_cast<int64_t>(ids.size()),
                   "inconsistent UHG guide sizes");
    for (auto id : ids) {
        // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
        CHECK_ARGUMENT(dense->CheckIdExist(id) && sparse->CheckIdExist(id),
                       "inconsistent UHG guide IDs");
    }
    FlattenInterfacePtr dense_codes;
    FlattenInterfacePtr sparse_codes;
    if (magic != 0x55484701) {
        bool forward_vectors = false;
        StreamReader::ReadObj(reader, forward_vectors);
        if (forward_vectors) {
            std::tie(dense_codes, sparse_codes) = make_distance_cells();
            dense_codes->Deserialize(reader);
            sparse_codes->Deserialize(reader);
            // NOLINTNEXTLINE(readability-simplify-boolean-expr): CHECK_ARGUMENT negates its condition.
            CHECK_ARGUMENT(
                dense_codes->TotalCount() == ids.size() && sparse_codes->TotalCount() == ids.size(),
                "inconsistent UHG forward vector counts");
        }
    }
    auto visited_pool = std::make_shared<VisitedListPool>(1, allocator_, ids.size(), allocator_);
    reusable_dense_guide_ = match_dense_guide(dense, dense_codes, ids);
    dense_codes_ = std::move(dense_codes);
    sparse_codes_ = std::move(sparse_codes);
    visited_pool_ = std::move(visited_pool);
    dense_ = std::move(dense);
    sparse_ = std::move(sparse);
    ids_ = std::move(ids);
    norms_ = std::move(norms);
    graph_ = std::move(graph);
    rng_graph_ = std::move(rng_graph);
    grid_graph_ = std::move(grid_graph);
    grid8_graph_ = std::move(grid8_graph);
    positions_ = std::move(positions);
    if (exact_rng || grid_rng) {
        // Preserve the construction parameters that describe these serialized rows on re-save.
        param_ = std::move(stored);
    }
    label_table_ = dense_->label_table_;
}
}  // namespace vsag
