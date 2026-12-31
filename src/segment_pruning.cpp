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

#include "vsag/segment_pruning.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <queue>
#include <shared_mutex>
#include <tuple>
#include <utility>

#include "common.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/partition/balanced_kmeans.h"
#include "metric_type.h"
#include "quantization/rabitq_quantization/segment_quantizer.h"
#include "storage/serialization.h"
#include "utils/float_utils.h"
#include "utils/search_threshold.h"
#include "vsag/constants.h"
#include "vsag/segment_router.h"

namespace vsag {
namespace {

constexpr uint32_t MAX_NODES = 256;  // One byte per edge.
constexpr uint32_t DEGREE = 4;
constexpr uint32_t SUMMARY_VERSION = 1;
constexpr uint32_t SUMMARY_MAGIC = 0x53454750;
constexpr uint32_t ROUTER_MAGIC = 0x53475254;
constexpr uint32_t ROUTER_VERSION = 1;

void
require(bool valid, const char* message) {
    CHECK_ARGUMENT(valid, message);
}

MetricType
parse_metric(const SegmentOptions& options) {
    require(options.iterations > 0, "iterations must be positive");
    if (options.metric == METRIC_L2) {
        return MetricType::METRIC_TYPE_L2SQR;
    }
    if (options.metric == METRIC_IP) {
        return MetricType::METRIC_TYPE_IP;
    }
    require(options.metric == METRIC_COSINE, "expected l2, ip or cosine");
    return MetricType::METRIC_TYPE_COSINE;
}

bool
finite_float(const float& value) {
    // Read the object representation by reference. With finite-math-only, Clang can assume
    // a float passed by value is finite and eliminate even an exponent-bit test.
    return (BitCast<uint32_t>(value) & 0x7F800000U) != 0x7F800000U;
}

bool
finite_vector(const float* data, uint64_t size) {
    return std::all_of(data, data + size, finite_float);
}

// Keep L2/IP inputs in place. Use an ordered norm for cosine distance cutoffs.
const float*
prepare_rows(const DatasetPtr& dataset, MetricType metric, std::vector<float>& normalized) {
    require(dataset and dataset->GetNumElements() > 0 and dataset->GetDim() > 0 and
                dataset->GetDim() <= INT32_MAX and dataset->GetFloat32Vectors() != nullptr,
            "expected nonempty dense FP32 vectors");
    const auto count = static_cast<uint64_t>(dataset->GetNumElements());
    const auto dim = static_cast<uint64_t>(dataset->GetDim());
    require(count <= PTRDIFF_MAX / sizeof(float) / dim, "input shape overflows");
    const auto* data = dataset->GetFloat32Vectors();
    require(finite_vector(data, count * dim), "vectors must be finite");
    if (metric != MetricType::METRIC_TYPE_COSINE) {
        return data;
    }
    normalized.resize(count * dim);
    for (uint64_t i = 0; i < count; ++i) {
        const auto* row = data + i * dim;
        float squared = 0;
        for (uint64_t d = 0; d < dim; ++d) {
            squared += row[d] * row[d];
        }
        const float norm = squared == 0 ? 1.0F : std::sqrt(squared);
        for (uint64_t d = 0; d < dim; ++d) {
            normalized[i * dim + d] = row[d] / norm;
        }
        require(finite_float(norm), "cosine norm overflow");
    }
    require(finite_vector(normalized.data(), normalized.size()), "invalid cosine input");
    return normalized.data();
}

double
distance(const float* a, const float* b, uint64_t dim) {
    double sum = 0;
    for (uint64_t d = 0; d < dim; ++d) {
        const double delta = static_cast<double>(a[d]) - b[d];
        sum += delta * delta;
    }
    return std::sqrt(sum);
}

struct Interval {
    double lower;
    double upper;
};

// The support function of a Euclidean ball bounds 1 - dot(q, x) for both IP and cosine.
// For L2, do the triangle inequality in Euclidean units before squaring either endpoint.
struct BallScore {
    double score;
    double scale;
    double dim;
    double magnitude;
    bool l2;

    [[nodiscard]] Interval
    Bounds(double radius) const {
        // Widen the double-precision interval for FP32 accumulation and normalization.
        const double slack = 8.0 * (dim + 2) * std::numeric_limits<float>::epsilon();
        if (l2) {
            // Allow cancellation at the ball boundary and flush-to-zero in each component.
            const double roundoff =
                8.0 * (dim + 2) * std::numeric_limits<double>::epsilon() * (score + radius);
            const double underflow = dim * std::numeric_limits<float>::min();
            const double lo = std::max(0.0, score - radius - roundoff);
            const double hi = score + radius + roundoff;
            return {std::max(0.0, lo * lo * (1 - slack) - underflow),
                    hi * hi * (1 + slack) + underflow};
        }
        const double error = radius * scale + slack * (1 + magnitude + radius * scale);
        return {score - error, score + error};
    }
};

struct Query {
    Query(const SearchRequest& request, MetricType metric) : metric(metric) {
        require(request.mode_ == SearchMode::KNN_SEARCH and request.topk_ > 0 and request.query_ and
                    request.query_->GetNumElements() == 1 and not request.distance_batch_func_ and
                    not request.enable_iterator_search_ and not request.profile_,
                "segment pruning requires one dense KNN query with built-in scoring");
        require(not request.threshold_ or finite_float(*request.threshold_),
                "threshold must be finite");
        data = prepare_rows(request.query_, metric, normalized);
        dim = request.query_->GetDim();
        if (metric != MetricType::METRIC_TYPE_L2SQR) {
            double sum = 0;
            for (uint64_t d = 0; d < dim; ++d) {
                sum += static_cast<double>(data[d]) * data[d];
            }
            norm = std::sqrt(sum);
        }
    }

    [[nodiscard]] BallScore
    Measure(const float* center) const {
        if (metric == MetricType::METRIC_TYPE_L2SQR) {
            return {distance(data, center, dim), 1, static_cast<double>(dim), 0, true};
        }
        double dot = 0;
        double magnitude = 0;
        for (uint64_t d = 0; d < dim; ++d) {
            const double term = static_cast<double>(data[d]) * center[d];
            dot += term;
            magnitude += std::abs(term);
        }
        // Cancellation can make the dot product small despite large absolute terms.
        return {1 - dot, norm, static_cast<double>(dim), magnitude, false};
    }

    MetricType metric;
    std::vector<float> normalized;
    const float* data;
    uint64_t dim;
    double norm{0};
};

struct Node {
    double radius{0};
    double cover{0};
    std::array<uint8_t, DEGREE> neighbors{};
};

void
check_binary(bool valid) {
    if (not valid) {
        throw VsagException(ErrorType::INVALID_BINARY, "invalid segment routing metadata");
    }
}

template <typename Write>
Binary
serialize_checked(const Write& write) {
    CountingStreamWriter counter;
    write(counter);
    Binary result;
    result.size = counter.GetCursor() + sizeof(uint32_t);
    result.data.reset(new int8_t[result.size]);
    auto* bytes = reinterpret_cast<char*>(result.data.get());
    BufferStreamWriter writer(bytes);
    write(writer);
    const auto checksum =
        StreamHeader::CalculateChecksum(std::string_view(bytes, counter.GetCursor()));
    StreamWriter::WriteObj(writer, checksum);
    return result;
}

ReadFuncStreamReader
checked_reader(const Binary& binary) {
    check_binary(binary.data and binary.size > sizeof(uint32_t) and binary.size <= PTRDIFF_MAX);
    const auto length = binary.size - sizeof(uint32_t);
    const auto* bytes = reinterpret_cast<const char*>(binary.data.get());
    uint32_t checksum;
    std::memcpy(&checksum, bytes + length, sizeof(checksum));
    check_binary(checksum == StreamHeader::CalculateChecksum(std::string_view(bytes, length)));
    return {[bytes, length](uint64_t offset, uint64_t size, void* dest) {
                check_binary(offset <= length and size <= length - offset);
                std::memcpy(dest, bytes + offset, size);
            },
            0,
            length};
}

bool
valid_radius(double radius, uint32_t dim) {
    // Distances between finite FP32 vectors and the sum of two such distances fit here.
    // Use bits so fast-math also rejects NaN, infinity and negative radii.
    const double limit =
        4.0 * std::sqrt(static_cast<double>(dim)) * std::numeric_limits<float>::max();
    return BitCast<uint64_t>(radius) <= BitCast<uint64_t>(limit);
}

}  // namespace

tl::expected<std::vector<std::vector<int64_t>>, Error>
balanced_kmeans_partition(const DatasetPtr& base,
                          uint32_t segment_count,
                          const SegmentOptions& options) {
    SAFE_CALL({
        std::vector<float> normalized;
        const auto* data = prepare_rows(base, parse_metric(options), normalized);
        const auto count = static_cast<uint64_t>(base->GetNumElements());
        require(segment_count > 0 and segment_count <= count, "invalid segment count");
        const auto labels =
            balanced_kmeans(data, count, base->GetDim(), segment_count, options.iterations);
        std::vector<std::vector<int64_t>> result(segment_count);
        for (uint64_t i = 0; i < count; ++i) {
            result[labels[i]].push_back(static_cast<int64_t>(i));
        }
        return result;
    });
}

struct SegmentSummary::Impl {
    MetricType metric;
    std::vector<float> center;
    double radius{0};
    std::shared_ptr<Allocator> allocator;
    std::unique_ptr<SegmentQuantizer> quantizer;
    using Decoder = SegmentQuantizer::Decoder;
    Decoder decoder{Decoder::ORDERED};
    std::vector<uint8_t> codes;
    std::vector<Node> nodes;
    uint32_t decoded_checksum{0};

    void
    InitGraph(uint32_t size) {
        // Rotations can outlive the first summary that used them.
        static const auto graph_allocator = SafeAllocator::FactoryDefaultAllocator();
        allocator = graph_allocator;
        const auto dim = static_cast<int>(center.size());
        quantizer = std::make_unique<SegmentQuantizer>(dim, allocator.get());
        codes.resize(quantizer->GetCodeSize() * size);
        nodes.resize(size);
    }

    void
    Build(const DatasetPtr& base, const SegmentOptions& options) {
        metric = parse_metric(options);
        require(options.graph_nodes <= MAX_NODES, "graph_nodes must be in [0, 256]");
        std::vector<float> normalized;
        const auto* data = prepare_rows(base, metric, normalized);
        const auto count = static_cast<uint64_t>(base->GetNumElements());
        const auto dim = static_cast<uint64_t>(base->GetDim());
        center.resize(dim);
        std::vector<double> sum(dim);
        for (uint64_t i = 0; i < count; ++i) {
            for (uint64_t d = 0; d < dim; ++d) {
                sum[d] += data[i * dim + d];
            }
        }
        for (uint64_t d = 0; d < dim; ++d) {
            center[d] = static_cast<float>(sum[d] / static_cast<double>(count));
        }
        for (uint64_t i = 0; i < count; ++i) {
            radius = std::max(radius, distance(center.data(), data + i * dim, dim));
        }
        if (options.graph_nodes == 0 or radius == 0) {
            return;
        }

        const auto size = static_cast<uint32_t>(std::min<uint64_t>(count, options.graph_nodes));
        InitGraph(size);
        // The FHT is data-independent. Train with the already computed segment mean.
        quantizer->Train(center.data(), 1);
        const auto labels = balanced_kmeans(data, count, dim, size, options.iterations);
        std::vector<double> sums(size * dim);
        std::vector<uint64_t> counts(size);
        for (uint64_t i = 0; i < count; ++i) {
            ++counts[labels[i]];
            for (uint64_t d = 0; d < dim; ++d) {
                sums[labels[i] * dim + d] += data[i * dim + d];
            }
        }
        std::vector<float> decoded(size * dim);
        std::vector<float> scratch(dim);
        for (uint32_t i = 0; i < size; ++i) {
            auto* row = decoded.data() + i * dim;
            for (uint64_t d = 0; d < dim; ++d) {
                row[d] = static_cast<float>(sums[i * dim + d] / static_cast<double>(counts[i]));
            }
            auto* code = codes.data() + i * quantizer->GetCodeSize();
            require(quantizer->EncodeOne(row, code), "cannot encode segment center");
            quantizer->DecodeCenter(code, row, scratch.data(), decoder);
            require(finite_vector(row, dim), "cannot represent segment centers with RaBitQ");
        }
        // Measure against the decoded representative. This includes quantization error and
        // covers every row, including outliers, without assuming a probabilistic error rate.
        for (uint64_t i = 0; i < count; ++i) {
            auto& node = nodes[labels[i]];
            const auto* row = decoded.data() + labels[i] * dim;
            node.radius = std::max(node.radius, distance(data + i * dim, row, dim));
        }
        Connect(decoded, dim);
        decoded_checksum = StreamHeader::CalculateChecksum(std::string_view(
            reinterpret_cast<const char*>(decoded.data()), decoded.size() * sizeof(float)));
    }

    void
    Connect(const std::vector<float>& decoded, uint64_t dim) {
        // A neighborhood ball certifies all outgoing neighbors with one decoded center.
        std::vector<std::pair<double, uint32_t>> candidates;
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            candidates.clear();
            for (uint32_t j = 0; j < nodes.size(); ++j) {
                if (i != j) {
                    candidates.emplace_back(
                        distance(decoded.data() + i * dim, decoded.data() + j * dim, dim), j);
                }
            }
            const auto degree = std::min<uint64_t>(candidates.size(), DEGREE);
            std::partial_sort(candidates.begin(),
                              candidates.begin() + static_cast<int64_t>(degree),
                              candidates.end());
            auto& node = nodes[i];
            node.cover = node.radius;
            for (uint32_t k = 0; k < degree; ++k) {
                const auto& edge = candidates[k];
                node.neighbors[k] = static_cast<uint8_t>(edge.second);
                node.cover = std::max(node.cover, edge.first + nodes[edge.second].radius);
            }
        }
    }

    [[nodiscard]] Interval
    Ball(const Query& query) const {
        require(query.metric == metric and query.dim == center.size(),
                "inconsistent segment metric or dimension");
        return query.Measure(center.data()).Bounds(radius);
    }

    // Rank estimates only. The graph covering bounds continue to use the original codes.
    [[nodiscard]] std::optional<float>
    Estimate(const float* rotated, float* normalized, const std::vector<uint8_t>& packed) const {
        const float norm = quantizer->NormalizeQuery(rotated, normalized);
        const auto stride = quantizer->GetCodeSize();
        float best = std::numeric_limits<float>::max();
        constexpr auto block = RaBitQuantizer<>::FASTSCAN_BATCH_SIZE;
        for (uint64_t i = 0; i < nodes.size();) {
            const auto* code = codes.data() + i * stride;
            float scores[block];
            uint64_t batch = 1;
            if (i * stride < packed.size()) {
                batch = block;
                quantizer->ComputePackedBinaryBlock(
                    normalized, norm, packed.data() + i * stride, scores);
            } else {
                scores[0] = quantizer->ComputeTailDistance(normalized, norm, code);
            }
            for (uint64_t j = 0; j < batch; ++j) {
                if (not finite_float(scores[j])) {
                    return std::nullopt;
                }
                best = std::min(best, scores[j]);
            }
            i += batch;
        }
        return std::max(0.0F, best);
    }

    [[nodiscard]] SegmentProbe
    Probe(const Query& query, Interval ball, const std::optional<float>& threshold) const {
        SegmentProbe result{SegmentDecision::SEARCH, ball.lower, ball.upper};
        if (not threshold) {
            return result;
        }
        if (ball.lower > *threshold) {
            result.decision = SegmentDecision::SKIP_BALL;
            return result;
        }
        if (nodes.empty() or decoder == Decoder::UNVERIFIED or ball.upper <= *threshold) {
            return result;
        }

        // A graph miss alone cannot rule out a segment. Each node must be checked directly
        // or excluded by a previously checked neighborhood, including disconnected nodes.
        std::array<bool, MAX_NODES> covered{};
        std::vector<float> decoded(query.dim);
        std::vector<float> scratch(query.dim);
        double lower = ball.upper;
        for (uint32_t i = 0; i < nodes.size(); ++i) {
            if (covered[i]) {
                continue;
            }
            ++result.visited_nodes;
            const auto* code = codes.data() + i * quantizer->GetCodeSize();
            quantizer->DecodeCenter(code, decoded.data(), scratch.data(), decoder);
            if (not finite_vector(decoded.data(), query.dim)) {
                return result;
            }
            const auto score = query.Measure(decoded.data());
            const auto& node = nodes[i];
            const auto bounds = score.Bounds(node.radius);
            result.upper_bound = std::min(result.upper_bound, bounds.upper);
            if (bounds.lower <= *threshold) {
                return result;
            }
            const auto neighborhood = score.Bounds(node.cover);
            if (neighborhood.lower > *threshold) {
                lower = std::min(lower, neighborhood.lower);
                for (uint32_t k = 0; k < DEGREE and k + 1 < nodes.size(); ++k) {
                    covered[node.neighbors[k]] = true;
                }
            } else {
                lower = std::min(lower, bounds.lower);
            }
        }
        result.lower_bound = std::max(ball.lower, lower);
        result.decision = SegmentDecision::SKIP_RABITQ;
        return result;
    }

    void
    Write(StreamWriter& writer) const {
        StreamWriter::WriteObj(writer, SUMMARY_MAGIC);
        StreamWriter::WriteObj(writer, SUMMARY_VERSION);
        StreamWriter::WriteObj(writer, static_cast<uint32_t>(metric));
        StreamWriter::WriteObj(writer, static_cast<uint32_t>(center.size()));
        StreamWriter::WriteObj(writer, static_cast<uint32_t>(nodes.size()));
        StreamWriter::WriteObj(writer, radius);
        writer.Write(reinterpret_cast<const char*>(center.data()), center.size() * sizeof(float));
        if (not nodes.empty()) {
            StreamWriter::WriteObj(writer, decoded_checksum);
            quantizer->Serialize(writer);
            writer.Write(reinterpret_cast<const char*>(codes.data()), codes.size());
            for (const auto& node : nodes) {
                StreamWriter::WriteObj(writer, node.radius);
                StreamWriter::WriteObj(writer, node.cover);
                StreamWriter::WriteObj(writer, node.neighbors);
            }
        }
    }

    [[nodiscard]] bool
    VerifyCenters(Decoder order) const {
        std::vector<float> decoded(center.size());
        std::vector<float> scratch(center.size());
        auto crc = StreamHeader::InitialChecksum();
        for (uint64_t i = 0; i < nodes.size(); ++i) {
            quantizer->DecodeCenter(
                codes.data() + i * quantizer->GetCodeSize(), decoded.data(), scratch.data(), order);
            check_binary(finite_vector(decoded.data(), decoded.size()));
            crc = StreamHeader::UpdateChecksum(
                crc,
                std::string_view(reinterpret_cast<const char*>(decoded.data()),
                                 decoded.size() * sizeof(float)));
        }
        return StreamHeader::FinalizeChecksum(crc) == decoded_checksum;
    }

    void
    Read(StreamReader& reader) {
        uint32_t magic;
        uint32_t version;
        uint32_t type;
        uint32_t dim;
        uint32_t size;
        StreamReader::ReadObj(reader, magic);
        StreamReader::ReadObj(reader, version);
        StreamReader::ReadObj(reader, type);
        StreamReader::ReadObj(reader, dim);
        StreamReader::ReadObj(reader, size);
        StreamReader::ReadObj(reader, radius);
        check_binary(magic == SUMMARY_MAGIC and version == SUMMARY_VERSION and
                     type <= static_cast<uint32_t>(MetricType::METRIC_TYPE_COSINE) and dim > 0 and
                     dim <= INT32_MAX and size <= MAX_NODES and valid_radius(radius, dim) and
                     dim <= (reader.Length() - reader.GetCursor()) / sizeof(float));
        metric = static_cast<MetricType>(type);
        center.resize(dim);
        reader.Read(reinterpret_cast<char*>(center.data()), dim * sizeof(float));
        check_binary(finite_vector(center.data(), dim));
        if (size > 0) {
            check_binary((reader.Length() - reader.GetCursor()) / size >= (dim + 7) / 8);
            InitGraph(size);
            StreamReader::ReadObj(reader, decoded_checksum);
            quantizer->DeserializeChecked(reader);
            reader.Read(reinterpret_cast<char*>(codes.data()), codes.size());
            for (auto& node : nodes) {
                StreamReader::ReadObj(reader, node.radius);
                StreamReader::ReadObj(reader, node.cover);
                StreamReader::ReadObj(reader, node.neighbors);
                check_binary(valid_radius(node.radius, dim) and valid_radius(node.cover, dim) and
                             node.cover >= node.radius);
                for (auto id : node.neighbors) {
                    check_binary(id < size);
                }
            }
            // Only the covering radii depend on decoded centers. Ranking uses the
            // checksummed model and codes directly, even for unknown legacy orders.
            if (not VerifyCenters(Decoder::ORDERED)) {
                decoder = dim >= 256 and VerifyCenters(Decoder::LEGACY_AVX512)
                              ? Decoder::LEGACY_AVX512
                              : Decoder::UNVERIFIED;
            }
        }
        check_binary(reader.GetCursor() == reader.Length());
    }

    static tl::expected<std::shared_ptr<Impl>, Error>
    Decode(const Binary& binary) {
        try {
            auto reader = checked_reader(binary);
            auto model = std::make_shared<Impl>();
            model->Read(reader);
            return model;
        } catch (const std::bad_alloc& e) {
            return tl::unexpected(Error(ErrorType::NO_ENOUGH_MEMORY, e.what()));
        } catch (const std::exception& e) {
            return tl::unexpected(Error(ErrorType::INVALID_BINARY, e.what()));
        }
    }
};

SegmentSummary::SegmentSummary(std::shared_ptr<Impl> impl) : impl_(std::move(impl)) {
}

tl::expected<SegmentSummaryPtr, Error>
SegmentSummary::Build(const DatasetPtr& base, const SegmentOptions& options) {
    SAFE_CALL({
        auto impl = std::make_shared<Impl>();
        impl->Build(base, options);
        return SegmentSummaryPtr(new SegmentSummary(std::move(impl)));
    });
}

tl::expected<SegmentProbe, Error>
SegmentSummary::Probe(const SearchRequest& request) const {
    SAFE_CALL({
        const Query query(request, impl_->metric);
        return impl_->Probe(query, impl_->Ball(query), request.threshold_);
    });
}

tl::expected<Binary, Error>
SegmentSummary::Serialize() const {
    SAFE_CALL({ return serialize_checked([&](StreamWriter& writer) { impl_->Write(writer); }); });
}

tl::expected<SegmentSummaryPtr, Error>
SegmentSummary::Deserialize(const Binary& binary) {
    auto model = Impl::Decode(binary);
    if (not model) {
        return tl::unexpected(model.error());
    }
    SAFE_CALL({ return SegmentSummaryPtr(new SegmentSummary(std::move(*model))); });
}

namespace {

struct Route {
    uint64_t id;
    Interval ball;
};

using Hit = std::pair<float, int64_t>;
using HitHeap = std::priority_queue<Hit>;

void
merge_hits(HitHeap& heap, const DatasetPtr& hits, SearchRequest& request) {
    require(hits and hits->GetNumElements() == 1 and hits->GetDim() >= 0 and
                hits->GetDim() <= request.topk_ and
                (hits->GetDim() == 0 or
                 (hits->GetIds() != nullptr and hits->GetDistances() != nullptr)),
            "invalid segment KNN result");
    const auto k = static_cast<uint64_t>(request.topk_);
    for (int64_t i = 0; i < hits->GetDim(); ++i) {
        const auto& dist = hits->GetDistances()[i];
        require(finite_float(dist), "nonfinite segment distance");
        if (request.threshold_ and dist > *request.threshold_) {
            continue;
        }
        Hit hit{dist, hits->GetIds()[i]};
        if (heap.size() < k or hit < heap.top()) {
            heap.push(hit);
            if (heap.size() > k) {
                heap.pop();
            }
        }
    }
    if (heap.size() == k) {
        // Every admitted hit passed the previous ceiling. This can only tighten it.
        request.threshold_ = heap.top().first;
    }
}

DatasetPtr
pack_hits(HitHeap& heap, Allocator* allocator) {
    auto result = Dataset::Make()
                      ->NumElements(1)
                      ->Dim(static_cast<int64_t>(heap.size()))
                      ->Owner(true, allocator);
    auto* ids = AllocateThresholdArray<int64_t>(heap.size(), allocator);
    result->Ids(ids);
    auto* distances = AllocateThresholdArray<float>(heap.size(), allocator);
    result->Distances(distances);
    while (not heap.empty()) {
        ids[heap.size() - 1] = heap.top().second;
        distances[heap.size() - 1] = heap.top().first;
        heap.pop();
    }
    return result;
}

}  // namespace

tl::expected<SegmentSearchResult, Error>
search_segments(const std::vector<SegmentSummaryPtr>& summaries,
                const SearchRequest& request,
                const SegmentSearchFn& search) {
    SAFE_CALL({
        CHECK_ARGUMENT(search, "a segment search callback is required");
        auto metric = MetricType::METRIC_TYPE_L2SQR;
        for (const auto& summary : summaries) {
            if (summary) {
                metric = summary->impl_->metric;
                break;
            }
        }
        const Query query(request, metric);
        SegmentSearchResult result;
        std::vector<Route> routes;
        routes.reserve(summaries.size());
        // Validate all summaries before the first callback. Never skip a missing summary.
        for (uint64_t i = 0; i < summaries.size(); ++i) {
            Route route;
            route.id = i;
            route.ball.lower = std::numeric_limits<double>::lowest();
            route.ball.upper = std::numeric_limits<double>::max();
            if (summaries[i]) {
                route.ball = summaries[i]->impl_->Ball(query);
                if (request.threshold_ and route.ball.lower > *request.threshold_) {
                    ++result.skipped_by_ball;
                    continue;
                }
            }
            routes.push_back(route);
        }
        auto first = routes.begin();
        if (not request.threshold_ and first != routes.end()) {
            // A wide ball can enclose the query yet have no close points. Start with the
            // tightest upper bound, but only actual eligible hits may set the cutoff.
            const auto seed =
                std::min_element(first, routes.end(), [](const Route& a, const Route& b) {
                    return a.ball.upper < b.ball.upper;
                });
            std::iter_swap(first, seed);
            ++first;
        }
        std::sort(first, routes.end(), [](const Route& a, const Route& b) {
            return std::tie(a.ball.lower, a.ball.upper, a.id) <
                   std::tie(b.ball.lower, b.ball.upper, b.id);
        });

        auto local = request;
        HitHeap heap;
        for (uint64_t i = 0; i < routes.size(); ++i) {
            const auto& route = routes[i];
            const auto& summary = summaries[route.id];
            if (summary) {
                const auto probe = summary->impl_->Probe(query, route.ball, local.threshold_);
                result.visited_nodes += probe.visited_nodes;
                if (probe.decision == SegmentDecision::SKIP_BALL) {
                    // Lower bounds are sorted, and all missing summaries came first.
                    result.skipped_by_ball += routes.size() - i;
                    break;
                }
                if (probe.decision == SegmentDecision::SKIP_RABITQ) {
                    ++result.skipped_by_rabitq;
                    continue;
                }
            }
            auto hits = search(route.id, local);
            if (not hits) {
                return tl::unexpected(hits.error());
            }
            ++result.searched;
            merge_hits(heap, hits.value(), local);
        }
        result.neighbors = pack_hits(heap, request.search_allocator_);
        return result;
    });
}

// The coordinator and the existing segment search share the same immutable summary
// representation. No serialized offsets, index objects or database callbacks are needed.
struct SegmentRouter::Impl {
    struct Entry {
        uint64_t version;
        SegmentSummaryPtr summary;
        std::vector<uint8_t> packed;
    };
    using Score = std::pair<float, uint64_t>;

    mutable std::shared_mutex mutex;
    std::map<uint64_t, Entry> entries;
    int64_t calibrated_k{0};
    std::vector<uint64_t> cumulative;

    const SegmentSummary::Impl*
    Schema() const {
        for (const auto& item : entries) {
            if (item.second.summary) {
                return item.second.summary->impl_.get();
            }
        }
        return nullptr;
    }

    static bool
    Rankable(const Entry& entry) {
        return entry.summary and not entry.summary->impl_->nodes.empty() and
               entry.summary->impl_->metric == MetricType::METRIC_TYPE_L2SQR;
    }

    // A privately decoded summary can adopt the catalog's existing immutable FHT.
    // Never mutate a caller-supplied summary, which may belong to another router.
    void
    Register(uint64_t id,
             uint64_t version,
             SegmentSummaryPtr summary,
             std::shared_ptr<SegmentSummary::Impl> decoded = nullptr) {
        std::unique_lock lock(mutex);
        const auto current = entries.find(id);
        require(current == entries.end() or current->second.version < version,
                "segment version must increase");
        const auto* incoming = decoded ? decoded.get() : (summary ? summary->impl_.get() : nullptr);
        if (const auto* schema = incoming != nullptr ? Schema() : nullptr) {
            require(schema->metric == incoming->metric and
                        schema->center.size() == incoming->center.size(),
                    "incompatible segment metric or dimension");
        }
        if (decoded) {
            if (decoded->quantizer) {
                for (const auto& item : entries) {
                    const auto& other = item.second.summary;
                    if (other and other->impl_->quantizer and
                        decoded->quantizer->HasSameFhtRotation(*other->impl_->quantizer)) {
                        decoded->quantizer->ShareFusedModelFrom(*other->impl_->quantizer);
                        break;
                    }
                }
            }
            summary.reset(new SegmentSummary(std::move(decoded)));
        }
        Entry entry{version, std::move(summary), {}};
        if (Rankable(entry)) {
            const auto& model = *entry.summary->impl_;
            entry.packed =
                model.quantizer->PackBinaryBlocks(model.codes.data(), model.nodes.size());
        }
        entries.insert_or_assign(id, std::move(entry));
        Invalidate();
    }

    void
    Invalidate() {
        calibrated_k = 0;
        cumulative.clear();
    }

    // Scores are in external ID order. Never silently drop a bad estimate, since
    // changing the set being ranked would invalidate the calibrated positions.
    bool
    Scores(const float* query, std::vector<Score>& scores) const {
        scores.clear();
        scores.reserve(entries.size());
        // All rankable entries use the same L2/FP32 query layout. Reuse one scratch
        // buffer per call, applying each segment's own rotated centroid afterwards.
        const SegmentQuantizer* rotation = nullptr;
        std::vector<float> rotated;
        std::vector<float> normalized;
        for (const auto& item : entries) {
            if (Rankable(item.second)) {
                const auto& model = *item.second.summary->impl_;
                if (rotated.empty()) {
                    normalized.resize(model.center.size());
                    rotated.resize(model.center.size());
                }
                if (rotation == nullptr or not rotation->HasSameFhtRotation(*model.quantizer)) {
                    rotation = model.quantizer.get();
                    rotation->RotateQuery(query, rotated.data());
                }
                auto score = model.Estimate(rotated.data(), normalized.data(), item.second.packed);
                if (not score) {
                    return false;
                }
                scores.emplace_back(*score, item.first);
            }
        }
        return true;
    }

    // Use the smallest m where cumulative_count[m] >= ceil((n + 1) * confidence).
    // An unobserved quantile or a mismatched request keeps all segments eligible.
    uint64_t
    Budget(const SearchRequest& request, double confidence) const {
        if (calibrated_k != request.topk_ or confidence == 1.0 or request.enable_filter_ or
            request.enable_bitset_filter_ or request.enable_attribute_filter_) {
            return entries.size();
        }
        const auto denominator = static_cast<double>(cumulative.back() + 1);
        const auto pos = std::lower_bound(cumulative.begin(),
                                          cumulative.end(),
                                          confidence,
                                          [denominator](uint64_t sum, double p) {
                                              return static_cast<double>(sum) / denominator < p;
                                          });
        return static_cast<uint64_t>(pos - cumulative.begin()) + 1;
    }
};

SegmentRouter::SegmentRouter() : impl_(std::make_unique<Impl>()) {
}

SegmentRouter::~SegmentRouter() = default;

tl::expected<void, Error>
SegmentRouter::AddSegment(uint64_t id, uint64_t version, const Binary& binary) {
    auto model = SegmentSummary::Impl::Decode(binary);
    if (not model) {
        return tl::unexpected(model.error());
    }
    SAFE_CALL({ impl_->Register(id, version, nullptr, std::move(*model)); });
}

tl::expected<void, Error>
SegmentRouter::AddSegment(uint64_t id, uint64_t version, SegmentSummaryPtr summary) {
    SAFE_CALL({ impl_->Register(id, version, std::move(summary)); });
}

tl::expected<void, Error>
SegmentRouter::RemoveSegment(uint64_t id, uint64_t version) {
    SAFE_CALL({
        std::unique_lock lock(impl_->mutex);
        const auto it = impl_->entries.find(id);
        require(it != impl_->entries.end() and it->second.version == version,
                "unknown segment or version mismatch");
        impl_->entries.erase(it);
        impl_->Invalidate();
    });
}

tl::expected<SegmentRoutingCalibration, Error>
SegmentRouter::Calibrate(const DatasetPtr& queries,
                         int64_t topk,
                         const std::vector<std::vector<uint64_t>>& truth_segment_ids) const {
    SAFE_CALL({
        std::shared_lock lock(impl_->mutex);
        const auto* schema = impl_->Schema();
        require(schema and schema->metric == MetricType::METRIC_TYPE_L2SQR,
                "rank calibration requires L2 summaries");
        std::vector<float> scratch;
        const auto* data = prepare_rows(queries, schema->metric, scratch);
        const auto dim = schema->center.size();
        require(topk > 0 and static_cast<uint64_t>(queries->GetDim()) == dim and
                    static_cast<uint64_t>(queries->GetNumElements()) == truth_segment_ids.size(),
                "invalid calibration k, dimension or number of target lists");

        SegmentRoutingCalibration result;
        result.topk = topk;
        for (const auto& item : impl_->entries) {
            result.segments.emplace_back(item.first, item.second.version);
            if (Impl::Rankable(item.second)) {
                result.rank_counts.push_back(0);
            }
        }
        require(not result.rank_counts.empty(), "no rankable RaBitQ summaries");
        std::vector<Impl::Score> scores;
        for (uint64_t i = 0; i < truth_segment_ids.size(); ++i) {
            const auto& targets = truth_segment_ids[i];
            require(not targets.empty(), "each calibration query needs top-k segment IDs");
            require(impl_->Scores(data + i * dim, scores), "nonfinite calibration estimate");

            // Find the last true segment under the same (score, id) ordering as Select.
            // Segments without a graph are always candidates, so consume no rank slots.
            auto worst = Impl::Score{};
            for (const auto id : targets) {
                require(impl_->entries.count(id) != 0, "unknown true segment ID");
                const auto it = std::lower_bound(
                    scores.begin(), scores.end(), id, [](const Impl::Score& score, uint64_t key) {
                        return score.second < key;
                    });
                if (it != scores.end() and it->second == id) {
                    worst = std::max(worst, *it);
                }
            }
            const auto bin = std::count_if(
                scores.begin(), scores.end(), [&](const auto& score) { return score < worst; });
            ++result.rank_counts[bin];
        }
        return result;
    });
}

tl::expected<void, Error>
SegmentRouter::SetCalibration(const SegmentRoutingCalibration& calibration) {
    SAFE_CALL({
        std::unique_lock lock(impl_->mutex);
        require(calibration.topk > 0 and calibration.segments.size() == impl_->entries.size(),
                "invalid calibration k or segment count");
        uint64_t index = 0;
        uint64_t rankable = 0;
        for (const auto& item : impl_->entries) {
            const auto& key = calibration.segments[index++];
            require(key.first == item.first and key.second == item.second.version,
                    "calibration does not match segment IDs and versions");
            rankable += Impl::Rankable(item.second);
        }
        require(rankable > 0 and rankable == calibration.rank_counts.size(),
                "calibration does not match rankable segment count");
        // Keep n + 1 exactly representable as a double and reject overflowing input.
        constexpr uint64_t max_samples = (uint64_t{1} << 53) - 1;
        uint64_t total = 0;
        std::vector<uint64_t> cumulative;
        cumulative.reserve(rankable);
        for (const auto count : calibration.rank_counts) {
            require(count <= max_samples - total, "too many calibration samples");
            total += count;
            cumulative.push_back(total);
        }
        require(total > 0, "empty calibration histogram");
        impl_->cumulative = std::move(cumulative);
        impl_->calibrated_k = calibration.topk;
    });
}

tl::expected<std::vector<uint64_t>, Error>
SegmentRouter::Select(const SearchRequest& request, const RoutingParameters& params) const {
    SAFE_CALL({
        const auto bits = BitCast<uint64_t>(params.confidence);
        require(bits > 0 and bits <= BitCast<uint64_t>(1.0), "confidence must be in (0, 1]");
        std::shared_lock lock(impl_->mutex);
        const auto* schema = impl_->Schema();
        const Query query(request, schema ? schema->metric : MetricType::METRIC_TYPE_L2SQR);
        require(not schema or query.dim == schema->center.size(), "query dimension mismatch");
        const auto budget = impl_->Budget(request, params.confidence);
        std::vector<Impl::Score> scores;
        std::optional<Impl::Score> cutoff;
        if (budget < impl_->cumulative.size() and impl_->Scores(query.data, scores)) {
            // Preserve the score order for the linear catalog scan. Rank before applying
            // any distance cutoff, using the entire population used during calibration.
            auto ranked = scores;
            auto nth = ranked.begin() + static_cast<int64_t>(budget - 1);
            std::nth_element(ranked.begin(), nth, ranked.end());
            cutoff = *nth;
        }
        std::vector<uint64_t> selected;
        selected.reserve(impl_->entries.size());
        uint64_t pos = 0;
        for (const auto& item : impl_->entries) {
            if (cutoff and Impl::Rankable(item.second) and scores[pos++] > *cutoff) {
                continue;
            }
            const auto& summary = item.second.summary;
            if (summary and request.threshold_) {
                const auto& model = *summary->impl_;
                const auto probe = model.Probe(query, model.Ball(query), request.threshold_);
                if (probe.decision != SegmentDecision::SEARCH) {
                    continue;
                }
            }
            selected.push_back(item.first);
        }
        return selected;
    });
}

tl::expected<Binary, Error>
SegmentRouter::Serialize() const {
    SAFE_CALL({
        std::shared_lock lock(impl_->mutex);
        // One checksum covers the manifest, model bytes and calibration together.
        return serialize_checked([&](StreamWriter& writer) {
            StreamWriter::WriteObj(writer, ROUTER_MAGIC);
            StreamWriter::WriteObj(writer, ROUTER_VERSION);
            StreamWriter::WriteObj(writer, static_cast<uint64_t>(impl_->entries.size()));
            StreamWriter::WriteObj(writer, impl_->calibrated_k);
            StreamWriter::WriteObj(writer, static_cast<uint64_t>(impl_->cumulative.size()));
            uint64_t previous = 0;
            for (const auto sum : impl_->cumulative) {
                StreamWriter::WriteObj(writer, sum - previous);
                previous = sum;
            }
            for (const auto& item : impl_->entries) {
                StreamWriter::WriteObj(writer, item.first);
                StreamWriter::WriteObj(writer, item.second.version);
                const auto& summary = item.second.summary;
                CountingStreamWriter counter;
                if (summary) {
                    summary->impl_->Write(counter);
                }
                StreamWriter::WriteObj(writer, counter.GetCursor());
                if (summary) {
                    summary->impl_->Write(writer);
                }
            }
        });
    });
}

tl::expected<std::shared_ptr<SegmentRouter>, Error>
SegmentRouter::Deserialize(const Binary& snapshot) {
    try {
        auto reader = checked_reader(snapshot);
        uint32_t magic;
        uint32_t version;
        uint64_t count;
        uint64_t bins;
        SegmentRoutingCalibration calibration;
        StreamReader::ReadObj(reader, magic);
        StreamReader::ReadObj(reader, version);
        StreamReader::ReadObj(reader, count);
        StreamReader::ReadObj(reader, calibration.topk);
        StreamReader::ReadObj(reader, bins);
        const auto remaining = [&]() { return reader.Length() - reader.GetCursor(); };
        check_binary(magic == ROUTER_MAGIC and version == ROUTER_VERSION and
                     count <= remaining() / (3 * sizeof(uint64_t)) and bins <= count and
                     calibration.topk >= 0 and (calibration.topk == 0) == (bins == 0));
        calibration.rank_counts.resize(bins);
        for (auto& frequency : calibration.rank_counts) {
            StreamReader::ReadObj(reader, frequency);
        }
        auto router = std::make_shared<SegmentRouter>();
        for (uint64_t i = 0; i < count; ++i) {
            uint64_t id;
            uint64_t generation;
            uint64_t length;
            StreamReader::ReadObj(reader, id);
            StreamReader::ReadObj(reader, generation);
            StreamReader::ReadObj(reader, length);
            check_binary(length <= remaining() and
                         (i == 0 or calibration.segments.back().first < id));
            calibration.segments.emplace_back(id, generation);
            std::shared_ptr<SegmentSummary::Impl> model;
            if (length > 0) {
                auto slice = reader.Slice(length);
                model = std::make_shared<SegmentSummary::Impl>();
                model->Read(slice);
            }
            router->impl_->Register(id, generation, nullptr, std::move(model));
        }
        check_binary(remaining() == 0);
        if (bins > 0) {
            check_binary(router->SetCalibration(calibration).has_value());
        }
        return router;
    } catch (const std::bad_alloc& e) {
        return tl::unexpected(Error(ErrorType::NO_ENOUGH_MEMORY, e.what()));
    } catch (const std::exception& e) {
        return tl::unexpected(Error(ErrorType::INVALID_BINARY, e.what()));
    }
}

}  // namespace vsag
