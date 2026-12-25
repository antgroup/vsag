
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

#include "pyramid.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include "core/temp_dir.h"
#include "data/vector_generator.h"
#include "datacell/sparse_graph_datacell.h"
#include "impl/allocator/safe_allocator.h"
#include "impl/thread_pool/safe_thread_pool.h"
#include "index/index_impl.h"
#include "index_common_param.h"
#include "route_sq8_prepare.h"
#include "storage/stream_reader.h"
#include "storage/stream_writer.h"
#include "unittest.h"
#include "vsag/options.h"
#include "vsag/vsag.h"

TEST_CASE("Pyramid reserved slots are not labels", "[ut][pyramid][reserved_labels]") {
    const bool real_zero = GENERATE(false, true);
    const bool immutable = GENERATE(false, true);
    const bool streaming = GENERATE(false, true);
    const auto create = []() {
        auto result = vsag::Factory::CreateIndex("pyramid", R"({
            "dim":8,"dtype":"float32","metric_type":"ip",
            "index_param":{"base_quantization_type":"fp32","use_reorder":false}
        })");
        REQUIRE(result.has_value());
        return result.value();
    };
    auto index = create();
    int64_t id = real_zero ? 0 : 118;
    float vector[8] = {0.25F};
    float query[8] = {1.0F};
    std::string path;
    auto base = vsag::Dataset::Make()
                    ->NumElements(1)
                    ->Dim(8)
                    ->Ids(&id)
                    ->Float32Vectors(vector)
                    ->Paths(&path)
                    ->Owner(false);
    REQUIRE(index->Build(base).has_value());
    if (immutable) {
        REQUIRE(index->SetImmutable().has_value());
    }
    const auto check = [&](const auto& value) {
        CHECK(value->CheckIdExist(0) == real_zero);
        auto distance = value->CalcDistanceById(query, 0);
        CHECK(distance.has_value() == real_zero);
        if (real_zero && distance.has_value()) {
            CHECK(distance.value() == 0.75F);
        }
        auto existing = value->CalcDistanceById(query, id);
        REQUIRE(existing.has_value());
        CHECK(existing.value() == 0.75F);
    };
    check(index);
    std::stringstream stream;
    REQUIRE((streaming ? index->SerializeStreaming(stream) : index->Serialize(stream)).has_value());
    auto restored = create();
    if (immutable) {
        REQUIRE(restored->SetImmutable().has_value());
    }
    REQUIRE((streaming ? restored->DeserializeStreaming(stream) : restored->Deserialize(stream))
                .has_value());
    CHECK(restored->GetNumElements() == 1);
    check(restored);
}

namespace {

constexpr int64_t PYRAMID_TEST_DIM = 4;

struct PyramidTestIndex {
    std::shared_ptr<vsag::Allocator> allocator;
    std::shared_ptr<vsag::Pyramid> index;
};

class BlockSizeLimitGuard {
public:
    explicit BlockSizeLimitGuard(uint64_t block_size_limit)
        : previous_limit_(vsag::Options::Instance().block_size_limit()) {
        vsag::Options::Instance().set_block_size_limit(block_size_limit);
    }

    ~BlockSizeLimitGuard() {
        vsag::Options::Instance().set_block_size_limit(previous_limit_);
    }

private:
    uint64_t previous_limit_;
};

PyramidTestIndex
MakePyramidIndex(uint32_t index_min_size,
                 uint64_t build_thread_count = 1,
                 bool use_rabitq_with_sq8 = false,
                 bool split_rabitq = false,
                 bool use_mrle_split = false,
                 bool use_mrle_fp32 = false,
                 bool use_reorder = false,
                 bool store_raw_vector = false,
                 bool adaptive = false,
                 std::shared_ptr<vsag::SafeThreadPool> thread_pool = nullptr) {
    PyramidTestIndex result;
    vsag::IndexCommonParam common_param;
    common_param.dim_ = PYRAMID_TEST_DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    result.allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    common_param.allocator_ = result.allocator;
    common_param.thread_pool_ = std::move(thread_pool);

    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "base_io_type": "memory_io",
        "max_degree": 8,
        "ef_construction": 8,
        "alpha": 1.2,
        "graph_type": "nsw",
        "no_build_levels": [0],
        "index_min_size": 3
    })");
    if (split_rabitq) {
        external_param[vsag::PYRAMID_BASE_QUANTIZATION_TYPE].SetString("rabitq");
        external_param[vsag::PYRAMID_PRECISE_QUANTIZATION_TYPE].SetString("rabitq");
        external_param[vsag::PYRAMID_RABITQ_BITS_PER_DIM_BASE].SetInt(3);
        external_param[vsag::PYRAMID_RABITQ_BITS_PER_DIM_PRECISE].SetInt(5);
        external_param[vsag::PYRAMID_USE_REORDER].SetBool(true);
    }
    if (use_mrle_split) {
        external_param[vsag::PYRAMID_BASE_QUANTIZATION_TYPE].SetString(
            vsag::QUANTIZATION_TYPE_VALUE_TQ);
        external_param[vsag::PYRAMID_PRECISE_QUANTIZATION_TYPE].SetString(
            vsag::QUANTIZATION_TYPE_VALUE_RABITQ);
        external_param[vsag::PYRAMID_USE_REORDER].SetBool(true);
        external_param[vsag::INDEX_TQ_CHAIN].SetString("mrle, rabitq");
        external_param[vsag::INDEX_MRLE_DIM].SetInt(2);
        external_param[vsag::PYRAMID_RABITQ_BITS_PER_DIM_BASE].SetInt(3);
        external_param[vsag::PYRAMID_RABITQ_BITS_PER_DIM_PRECISE].SetInt(5);
    }
    if (use_mrle_fp32) {
        external_param[vsag::PYRAMID_BASE_QUANTIZATION_TYPE].SetString(
            vsag::QUANTIZATION_TYPE_VALUE_TQ);
        external_param[vsag::PYRAMID_USE_REORDER].SetBool(false);
        external_param[vsag::INDEX_TQ_CHAIN].SetString("mrle, fp32");
        external_param[vsag::INDEX_MRLE_DIM].SetInt(2);
    }
    external_param[vsag::PYRAMID_INDEX_MIN_SIZE].SetInt(index_min_size);
    external_param[vsag::PYRAMID_BUILD_THREAD_COUNT].SetUint64(build_thread_count);
    external_param[vsag::STORE_RAW_VECTOR].SetBool(store_raw_vector);
    external_param[vsag::PYRAMID_USE_REORDER].SetBool(use_rabitq_with_sq8 or split_rabitq or
                                                      use_mrle_split or use_reorder);
    if (use_rabitq_with_sq8) {
        external_param[vsag::PYRAMID_BASE_QUANTIZATION_TYPE].SetString("rabitq");
        external_param[vsag::PYRAMID_PRECISE_QUANTIZATION_TYPE].SetString("sq8");
        external_param[vsag::PYRAMID_BASE_IO_TYPE].SetString("block_memory_io");
        external_param[vsag::PYRAMID_PRECISE_IO_TYPE].SetString("block_memory_io");
        external_param[vsag::PYRAMID_RABITQ_BITS_PER_DIM_BASE].SetUint64(3);
    } else if (use_reorder) {
        external_param[vsag::PYRAMID_PRECISE_QUANTIZATION_TYPE].SetString(
            vsag::QUANTIZATION_TYPE_VALUE_FP32);
    }
    if (adaptive) {
        external_param["adaptive_pruning"].SetBool(true);
        external_param["adaptive_pruning_apply_to_reverse"].SetBool(true);
    }
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(external_param, common_param);
    result.index = std::make_shared<vsag::Pyramid>(param, common_param);
    return result;
}

PyramidTestIndex
MakeRootPyramidIndex(const std::string& root_graph_type,
                     bool use_reorder = false,
                     const std::string& graph_type = vsag::GRAPH_TYPE_VALUE_NSW,
                     bool support_duplicate = false,
                     uint64_t build_thread_count = 1,
                     bool use_rabitq_with_sq8 = false,
                     const std::string& graph_storage_type = vsag::GRAPH_STORAGE_TYPE_VALUE_FLAT,
                     bool adaptive = false,
                     bool reverse = false,
                     std::shared_ptr<vsag::SafeThreadPool> thread_pool = nullptr) {
    PyramidTestIndex result;
    vsag::IndexCommonParam common_param;
    common_param.dim_ = PYRAMID_TEST_DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    result.allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    common_param.allocator_ = result.allocator;
    common_param.thread_pool_ = std::move(thread_pool);
    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "precise_quantization_type": "fp32",
        "base_io_type": "memory_io",
        "precise_io_type": "memory_io",
        "max_degree": 8,
        "ef_construction": 32,
        "alpha": 1.2,
        "no_build_levels": [],
        "index_min_size": 1,
        "build_thread_count": 1
    })");
    external[vsag::PYRAMID_ROOT_GRAPH_TYPE].SetString(root_graph_type);
    external[vsag::PYRAMID_GRAPH_TYPE].SetString(graph_type);
    external[vsag::PYRAMID_GRAPH_STORAGE_TYPE].SetString(graph_storage_type);
    external[vsag::PYRAMID_USE_REORDER].SetBool(use_reorder || use_rabitq_with_sq8);
    external[vsag::PYRAMID_SUPPORT_DUPLICATE].SetBool(support_duplicate);
    external[vsag::PYRAMID_BUILD_THREAD_COUNT].SetUint64(build_thread_count);
    if (use_rabitq_with_sq8) {
        external[vsag::PYRAMID_BASE_QUANTIZATION_TYPE].SetString("rabitq");
        external[vsag::PYRAMID_PRECISE_QUANTIZATION_TYPE].SetString("sq8");
        external[vsag::PYRAMID_BASE_IO_TYPE].SetString("block_memory_io");
        external[vsag::PYRAMID_PRECISE_IO_TYPE].SetString("block_memory_io");
        external[vsag::PYRAMID_RABITQ_BITS_PER_DIM_BASE].SetUint64(3);
    }
    if (adaptive) {
        external["adaptive_pruning"].SetBool(true);
        external["adaptive_pruning_apply_to_reverse"].SetBool(reverse);
    }
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(external, common_param);
    result.index = std::make_shared<vsag::Pyramid>(param, common_param);
    return result;
}

void
FillRootVectors(std::vector<float>& vectors, int64_t count) {
    for (int64_t i = 0; i < count; ++i) {
        for (int64_t d = 0; d < PYRAMID_TEST_DIM; ++d) {
            vectors[i * PYRAMID_TEST_DIM + d] =
                static_cast<float>((i * (d + 3) + d * 17) % 997) / 997.0F;
        }
    }
}

std::vector<float>
MakeSeparatedRouteVectors(uint64_t count) {
    std::vector<float> vectors(count * PYRAMID_TEST_DIM, 0.0F);
    // Two disjoint intervals on a line. The five nearest route neighbors stay
    // in each interval, while the closest pair across the gap connects them.
    for (uint64_t i = 0; i < count; ++i) {
        vectors[i * PYRAMID_TEST_DIM] = static_cast<float>(i) / count + (i % 2 == 0 ? 0.0F : 10.0F);
    }
    return vectors;
}

vsag::DatasetPtr
MakePyramidDataset(float* vectors, int64_t* ids, std::string* paths, int64_t count) {
    return vsag::Dataset::Make()
        ->NumElements(count)
        ->Dim(PYRAMID_TEST_DIM)
        ->Ids(ids)
        ->Float32Vectors(vectors)
        ->Paths(paths)
        ->Owner(false);
}

int64_t
GetPyramidSubindexCount(const std::shared_ptr<vsag::Pyramid>& index, const char* status) {
    auto stats = vsag::JsonType::Parse(index->GetStats());
    return stats["subindex_quality"][status].GetInt();
}

float
GetPyramidDuplicateRatio(const std::shared_ptr<vsag::Pyramid>& index) {
    auto stats = vsag::JsonType::Parse(index->GetStats());
    return stats["duplicate_ratio"].GetFloat();
}

void
RequirePyramidSearchStatistics(const vsag::DatasetPtr& result, uint64_t approximate) {
    auto statistics = vsag::JsonType::Parse(result->GetStatistics());
    REQUIRE(statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() == approximate);
    REQUIRE(statistics["distance_evaluations_by_phase"]["rerank"].GetUint64() > 0);
    REQUIRE(statistics["distance_evaluations"].GetUint64() ==
            statistics["distance_evaluations_by_phase"]["routing"].GetUint64() +
                statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() +
                statistics["distance_evaluations_by_phase"]["rerank"].GetUint64());
    REQUIRE(statistics["distance_evaluations_by_backend"]["fp32"].GetUint64() ==
            statistics["distance_evaluations"].GetUint64());
    REQUIRE(statistics["complete"].GetBool());
}

}  // namespace

TEST_CASE("Pyramid immutable preserves reverse label lookup", "[ut][pyramid][immutable]") {
    const bool streaming = GENERATE(false, true);
    const bool freeze_before_load = GENERATE(false, true);
    auto source = MakePyramidIndex(100);
    std::vector<float> vectors(3 * PYRAMID_TEST_DIM, 0.25F);
    std::vector<int64_t> ids = {0, 118, 999};
    std::vector<std::string> paths(ids.size());
    REQUIRE(source.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 3))
                .empty());
    REQUIRE(source.index->Remove({118}, vsag::RemoveMode::MARK_REMOVE) == 1);
    const auto check = [&](const auto& index) {
        // Correct distances alone cannot detect a fallback to linear label scans.
        REQUIRE(index->label_table_->use_reverse_map_);
        CHECK(index->label_table_->GetRemapSize() == ids.size());
        CHECK(index->CheckIdExist(0));
        CHECK(index->CheckIdExist(999));
        CHECK_FALSE(index->CheckIdExist(42));
        CHECK(index->CalcDistanceById(vectors.data(), 999) == 0.0F);
        int64_t candidates[] = {999, 42};
        const auto result = index->CalcDistancesById(vectors.data(), candidates, 2);
        CHECK(result->GetDistances()[0] == 0.0F);
        CHECK(std::isnan(result->GetDistances()[1]));
        CHECK(result->GetValids()[0]);
        CHECK_FALSE(result->GetValids()[1]);
        CHECK_THROWS_AS(index->CalcDistanceById(vectors.data(), 42), vsag::VsagException);
    };
    source.index->SetImmutable();
    source.index->SetImmutable();
    check(source.index);
    CHECK_FALSE(source.index->CheckIdExist(118));
    int64_t removed_id = 118;
    auto removed_result = source.index->CalcDistancesById(vectors.data(), &removed_id, 1);
    CHECK(std::isnan(removed_result->GetDistances()[0]));
    CHECK_FALSE(removed_result->GetValids()[0]);
    CHECK_THROWS_AS(source.index->CalcDistanceById(vectors.data(), removed_id),
                    vsag::VsagException);
    std::stringstream stream;
    if (streaming) {
        source.index->SerializeStreaming(stream);
    } else {
        vsag::IOStreamWriter writer(stream);
        source.index->Serialize(writer);
    }
    auto restored = MakePyramidIndex(100);
    if (freeze_before_load) {
        restored.index->SetImmutable();
    }
    if (streaming) {
        restored.index->DeserializeStreaming(stream);
    } else {
        vsag::IOStreamReader reader(stream);
        restored.index->Deserialize(reader);
    }
    restored.index->SetImmutable();
    check(restored.index);
}

TEST_CASE("Pyramid reads legacy reserved label slots", "[ut][pyramid][reserved_labels]") {
    const bool real_zero = GENERATE(false, true);
    const bool immutable = GENERATE(false, true);
    const bool streaming = GENERATE(false, true);
    auto source = MakePyramidIndex(100);
    std::vector<float> vectors(9 * PYRAMID_TEST_DIM, 0.25F);
    std::vector<int64_t> ids = {118, 136, 123, 125, 114, 151, 116, 117, 161};
    if (real_zero) {
        ids[0] = 0;
    }
    std::vector<std::string> paths(9);
    REQUIRE(source.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 9))
                .empty());
    // Reproduce the old vector payload, including its zero-filled unused suffix.
    source.index->label_table_->Resize(10);
    std::stringstream stream;
    if (streaming) {
        source.index->SerializeStreaming(stream);
    } else {
        vsag::IOStreamWriter writer(stream);
        source.index->Serialize(writer);
    }
    auto restored = MakePyramidIndex(100);
    if (immutable) {
        restored.index->SetImmutable();
    }
    if (streaming) {
        restored.index->DeserializeStreaming(stream);
    } else {
        vsag::IOStreamReader reader(stream);
        restored.index->Deserialize(reader);
    }
    CHECK(restored.index->label_table_->GetTotalCount() == 9);
    CHECK(restored.index->label_table_->use_reverse_map_);
    CHECK(restored.index->label_table_->GetRemapSize() == 9);
    CHECK(restored.index->CheckIdExist(0) == real_zero);
    if (real_zero) {
        CHECK(restored.index->label_table_->GetIdByLabel(0) == 0);
        CHECK(restored.index->CalcDistanceById(vectors.data(), 0) == 0.0F);
    } else {
        CHECK_THROWS_AS(restored.index->CalcDistanceById(vectors.data(), 0), vsag::VsagException);
    }
    if (not immutable) {
        int64_t added_ids[2] = {200, 201};
        REQUIRE(restored.index->Add(MakePyramidDataset(vectors.data(), added_ids, paths.data(), 2))
                    .empty());
        CHECK(restored.index->label_table_->GetTotalCount() == 11);
        CHECK(restored.index->CalcDistanceById(vectors.data(), added_ids[1]) == 0.0F);
        CHECK(restored.index->CheckIdExist(0) == real_zero);
        CHECK(restored.index->Remove({ids[0]}, vsag::RemoveMode::MARK_REMOVE) == 1);
        CHECK(restored.index->GetNumElements() == 10);
        CHECK(restored.index->label_table_->GetTotalCount() == 11);
        CHECK_FALSE(restored.index->CheckIdExist(ids[0]));
        CHECK_THROWS_AS(restored.index->CalcDistanceById(vectors.data(), ids[0]),
                        vsag::VsagException);
    }
}

namespace vsag {
// Narrow test peer: manufacture a legacy persisted row state without exposing a
// public mutation API or changing production serialization.
class PyramidDuplicateTestPeer {
public:
    static void
    CheckIndependentPiPNNPaths(Pyramid& index) {
        auto& root = *index.hierarchies_.begin()->second->root;
        auto& parent = *root.children_.at("all");
        auto& child = *parent.children_.at("nested");
        REQUIRE(parent.graph_ != child.graph_);
        Vector<InnerIdType> before(index.allocator_), after(index.allocator_);
        parent.graph_->GetNeighbors(0, before);
        REQUIRE_FALSE(before.empty());
        child.graph_->InsertNeighborsById(0, after);
        parent.graph_->GetNeighbors(0, after);
        REQUIRE(after == before);
    }

    static void
    CheckPiPNNGraphs(Pyramid& index, const float* vectors, uint64_t count, bool ordered = false) {
        const auto check_graph = [&](const GraphInterfacePtr& graph,
                                     Vector<InnerIdType> ids,
                                     float alpha) {
            std::sort(ids.begin(), ids.end());
            auto policy = index.pipnn_param_;
            policy.alpha = alpha;
            auto graph_param = std::make_shared<SparseGraphDatacellParameter>();
            graph_param->max_degree_ = graph->MaximumDegree();
            auto expected = std::make_shared<SparseGraphDataCell>(graph_param, index.allocator_);
            expected->SetMaxCapacity(static_cast<InnerIdType>(count));
            Vector<const float*> rows(index.allocator_);
            for (auto id : ids) {
                rows.emplace_back(vectors + id * PYRAMID_TEST_DIM);
            }
            // Verify root bottom graphs and path graphs against the serial PiPNN builder.
            PiPNNGraphBuilder builder(
                policy, PYRAMID_TEST_DIM, MetricType::METRIC_TYPE_L2SQR, index.allocator_);
            builder.Build(expected, ids, rows);
            Vector<InnerIdType> actual_neighbors(index.allocator_);
            Vector<InnerIdType> expected_neighbors(index.allocator_);
            for (auto id : ids) {
                graph->GetNeighbors(id, actual_neighbors);
                expected->GetNeighbors(id, expected_neighbors);
                if (!ordered) {
                    std::sort(actual_neighbors.begin(), actual_neighbors.end());
                    std::sort(expected_neighbors.begin(), expected_neighbors.end());
                }
                REQUIRE(actual_neighbors == expected_neighbors);
            }
        };
        for (const auto& entry : index.hierarchies_) {
            // Clang < 16 cannot capture structured bindings in lambdas, so name the entry.
            const auto& hierarchy = entry.second;
            const auto walk = [&](const auto& self, IndexNode& node) -> void {
                if (node.status_ == IndexNode::Status::GRAPH) {
                    check_graph(node.graph_, node.get_ids_unlocked(), hierarchy->alpha);
                }
                for (const auto& [key, child] : node.children_) {
                    self(self, *child);
                }
            };
            walk(walk, *hierarchy->root);
            if (hierarchy->root->has_routing()) {
                REQUIRE_FALSE(hierarchy->root->routing_->graphs.empty());
                for (const auto& graph : hierarchy->root->routing_->graphs) {
                    Vector<InnerIdType> neighbors(index.allocator_);
                    for (auto id : graph->GetIds()) {
                        graph->GetNeighbors(id, neighbors);
                        CHECK(neighbors.size() <= graph->MaximumDegree());
                        for (auto neighbor : neighbors) {
                            REQUIRE(graph->CheckIdExists(neighbor));
                        }
                    }
                }
            }
        }
    }

    class ObservedRouteBuild : public Pyramid {
    public:
        using Pyramid::Pyramid;

        void
        Train(const DatasetPtr& base) override {
            ++train_calls;
            used_scalar_codes = optimized_build_codes_ != nullptr;
            Pyramid::Train(base);
        }

        uint64_t
        CacheHitNodes() const {
            return build_cache_hit_nodes_;
        }

        uint64_t train_calls{0};
        bool used_scalar_codes{false};
    };

    static void
    CheckPreciseRaBitQRouteStore(Pyramid& index, bool split, bool store_raw) {
        REQUIRE(index.has_precise_reorder());
        REQUIRE(index.precise_codes_->SupportSplitCodeStorage() == split);
        REQUIRE((index.raw_vector_ != nullptr) == store_raw);
        CHECK(index.existing_route_build_codes() ==
              (split ? index.precise_codes_ : index.raw_vector_));
    }

    static void
    PinPiPNNRoute(Pyramid& index) {
        auto& root = Root(index);
        auto route = root.make_route_graph();
        route->SetMaxCapacity(root.graph_->TotalCount());
        route->InsertNeighborsById(0, Vector<InnerIdType>({1, 9}, index.allocator_));
        const Vector<InnerIdType> back_edge(1, 0, index.allocator_);
        route->InsertNeighborsById(1, back_edge);
        route->InsertNeighborsById(9, back_edge);
        root.routing_->graphs.assign(1, route);
        root.entry_point_ = 0;
    }

    static void
    CheckSeparatedRouteConnectivity(Pyramid& index) {
        const auto& root = Root(index);
        REQUIRE_FALSE(root.routing_->graphs.empty());
        const auto& graph = root.routing_->graphs.front();
        const auto route_ids = graph->GetIds();
        const auto left = std::count_if(
            route_ids.begin(), route_ids.end(), [](InnerIdType id) { return id % 2 == 0; });
        REQUIRE(left > 5);
        REQUIRE(route_ids.size() - left > 5);

        std::set<InnerIdType> reached{root.entry_point_};
        std::vector<InnerIdType> pending{root.entry_point_};
        Vector<InnerIdType> neighbors(index.allocator_);
        while (not pending.empty()) {
            const auto id = pending.back();
            pending.pop_back();
            graph->GetNeighbors(id, neighbors);
            for (auto neighbor : neighbors) {
                if (reached.insert(neighbor).second) {
                    pending.push_back(neighbor);
                }
            }
        }
        REQUIRE(reached.size() == route_ids.size());
    }

    static IndexNode&
    Root(Pyramid& index) {
        return *index.hierarchies_.begin()->second->root;
    }
    static void
    CheckPromotedAdmissions(Pyramid& index, bool enabled) {
        auto& root = Root(index);
        for (const auto* path : {"a", "b"}) {
            auto* leaf = root.GetChild(path, false);
            REQUIRE(leaf != nullptr);
            REQUIRE(leaf->status_ == IndexNode::Status::GRAPH);
            if (enabled) {
                REQUIRE(leaf->duplicate_admission_ != nullptr);
                REQUIRE(leaf->duplicate_admission_->representative_count.load() == 1);
            } else {
                REQUIRE(leaf->duplicate_admission_ == nullptr);
            }
        }
    }
    static void
    ClearAdmission(Pyramid& index) {
        auto& node = Root(index);
        REQUIRE(node.duplicate_admission_ != nullptr);
        for (auto& stripe : node.duplicate_admission_->stripes) {
            stripe->representatives.clear();
        }
        node.duplicate_admission_->representative_count.store(0);
    }

    static InnerIdType
    OnlyAdmissionOwner(Pyramid& index) {
        auto& node = Root(index);
        REQUIRE(node.duplicate_admission_->representative_count.load() == 1);
        for (const auto& stripe : node.duplicate_admission_->stripes) {
            if (not stripe->representatives.empty()) {
                return stripe->representatives.begin()->second;
            }
        }
        FAIL("Missing admission owner");
        return 0;
    }
};

TEST_CASE("Pyramid candidate replay preserves sparse members and duplicates", "[ut][pyramid]") {
    const bool support_duplicate = GENERATE(false, true);
    auto common = vsag::IndexCommonParam{};
    common.dim_ = PYRAMID_TEST_DIM;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32", "max_degree": 8, "ef_construction": 8,
        "alpha": 1.2, "graph_type": "nsw", "build_thread_count": 1, "index_min_size": 3
    })");
    param[vsag::PYRAMID_SUPPORT_DUPLICATE].SetBool(support_duplicate);
    auto index = std::make_shared<vsag::Pyramid>(
        vsag::Pyramid::CheckAndMappingExternalParam(param, common), common);
    // Interleave paths: each candidate global ID is sparse, and one candidate
    // consists entirely of equal vectors. Processing three members need not create
    // three physical graph nodes when duplicate support is enabled.
    std::vector<float> vectors(6 * PYRAMID_TEST_DIM, 1.0F);
    std::vector<int64_t> ids = {901, 117, 603, 229, 405, 331};
    std::vector<std::string> paths = {"a", "b", "a", "b", "a", "b"};
    REQUIRE(index->Add(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 4)).empty());
    REQUIRE(GetPyramidSubindexCount(index, "flat_subindexes") == 2);
    REQUIRE(index
                ->Add(MakePyramidDataset(
                    vectors.data() + 4 * PYRAMID_TEST_DIM, ids.data() + 4, paths.data() + 4, 2))
                .empty());
    REQUIRE(GetPyramidSubindexCount(index, "flat_subindexes") == 0);
    REQUIRE(GetPyramidSubindexCount(index, "graph_subindexes") == 2);
    // Exact admission must be populated during promotion even when approximate
    // neighbor search happens to find every duplicate in this small graph.
    vsag::PyramidDuplicateTestPeer::CheckPromotedAdmissions(*index, support_duplicate);
    REQUIRE(GetPyramidSubindexCount(index, "total_vectors_in_graph") ==
            (support_duplicate ? 2 : 6));
    REQUIRE(index->GetNumElements() == 6);
    for (int p = 0; p < 2; ++p) {
        auto query = MakePyramidDataset(vectors.data(), nullptr, paths.data() + p, 1);
        auto result =
            index->KnnSearch(query, 3, R"({"pyramid":{"ef_search":16}})", vsag::FilterPtr{});
        // An all-duplicate leaf yields all three members; when duplicate support is on
        // the stored representative may be any member of the equivalent group, so the
        // result set is asserted instead of a positional representative id.
        REQUIRE(result->GetDim() == 3);
        std::set<int64_t> actual(result->GetIds(), result->GetIds() + 3);
        REQUIRE(actual == std::set<int64_t>{ids[p], ids[p + 2], ids[p + 4]});
    }
    int64_t next_id = 777;
    REQUIRE(index->Add(MakePyramidDataset(vectors.data(), &next_id, paths.data(), 1)).empty());
    REQUIRE(index->GetNumElements() == 7);
}

TEST_CASE("Pyramid multipath flat candidates promote after streaming restore",
          "[ut][pyramid][multi_path][streaming_serialize]") {
    const bool restore_flat = GENERATE(false, true);
    auto common = vsag::IndexCommonParam{};
    common.dim_ = PYRAMID_TEST_DIM;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto param = vsag::JsonType::Parse(R"({
        "base_quantization_type":"fp32", "max_degree":8, "ef_construction":32,
        "build_thread_count":1, "graph_type":"nsw", "index_min_size":3,
        "hierarchies":[{"name":"tag","no_build_levels":[0]}]
    })");
    auto make_index = [&] {
        return std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(param, common);
    };
    auto index = make_index();
    std::vector<float> vectors = {0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0};
    std::vector<int64_t> ids = {17, 81, 43, 99};
    auto dataset = [&](int64_t offset, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(PYRAMID_TEST_DIM)
            ->Float32Vectors(vectors.data() + offset * PYRAMID_TEST_DIM)
            ->Ids(ids.data() + offset)
            ->Paths("tag", std::vector<std::vector<std::string>>(count, {"a/x", "a/y", "a/x", "a"}))
            ->Owner(false);
    };
    auto add = [&](int64_t offset, int64_t count) {
        auto result = index->Add(dataset(offset, count));
        REQUIRE(result.has_value());
        REQUIRE(result.value().empty());
    };
    add(0, 2);
    auto check_stats = [&](uint64_t flat, uint64_t graph) {
        auto stats = index->GetStats();
        auto json = vsag::JsonType::Parse(stats);
        auto quality = json["hierarchies"]["tag"]["subindex_quality"];
        REQUIRE(quality["flat_subindexes"].GetUint64() == flat);
        REQUIRE(quality["graph_subindexes"].GetUint64() == graph);
    };
    // Quality stats count leaves only, not their shared prefix a. Repeated paths
    // must not inflate leaf membership and trigger promotion before the threshold.
    check_stats(2, 0);
    auto round_trip = [&] {
        class BufferWriter : public vsag::SerializeWriter {
        public:
            std::string bytes;
            void
            Write(const char* data, uint64_t size) override {
                bytes.append(data, size);
            }
        } writer;
        // Chunked serialization is currently unsupported by Pyramid, unlike HGraph.
        auto chunked = index->Serialize(writer, 64);
        REQUIRE_FALSE(chunked.has_value());
        REQUIRE(chunked.error().type == vsag::ErrorType::UNSUPPORTED_INDEX_OPERATION);
        REQUIRE(chunked.error().message.find("chunked serialization") != std::string::npos);
        std::stringstream stream;
        REQUIRE(index->SerializeStreaming(stream).has_value());
        auto restored = make_index();
        REQUIRE(restored->DeserializeStreaming(stream).has_value());
        index = restored;
    };
    if (restore_flat) {
        round_trip();
        check_stats(2, 0);
    }
    auto prefix_query = dataset(0, 1);
    prefix_query->Paths("tag", std::vector<std::vector<std::string>>{{"a"}});
    auto prefix_result =
        index->KnnSearch(prefix_query, 10, R"({"pyramid":{"ef_search":32,"hierarchies":["tag"]}})");
    REQUIRE(prefix_result.has_value());
    REQUIRE(prefix_result.value()->GetDim() == 2);
    add(2, 1);
    check_stats(0, 2);
    REQUIRE(index->GetNumElements() == 3);
    auto query = dataset(0, 1);
    auto result =
        index->KnnSearch(query, 10, R"({"pyramid":{"ef_search":32,"hierarchies":["tag"]}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 3);
    std::set<int64_t> actual(result.value()->GetIds(), result.value()->GetIds() + 3);
    REQUIRE(actual == std::set<int64_t>{17, 81, 43});
    round_trip();
    check_stats(0, 2);
    add(3, 1);
    REQUIRE(index->GetNumElements() == 4);
    check_stats(0, 2);
    result = index->KnnSearch(query, 10, R"({"pyramid":{"ef_search":32,"hierarchies":["tag"]}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 4);
    actual = std::set<int64_t>(result.value()->GetIds(), result.value()->GetIds() + 4);
    REQUIRE(actual == std::set<int64_t>{17, 81, 43, 99});
}

}  // namespace vsag

TEST_CASE("Split function tests", "[ut][pyramid]") {
    SECTION("Empty input string") {
        auto result = vsag::split("", ',');
        REQUIRE(result.empty());
    }

    SECTION("No delimiters in string") {
        auto result = vsag::split("hello", ',');
        REQUIRE(result == std::vector<std::string>{"hello"});
    }

    SECTION("Delimiter at start") {
        auto result = vsag::split(",hello,world", ',');
        REQUIRE(result == std::vector<std::string>{"hello", "world"});
    }

    SECTION("Delimiter at end") {
        auto result = vsag::split("hello,world,", ',');
        REQUIRE(result == std::vector<std::string>{"hello", "world"});
    }

    SECTION("Multiple consecutive delimiters") {
        auto result = vsag::split("a,,b,,,c", ',');
        REQUIRE(result == std::vector<std::string>{"a", "b", "c"});
    }

    SECTION("Normal split with multiple tokens") {
        auto result = vsag::split("one,two,three", ',');
        REQUIRE(result == std::vector<std::string>{"one", "two", "three"});
    }

    SECTION("All delimiters") {
        auto result = vsag::split(",,,", ',');
        REQUIRE(result.empty());
    }

    SECTION("Mixed delimiters and spaces") {
        auto result = vsag::split("  , hello,  world  ", ',');
        REQUIRE(result == std::vector<std::string>{"  ", " hello", "  world  "});
    }
}

TEST_CASE("Pyramid stats count duplicates within each leaf", "[ut][pyramid][analyzer]") {
    constexpr int64_t count = 7;
    auto test_index = MakePyramidIndex(100, 1, true);
    const auto& index = test_index.index;
    std::vector<float> vectors = {
        1.0F, 2.0F, 3.0F, 4.0F,  // leaf a: representative
        1.0F, 2.0F, 3.0F, 4.0F,  // leaf a: duplicate
        2.0F, 3.0F, 4.0F, 5.0F,  // leaf a: unique
        1.0F, 2.0F, 3.0F, 4.0F,  // leaf b: not a cross-leaf duplicate
        6.0F, 7.0F, 8.0F, 9.0F,  // leaf c: representative
        6.0F, 7.0F, 8.0F, 9.0F,  // leaf c: duplicate
        9.0F, 8.0F, 7.0F, 6.0F,  // leaf d: singleton
    };
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths = {"a", "a", "a", "b", "c", "c", "d"};

    REQUIRE(
        index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count)).empty());
    REQUIRE(std::abs(GetPyramidDuplicateRatio(index) - 2.0F / static_cast<float>(count)) < 1e-6F);
}

TEST_CASE("Pyramid query analyzer honors paths and removals", "[ut][pyramid][analyzer]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = PYRAMID_TEST_DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "max_degree": 4,
        "ef_construction": 8,
        "graph_type": "nsw",
        "no_build_levels": [0, 1, 2],
        "index_min_size": 28
    })");
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(external_param, common_param);
    auto index = std::make_shared<vsag::Pyramid>(param, common_param);

    std::array<float, PYRAMID_TEST_DIM * 4> vectors = {10.0F,
                                                       0.0F,
                                                       0.0F,
                                                       0.0F,
                                                       1.0F,
                                                       0.0F,
                                                       0.0F,
                                                       0.0F,
                                                       0.0F,
                                                       0.0F,
                                                       0.0F,
                                                       0.0F,
                                                       100.0F,
                                                       0.0F,
                                                       0.0F,
                                                       0.0F};
    std::array<int64_t, 4> ids = {101, 102, 201, 202};
    std::array<std::string, 4> paths = {"root/a/leaf", "root/a/leaf", "root/b/leaf", "root/b/leaf"};
    auto base = vsag::Dataset::Make()
                    ->NumElements(4)
                    ->Dim(PYRAMID_TEST_DIM)
                    ->Float32Vectors(vectors.data())
                    ->Ids(ids.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).empty());

    std::array<float, PYRAMID_TEST_DIM * 2> query_vectors = {
        0.0F, 0.0F, 0.0F, 0.0F, 100.0F, 0.0F, 0.0F, 0.0F};
    std::array<std::string, 2> query_paths = {"root/a/leaf", "root/b/leaf"};
    auto query = vsag::Dataset::Make()
                     ->NumElements(2)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(query_vectors.data())
                     ->Paths(query_paths.data())
                     ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"pyramid":{"ef_search":20}})";

    auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(std::abs(stats["recall_query"].GetFloat() - 1.0F) < 1e-6F);
    REQUIRE(std::abs(stats["avg_distance_query"].GetFloat() - 0.5F) < 1e-6F);

    REQUIRE(index->Remove(std::vector<int64_t>{102}, vsag::RemoveMode::MARK_REMOVE) == 1);
    stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(std::abs(stats["recall_query"].GetFloat() - 1.0F) < 1e-6F);
    REQUIRE(std::abs(stats["avg_distance_query"].GetFloat() - 50.0F) < 1e-6F);

    request.mode_ = vsag::SearchMode::RANGE_SEARCH;
    REQUIRE_THROWS(index->AnalyzeIndexBySearch(request));
}

TEST_CASE("Pyramid query analyzer includes graph duplicates in path ground truth",
          "[ut][pyramid][analyzer]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = PYRAMID_TEST_DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "max_degree": 4,
        "ef_construction": 8,
        "graph_type": "nsw",
        "no_build_levels": [0],
        "index_min_size": 1,
        "support_duplicate": true
    })");
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(external_param, common_param);
    auto index = std::make_shared<vsag::Pyramid>(param, common_param);

    std::array<float, PYRAMID_TEST_DIM * 4> vectors = {1.0F,
                                                       2.0F,
                                                       3.0F,
                                                       4.0F,
                                                       1.0F,
                                                       2.0F,
                                                       3.0F,
                                                       4.0F,
                                                       1.0F,
                                                       2.0F,
                                                       3.0F,
                                                       4.0F,
                                                       9.0F,
                                                       8.0F,
                                                       7.0F,
                                                       6.0F};
    std::array<int64_t, 4> ids = {100, 101, 102, 103};
    std::array<std::string, 4> paths = {"tenant", "tenant", "tenant", "tenant"};
    auto base = vsag::Dataset::Make()
                    ->NumElements(4)
                    ->Dim(PYRAMID_TEST_DIM)
                    ->Float32Vectors(vectors.data())
                    ->Ids(ids.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).empty());
    REQUIRE(index->Remove(std::vector<int64_t>{100}, vsag::RemoveMode::MARK_REMOVE) == 1);

    auto query = MakePyramidDataset(vectors.data(), nullptr, paths.data(), 1);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"pyramid":{"ef_search":10}})";

    auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(std::abs(stats["recall_query"].GetFloat() - 1.0F) < 1e-6F);
    REQUIRE(std::abs(stats["avg_distance_query"].GetFloat()) < 1e-6F);
}

TEST_CASE("Pyramid query analyzer supports a built root without query paths",
          "[ut][pyramid][analyzer]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = PYRAMID_TEST_DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32",
        "max_degree": 4,
        "ef_construction": 8,
        "graph_type": "odescent",
        "no_build_levels": [],
        "index_min_size": 100
    })");
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(external_param, common_param);
    auto index = std::make_shared<vsag::Pyramid>(param, common_param);

    std::array<float, PYRAMID_TEST_DIM * 2> vectors = {
        0.0F, 0.0F, 0.0F, 0.0F, 10.0F, 0.0F, 0.0F, 0.0F};
    std::array<int64_t, 2> ids = {100, 101};
    std::array<std::string, 2> paths = {"", ""};
    auto base = vsag::Dataset::Make()
                    ->NumElements(2)
                    ->Dim(PYRAMID_TEST_DIM)
                    ->Float32Vectors(vectors.data())
                    ->Ids(ids.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).empty());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"pyramid":{"ef_search":10}})";

    auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(std::abs(stats["recall_query"].GetFloat() - 1.0F) < 1e-6F);
    REQUIRE(std::abs(stats["avg_distance_query"].GetFloat()) < 1e-6F);
}

TEST_CASE("Pyramid query analyzer selects an available ground truth code source",
          "[ut][pyramid][raw_vector][analyzer]") {
    const bool store_raw_vector = GENERATE(false, true);
    CAPTURE(store_raw_vector);
    constexpr int64_t dim = 4;
    std::array<float, dim * 3> vectors = {
        0.0F, 0.0F, 0.0F, 0.0F, 0.123456F, 0.234567F, 0.345678F, 0.456789F, 1.0F, 1.0F, 1.0F, 1.0F};
    std::array<int64_t, 3> ids = {10, 11, 12};
    std::array<std::string, 3> paths = {"leaf", "leaf", "leaf"};

    vsag::IndexCommonParam common_param;
    common_param.dim_ = dim;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "tq",
        "precise_quantization_type": "rabitq",
        "use_reorder": true,
        "tq_chain": "mrle, rabitq",
        "mrle_dim": 2,
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "max_degree": 4,
        "ef_construction": 8,
        "index_min_size": 4,
        "no_build_levels": [0]
    })");
    external_param[vsag::STORE_RAW_VECTOR].SetBool(store_raw_vector);
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(external_param, common_param);
    auto pyramid_param = std::dynamic_pointer_cast<vsag::PyramidParameters>(param);
    REQUIRE(pyramid_param != nullptr);
    REQUIRE(pyramid_param->store_raw_vector == store_raw_vector);
    REQUIRE((pyramid_param->raw_vector_param != nullptr) == store_raw_vector);
    REQUIRE(pyramid_param->precise_codes_param == nullptr);
    REQUIRE(pyramid_param->base_codes_param != nullptr);
    REQUIRE(pyramid_param->base_codes_param->name == vsag::RABITQ_SPLIT_DATA_CELL);
    auto index = std::make_shared<vsag::Pyramid>(param, common_param);
    auto base = vsag::Dataset::Make()
                    ->NumElements(3)
                    ->Dim(dim)
                    ->Float32Vectors(vectors.data())
                    ->Ids(ids.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    REQUIRE(index->Build(base).empty());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data() + dim)
                     ->Paths(paths.data() + 1)
                     ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"pyramid":{"ef_search":10}})";

    auto stats = vsag::JsonType::Parse(index->AnalyzeIndexBySearch(request));
    REQUIRE(std::abs(stats["recall_query"].GetFloat() - 1.0F) < 1e-6F);
    const auto avg_distance = stats["avg_distance_query"].GetFloat();
    REQUIRE(std::isfinite(avg_distance));
    if (store_raw_vector) {
        REQUIRE(std::abs(avg_distance) < 1e-12F);
    }
}

TEST_CASE("Pyramid promotes flat node at index minimum size", "[ut][pyramid][adaptive_pruning]") {
    const bool adaptive = GENERATE(false, true);
    const bool split_rabitq = GENERATE(false, true);
    const bool build_all_at_once = GENERATE(false, true);
    CAPTURE(split_rabitq, build_all_at_once);
    auto test_index =
        MakePyramidIndex(3, 4, false, split_rabitq, false, false, false, false, adaptive);
    const auto& index = test_index.index;
    std::vector<float> vectors = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        1.0F,
        1.0F,
        1.0F,
        2.0F,
        2.0F,
        2.0F,
        2.0F,
    };
    std::vector<int64_t> ids = {100, 101, 102};
    std::vector<std::string> paths(3, "tenant");

    if (build_all_at_once) {
        REQUIRE(
            index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 3)).empty());
    } else {
        REQUIRE(
            index->Add(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 2)).empty());
        REQUIRE(GetPyramidSubindexCount(index, "flat_subindexes") == 1);
        REQUIRE(GetPyramidSubindexCount(index, "graph_subindexes") == 0);

        REQUIRE(index
                    ->Add(MakePyramidDataset(
                        vectors.data() + 2 * PYRAMID_TEST_DIM, ids.data() + 2, paths.data() + 2, 1))
                    .empty());
    }
    REQUIRE(GetPyramidSubindexCount(index, "flat_subindexes") == 0);
    REQUIRE(GetPyramidSubindexCount(index, "graph_subindexes") == 1);
    REQUIRE(GetPyramidSubindexCount(index, "total_vectors_in_graph") == 3);

    for (int64_t i = 0; i < 3; ++i) {
        auto query =
            MakePyramidDataset(vectors.data() + i * PYRAMID_TEST_DIM, nullptr, paths.data() + i, 1);
        auto result =
            index->KnnSearch(query, 1, R"({"pyramid":{"ef_search":10}})", vsag::FilterPtr{});
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == ids[i]);
        if (split_rabitq) {
            auto stats = result->GetStatistics({"reorder_lower_bound_probe_count"});
            REQUIRE(stats.size() == 1);
            REQUIRE(std::stoul(stats[0]) > 0);
        }
    }
}

TEST_CASE("Pyramid SearchWithRequest reports reasoning for expected labels",
          "[ut][pyramid][reasoning]") {
    auto test_index = MakePyramidIndex(100);
    const auto& index = test_index.index;
    std::array<float, PYRAMID_TEST_DIM * 2> vectors = {
        0.0F, 0.0F, 0.0F, 0.0F, 10.0F, 0.0F, 0.0F, 0.0F};
    std::array<int64_t, 2> ids = {100, 101};
    std::array<std::string, 2> paths = {"tenant", "tenant"};
    REQUIRE(index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 2)).empty());

    auto query = MakePyramidDataset(vectors.data(), nullptr, paths.data(), 1);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 1;
    request.params_str_ = R"({"pyramid":{"ef_search":10}})";
    request.expected_labels_ = {ids[0]};

    auto result = index->SearchWithRequest(request);
    REQUIRE(result != nullptr);
    REQUIRE(result->GetIds()[0] == ids[0]);
    REQUIRE(result->GetReasoning().find("1/1 expected labels found") != std::string::npos);
    REQUIRE(result->GetReasoning().find("0 missed") != std::string::npos);

    request.topk_ = 2;
    request.expected_labels_ = {ids[0], ids[1]};
    auto multi_result = index->SearchWithRequest(request);
    REQUIRE(multi_result != nullptr);
    REQUIRE(multi_result->GetDim() == 2);
    REQUIRE(multi_result->GetReasoning().find("2/2 expected labels found") != std::string::npos);

    request.threshold_ = 1.0F;
    request.expected_labels_ = {ids[0]};
    auto threshold_result = index->SearchWithRequest(request);
    REQUIRE(threshold_result != nullptr);
    REQUIRE(threshold_result->GetDim() == 1);
    REQUIRE(threshold_result->GetIds()[0] == ids[0]);

    request.expected_labels_.clear();
    request.threshold_ = std::nullopt;
    auto result_without_reasoning = index->SearchWithRequest(request);
    REQUIRE(result_without_reasoning != nullptr);
    REQUIRE(result_without_reasoning->GetIds()[0] == ids[0]);
    REQUIRE(result_without_reasoning->GetReasoning().find("expected_analysis") ==
            std::string::npos);
}

TEST_CASE("Pyramid MRLE split promotes flat nodes without raw vectors", "[ut][pyramid][MRLE]") {
    auto test_index = MakePyramidIndex(3, 4, false, false, true);
    const auto& index = test_index.index;
    std::vector<float> vectors = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {100, 101, 102};
    std::vector<std::string> paths(3, "tenant");

    REQUIRE(index->Add(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 2)).empty());
    REQUIRE(index
                ->Add(MakePyramidDataset(
                    vectors.data() + 2 * PYRAMID_TEST_DIM, ids.data() + 2, paths.data() + 2, 1))
                .empty());

    REQUIRE(GetPyramidSubindexCount(index, "graph_subindexes") == 1);
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE_FALSE(stats["sample_metrics_available"].GetBool());
    REQUIRE(stats.Contains("sample_metrics_unavailable_reason"));
    for (int64_t i = 0; i < 3; ++i) {
        auto query =
            MakePyramidDataset(vectors.data() + i * PYRAMID_TEST_DIM, nullptr, paths.data() + i, 1);
        auto result =
            index->KnnSearch(query, 1, R"({"pyramid":{"ef_search":10}})", vsag::FilterPtr{});
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == ids[i]);
    }
}

TEST_CASE("Pyramid MRLE split stores raw vectors when enabled", "[ut][pyramid][MRLE]") {
    auto test_index = MakePyramidIndex(3, 1, false, false, true, false, false, true);
    const auto& index = test_index.index;
    std::vector<float> vectors = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {100, 101, 102};
    std::vector<std::string> paths(3, "tenant");

    REQUIRE(index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 3)).empty());
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["sample_metrics_available"].GetBool());
    for (int64_t i = 0; i < 3; ++i) {
        std::array<float, PYRAMID_TEST_DIM> decoded{};
        index->GetVectorByInnerId(i, decoded.data());
        REQUIRE(std::equal(decoded.begin(), decoded.end(), vectors.begin() + i * PYRAMID_TEST_DIM));
    }
}

TEST_CASE("Pyramid TQ retains vectors without precise decode source", "[ut][pyramid][TQ]") {
    auto test_index = MakePyramidIndex(3, 1, false, false, false, true);
    const auto& index = test_index.index;
    std::vector<float> vectors = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        0.0F,
        0.0F,
    };
    std::vector<int64_t> ids = {100, 101, 102};
    std::vector<std::string> paths(3, "tenant");

    REQUIRE(index->Add(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 2)).empty());
    REQUIRE(index
                ->Add(MakePyramidDataset(
                    vectors.data() + 2 * PYRAMID_TEST_DIM, ids.data() + 2, paths.data() + 2, 1))
                .empty());

    REQUIRE(GetPyramidSubindexCount(index, "graph_subindexes") == 1);
    for (int64_t i = 0; i < 3; ++i) {
        std::array<float, PYRAMID_TEST_DIM> decoded{};
        index->GetVectorByInnerId(i, decoded.data());
        REQUIRE(std::equal(decoded.begin(), decoded.end(), vectors.begin() + i * PYRAMID_TEST_DIM));
    }
}

TEST_CASE("Pyramid Build stores RaBitQ and SQ8 codes in parallel", "[ut][pyramid]") {
    constexpr int64_t count = 804;
    auto test_index = MakePyramidIndex(count + 1, 4, true);

    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "tenant");
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
        for (int64_t j = 0; j < PYRAMID_TEST_DIM; ++j) {
            vectors[i * PYRAMID_TEST_DIM + j] = static_cast<float>((i + j) % 101) / 100.0F;
        }
    }

    auto failed_ids = test_index.index->Build(
        MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count));

    REQUIRE(failed_ids.empty());
    REQUIRE(test_index.index->GetNumElements() == count);
    for (const int64_t inner_id : {0, 401, 803}) {
        std::vector<float> decoded(PYRAMID_TEST_DIM);
        test_index.index->GetVectorByInnerId(inner_id, decoded.data());
        for (int64_t j = 0; j < PYRAMID_TEST_DIM; ++j) {
            REQUIRE(std::abs(decoded[j] - vectors[inner_id * PYRAMID_TEST_DIM + j]) < 0.02F);
        }
    }
}

TEST_CASE("Pyramid reports statistics for flat and graph leaves", "[ut][pyramid][statistics]") {
    auto test_index = MakePyramidIndex(3, 1, false, false, false, false, true);
    const auto& index = test_index.index;
    std::vector<float> vectors = {
        0.0F,
        0.0F,
        0.0F,
        0.0F,
        1.0F,
        1.0F,
        1.0F,
        1.0F,
        2.0F,
        2.0F,
        2.0F,
        2.0F,
    };
    std::vector<int64_t> ids = {100, 101, 102};
    std::vector<std::string> paths(3, "tenant");
    auto query = MakePyramidDataset(vectors.data(), nullptr, paths.data(), 1);
    const auto parameters = R"({"pyramid":{"ef_search":10}})";

    REQUIRE(index->Add(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 2)).empty());
    auto flat_result = index->KnnSearch(query, 1, parameters, vsag::FilterPtr{});
    RequirePyramidSearchStatistics(flat_result, 2);

    REQUIRE(index
                ->Add(MakePyramidDataset(
                    vectors.data() + 2 * PYRAMID_TEST_DIM, ids.data() + 2, paths.data() + 2, 1))
                .empty());
    auto graph_result = index->KnnSearch(query, 1, parameters, vsag::FilterPtr{});
    auto graph_statistics = vsag::JsonType::Parse(graph_result->GetStatistics());
    REQUIRE(graph_statistics["distance_evaluations_by_phase"]["approximate"].GetUint64() > 0);
    RequirePyramidSearchStatistics(
        graph_result, graph_statistics["distance_evaluations_by_phase"]["approximate"].GetUint64());
}

TEST_CASE("Pyramid exposes stored raw vectors", "[ut][pyramid][raw_vector]") {
    constexpr int64_t count = 3;
    const auto graph_type = GENERATE("nsw", "odescent");
    std::array<float, count * PYRAMID_TEST_DIM> vectors = {
        0.123456F,
        0.234567F,
        0.345678F,
        0.456789F,
        1.0F,
        2.0F,
        3.0F,
        4.0F,
        5.0F,
        6.0F,
        7.0F,
        8.0F,
    };
    std::array<int64_t, count> ids = {10, 42, 1001};
    std::array<std::string, count> paths = {"a", "b", "c"};

    vsag::IndexCommonParam common_param;
    common_param.dim_ = PYRAMID_TEST_DIM;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common_param.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common_param.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();

    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "sq8",
        "store_raw_vector": true,
        "max_degree": 4,
        "ef_construction": 8,
        "no_build_levels": [0, 1]
    })");
    external_param[vsag::PYRAMID_GRAPH_TYPE].SetString(graph_type);
    auto index = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external_param, common_param);
    auto dataset = MakePyramidDataset(
        vectors.data(), ids.data(), paths.data(), static_cast<int64_t>(ids.size()));

    REQUIRE(index->Build(dataset).has_value());
    auto restored = index->GetRawVectorByIds(ids.data(), count, nullptr);
    REQUIRE(restored.has_value());
    REQUIRE(std::equal(vectors.begin(), vectors.end(), restored.value()->GetFloat32Vectors()));

    auto distance = index->CalcDistanceById(vectors.data(), ids[0], true);
    REQUIRE(distance.has_value());
    REQUIRE(distance.value() == 0.0F);

    auto distances = index->CalcDistancesById(vectors.data(), ids.data(), count, true);
    REQUIRE(distances.has_value());
    REQUIRE(distances.value()->GetDistances()[0] == 0.0F);
}

TEST_CASE("Pyramid rejects TQ-only fields for non-TQ quantizers", "[ut][pyramid]") {
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto tq_chain = vsag::JsonType::Parse(R"({"base_quantization_type":"fp32",
                                               "tq_chain":"mrle,fp32"})");
    REQUIRE_THROWS(vsag::Pyramid::CheckAndMappingExternalParam(tq_chain, common_param));

    auto mrle_dim = vsag::JsonType::Parse(R"({"base_quantization_type":"int8",
                                               "mrle_dim":64})");
    REQUIRE_THROWS(vsag::Pyramid::CheckAndMappingExternalParam(mrle_dim, common_param));
}

TEST_CASE("Pyramid multi-layer root builds routes and survives serialization",
          "[ut][pyramid][root_graph][adaptive_pruning][pipnn]") {
    // Adaptive pruning is NSW-only, so pair PiPNN with the disabled policy and vary
    // the adaptive axes only on the NSW builds.
    const auto graph_type = GENERATE(std::string(vsag::GRAPH_TYPE_VALUE_NSW),
                                     std::string(vsag::GRAPH_TYPE_VALUE_PIPNN));
    const bool adaptive_generated = GENERATE(false, true);
    const bool reverse_generated = GENERATE(false, true);
    // Adaptive pruning only supports NSW, so PiPNN builds always use the disabled policy.
    const bool adaptive = graph_type == vsag::GRAPH_TYPE_VALUE_NSW ? adaptive_generated : false;
    const bool reverse = graph_type == vsag::GRAPH_TYPE_VALUE_NSW ? reverse_generated : false;
    const auto graph_storage_type =
        GENERATE(std::string(vsag::GRAPH_STORAGE_TYPE_VALUE_FLAT),
                 std::string(vsag::GRAPH_STORAGE_TYPE_VALUE_COMPRESSED));
    CAPTURE(graph_type, graph_storage_type, adaptive, reverse);
    constexpr int64_t count = 512;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "");
    auto source = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                                       false,
                                       graph_type,
                                       false,
                                       1,
                                       false,
                                       graph_storage_type,
                                       adaptive,
                                       reverse);
    REQUIRE(source.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
                .empty());

    auto stats = vsag::JsonType::Parse(source.index->GetStats());
    auto root_stats = stats["root_graphs"]["default"];
    REQUIRE(root_stats[vsag::PYRAMID_ROOT_GRAPH_TYPE].GetString() ==
            vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER);
    REQUIRE(root_stats["bottom_graph_storage_type"].GetString() == graph_storage_type);
    REQUIRE(root_stats["bottom_graph_node_count"].GetUint64() == count);
    REQUIRE(root_stats["bottom_graph_size"].GetUint64() > 0);
    REQUIRE(root_stats["route_graph_count"].GetUint64() > 0);
    REQUIRE(root_stats["route_node_counts"].GetVector().front() < count);
    REQUIRE(source.index->GetMemoryUsageDetail().at("root_route_graphs") > 0);

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 137 * PYRAMID_TEST_DIM)
                     ->Owner(false);
    const auto search_params = R"({"pyramid":{"ef_search":128,"hops_limit":256}})";
    auto result = source.index->KnnSearch(query, 10, search_params, nullptr);
    REQUIRE(result->GetDim() == 10);
    auto search_stats = vsag::JsonType::Parse(result->GetStatistics());
    REQUIRE(search_stats["distance_evaluations_by_phase"]["routing"].GetUint64() > 0);

    constexpr int64_t added_count = 64;
    std::vector<float> added_vectors(added_count * PYRAMID_TEST_DIM);
    FillRootVectors(added_vectors, added_count);
    std::vector<int64_t> added_ids(added_count);
    std::iota(added_ids.begin(), added_ids.end(), count);
    std::vector<std::string> added_paths(added_count, "");
    REQUIRE(source.index
                ->Add(MakePyramidDataset(
                    added_vectors.data(), added_ids.data(), added_paths.data(), added_count))
                .empty());
    auto added_query = vsag::Dataset::Make()
                           ->NumElements(1)
                           ->Dim(PYRAMID_TEST_DIM)
                           ->Float32Vectors(added_vectors.data())
                           ->Owner(false);
    REQUIRE(source.index->KnnSearch(added_query, 10, search_params, nullptr)->GetDim() == 10);
    const auto source_result = source.index->KnnSearch(query, 10, search_params, nullptr);

    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    source.index->Serialize(writer);
    auto restored = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                                         false,
                                         graph_type,
                                         false,
                                         1,
                                         false,
                                         graph_storage_type,
                                         adaptive,
                                         reverse);
    vsag::IOStreamReader reader(stream);
    restored.index->Deserialize(reader);
    auto restored_result = restored.index->KnnSearch(query, 10, search_params, nullptr);
    const auto source_stats = vsag::JsonType::Parse(source.index->GetStats());
    const auto restored_stats = vsag::JsonType::Parse(restored.index->GetStats());
    const auto source_root_stats = source_stats["root_graphs"]["default"];
    const auto restored_root_stats = restored_stats["root_graphs"]["default"];
    REQUIRE(restored_root_stats["bottom_graph_node_count"].GetUint64() == count + added_count);
    REQUIRE(restored_root_stats["route_graph_count"].GetUint64() ==
            source_root_stats["route_graph_count"].GetUint64());
    REQUIRE(restored_root_stats["route_node_counts"].GetVector() ==
            source_root_stats["route_node_counts"].GetVector());
    REQUIRE(restored_result->GetDim() == source_result->GetDim());
    REQUIRE(std::equal(source_result->GetIds(),
                       source_result->GetIds() + source_result->GetDim(),
                       restored_result->GetIds()));
    for (uint64_t i = 0; i < source_result->GetDim(); ++i) {
        REQUIRE(std::abs(restored_result->GetDistances()[i] - source_result->GetDistances()[i]) <
                1e-6F);
    }

    constexpr int64_t post_restore_count = 512;
    std::vector<float> post_restore_vectors(post_restore_count * PYRAMID_TEST_DIM);
    FillRootVectors(post_restore_vectors, post_restore_count);
    for (auto& value : post_restore_vectors) {
        value += 2.0F;
    }
    std::vector<int64_t> post_restore_ids(post_restore_count);
    std::iota(post_restore_ids.begin(), post_restore_ids.end(), count + added_count);
    std::vector<std::string> post_restore_paths(post_restore_count, "");
    REQUIRE(restored.index
                ->Add(MakePyramidDataset(post_restore_vectors.data(),
                                         post_restore_ids.data(),
                                         post_restore_paths.data(),
                                         post_restore_count))
                .empty());
    REQUIRE(restored.index->GetNumElements() == count + added_count + post_restore_count);
    for (const int64_t offset : {int64_t{0}, post_restore_count - 1}) {
        auto post_restore_query =
            vsag::Dataset::Make()
                ->NumElements(1)
                ->Dim(PYRAMID_TEST_DIM)
                ->Float32Vectors(post_restore_vectors.data() + offset * PYRAMID_TEST_DIM)
                ->Owner(false);
        const auto post_restore_result =
            restored.index->KnnSearch(post_restore_query, 1, search_params, nullptr);
        REQUIRE(post_restore_result->GetDim() == 1);
        REQUIRE(post_restore_result->GetIds()[0] == post_restore_ids[offset]);
        REQUIRE(std::abs(post_restore_result->GetDistances()[0]) < 1e-6F);
    }
}

TEST_CASE("Pyramid NSW and PiPNN builds retain descendant path search",
          "[ut][pyramid][pipnn][path]") {
    const auto graph_type = GENERATE(std::string(vsag::GRAPH_TYPE_VALUE_NSW),
                                     std::string(vsag::GRAPH_TYPE_VALUE_PIPNN));
    CAPTURE(graph_type);
    constexpr int64_t count = 128;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "tenant/leaf");
    auto test_index = MakeRootPyramidIndex(
        vsag::PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER, false, graph_type, false, 4);
    REQUIRE(
        test_index.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());

    const auto stats = vsag::JsonType::Parse(test_index.index->GetStats());
    REQUIRE(stats["root_graphs"]["default"]["bottom_graph_node_count"].GetUint64() == count);
    std::string query_path = "tenant/leaf";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 73 * PYRAMID_TEST_DIM)
                     ->Paths(&query_path)
                     ->Owner(false);
    auto result = test_index.index->KnnSearch(
        query, 1, R"({"pyramid":{"ef_search":128,"subindex_ef_search":128}})", nullptr);
    REQUIRE(result->GetDim() == 1);
    REQUIRE(result->GetIds()[0] == ids[73]);
}

TEST_CASE("Pyramid NSW Build and empty Add share routed construction",
          "[ut][pyramid][root_graph][build]") {
    constexpr int64_t count = 512;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "");

    auto built = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                                      true,
                                      vsag::GRAPH_TYPE_VALUE_NSW,
                                      false,
                                      1,
                                      true);
    auto added = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                                      true,
                                      vsag::GRAPH_TYPE_VALUE_NSW,
                                      false,
                                      1,
                                      true);
    auto dataset = MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count);
    REQUIRE(built.index->Build(dataset).empty());
    REQUIRE(added.index->Add(dataset).empty());

    const auto built_stats = vsag::JsonType::Parse(built.index->GetStats());
    const auto added_stats = vsag::JsonType::Parse(added.index->GetStats());
    const auto built_root = built_stats["root_graphs"]["default"];
    const auto added_root = added_stats["root_graphs"]["default"];
    REQUIRE(built_root["bottom_graph_node_count"].GetUint64() == count);
    REQUIRE(added_root["bottom_graph_node_count"].GetUint64() == count);
    REQUIRE(built_root["route_node_counts"].GetVector() ==
            added_root["route_node_counts"].GetVector());

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 137 * PYRAMID_TEST_DIM)
                     ->Owner(false);
    const auto search_params = R"({"pyramid":{"ef_search":128,"hops_limit":256}})";
    const auto built_result = built.index->KnnSearch(query, 10, search_params, nullptr);
    const auto added_result = added.index->KnnSearch(query, 10, search_params, nullptr);
    REQUIRE(std::equal(built_result->GetIds(),
                       built_result->GetIds() + built_result->GetDim(),
                       added_result->GetIds()));
}

TEST_CASE("Pyramid flat routed root crosses memory blocks and resizes",
          "[ut][pyramid][root_graph][parallel]") {
    BlockSizeLimitGuard block_size_guard(256 * 1024);
    constexpr int64_t initial_count = 8192;
    constexpr int64_t added_count = 1024;
    constexpr int64_t total_count = initial_count + added_count;
    std::vector<float> vectors(total_count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, total_count);
    std::vector<int64_t> ids(total_count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(total_count, "");

    auto test_index = MakeRootPyramidIndex(
        vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER, false, vsag::GRAPH_TYPE_VALUE_NSW, false, 8);
    REQUIRE(test_index.index
                ->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), initial_count))
                .empty());
    REQUIRE(test_index.index
                ->Add(MakePyramidDataset(vectors.data() + initial_count * PYRAMID_TEST_DIM,
                                         ids.data() + initial_count,
                                         paths.data() + initial_count,
                                         added_count))
                .empty());

    const auto stats = vsag::JsonType::Parse(test_index.index->GetStats());
    const auto root_stats = stats["root_graphs"]["default"];
    REQUIRE(root_stats["bottom_graph_storage_type"].GetString() == "flat");
    REQUIRE(root_stats["bottom_graph_node_count"].GetUint64() == total_count);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + (total_count - 1) * PYRAMID_TEST_DIM)
                     ->Owner(false);
    const auto result =
        test_index.index->KnnSearch(query, 10, R"({"pyramid":{"ef_search":128}})", nullptr);
    // A directed approximate graph does not guarantee that every query reaches k nodes. Verify
    // that traversal remains usable and that the vector appended after the block resize is intact.
    REQUIRE(result->GetDim() > 0);
    REQUIRE(result->GetDim() <= 10);
    REQUIRE(result->GetDistances()[0] < 1e-6F);
    REQUIRE(
        std::abs(test_index.index->CalcDistanceById(
            vectors.data() + (total_count - 1) * PYRAMID_TEST_DIM, ids[total_count - 1], false)) <
        1e-6F);
}

TEST_CASE("Pyramid routed root supports concurrent Add and Search",
          "[ut][pyramid][root_graph][concurrent]") {
    constexpr int64_t initial_count = 512;
    constexpr int64_t added_count = 128;
    std::vector<float> initial_vectors(initial_count * PYRAMID_TEST_DIM);
    std::vector<float> added_vectors(added_count * PYRAMID_TEST_DIM);
    FillRootVectors(initial_vectors, initial_count);
    FillRootVectors(added_vectors, added_count);
    std::vector<int64_t> initial_ids(initial_count);
    std::vector<int64_t> added_ids(added_count);
    std::iota(initial_ids.begin(), initial_ids.end(), 0);
    std::iota(added_ids.begin(), added_ids.end(), initial_count);
    std::vector<std::string> initial_paths(initial_count, "");
    std::vector<std::string> added_paths(added_count, "");

    auto source = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER, true);
    REQUIRE(
        source.index
            ->Build(MakePyramidDataset(
                initial_vectors.data(), initial_ids.data(), initial_paths.data(), initial_count))
            .empty());

    auto add_future = std::async(std::launch::async, [&]() {
        return source.index->Add(MakePyramidDataset(
            added_vectors.data(), added_ids.data(), added_paths.data(), added_count));
    });
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(initial_vectors.data() + 137 * PYRAMID_TEST_DIM)
                     ->Owner(false);
    const auto search_params = R"({"pyramid":{"ef_search":128,"hops_limit":256}})";
    for (uint64_t i = 0; i < 32; ++i) {
        REQUIRE(source.index->KnnSearch(query, 10, search_params, nullptr)->GetDim() == 10);
    }
    REQUIRE(add_future.get().empty());
    const auto stats = vsag::JsonType::Parse(source.index->GetStats());
    REQUIRE(stats["root_graphs"]["default"]["bottom_graph_node_count"].GetUint64() ==
            initial_count + added_count);
}

TEST_CASE("Pyramid factor controls reorder candidates without changing final topk",
          "[ut][pyramid][factor]") {
    const auto root_graph_type = GENERATE(std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER),
                                          std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER));
    constexpr int64_t count = 128;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "");
    auto test_index = MakeRootPyramidIndex(root_graph_type, true);
    REQUIRE(
        test_index.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    const std::array<std::pair<std::string, uint32_t>, 5> cases = {
        std::pair{R"({"pyramid":{"ef_search":20}})", 20U},
        std::pair{R"({"pyramid":{"ef_search":20,"factor":1.0}})", 20U},
        std::pair{R"({"pyramid":{"ef_search":20,"factor":2.0}})", 10U},
        std::pair{R"({"pyramid":{"ef_search":20,"factor":10.0}})", 20U},
        std::pair{R"({"pyramid":{"ef_search":20,"factor":3.0e38}})", 20U}};
    for (const auto& [params, expected_candidates] : cases) {
        auto result = test_index.index->KnnSearch(query, 5, params, nullptr);
        REQUIRE(result->GetDim() == 5);
        auto stats = vsag::JsonType::Parse(result->GetStatistics());
        REQUIRE(stats["reorder_candidate_count"].GetInt() == expected_candidates);
        REQUIRE(stats["reorder_distance_count"].GetInt() == expected_candidates);
    }

    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 5;
    request.params_str_ = R"({"pyramid":{"ef_search":20,"factor":2.0}})";
    const auto request_result = test_index.index->SearchWithRequest(request);
    REQUIRE(request_result->GetDim() == 5);
    REQUIRE(vsag::JsonType::Parse(request_result->GetStatistics())["reorder_candidate_count"]
                .GetUint64() == 10);

    auto large_topk = test_index.index->KnnSearch(
        query, 25, R"({"pyramid":{"ef_search":20,"factor":2.0}})", nullptr);
    REQUIRE(large_topk->GetDim() == 25);
    REQUIRE(
        vsag::JsonType::Parse(large_topk->GetStatistics())["reorder_candidate_count"].GetInt() ==
        25);

    auto no_reorder = MakeRootPyramidIndex(root_graph_type, false);
    REQUIRE(
        no_reorder.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    auto no_reorder_result = no_reorder.index->KnnSearch(
        query, 5, R"({"pyramid":{"ef_search":20,"factor":2.0}})", nullptr);
    REQUIRE(no_reorder_result->GetDim() == 5);
    REQUIRE(vsag::JsonType::Parse(no_reorder_result->GetStatistics())["reorder_candidate_count"]
                .GetInt() == 0);

    REQUIRE_THROWS(test_index.index->KnnSearch(
        query, 5, R"({"pyramid":{"ef_search":20,"factor":0.0}})", nullptr));
    REQUIRE_THROWS(test_index.index->KnnSearch(
        query, 5, R"({"pyramid":{"ef_search":20,"factor":-1.0}})", nullptr));
}

TEST_CASE("Pyramid factor limits merged subgraph candidates without changing subgraph search",
          "[ut][pyramid][factor]") {
    constexpr int64_t count = 512;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count);
    for (int64_t i = 0; i < count; ++i) {
        paths[i] = i % 2 == 0 ? "tenant/left" : "tenant/right";
    }
    auto test_index = MakePyramidIndex(1, 1, false, false, false, false, true);
    REQUIRE(
        test_index.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());

    std::string query_path = "tenant/left|tenant/right";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 137 * PYRAMID_TEST_DIM)
                     ->Paths(&query_path)
                     ->Owner(false);
    const std::array<std::pair<std::string, uint32_t>, 3> cases = {
        std::pair{R"({"pyramid":{"ef_search":100,"subindex_ef_search":20}})", 40U},
        std::pair{R"({"pyramid":{"ef_search":100,"subindex_ef_search":20,"factor":1.0}})", 40U},
        std::pair{R"({"pyramid":{"ef_search":100,"subindex_ef_search":20,"factor":2.0}})", 10U}};
    uint64_t approximate_distance_count = 0;
    for (uint64_t i = 0; i < cases.size(); ++i) {
        const auto& [params, expected_candidates] = cases[i];
        const auto result = test_index.index->KnnSearch(query, 5, params, nullptr);
        REQUIRE(result->GetDim() == 5);
        const auto stats = vsag::JsonType::Parse(result->GetStatistics());
        REQUIRE(stats["reorder_candidate_count"].GetUint64() == expected_candidates);
        const auto current_approximate_count =
            stats["distance_evaluations_by_phase"]["approximate"].GetUint64();
        if (i == 0) {
            approximate_distance_count = current_approximate_count;
        } else {
            REQUIRE(current_approximate_count == approximate_distance_count);
        }
    }

    auto split_index = MakePyramidIndex(1, 1, false, true);
    REQUIRE(split_index.index
                ->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
                .empty());
    const auto no_factor = split_index.index->KnnSearch(
        query,
        5,
        R"({"threshold":1e30,"pyramid":{"ef_search":100,"subindex_ef_search":1,"rabitq_one_bit_search":true,"rabitq_error_rate":1e-6}})",
        nullptr);
    const auto factor_one = split_index.index->KnnSearch(
        query,
        5,
        R"({"threshold":1e30,"pyramid":{"ef_search":100,"subindex_ef_search":1,"rabitq_one_bit_search":true,"rabitq_error_rate":1e-6,"factor":1.0}})",
        nullptr);
    const auto no_factor_stats = vsag::JsonType::Parse(no_factor->GetStatistics());
    const auto factor_one_stats = vsag::JsonType::Parse(factor_one->GetStatistics());
    REQUIRE(no_factor->GetDim() == 5);
    REQUIRE(factor_one->GetDim() == 5);
    REQUIRE(no_factor_stats["reorder_candidate_count"].GetUint64() ==
            factor_one_stats["reorder_candidate_count"].GetUint64());
    REQUIRE(no_factor_stats["reorder_distance_count"].GetUint64() ==
            factor_one_stats["reorder_distance_count"].GetUint64());
    REQUIRE(no_factor_stats["reorder_candidate_count"].GetUint64() >= 100);
    REQUIRE(no_factor_stats["reorder_lower_bound_probe_count"].GetUint64() > 0);
    REQUIRE(no_factor_stats["reorder_distance_count"].GetUint64() >= 100);
}

TEST_CASE("Pyramid legacy deserialization rejects incompatible root graph type",
          "[ut][pyramid][root_graph][serialization]") {
    constexpr int64_t count = 32;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "");

    const std::array<std::pair<std::string, std::string>, 2> cases = {
        std::pair{std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER),
                  std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER)},
        std::pair{std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER),
                  std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER)}};
    for (const auto& [serialized_type, configured_type] : cases) {
        auto source = MakeRootPyramidIndex(serialized_type);
        REQUIRE(source.index
                    ->Build(MakePyramidDataset(
                        vectors.data(), ids.data(), paths.data(), static_cast<int64_t>(ids.size())))
                    .empty());
        std::stringstream stream;
        vsag::IOStreamWriter writer(stream);
        source.index->Serialize(writer);

        auto target = MakeRootPyramidIndex(configured_type);
        vsag::IOStreamReader reader(stream);
        try {
            target.index->Deserialize(reader);
            FAIL("incompatible root graph type must be rejected");
        } catch (const vsag::VsagException& error) {
            REQUIRE(std::string(error.what()).find("Pyramid index parameter not match") !=
                    std::string::npos);
        }
    }
}

TEST_CASE("Pyramid multi-layer root routes duplicate representatives",
          "[ut][pyramid][root_graph][duplicate][pipnn]") {
    const auto graph_type = GENERATE(std::string(vsag::GRAPH_TYPE_VALUE_NSW),
                                     std::string(vsag::GRAPH_TYPE_VALUE_PIPNN));
    CAPTURE(graph_type);
    constexpr int64_t count = 512;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "");
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i;
        const auto representative = i / 2;
        for (int64_t d = 0; d < PYRAMID_TEST_DIM; ++d) {
            vectors[i * PYRAMID_TEST_DIM + d] =
                static_cast<float>((representative * (d + 3) + d * 17) % 997) / 997.0F;
        }
    }
    auto test_index =
        MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER, false, graph_type, true);
    REQUIRE(
        test_index.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    const auto stats = vsag::JsonType::Parse(test_index.index->GetStats());
    const auto bottom_count =
        stats["root_graphs"]["default"]["bottom_graph_node_count"].GetUint64();
    REQUIRE(bottom_count < count);
    REQUIRE(stats["root_graphs"]["default"]["route_node_counts"].GetVector().front() <
            bottom_count);

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 200 * PYRAMID_TEST_DIM)
                     ->Owner(false);
    auto result = test_index.index->KnnSearch(
        query, 10, R"({"pyramid":{"ef_search":256,"hops_limit":512}})", nullptr);
    REQUIRE(result->GetDim() == 10);
    std::set<int64_t> result_ids(result->GetIds(), result->GetIds() + result->GetDim());
    REQUIRE(result_ids.count(200) == 1);
}

TEST_CASE("Pyramid applies hops limit to non-root graphs", "[ut][pyramid][hops_limit]") {
    constexpr int64_t count = 512;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "tenant/leaf");
    auto test_index = MakePyramidIndex(1);
    REQUIRE(
        test_index.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    std::string query_path = "tenant/leaf";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 311 * PYRAMID_TEST_DIM)
                     ->Paths(&query_path)
                     ->Owner(false);
    auto unlimited =
        test_index.index->KnnSearch(query, 1, R"({"pyramid":{"ef_search":2}})", nullptr);
    auto limited = test_index.index->KnnSearch(
        query, 1, R"({"pyramid":{"ef_search":2,"hops_limit":3}})", nullptr);
    const auto unlimited_stats = vsag::JsonType::Parse(unlimited->GetStatistics());
    const auto limited_stats = vsag::JsonType::Parse(limited->GetStatistics());
    REQUIRE(unlimited_stats["hops"].GetInt() > limited_stats["hops"].GetInt());
    REQUIRE(limited_stats["hops"].GetInt() <= 3);
}

TEST_CASE("Pyramid IndexNode allows concurrent existing-child lookup",
          "[ut][pyramid][index_node]") {
    vsag::IndexCommonParam common_param;
    auto allocator = vsag::SafeAllocator::FactoryDefaultAllocator();
    common_param.allocator_ = allocator;
    auto graph_param = std::make_shared<vsag::SparseGraphDatacellParameter>();
    vsag::IndexNode node(allocator.get(), graph_param, 1, common_param, graph_param);
    auto* expected = node.GetChild("existing", true);

    std::shared_lock node_lock(node.mutex_);
    std::promise<void> started;
    auto started_future = started.get_future();
    auto lookup = std::async(std::launch::async, [&]() {
        started.set_value();
        return node.GetChild("existing", true);
    });
    started_future.wait();
    const bool completed_while_shared =
        lookup.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    node_lock.unlock();

    REQUIRE(lookup.get() == expected);
    REQUIRE(completed_while_shared);
}

TEST_CASE("Pyramid adaptive pruning root and path build reload and add",
          "[ut][pyramid][adaptive_pruning]") {
    const auto root_type = GENERATE(std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER),
                                    std::string(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER));
    const uint64_t threads = GENERATE(1, 4);
    const bool reverse = GENERATE(false, true);
    const bool quantized = GENERATE(false, true);
    CAPTURE(root_type, threads, reverse, quantized);
    auto make_index = [&](bool enabled) {
        return MakeRootPyramidIndex(root_type,
                                    false,
                                    vsag::GRAPH_TYPE_VALUE_NSW,
                                    false,
                                    threads,
                                    quantized,
                                    vsag::GRAPH_STORAGE_TYPE_VALUE_FLAT,
                                    enabled,
                                    reverse);
    };
    constexpr int64_t count = 128;
    constexpr int64_t added_count = 32;
    std::vector<float> vectors((count + added_count) * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count + added_count);
    // Keep appended vectors inside the range learned by SQ8 during Build.
    for (int64_t i = 0; i < added_count; ++i) {
        for (int64_t d = 0; d < PYRAMID_TEST_DIM; ++d) {
            vectors[(count + i) * PYRAMID_TEST_DIM + d] =
                (vectors[i * PYRAMID_TEST_DIM + d] + vectors[(i + 1) * PYRAMID_TEST_DIM + d]) *
                0.5F;
        }
    }
    std::vector<int64_t> ids(count + added_count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count + added_count, "tenant/items");
    auto source = make_index(true);
    REQUIRE(source.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
                .empty());
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    source.index->Serialize(writer);
    auto restored = make_index(true);
    vsag::IOStreamReader reader(stream);
    restored.index->Deserialize(reader);
    REQUIRE(restored.index->GetNumElements() == count);
    const auto search_params = R"({"pyramid":{"ef_search":128}})";
    for (const bool use_path : {false, true}) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(PYRAMID_TEST_DIM)
                         ->Float32Vectors(vectors.data() + 37 * PYRAMID_TEST_DIM)
                         ->Owner(false);
        if (use_path) {
            query->Paths(paths.data());
        }
        auto before = source.index->KnnSearch(query, 10, search_params, nullptr);
        auto after = restored.index->KnnSearch(query, 10, search_params, nullptr);
        REQUIRE(before->GetDim() == 10);
        REQUIRE(after->GetDim() == before->GetDim());
        CHECK(std::equal(before->GetIds(), before->GetIds() + 10, after->GetIds()));
        CHECK(
            std::equal(before->GetDistances(), before->GetDistances() + 10, after->GetDistances()));
    }
    REQUIRE(restored.index
                ->Add(MakePyramidDataset(vectors.data() + count * PYRAMID_TEST_DIM,
                                         ids.data() + count,
                                         paths.data() + count,
                                         added_count))
                .empty());
    REQUIRE(restored.index->GetNumElements() == count + added_count);
    auto added_query = MakePyramidDataset(
        vectors.data() + count * PYRAMID_TEST_DIM, nullptr, paths.data() + count, 1);
    const int64_t topk = quantized ? 10 : 1;
    auto found = restored.index->KnnSearch(added_query, topk, search_params, nullptr);
    REQUIRE(found->GetDim() == topk);
    CHECK(std::find(found->GetIds(), found->GetIds() + topk, count) != found->GetIds() + topk);
    auto incompatible = make_index(false);
    std::stringstream incompatible_stream(stream.str());
    vsag::IOStreamReader incompatible_reader(incompatible_stream);
    CHECK_THROWS(incompatible.index->Deserialize(incompatible_reader));
}

TEST_CASE("Pyramid adaptive pruning rejects nonempty imported build cache",
          "[ut][pyramid][adaptive_pruning][pyramid_build_cache]") {
    auto target = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_SINGLE_LAYER,
                                       false,
                                       vsag::GRAPH_TYPE_VALUE_NSW,
                                       false,
                                       1,
                                       false,
                                       vsag::GRAPH_STORAGE_TYPE_VALUE_FLAT,
                                       true,
                                       GENERATE(false, true));
    vsag::PyramidBuildCache cache(target.allocator.get());
    const bool populated = GENERATE(false, true);
    if (populated) {
        auto& graph = cache.CreateGraphCache("default", "");
        graph.source_ids_.push_back("cached");
        graph.source_ids_.push_back("other");
        vsag::Vector<vsag::InnerIdType> neighbors(target.allocator.get());
        neighbors.push_back(1);
        graph.neighbors_.emplace("cached", std::move(neighbors));
    }
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    cache.Serialize(writer);
    target.index->ImportCache(stream);
    std::vector<float> vectors(PYRAMID_TEST_DIM, 0.0F);
    std::vector<int64_t> ids{0};
    std::vector<std::string> paths{""};
    auto dataset = MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 1);
    if (populated) {
        CHECK_THROWS(target.index->Build(dataset));
        CHECK(target.index->GetNumElements() == 0);
    } else {
        REQUIRE(target.index->Build(dataset).empty());
        CHECK(target.index->GetNumElements() == 1);
    }
}

TEST_CASE("Pyramid PiPNN multi-layer root supports RaBitQ with SQ8 reorder",
          "[ut][pipnn][pyramid]") {
    constexpr int64_t count = 48;
    std::vector<float> vectors((count + 1) * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count + 1);
    std::vector<int64_t> ids(count + 1);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<std::string> paths(count + 1, "tenant");

    auto test_index = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                                           false,
                                           vsag::GRAPH_TYPE_VALUE_PIPNN,
                                           false,
                                           4,
                                           true);
    REQUIRE(
        test_index.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    auto stats = vsag::JsonType::Parse(test_index.index->GetStats());
    REQUIRE(stats["root_graphs"]["default"]["route_graph_count"].GetUint64() > 0);

    auto added = MakePyramidDataset(
        vectors.data() + count * PYRAMID_TEST_DIM, ids.data() + count, paths.data() + count, 1);
    REQUIRE(test_index.index->Add(added).empty());

    std::stringstream stream(std::ios::in | std::ios::out | std::ios::binary);
    vsag::IOStreamWriter writer(stream);
    test_index.index->Serialize(writer);
    auto restored = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                                         false,
                                         vsag::GRAPH_TYPE_VALUE_PIPNN,
                                         false,
                                         4,
                                         true);
    stream.seekg(0);
    vsag::IOStreamReader reader(stream);
    restored.index->Deserialize(reader);

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + count * PYRAMID_TEST_DIM)
                     ->Owner(false);
    auto result =
        restored.index->KnnSearch(query, 5, R"({"pyramid":{"ef_search":64}})", vsag::FilterPtr{});
    REQUIRE(std::find(result->GetIds(), result->GetIds() + result->GetDim(), ids[count]) !=
            result->GetIds() + result->GetDim());
}

TEST_CASE("Pyramid PiPNN uses shared RaBitQ scalar rows for paths and routing",
          "[ut][pyramid][pipnn][pipnn_rabitq]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 513;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ =
        GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR, vsag::MetricType::METRIC_TYPE_IP);
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto p = vsag::JsonType::Parse(R"({
        "graph_type":"pipnn", "pipnn_build_quantization_type":"rabitq",
        "root_graph_type":"multi_layer", "base_quantization_type":"rabitq",
        "precise_quantization_type":"rabitq", "use_reorder":true,
        "rabitq_bits_per_dim_base":3, "rabitq_bits_per_dim_precise":5,
        "rabitq_bits_per_dim_query":32, "fast_encode_rabitq":true,
        "pipnn_max_leaf_size":48, "pipnn_min_leaf_size":8, "pipnn_leader_sample_rate":0.1,
        "index_min_size":8, "max_degree":16, "build_thread_count":4
    })");
    const bool fused = GENERATE(false, true);
    if (fused) {
        p["rabitq_fused_datacell"].SetBool(true);
        p["rabitq_fused_train_type"].SetString("e_means");
        p["rabitq_fused_layout"].SetString("external_supplement");
        p["max_degree"].SetInt(64);
    }
    using Index = vsag::IndexImpl<vsag::Pyramid>;
    auto index = std::make_shared<Index>(p, common);
    std::vector<int64_t> ids(count);
    std::vector<float> data(dim * count);
    std::vector<std::string> paths(count);
    std::mt19937 rng(3479);
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = i == 1 ? 0 : i;
        paths[i] = i % 2 ? "a/one" : "a/two";
        for (int64_t j = 0; j < dim; ++j) data[i * dim + j] = (rng() & 1U) ? 1.F : -1.F;
    }
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(data.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value() == std::vector<int64_t>{0});
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto restored = std::make_shared<Index>(p, common);
    REQUIRE(restored->DeserializeStreaming(stream).has_value());
    for (int row : {73, 144}) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(data.data() + row * dim)
                         ->Paths(&paths[row])
                         ->Owner(false);
        auto result = restored->KnnSearch(
            query, 5, R"({"pyramid":{"ef_search":128,"subindex_ef_search":128}})");
        REQUIRE(result.has_value());
        REQUIRE(result.value()->GetDim() == 5);
        REQUIRE(result.value()->GetIds()[0] == ids[row]);
    }
}

TEST_CASE("Pyramid PiPNN preserves vectors after duplicate label filtering",
          "[ut][pyramid][pipnn][optimized_build][duplicate_label_mapping]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 96;
    const bool fast = GENERATE(true, false);
    const uint64_t threads = GENERATE(1, 4);
    CAPTURE(fast, threads);
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external = vsag::JsonType::Parse(R"({
        "graph_type": "pipnn",
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_bits_per_dim_query": 32,
        "use_reorder": true,
        "store_raw_vector": true,
        "max_degree": 16,
        "ef_construction": 64,
        "index_min_size": 8,
        "hierarchies": ["site"]
    })");
    external["fast_encode_rabitq"].SetBool(fast);
    external["build_thread_count"].SetUint64(threads);
    auto index = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external, common);
    std::vector<float> vectors(count * dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    for (int64_t row = 0; row < count; ++row) {
        for (int64_t d = 0; d < dim; ++d) {
            vectors[row * dim + d] = static_cast<float>(row) + 0.01F * static_cast<float>(d);
        }
    }
    // Reject rows at two positions; subsequent labels must still refer to their original rows.
    ids[1] = ids[0];
    ids[48] = ids[47];
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Owner(false);
    auto built = index->Build(data);
    REQUIRE(built.has_value());
    REQUIRE(built.value() == std::vector<int64_t>{0, 47});
    REQUIRE(index->GetNumElements() == count - 2);

    const auto check_vectors = [&](const auto& target) {
        for (int64_t row = 0; row < count; ++row) {
            if (row == 1 or row == 48) {
                continue;
            }
            CAPTURE(row);
            auto result = target->GetRawVectorByIds(&ids[row], 1, nullptr);
            REQUIRE(result.has_value());
            const auto* actual = result.value()->GetFloat32Vectors();
            REQUIRE(
                std::equal(vectors.data() + row * dim, vectors.data() + (row + 1) * dim, actual));
        }
    };
    check_vectors(index);
    std::stringstream stream;
    REQUIRE(index->SerializeStreaming(stream).has_value());
    auto restored = std::make_shared<vsag::IndexImpl<vsag::Pyramid>>(external, common);
    REQUIRE(restored->DeserializeStreaming(stream).has_value());
    check_vectors(restored);
}

TEST_CASE("Pyramid ODescent build preserves shared parameters",
          "[ut][pyramid][odescent_parameter_isolation]") {
    const auto threads = GENERATE(1, 4);
    vsag::IndexCommonParam common;
    common.dim_ = PYRAMID_TEST_DIM;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type": "fp32", "graph_type": "odescent",
        "max_degree": 8, "index_min_size": 8,
        "hierarchies": ["site", "category"]
    })");
    external["build_thread_count"].SetInt(threads);
    auto param = std::dynamic_pointer_cast<vsag::PyramidParameters>(
        vsag::Pyramid::CheckAndMappingExternalParam(external, common));
    // Deliberately differ from the graph degree so mutation is observable even serially.
    param->odescent_param->max_degree = 32;
    auto index = std::make_shared<vsag::Pyramid>(param, common);
    constexpr int64_t count = 96;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> sites(count, "tenant/leaf");
    std::vector<std::string> categories(count, "group");
    auto data = MakePyramidDataset(vectors.data(), ids.data(), sites.data(), count);
    data->Paths("site", sites.data())->Paths("category", categories.data());
    REQUIRE(index->Build(data).empty());
    REQUIRE(index->GetNumElements() == count);
    CHECK(param->odescent_param->max_degree == 32);
}

TEST_CASE("Pyramid scalar RaBitQ split build supports search serialization and Add",
          "[ut][pyramid][optimized_build]") {
    constexpr int64_t dim = 64;
    constexpr int64_t count = 96;
    const auto graph_type = GENERATE("nsw", "odescent", "pipnn");
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    const bool fast = GENERATE(true, false);
    const bool store_raw = GENERATE(false, true);
    CAPTURE(graph_type, metric, fast, store_raw);
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = metric;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type": "rabitq",
        "precise_quantization_type": "rabitq",
        "rabitq_bits_per_dim_base": 3,
        "rabitq_bits_per_dim_precise": 5,
        "rabitq_bits_per_dim_query": 32,
        "use_reorder": true,
        "base_io_type": "block_memory_io",
        "max_degree": 16,
        "ef_construction": 64,
        "index_min_size": 8,
        "build_thread_count": 4,
        "hierarchies": ["site", "category"]
    })");
    external["graph_type"].SetString(graph_type);
    const bool pipnn = std::string(graph_type) == "pipnn";
    if (pipnn) {
        external["pipnn_build_quantization_type"].SetString("sq8_local");
    }
    external["fast_encode_rabitq"].SetBool(fast);
    external["store_raw_vector"].SetBool(store_raw);
    if (store_raw) {
        external["hierarchies"].SetJson(vsag::JsonType::Parse(R"(["site"])"));
        if (std::string(graph_type) == "nsw") {
            external["root_graph_type"].SetString("multi_layer");
        }
    }
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(external, common);
    class ObservedPyramid : public vsag::Pyramid {
    public:
        using vsag::Pyramid::Pyramid;
        bool scalar_build_observed{false};
        bool fail_training{false};

        void
        Train(const vsag::DatasetPtr& data) override {
            vsag::Pyramid::Train(data);
            // The existing split serializer rejects temporary scalar storage. Observe that
            // invariant through the public interface without exposing private build state.
            std::stringstream stream;
            vsag::IOStreamWriter writer(stream);
            try {
                Serialize(writer);
            } catch (const vsag::VsagException& error) {
                REQUIRE(std::string(error.what()).find("during optimized build") !=
                        std::string::npos);
                scalar_build_observed = true;
            }
            if (fail_training) {
                throw std::runtime_error("injected training failure");
            }
        }
    };
    auto index = std::make_shared<ObservedPyramid>(param, common);
    std::vector<float> vectors((count + 1) * dim);
    std::vector<int64_t> ids(count + 1);
    std::vector<std::string> sites(count + 1, "tenant/leaf");
    std::vector<std::string> categories(count + 1, "group");
    std::mt19937 generator(42);
    std::normal_distribution<float> distribution;
    for (int64_t i = 0; i <= count; ++i) {
        ids[i] = 1000 + i;
        float norm = 0.0F;
        for (int64_t d = 0; d < dim; ++d) {
            const auto value = distribution(generator);
            vectors[i * dim + d] = value;
            norm += value * value;
        }
        for (int64_t d = 0; d < dim; ++d) {
            vectors[i * dim + d] /= std::sqrt(norm);
        }
    }
    auto dataset = [&](int64_t offset, int64_t size) {
        return vsag::Dataset::Make()
            ->NumElements(size)
            ->Dim(dim)
            ->Ids(ids.data() + offset)
            ->Float32Vectors(vectors.data() + offset * dim)
            ->Paths("site", sites.data() + offset)
            ->Paths("category", categories.data() + offset)
            ->Owner(false);
    };
    if (fast and std::string(graph_type) == "odescent") {
        index->fail_training = true;
        REQUIRE_THROWS_AS(index->Build(dataset(0, count)), std::runtime_error);
        REQUIRE(index->scalar_build_observed);
        // Aborting the session must release scalar mode even when training fails.
        std::stringstream aborted_stream;
        vsag::IOStreamWriter aborted_writer(aborted_stream);
        REQUIRE_NOTHROW(index->Serialize(aborted_writer));
        index = std::make_shared<ObservedPyramid>(param, common);
    }
    REQUIRE(index->Build(dataset(0, count)).empty());
    REQUIRE(index->scalar_build_observed == (fast && !(pipnn && !store_raw)));
    REQUIRE(index->GetNumElements() == count);
    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["hierarchies"]["site"]["subindex_quality"]["graph_subindexes"].GetInt() >= 1);
    if (not store_raw) {
        REQUIRE(stats["hierarchies"]["category"]["subindex_quality"]["graph_subindexes"].GetInt() >=
                1);
    }
    const auto search_params =
        R"({"pyramid":{"ef_search":96,"hierarchies":["site"],"rabitq_one_bit_search":true}})";
    const auto check_query = [&](const std::shared_ptr<vsag::Pyramid>& target, int64_t id) {
        auto result = target->KnnSearch(dataset(id, 1), 1, search_params, vsag::FilterPtr{});
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == ids[id]);
        REQUIRE(std::isfinite(result->GetDistances()[0]));
    };
    for (int64_t id : {0, 37, 95}) {
        check_query(index, id);
    }
    // Serialization must only see final split records, never temporary scalar build codes.
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    index->Serialize(writer);
    auto loaded = std::make_shared<vsag::Pyramid>(param, common);
    vsag::IOStreamReader reader(stream);
    loaded->Deserialize(reader);
    check_query(loaded, 37);
    REQUIRE(index->Add(dataset(count, 1)).empty());
    REQUIRE(loaded->Add(dataset(count, 1)).empty());
    check_query(index, count);
    check_query(loaded, count);
}

TEST_CASE("Pyramid split model supports repeated single-vector Add",
          "[ut][pyramid][pairwise_cache]") {
    constexpr int64_t dim = 64, train_count = 96, add_count = 64;
    const auto metric = GENERATE(vsag::MetricType::METRIC_TYPE_L2SQR,
                                 vsag::MetricType::METRIC_TYPE_IP,
                                 vsag::MetricType::METRIC_TYPE_COSINE);
    const auto storage = GENERATE("flat", "compressed");
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = metric;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto external = vsag::JsonType::Parse(R"({
        "base_quantization_type":"rabitq", "precise_quantization_type":"rabitq",
        "rabitq_bits_per_dim_base":3, "rabitq_bits_per_dim_precise":5,
        "rabitq_bits_per_dim_query":32, "use_reorder":true,
        "max_degree":12, "ef_construction":64, "index_min_size":8,
        "build_thread_count":4, "support_duplicate":true,
        "hierarchies":[{"name":"default", "root_graph_type":"multi_layer"}]
    })");
    external["graph_storage_type"].SetString(storage);
    const auto param = vsag::Pyramid::CheckAndMappingExternalParam(external, common);
    auto vectors = fixtures::generate_vectors(train_count + add_count, dim, true, 42);
    std::vector<int64_t> ids(train_count + add_count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(ids.size(), "a");
    const auto dataset = [&](int64_t offset, int64_t count) {
        return vsag::Dataset::Make()
            ->NumElements(count)
            ->Dim(dim)
            ->Ids(ids.data() + offset)
            ->Float32Vectors(vectors.data() + offset * dim)
            ->Paths("default", paths.data() + offset)
            ->Owner(false);
    };
    auto seed = std::make_shared<vsag::Pyramid>(param, common);
    REQUIRE(seed->Build(dataset(0, train_count)).empty());
    auto model = seed->ExportModel(common);
    REQUIRE(model->GetNumElements() == 0);
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    model->Serialize(writer);
    auto restored = std::make_shared<vsag::Pyramid>(param, common);
    vsag::IOStreamReader reader(stream);
    restored->Deserialize(reader);
    REQUIRE(restored->GetNumElements() == 0);
    for (int64_t i = 0; i < add_count; ++i) {
        REQUIRE(restored->Add(dataset(train_count + i, 1)).empty());
    }
    REQUIRE(restored->GetNumElements() == add_count);
    const auto search = R"({"pyramid":{"ef_search":64,"hierarchies":["default"]}})";
    for (int64_t i : {0, 31, 63}) {
        auto result =
            restored->KnnSearch(dataset(train_count + i, 1), 1, search, vsag::FilterPtr{});
        REQUIRE(result->GetDim() == 1);
        REQUIRE(result->GetIds()[0] == train_count + i);
    }
    std::stringstream saved;
    vsag::IOStreamWriter saved_writer(saved);
    REQUIRE_NOTHROW(restored->Serialize(saved_writer));
}

TEST_CASE("Pyramid rehydrates isolated physical duplicate owners after deserialize",
          "[ut][pyramid][duplicate][duplicate_legacy_empty_owner]") {
    const auto root_type = GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto storage = GENERATE(std::string("flat"), std::string("compressed"));
    CAPTURE(root_type, storage);
    constexpr int64_t count = 8;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    std::vector<int64_t> ids(count);
    std::vector<std::string> paths(count, "");
    for (int64_t i = 0; i < count; ++i) {
        ids[i] = 100 + i;
        const auto group = i / 2;
        for (int64_t d = 0; d < PYRAMID_TEST_DIM; ++d) {
            vectors[i * PYRAMID_TEST_DIM + d] = static_cast<float>(group * (d + 1));
        }
    }
    auto source =
        MakeRootPyramidIndex(root_type, false, vsag::GRAPH_TYPE_VALUE_NSW, true, 1, false, storage);
    REQUIRE(source.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
                .empty());
    auto& root = vsag::PyramidDuplicateTestPeer::Root(*source.index);
    vsag::InnerIdType owner = 0;
    bool selected = false;
    for (const auto candidate :
         {vsag::InnerIdType{0}, vsag::InnerIdType{2}, vsag::InnerIdType{4}, vsag::InnerIdType{6}}) {
        if (candidate != root.entry_point_ && root.graph_->GetNeighborSize(candidate) != 0) {
            owner = candidate;
            selected = true;
            break;
        }
    }
    REQUIRE(selected);
    const auto previous_aliases = root.graph_->GetDuplicateIds(owner);
    REQUIRE(previous_aliases.size() == 1);
    root.graph_->InsertNeighborsById(owner,
                                     vsag::Vector<vsag::InnerIdType>(source.allocator.get()));
    // Remove every incoming link as well: ordinary neighbor-search duplicate
    // detection must not accidentally mask a missing admission-registry owner.
    for (vsag::InnerIdType id = 0; id < count; ++id) {
        vsag::Vector<vsag::InnerIdType> row(source.allocator.get());
        root.graph_->GetNeighbors(id, row);
        const auto end = std::remove(row.begin(), row.end(), owner);
        if (end != row.end()) {
            row.erase(end, row.end());
            root.graph_->InsertNeighborsById(id, row);
        }
    }
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    source.index->Serialize(writer);
    auto restored =
        MakeRootPyramidIndex(root_type, false, vsag::GRAPH_TYPE_VALUE_NSW, true, 1, false, storage);
    vsag::IOStreamReader reader(stream);
    restored.index->Deserialize(reader);
    std::vector<float> added(vectors.begin() + owner * PYRAMID_TEST_DIM,
                             vectors.begin() + (owner + 1) * PYRAMID_TEST_DIM);
    int64_t label = 999;
    std::string path;
    REQUIRE(restored.index->Add(MakePyramidDataset(added.data(), &label, &path, 1)).empty());
    auto& graph = vsag::PyramidDuplicateTestPeer::Root(*restored.index);
    auto aliases = graph.graph_->GetDuplicateIds(owner);
    REQUIRE(std::find(aliases.begin(), aliases.end(), vsag::InnerIdType{count}) != aliases.end());
    REQUIRE(aliases.size() == previous_aliases.size() + 1);
    REQUIRE(graph.graph_->GetNeighborSize(count) == 0);
    std::stringstream second_stream;
    vsag::IOStreamWriter second_writer(second_stream);
    restored.index->Serialize(second_writer);
    auto second =
        MakeRootPyramidIndex(root_type, false, vsag::GRAPH_TYPE_VALUE_NSW, true, 1, false, storage);
    vsag::IOStreamReader second_reader(second_stream);
    second.index->Deserialize(second_reader);
    label = 1000;
    REQUIRE(second.index->Add(MakePyramidDataset(added.data(), &label, &path, 1)).empty());
    auto& second_root = vsag::PyramidDuplicateTestPeer::Root(*second.index);
    const auto second_aliases = second_root.graph_->GetDuplicateIds(owner);
    REQUIRE(second_aliases.size() == previous_aliases.size() + 2);
    REQUIRE(std::find(second_aliases.begin(), second_aliases.end(), vsag::InnerIdType{count + 1}) !=
            second_aliases.end());
    REQUIRE(second_root.graph_->GetNeighborSize(count + 1) == 0);
}

TEST_CASE("Pyramid neighbor-found duplicates publish the physical owner",
          "[ut][pyramid][duplicate][duplicate_admission_owner][concurrent]") {
    const auto root_type = GENERATE(std::string("single_layer"), std::string("multi_layer"));
    auto fixture = MakeRootPyramidIndex(root_type, false, vsag::GRAPH_TYPE_VALUE_NSW, true);
    std::vector<float> vectors(8 * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, 8);
    std::vector<int64_t> ids{10, 11, 12, 13, 14, 15, 16, 17};
    std::vector<std::string> paths(8, "");
    REQUIRE(fixture.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), 8))
                .empty());
    const auto owner = vsag::PyramidDuplicateTestPeer::Root(*fixture.index).entry_point_;
    vsag::PyramidDuplicateTestPeer::ClearAdmission(*fixture.index);
    int64_t label = 100;
    std::string path;
    REQUIRE(
        fixture.index
            ->Add(MakePyramidDataset(vectors.data() + owner * PYRAMID_TEST_DIM, &label, &path, 1))
            .empty());
    REQUIRE(vsag::PyramidDuplicateTestPeer::OnlyAdmissionOwner(*fixture.index) == owner);
    REQUIRE(vsag::PyramidDuplicateTestPeer::Root(*fixture.index).graph_->GetNeighborSize(8) == 0);
}

TEST_CASE("Pyramid parallelism degrades to serial search without a thread pool",
          "[ut][pyramid][parallel]") {
    constexpr int64_t count = 256;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count);
    for (int64_t i = 0; i < count; ++i) {
        paths[i] = "tenant/branch" + std::to_string(i % 4);
    }
    // `build_thread_count == 1` and no Resource thread pool: the index cannot honor
    // `parallelism`, so the search must fall back to the serial path without failing.
    auto test_index = MakePyramidIndex(1, 1);
    auto base = MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count);
    REQUIRE(test_index.index->Build(base).empty());

    std::string query_path = "tenant/branch0|tenant/branch1|tenant/branch2|tenant/branch3";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 37 * PYRAMID_TEST_DIM)
                     ->Paths(&query_path)
                     ->Owner(false);

    const auto serial = test_index.index->KnnSearch(
        query,
        5,
        R"({"pyramid":{"ef_search":50,"subindex_ef_search":50,"parallelism":1}})",
        nullptr);
    REQUIRE(serial->GetDim() == 5);

    // Compare each index against its own serial baseline: a supplied pool can also change
    // graph construction, even when build_thread_count is one.
    auto pooled_index = MakePyramidIndex(1,
                                         1,
                                         false,
                                         false,
                                         false,
                                         false,
                                         false,
                                         false,
                                         false,
                                         vsag::SafeThreadPool::FactoryDefaultThreadPool());
    REQUIRE(pooled_index.index->Build(base).empty());
    const auto pooled_serial = pooled_index.index->KnnSearch(
        query,
        5,
        R"({"pyramid":{"ef_search":50,"subindex_ef_search":50,"parallelism":1}})",
        nullptr);
    REQUIRE(pooled_serial->GetDim() == 5);

    for (const int64_t parallelism : {2, 4, 16}) {
        CAPTURE(parallelism);
        const std::string params =
            R"({"pyramid":{"ef_search":50,"subindex_ef_search":50,"parallelism":)" +
            std::to_string(parallelism) + "}}";
        const auto result = test_index.index->KnnSearch(query, 5, params, nullptr);
        const auto pooled = pooled_index.index->KnnSearch(query, 5, params, nullptr);
        REQUIRE(result->GetDim() == serial->GetDim());
        REQUIRE(pooled->GetDim() == pooled_serial->GetDim());
        for (int64_t i = 0; i < serial->GetDim(); ++i) {
            CAPTURE(i,
                    result->GetIds()[i],
                    serial->GetIds()[i],
                    result->GetDistances()[i],
                    serial->GetDistances()[i],
                    pooled->GetIds()[i],
                    pooled_serial->GetIds()[i],
                    pooled->GetDistances()[i],
                    pooled_serial->GetDistances()[i]);
            REQUIRE(result->GetIds()[i] == serial->GetIds()[i]);
            REQUIRE(pooled->GetIds()[i] == pooled_serial->GetIds()[i]);
        }
    }
}

namespace {
class PyramidSearchPool final : public vsag::ThreadPool {
public:
    explicit PyramidSearchPool(uint64_t threads) : pool_(threads) {
    }

    std::future<void>
    Enqueue(std::function<void()> task) override {
        const auto ordinal = ++submitted;
        if (reject_after != 0 && ordinal > reject_after) {
            throw std::runtime_error("injected Pyramid enqueue failure");
        }
        return pool_.Enqueue([this, ordinal, task = std::move(task)] {
            const auto current = ++running;
            auto previous = peak.load();
            while (current > previous && !peak.compare_exchange_weak(previous, current)) {
            }
            struct Finish {
                std::atomic<uint64_t>& running;
                ~Finish() {
                    --running;
                }
            } finish{running};
            if (before_task) {
                before_task(ordinal);
            }
            task();
        });
    }

    void
    WaitUntilEmpty() override {
        pool_.WaitUntilEmpty();
    }
    void
    SetQueueSizeLimit(uint64_t limit) override {
        pool_.SetQueueSizeLimit(limit);
    }
    void
    SetPoolSize(uint64_t limit) override {
        pool_.SetPoolSize(limit);
    }

    std::atomic<uint64_t> submitted{0}, running{0}, peak{0};
    uint64_t reject_after{0};
    std::function<void(uint64_t)> before_task;

private:
    vsag::DefaultThreadPool pool_;
};

class PyramidTestFilter final : public vsag::Filter {
public:
    explicit PyramidTestFilter(std::function<bool(int64_t)> check) : check_(std::move(check)) {
    }

    bool
    CheckValid(int64_t id) const override {
        return check_(id);
    }

private:
    std::function<bool(int64_t)> check_;
};
}  // namespace

TEST_CASE("Pyramid cold and warm encoding submit tasks only for supported stores",
          "[ut][pyramid][pyramid_build_cache][warm_encode][cold_encode]") {
    // Cross the 4096-vector batch boundary. Flat-only nodes avoid graph construction;
    // cold Add still submits one hierarchy-insertion task per vector, accounted for below.
    constexpr int64_t count = 4097;
    const auto mode =
        GENERATE(std::string("fp32"), std::string("split_rabitq"), std::string("mrle_fp32"));
    const auto warm = GENERATE(false, true);
    CAPTURE(mode, warm);
    auto pool = std::make_shared<PyramidSearchPool>(4);
    auto target = MakePyramidIndex(count + 1,
                                   4,
                                   false,
                                   mode == "split_rabitq",
                                   false,
                                   mode == "mrle_fp32",
                                   false,
                                   false,
                                   false,
                                   std::make_shared<vsag::SafeThreadPool>(pool));
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "leaf"), sources(count);
    vsag::PyramidBuildCache cache(target.allocator.get());
    auto& graph = cache.CreateGraphCache("default", "leaf");
    for (int64_t i = 0; i < count; ++i) {
        sources[i] = "warm-encode-" + std::to_string(i);
        graph.source_ids_.push_back(sources[i]);
    }
    vsag::Vector<vsag::InnerIdType> neighbors(target.allocator.get());
    neighbors.push_back(0);
    graph.neighbors_.emplace(sources.front(), std::move(neighbors));
    std::stringstream stream;
    vsag::IOStreamWriter writer(stream);
    cache.Serialize(writer);
    if (warm) {
        target.index->ImportCache(stream);
    }
    auto dataset = MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count);
    dataset->SourceID(sources.data());
    REQUIRE(target.index->Build(dataset).empty());
    REQUIRE(target.index->GetNumElements() == count);
    const auto stats = vsag::JsonType::Parse(target.index->GetStats());
    // Cache statistics distinguish warm reuse from cold Build even without graph nodes.
    if (warm) {
        REQUIRE(stats["build_cache_hit_rate"].GetFloat() >= 0.0F);
    } else {
        REQUIRE(stats["build_cache_hit_rate"]["skipped_reason"].GetString() ==
                "index was not built from an imported cache");
    }
    // Both encoding and Finalize use the supplied pool. Warm encoding submits two batches
    // per supported store; split RaBitQ additionally submits four finalization workers.
    // Cold NSW Build uses Add/encode_add_batch: four fused encoding workers for supported
    // stores, plus four finalization workers only for split RaBitQ. TQ/MRLE has no optimized
    // session and makes that entire cold encode serial, including its retained FP32 raw store.
    const auto memory = target.index->GetMemoryUsageDetail();
    CHECK(memory.count("raw_vector") == (mode == "mrle_fp32" ? 1 : 0));
    CHECK(memory.count("precise_codes") == 0);
    // add_to_hierarchy/run_parallel_insertions submits count tasks even for flat nodes.
    const uint64_t cold_insert_tasks = count;
    const uint64_t cold_encode_tasks = mode == "mrle_fp32" ? 0 : 4;
    const uint64_t finalize_tasks = mode == "split_rabitq" ? 4 : 0;
    const uint64_t expected_tasks =
        warm ? 2 + finalize_tasks : cold_insert_tasks + cold_encode_tasks + finalize_tasks;
    CHECK(pool->submitted.load() == expected_tasks);
    CHECK(pool->running.load() == 0);
    // Check both batches and the tail via the public distance API after finalization.
    for (const auto id : {int64_t{0}, int64_t{4095}, int64_t{4096}}) {
        const auto distance =
            target.index->CalcDistanceById(vectors.data() + id * PYRAMID_TEST_DIM, id, true);
        CHECK(std::isfinite(distance));
        CHECK(distance == Catch::Approx(0.0F).margin(0.01F));
    }
}

TEST_CASE("Pyramid limits node tasks to request parallelism", "[ut][pyramid][parallel][bounded]") {
    const auto threads = GENERATE(1, 2, 4, 8, 32);
    const auto parallelism = GENERATE(1, 2, 4, 8);
    const auto path_mode = GENERATE(0, 1, 2, 3, 4);
    const auto range_search = GENERATE(false, true);
    const auto use_filter = GENERATE(false, true);
    CAPTURE(threads, parallelism, path_mode, range_search, use_filter);
    constexpr int64_t count = 512;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count);
    std::string query_path;
    for (int64_t i = 0; i < count; ++i) {
        paths[i] = "branch" + std::to_string(i % 64);
        if (i < 64) {
            if (!query_path.empty())
                query_path += "|";
            query_path += paths[i];
        }
    }
    if (path_mode == 1) {
        query_path = "/";  // Expand the NO_INDEX root to all leaves.
    } else if (path_mode == 2) {
        query_path = "/|branch0|branch0|missing";  // Expansion and explicit paths overlap.
    } else if (path_mode == 3) {
        query_path = "missing";
    } else if (path_mode == 4) {
        query_path = "branch0";
    }
    const auto node_count = path_mode == 3 ? 0 : (path_mode == 4 ? 1 : 64);
    // Keep all leaves flat so every returned distance has an exact independent oracle.
    auto pool = std::make_shared<PyramidSearchPool>(threads);
    auto safe_pool = std::make_shared<vsag::SafeThreadPool>(pool);
    auto fixture =
        MakePyramidIndex(count + 1, 1, false, false, false, false, false, false, false, safe_pool);
    REQUIRE(
        fixture.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    pool->WaitUntilEmpty();
    pool->submitted = 0;
    pool->peak = 0;
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 37 * PYRAMID_TEST_DIM)
                     ->Paths(&query_path)
                     ->Owner(false);
    const auto params =
        R"({"pyramid":{"ef_search":512,"parallelism":)" + std::to_string(parallelism) + "}}";
    std::mutex mutex;
    std::condition_variable ready;
    uint64_t arrivals = 0;
    vsag::FilterPtr filter;
    if (use_filter) {
        filter = std::make_shared<PyramidTestFilter>([&](int64_t id) {
            if (std::min({threads, parallelism, node_count}) > 1) {
                std::unique_lock lock(mutex);
                if (arrivals < 2) {
                    ++arrivals;
                    ready.notify_all();
                    if (!ready.wait_for(
                            lock, std::chrono::seconds(5), [&] { return arrivals == 2; })) {
                        throw std::runtime_error("Pyramid node searches did not overlap");
                    }
                }
            }
            return id % 3 == 0;
        });
    }
    auto result = range_search ? fixture.index->RangeSearch(query, 1e9F, params, filter)
                               : fixture.index->KnnSearch(query, count, params, filter);
    const auto expected_id = [&](int64_t id) {
        return path_mode != 3 && (path_mode != 4 || id % 64 == 0) && (!use_filter || id % 3 == 0);
    };
    REQUIRE(result->GetDim() == std::count_if(ids.begin(), ids.end(), expected_id));
    std::set<int64_t> seen;
    for (int64_t position = 0; position < result->GetDim(); ++position) {
        const auto id = result->GetIds()[position];
        REQUIRE(id >= 0);
        REQUIRE(id < count);
        CHECK(expected_id(id));
        REQUIRE(seen.insert(id).second);
        float distance = 0;
        for (int64_t dim = 0; dim < PYRAMID_TEST_DIM; ++dim) {
            const auto difference =
                vectors[id * PYRAMID_TEST_DIM + dim] - vectors[37 * PYRAMID_TEST_DIM + dim];
            distance += difference * difference;
        }
        CHECK(result->GetDistances()[position] == Catch::Approx(distance).margin(1e-5));
        if (position > 0) {
            CHECK(result->GetDistances()[position - 1] <= result->GetDistances()[position]);
        }
    }
    CHECK(pool->peak <= static_cast<uint64_t>(std::min({threads, parallelism, node_count})));
    CHECK(pool->submitted ==
          static_cast<uint64_t>(parallelism == 1 ? 0 : std::min(parallelism, node_count)));
    if (use_filter && std::min({threads, parallelism, node_count}) > 1) {
        CHECK(pool->peak >= 2);
    }
    pool->WaitUntilEmpty();
    CHECK(pool->running == 0);
}

TEST_CASE("Pyramid parallel routing preserves results and distance phases",
          "[ut][pyramid][parallel][bounded]") {
    constexpr int64_t count = 512;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count);
    for (int64_t i = 0; i < count; ++i) {
        paths[i] = "branch" + std::to_string(i % 4);
    }
    auto pool = std::make_shared<PyramidSearchPool>(4);
    auto fixture = MakeRootPyramidIndex(vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER,
                                        false,
                                        vsag::GRAPH_TYPE_VALUE_NSW,
                                        false,
                                        1,
                                        false,
                                        vsag::GRAPH_STORAGE_TYPE_VALUE_FLAT,
                                        false,
                                        false,
                                        std::make_shared<vsag::SafeThreadPool>(pool));
    REQUIRE(
        fixture.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    std::string query_path = "/|branch0|branch1|branch1|missing";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data() + 37 * PYRAMID_TEST_DIM)
                     ->Paths(&query_path)
                     ->Owner(false);
    vsag::SearchRequest request;
    request.query_ = query;
    request.topk_ = 10;
    request.expected_labels_.assign(1, 37);
    request.params_str_ = R"({"pyramid":{"ef_search":512,"subindex_ef_search":512}})";
    const auto serial = fixture.index->SearchWithRequest(request);
    REQUIRE(serial->GetDim() == 10);
    const auto serial_stats = vsag::JsonType::Parse(serial->GetStatistics());
    REQUIRE(serial_stats["distance_evaluations_by_phase"]["routing"].GetUint64() > 0);
    for (const auto parallelism : {2, 4}) {
        request.params_str_ =
            R"({"pyramid":{"ef_search":512,"subindex_ef_search":512,"parallelism":)" +
            std::to_string(parallelism) + "}}";
        for (uint64_t repeat = 0; repeat < 8; ++repeat) {
            CAPTURE(parallelism, repeat);
            pool->submitted = 0;
            const auto result = fixture.index->SearchWithRequest(request);
            REQUIRE(result->GetDim() == serial->GetDim());
            for (int64_t i = 0; i < result->GetDim(); ++i) {
                CHECK(result->GetIds()[i] == serial->GetIds()[i]);
                CHECK(result->GetDistances()[i] == Catch::Approx(serial->GetDistances()[i]));
            }
            const auto stats = vsag::JsonType::Parse(result->GetStatistics());
            for (const auto* phase : {"routing", "approximate"}) {
                CHECK(stats["distance_evaluations_by_phase"][phase].GetUint64() ==
                      serial_stats["distance_evaluations_by_phase"][phase].GetUint64());
            }
            CHECK(pool->submitted == static_cast<uint64_t>(std::min(parallelism, 3)));
        }
    }
}

TEST_CASE("Pyramid joins accepted node tasks before reporting failures",
          "[ut][pyramid][parallel][bounded]") {
    const auto worker_failure = GENERATE(false, true);
    CAPTURE(worker_failure);
    constexpr int64_t count = 16;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count);
    for (int64_t i = 0; i < count; ++i) paths[i] = "branch" + std::to_string(i % 4);
    auto pool = std::make_shared<PyramidSearchPool>(8);
    auto fixture = MakePyramidIndex(100,
                                    1,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    false,
                                    std::make_shared<vsag::SafeThreadPool>(pool));
    REQUIRE(
        fixture.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
            .empty());
    pool->WaitUntilEmpty();
    pool->submitted = 0;
    pool->reject_after = worker_failure ? 0 : 1;
    std::promise<void> entered, release;
    auto entered_future = entered.get_future().share();
    auto release_future = release.get_future().share();
    pool->before_task = [&](uint64_t ordinal) {
        if (ordinal == (worker_failure ? 2 : 1)) {
            entered.set_value();
            release_future.wait();
        }
    };
    vsag::FilterPtr filter;
    if (worker_failure) {
        filter = std::make_shared<PyramidTestFilter>([&](int64_t) -> bool {
            if (entered_future.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                throw std::runtime_error("Pyramid blocking worker did not start");
            }
            throw std::runtime_error("injected Pyramid search failure");
        });
    }
    std::string path = "branch0|branch1|branch2|branch3";
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data())
                     ->Paths(&path)
                     ->Owner(false);
    auto search = std::async(std::launch::async, [&] {
        try {
            fixture.index->KnnSearch(
                query, count, R"({"pyramid":{"ef_search":32,"parallelism":2}})", filter);
            return false;
        } catch (const std::runtime_error&) {
            return true;
        }
    });
    const auto started = entered_future.wait_for(std::chrono::seconds(5));
    const auto before_release = search.wait_for(std::chrono::milliseconds(50));
    release.set_value();
    CHECK(started == std::future_status::ready);
    CHECK(before_release == std::future_status::timeout);
    REQUIRE(search.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    CHECK(search.get());
    pool->WaitUntilEmpty();
    pool->before_task = {};
    CHECK(pool->running == 0);
}
TEST_CASE("Pyramid PiPNN root navigation connects separated neighborhoods",
          "[ut][pyramid][pipnn][pyramid_route_odescent]") {
    constexpr uint64_t count = 1536;
    vsag::IndexCommonParam common;
    common.dim_ = PYRAMID_TEST_DIM;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto config = vsag::JsonType::Parse(R"({
        "base_quantization_type":"fp32", "graph_type":"pipnn", "max_degree":64,
        "root_graph_type":"multi_layer", "no_build_levels":[1], "build_thread_count":1
    })");
    SECTION("single-thread route block sizes") {
        const auto block_size = GENERATE(7, 0, -1);
        const auto with_pool = GENERATE(false, true);
        CAPTURE(block_size, with_pool);
        if (with_pool) {
            common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
        }
        config["build_block_size"].SetInt(block_size);
    }
    SECTION("transform ending in RaBitQ without reorder") {
        config["base_quantization_type"].SetString("tq");
        config["tq_chain"].SetString("rom, rabitq");
        config["use_reorder"].SetBool(false);
    }
    SECTION("precise RaBitQ without raw storage") {
        config["precise_quantization_type"].SetString("rabitq");
        config["use_reorder"].SetBool(true);
        config["store_raw_vector"].SetBool(false);
    }
    vsag::Pyramid index(vsag::Pyramid::CheckAndMappingExternalParam(config, common), common);
    auto vectors = MakeSeparatedRouteVectors(count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "tenant");
    REQUIRE(
        index.Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count)).empty());
    vsag::PyramidDuplicateTestPeer::CheckSeparatedRouteConnectivity(index);
}

TEST_CASE("Pyramid routes with native split precise codes or reuses raw vectors",
          "[ut][pyramid][pipnn][pyramid_route_odescent]") {
    const auto split = GENERATE(false, true);
    const auto store_raw = GENERATE(false, true);
    const auto threads = GENERATE(1, 4);
    const bool fast = split && GENERATE(false, true);
    CAPTURE(split, store_raw, threads, fast);
    vsag::IndexCommonParam common;
    common.dim_ = PYRAMID_TEST_DIM;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    auto config = vsag::JsonType::Parse(R"({
        "graph_type":"pipnn", "root_graph_type":"multi_layer", "persist_source_id":true,
        "max_degree":64, "no_build_levels":[1], "base_quantization_type":"fp32",
        "use_reorder":true, "precise_quantization_type":"rabitq"
    })");
    config["build_thread_count"].SetInt(threads);
    config["store_raw_vector"].SetBool(store_raw);
    auto json = vsag::Pyramid::CheckAndMappingExternalParam(config, common)->ToJson();
    if (split) {
        auto precise = json[vsag::PRECISE_CODES_KEY];
        precise[vsag::CODES_TYPE_KEY].SetString(vsag::RABITQ_SPLIT_CODES);
        auto quantizer = precise[vsag::QUANTIZATION_PARAMS_KEY];
        quantizer[vsag::FAST_ENCODE_RABITQ_KEY].SetBool(fast);
        quantizer[vsag::RABITQ_QUANTIZATION_VERSION_KEY].SetString("split");
        quantizer[vsag::RABITQ_QUANTIZATION_BITS_PER_DIM_BASE_KEY].SetInt(8);
        quantizer[vsag::RABITQ_QUANTIZATION_BITS_PER_DIM_FILTER_KEY].SetInt(3);
        quantizer[vsag::RABITQ_QUANTIZATION_BITS_PER_DIM_QUERY_KEY].SetInt(32);
    }
    auto params = std::make_shared<vsag::PyramidParameters>();
    params->FromJson(json);
    vsag::PyramidDuplicateTestPeer::ObservedRouteBuild index(params, common);
    constexpr int64_t count = 1536;
    auto vectors = MakeSeparatedRouteVectors(count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "tenant");
    std::vector<std::string> sources(count);
    for (int64_t i = 0; i < count; ++i) {
        sources[i] = std::to_string(i);
    }
    auto data = MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count);
    data->SourceID(sources.data());
    REQUIRE(index.Build(data).empty());
    CHECK(index.used_scalar_codes == fast);
    vsag::PyramidDuplicateTestPeer::CheckPreciseRaBitQRouteStore(index, split, store_raw);
    vsag::PyramidDuplicateTestPeer::CheckSeparatedRouteConnectivity(index);
    if (fast && !store_raw && threads > 1) {
        std::stringstream cache;
        index.ExportCache(cache);
        vsag::PyramidDuplicateTestPeer::ObservedRouteBuild warm(params, common);
        warm.ImportCache(cache);
        REQUIRE(warm.Build(data).empty());
        REQUIRE(warm.used_scalar_codes);
        REQUIRE(warm.CacheHitNodes() > 0);
        vsag::PyramidDuplicateTestPeer::CheckSeparatedRouteConnectivity(warm);
    }
}

TEST_CASE("Pyramid PiPNN preserves ordered rows and independent storage for repeated paths",
          "[ut][pyramid][pipnn][pipnn_reuse]") {
    constexpr uint64_t count = 512;
    auto test = MakeRootPyramidIndex(
        vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER, false, vsag::GRAPH_TYPE_VALUE_PIPNN);
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count);
    for (uint64_t i = 0; i < count; ++i) {
        paths[i] = i % 2 == 0 ? "all/nested/even" : "all/nested/odd";
    }
    REQUIRE(test.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
                .empty());
    vsag::PyramidDuplicateTestPeer::CheckPiPNNGraphs(*test.index, vectors.data(), count, true);
    vsag::PyramidDuplicateTestPeer::CheckIndependentPiPNNPaths(*test.index);
}

TEST_CASE("Pyramid PiPNN resumes routed KNN outside a small bottom component",
          "[ut][pyramid][pipnn][route_refill]") {
    const bool reorder = GENERATE(false, true);
    auto test = MakeRootPyramidIndex(
        vsag::PYRAMID_ROOT_GRAPH_TYPE_MULTI_LAYER, reorder, vsag::GRAPH_TYPE_VALUE_PIPNN);
    constexpr uint64_t count = 40;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM, 0.0F);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "");
    for (uint64_t i = 0; i < count; ++i) {
        vectors[i * PYRAMID_TEST_DIM] = static_cast<float>(i < 9 ? i : i + 100);
    }
    REQUIRE(test.index->Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count))
                .empty());
    // Pin the route independently of the standard library's level sampler. The bottom
    // graph can reach only [0, 8] from 0. Route neighbor 1 is already visited, 9 is not.
    vsag::PyramidDuplicateTestPeer::PinPiPNNRoute(*test.index);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    const auto result =
        test.index->KnnSearch(query, 10, R"({"pyramid":{"ef_search":16}})", nullptr);
    REQUIRE(result->GetDim() == 10);
    REQUIRE(std::equal(ids.begin(), ids.begin() + 10, result->GetIds()));
}

TEST_CASE("Pyramid PiPNN refills carry split RaBitQ lower bounds into reorder",
          "[ut][pyramid][pipnn][route_refill]") {
    vsag::IndexCommonParam common;
    common.dim_ = PYRAMID_TEST_DIM;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    const auto config = vsag::JsonType::Parse(R"({
        "graph_type":"pipnn", "root_graph_type":"multi_layer", "index_min_size":1,
        "max_degree":8, "ef_construction":32, "build_thread_count":1,
        "base_quantization_type":"rabitq", "precise_quantization_type":"rabitq",
        "rabitq_bits_per_dim_base":3, "rabitq_bits_per_dim_precise":5, "use_reorder":true
    })");
    vsag::Pyramid index(vsag::Pyramid::CheckAndMappingExternalParam(config, common), common);
    constexpr uint64_t count = 40;
    std::vector<float> vectors(count * PYRAMID_TEST_DIM, 0.0F);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "");
    for (uint64_t i = 0; i < count; ++i) {
        vectors[i * PYRAMID_TEST_DIM] = static_cast<float>(i);
    }
    REQUIRE(
        index.Build(MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count)).empty());
    vsag::PyramidDuplicateTestPeer::PinPiPNNRoute(index);
    const auto& graph = vsag::PyramidDuplicateTestPeer::Root(index).graph_;
    const auto pin = [&](vsag::InnerIdType id, std::initializer_list<vsag::InnerIdType> neighbors) {
        graph->InsertNeighborsById(
            id, vsag::Vector<vsag::InnerIdType>(neighbors, common.allocator_.get()));
    };
    // The first component has only two IDs. Starting again at 9 fills the three
    // heap slots with 9, 10 and 30 before expanding 10 discovers 14.
    pin(0, {1});
    pin(1, {0});
    pin(9, {10, 30});
    pin(10, {14});
    pin(14, {9});
    pin(30, {9});

    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(PYRAMID_TEST_DIM)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    const auto result = index.KnnSearch(
        query,
        3,
        R"({"pyramid":{"ef_search":3,"rabitq_one_bit_search":true,"rabitq_error_rate":1e-6}})",
        nullptr);
    REQUIRE(result->GetDim() == 3);
    const std::array<int64_t, 3> expected{0, 1, 9};
    REQUIRE(std::equal(expected.begin(), expected.end(), result->GetIds()));
    const auto stats = vsag::JsonType::Parse(result->GetStatistics());
    // After merging, only 0, 1 and 9 fit in the heap. Reorder sees 14 as a
    // fourth candidate only if the retry forwarded its lower bound.
    REQUIRE(stats["reorder_lower_bound_probe_count"].GetUint64() == 3);
    REQUIRE(stats["reorder_candidate_count"].GetUint64() == 4);
}

TEST_CASE("Pyramid PiPNN fused centroid matches explicitly trained build",
          "[ut][pyramid][pipnn][centroid_fusion]") {
    const bool routing = GENERATE(false, true);
    constexpr uint64_t count = 512;
    constexpr uint64_t dim = PYRAMID_TEST_DIM;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    auto config = vsag::JsonType::Parse(R"({
        "base_quantization_type":"rabitq", "precise_quantization_type":"rabitq",
        "rabitq_bits_per_dim_base":3, "rabitq_bits_per_dim_precise":5,
        "rabitq_bits_per_dim_query":32, "use_reorder":true,
        "graph_type":"pipnn", "pipnn_build_quantization_type":"sq8_local",
        "root_graph_type":"single_layer", "max_degree":16, "index_min_size":8,
        "build_thread_count":4, "fast_encode_rabitq":true, "rabitq_use_fht":true
    })");
    if (routing) {
        config["root_graph_type"].SetString("multi_layer");
        REQUIRE_FALSE(vsag::SQ8RoutePreparation::FitsBuildBudget(count, dim, 0));
    }
    const auto param = vsag::Pyramid::CheckAndMappingExternalParam(config, common);
    vsag::PyramidDuplicateTestPeer::ObservedRouteBuild actual(param, common);
    vsag::PyramidDuplicateTestPeer::ObservedRouteBuild expected(param, common);
    std::vector<float> vectors(count * dim);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::string> paths(count, "");
    auto data = MakePyramidDataset(vectors.data(), ids.data(), paths.data(), count);
    expected.Train(data);
    REQUIRE(expected.Build(data).empty());
    REQUIRE(actual.Build(data).empty());
    REQUIRE(actual.train_calls == 0);
    auto& actual_root = vsag::PyramidDuplicateTestPeer::Root(actual);
    auto& expected_root = vsag::PyramidDuplicateTestPeer::Root(expected);
    REQUIRE(actual_root.graph_ != nullptr);
    REQUIRE(expected_root.graph_ != nullptr);
    vsag::Vector<vsag::InnerIdType> actual_neighbors(common.allocator_.get());
    vsag::Vector<vsag::InnerIdType> expected_neighbors(common.allocator_.get());
    for (vsag::InnerIdType id = 0; id < count; ++id) {
        actual_root.graph_->GetNeighbors(id, actual_neighbors);
        expected_root.graph_->GetNeighbors(id, expected_neighbors);
        REQUIRE(actual_neighbors == expected_neighbors);
    }
    if (routing) {
        // The small build uses legacy SQ8 routing after PiPNN; verify the bottom
        // graph, nonempty routing layers, and every route edge in its own layer.
        vsag::PyramidDuplicateTestPeer::CheckPiPNNGraphs(actual, vectors.data(), count);
        auto stats = vsag::JsonType::Parse(actual.GetStats());
        REQUIRE(stats["root_graphs"]["default"]["route_graph_count"].GetUint64() > 0);
    }
    vsag::PyramidDuplicateTestPeer::ObservedRouteBuild restored(param, common);
    if (routing) {
        std::stringstream stream;
        vsag::IOStreamWriter writer(stream);
        actual.Serialize(writer);
        vsag::IOStreamReader reader(stream);
        restored.Deserialize(reader);
    }
    for (uint64_t id = 0; id < count; id += 13) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(vectors.data() + id * dim)
                         ->Owner(false);
        CAPTURE(id, routing);
        const auto a = actual.KnnSearch(query, 10, R"({"pyramid":{"ef_search":64}})", nullptr);
        const auto b = expected.KnnSearch(query, 10, R"({"pyramid":{"ef_search":64}})", nullptr);
        REQUIRE(a->GetDim() == b->GetDim());
        if (!routing) {
            for (int64_t k = 0; k < a->GetDim(); ++k) {
                REQUIRE(a->GetIds()[k] == b->GetIds()[k]);
                REQUIRE(a->GetDistances()[k] == b->GetDistances()[k]);
            }
        } else {
            // Independently sampled routes may return different candidates. Compare
            // code distances for the same labels and the exact search after reload.
            const auto r =
                restored.KnnSearch(query, 10, R"({"pyramid":{"ef_search":64}})", nullptr);
            REQUIRE(a->GetDim() == 10);
            REQUIRE(r->GetDim() == a->GetDim());
            for (int64_t k = 0; k < a->GetDim(); ++k) {
                for (const auto& result : {a, b}) {
                    const auto label = result->GetIds()[k];
                    REQUIRE(label >= 0);
                    REQUIRE(label < count);
                    REQUIRE(std::isfinite(result->GetDistances()[k]));
                    REQUIRE(actual.CalcDistanceById(query, label) ==
                            expected.CalcDistanceById(query, label));
                    REQUIRE(actual.CalcDistanceById(query, label, false) ==
                            expected.CalcDistanceById(query, label, false));
                }
                REQUIRE(a->GetIds()[k] == r->GetIds()[k]);
                REQUIRE(a->GetDistances()[k] == r->GetDistances()[k]);
            }
        }
    }
}

TEST_CASE("Pyramid adaptive PiPNN builds root bottom and path graphs",
          "[ut][pyramid][pipnn][pyramid_pipnn_adaptive]") {
    const auto root_type = GENERATE(std::string("single_layer"), std::string("multi_layer"));
    const auto threads = GENERATE(1, 4);
    const auto step = GENERATE(0.0F, 0.06F);
    CAPTURE(root_type, threads, step);
    constexpr uint64_t count = 512;
    vsag::IndexCommonParam common;
    common.dim_ = PYRAMID_TEST_DIM;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    auto config = vsag::JsonType::Parse(R"({
        "base_quantization_type":"fp32", "graph_type":"pipnn", "max_degree":8,
        "alpha":1.2, "pipnn_adaptive_pruning":true,
        "hierarchies":[{"name":"site", "alpha":1.3},
                       {"name":"category", "alpha":1.1, "max_degree":12}]
    })");
    config["root_graph_type"].SetString(root_type);
    config["build_thread_count"].SetInt(threads);
    config["pipnn_adaptive_pruning_adjust_step"].SetFloat(step);
    auto index = std::make_shared<vsag::Pyramid>(
        vsag::Pyramid::CheckAndMappingExternalParam(config, common), common);
    std::vector<float> vectors(count * PYRAMID_TEST_DIM);
    FillRootVectors(vectors, count);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<std::vector<std::string>> site(count), category(count);
    for (uint64_t i = 0; i < count; ++i) {
        site[i] = {i % 2 == 0 ? "a/x" : "b/y"};
        category[i] = {i % 3 == 0 ? "tech" : "news"};
    }
    auto data = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(PYRAMID_TEST_DIM)
                    ->Ids(ids.data())
                    ->Float32Vectors(vectors.data())
                    ->Paths("site", site)
                    ->Paths("category", category)
                    ->Owner(false);
    REQUIRE(index->Build(data).empty());
    vsag::PyramidDuplicateTestPeer::CheckPiPNNGraphs(*index, vectors.data(), count);
}

TEST_CASE("Pyramid maps SAQ parameters", "[ut][pyramid][SAQ]") {
    auto external_param = vsag::JsonType::Parse(R"({
        "base_quantization_type": "saq",
        "saq_avg_bits": 4.5,
        "saq_segment_count": 2,
        "saq_random_rotation": false
    })");
    vsag::IndexCommonParam common_param;
    common_param.dim_ = 128;
    common_param.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;

    auto mapped = vsag::Pyramid::CheckAndMappingExternalParam(external_param, common_param);
    auto typed_param = std::dynamic_pointer_cast<vsag::PyramidParameters>(mapped);
    REQUIRE(typed_param != nullptr);
    const auto base_json = typed_param->base_codes_param->ToJson();
    const auto quantization = base_json["quantization_params"];
    REQUIRE(quantization["type"].GetString() == std::string("saq"));
    REQUIRE(quantization["saq_avg_bits"].GetFloat() == 4.5F);
    REQUIRE(quantization["saq_segment_count"].GetUint64() == 2);
    REQUIRE_FALSE(quantization["saq_random_rotation"].GetBool());
}

TEST_CASE("Pyramid searches a single-layer fused root with a non-64 degree",
          "[ut][pyramid][pyramid_fused_split]") {
    const auto graph_type = GENERATE("nsw", "odescent");
    CAPTURE(graph_type);
    auto config = vsag::JsonType::Parse(R"({
        "dtype":"float32","metric_type":"l2","dim":64,
        "index_param":{
            "root_graph_type":"single_layer","max_degree":65,"no_build_levels":[1],
            "index_min_size":8,"build_thread_count":1,"use_reorder":true,
            "base_quantization_type":"rabitq","precise_quantization_type":"rabitq",
            "rabitq_bits_per_dim_base":3,"rabitq_bits_per_dim_precise":5,
            "rabitq_fused_datacell":true,"rabitq_fused_layout":"external_supplement"
        }
    })");
    config["index_param"]["graph_type"].SetString(graph_type);
    auto created = vsag::Factory::CreateIndex("pyramid", config.Dump());
    REQUIRE(created.has_value());
    auto index = created.value();
    constexpr int64_t count = 128;
    constexpr int64_t dim = 64;
    auto vectors = fixtures::GenerateVectors<float>(count, dim);
    std::vector<int64_t> ids(count);
    std::iota(ids.begin(), ids.end(), 1000);
    std::vector<std::string> paths(count, "catalog");
    auto base = vsag::Dataset::Make()
                    ->NumElements(count)
                    ->Dim(dim)
                    ->Float32Vectors(vectors.data())
                    ->Ids(ids.data())
                    ->Paths(paths.data())
                    ->Owner(false);
    auto built = index->Build(base);
    REQUIRE(built.has_value());
    REQUIRE(built.value().empty());
    const auto stats = vsag::JsonType::Parse(index->GetStats());
    const auto root = stats["root_graphs"]["default"];
    CHECK(root["root_graph_type"].GetString() == "single_layer");
    CHECK(root["route_graph_count"].GetUint64() == 0);
    CHECK(root["bottom_graph_node_count"].GetUint64() == count);
    CHECK(root["rabitq_fused_layout"].GetString() == "external_supplement");
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(vectors.data())
                     ->Owner(false);
    auto result = index->KnnSearch(query, 10, R"({"pyramid":{"ef_search":128}})");
    REQUIRE(result.has_value());
    REQUIRE(result.value()->GetDim() == 10);
    CHECK(result.value()->GetIds()[0] == ids.front());
}

TEST_CASE("Pyramid fused split searches shared codes across root and path graphs",
          "[ut][pyramid][pyramid_fused_split]") {
    const int bits = GENERATE(1, 3);
    const bool streaming = GENERATE(false, true);
    const bool duplicates = GENERATE(false, true);
    constexpr int64_t dim = 64;
    constexpr int64_t count = 192;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_L2SQR;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    common.thread_pool_ = vsag::SafeThreadPool::FactoryDefaultThreadPool();
    auto config = vsag::JsonType::Parse(R"({
        "base_quantization_type":"rabitq","precise_quantization_type":"rabitq",
        "rabitq_fused_datacell":true,"rabitq_fused_layout":"external_supplement",
        "rabitq_bits_per_dim_query":32,"use_reorder":true,
        "graph_type":"pipnn","root_graph_type":"multi_layer","index_min_size":8
    })");
    const auto degree = GENERATE(17, 64, 95);
    CAPTURE(degree);
    config["max_degree"].SetInt(degree);
    config["support_duplicate"].SetBool(duplicates);
    config["rabitq_bits_per_dim_base"].SetInt(bits);
    config["rabitq_bits_per_dim_precise"].SetInt(8 - bits);
    auto create = [&] {
        return std::make_shared<vsag::Pyramid>(
            vsag::Pyramid::CheckAndMappingExternalParam(config, common), common);
    };
    std::vector<float> rows((count + 1) * dim);
    std::vector<int64_t> labels(count + 1);
    std::vector<std::string> paths(count + 1);
    std::mt19937 rng(42);
    std::normal_distribution<float> normal;
    for (auto& v : rows) {
        v = normal(rng);
    }
    for (int64_t i = 0; i <= count; ++i) {
        labels[i] = 1000 + i;
        paths[i] = i % 2 == 0 ? "even" : "odd";
    }
    auto base = [&](int64_t offset, int64_t n) {
        return vsag::Dataset::Make()
            ->NumElements(n)
            ->Dim(dim)
            ->Float32Vectors(rows.data() + offset * dim)
            ->Ids(labels.data() + offset)
            ->Paths(paths.data() + offset)
            ->Owner(false);
    };
    auto index = create();
    if (duplicates) {
        std::copy_n(rows.data() + 2 * dim, dim, rows.data() + 4 * dim);
    }
    REQUIRE(index->Build(base(0, count)).empty());
    REQUIRE(index->Add(base(count, 1)).empty());
    REQUIRE(index->UpdateId(labels[count], 9000));
    std::vector<float> decoded(dim);
    index->GetFloat32VectorByInnerId(count, decoded.data());
    REQUIRE(std::all_of(decoded.begin(), decoded.end(), [](float v) { return std::isfinite(v); }));

    auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["root_graphs"]["default"]["rabitq_fused_layout"].GetString() ==
            "external_supplement");
    auto search = [&](const auto& ix, bool path, int parallelism = 1) {
        auto q = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(rows.data() + count * dim)
                     ->Owner(false);
        if (path) {
            q->Paths(&paths[count]);
        }
        const auto params =
            fmt::format(R"({{"pyramid":{{"ef_search":120,"parallelism":{}}}}})", parallelism);
        const auto result = ix->KnnSearch(q, 5, params, nullptr);
        REQUIRE(result->GetDim() == 5);
        std::vector<std::pair<int64_t, float>> found;
        for (int i = 0; i < 5; ++i) {
            auto id = result->GetIds()[i];
            REQUIRE(std::isfinite(result->GetDistances()[i]));
            if (path) {
                REQUIRE(id % 2 == 0);
            }
            found.emplace_back(id, result->GetDistances()[i]);
        }
        REQUIRE(found.front().first == 9000);
        return found;
    };
    const auto global = search(index, false);
    const auto scoped = search(index, true);
    auto query = vsag::Dataset::Make()
                     ->NumElements(1)
                     ->Dim(dim)
                     ->Float32Vectors(rows.data() + count * dim)
                     ->Owner(false);
    auto odd = std::make_shared<PyramidTestFilter>([](int64_t label) { return label % 2 == 1; });
    auto filtered = index->KnnSearch(query, 5, R"({"pyramid":{"ef_search":120}})", odd);
    REQUIRE(filtered->GetDim() == 5);
    for (int64_t i = 0; i < 5; ++i) {
        REQUIRE(filtered->GetIds()[i] % 2 == 1);
    }
    const auto original = rows[0];
    rows[0] = std::numeric_limits<float>::quiet_NaN();
    REQUIRE_THROWS_AS(index->Add(base(0, 1)), vsag::VsagException);
    REQUIRE(index->GetNumElements() == count + 1);
    rows[0] = original;

    std::stringstream stream;
    fixtures::TempDir dir("pyramid_fused_supplement");
    const auto supplement_path = dir.GenerateRandomFile(false);
    config["base_supplement_io_type"].SetString("async_io");
    config["base_supplement_file_path"].SetString(supplement_path);
    auto restored = create();
    if (streaming) {
        index->SerializeStreaming(stream);
        restored->DeserializeStreaming(stream);
    } else {
        vsag::IOStreamWriter writer(stream);
        index->Serialize(writer);
        vsag::IOStreamReader reader(stream);
        restored->Deserialize(reader);
    }
    restored->SetImmutable();
    CHECK(search(restored, false) == global);
    CHECK(search(restored, true) == scoped);
    CHECK(search(restored, false, 2) == global);
    CHECK(search(restored, true, 2) == scoped);
    CHECK(std::filesystem::file_size(supplement_path) > 0);
    const auto radius = global.back().second + 0.01F;
    const auto range = [&](const auto& target) {
        auto result =
            target->RangeSearch(query, radius, R"({"pyramid":{"ef_search":192}})", nullptr);
        std::map<int64_t, float> labels_in_range;
        for (int64_t i = 0; i < result->GetDim(); ++i) {
            REQUIRE(result->GetDistances()[i] <= radius);
            labels_in_range.emplace(result->GetIds()[i], result->GetDistances()[i]);
        }
        REQUIRE(labels_in_range.count(9000) == 1);
        return labels_in_range;
    };
    CHECK(range(restored) == range(index));
    REQUIRE_THROWS_WITH(index->UpdateId(99999, 100000),
                        Catch::Matchers::ContainsSubstring("old label 99999 does not exist"));

    config["rabitq_fused_datacell"].SetBool(false);
    REQUIRE_THROWS_AS(create(), vsag::VsagException);
}

TEST_CASE("Pyramid stores fused codes once across named roots and exports an empty trained model",
          "[ut][pyramid][pyramid_fused_split]") {
    constexpr int64_t dim = 64;
    constexpr int64_t n = 80;
    vsag::IndexCommonParam common;
    common.dim_ = dim;
    common.data_type_ = vsag::DataTypes::DATA_TYPE_FLOAT;
    common.metric_ = vsag::MetricType::METRIC_TYPE_IP;
    common.allocator_ = vsag::SafeAllocator::FactoryDefaultAllocator();
    auto config = vsag::JsonType::Parse(R"({
        "base_quantization_type":"rabitq","precise_quantization_type":"rabitq",
        "rabitq_fused_datacell":true,"rabitq_bits_per_dim_base":3,"rabitq_bits_per_dim_precise":5,
        "rabitq_bits_per_dim_query":32,"use_reorder":true,"max_degree":64,
        "graph_type":"pipnn","index_min_size":8,"hierarchies":["site","category"]
    })");
    const bool use_e_means = GENERATE(false, true);
    if (use_e_means) {
        config[vsag::PYRAMID_RABITQ_FUSED_TRAIN_TYPE].SetString("e_means");
    }
    auto param = vsag::Pyramid::CheckAndMappingExternalParam(config, common);
    auto params = std::dynamic_pointer_cast<vsag::PyramidParameters>(param);
    REQUIRE(params->fused_use_e_means == use_e_means);
    vsag::PyramidParameters round_trip;
    round_trip.FromJson(params->ToJson());
    REQUIRE(round_trip.fused_use_e_means == use_e_means);
    auto invalid = config;
    invalid[vsag::PYRAMID_RABITQ_FUSED_TRAIN_TYPE].SetString("unknown");
    REQUIRE_THROWS_AS(vsag::Pyramid::CheckAndMappingExternalParam(invalid, common),
                      vsag::VsagException);
    invalid[vsag::PYRAMID_RABITQ_FUSED_TRAIN_TYPE].SetString("e_means");
    invalid["rabitq_fused_datacell"].SetBool(false);
    REQUIRE_THROWS_AS(vsag::Pyramid::CheckAndMappingExternalParam(invalid, common),
                      vsag::VsagException);
    auto index = std::make_shared<vsag::Pyramid>(param, common);
    std::vector<float> rows(n * dim);
    std::vector<int64_t> labels(n);
    std::vector<std::string> sites(n, "tenant"), categories(n, "item");
    std::mt19937 rng(7);
    std::normal_distribution<float> norm;
    for (auto& value : rows) {
        value = norm(rng);
    }
    std::iota(labels.begin(), labels.end(), 100);
    auto data = vsag::Dataset::Make()
                    ->NumElements(n)
                    ->Dim(dim)
                    ->Ids(labels.data())
                    ->Float32Vectors(rows.data())
                    ->Paths("site", sites.data())
                    ->Paths("category", categories.data())
                    ->Owner(false);
    REQUIRE(index->Build(data).empty());
    const auto stats = vsag::JsonType::Parse(index->GetStats());
    REQUIRE(stats["root_graphs"]["category"].Contains("rabitq_fused_layout"));
    REQUIRE_FALSE(stats["root_graphs"]["site"].Contains("rabitq_fused_layout"));
    for (bool streaming : {false, true}) {
        std::stringstream snapshot;
        auto loaded = std::make_shared<vsag::Pyramid>(param, common);
        if (streaming) {
            index->SerializeStreaming(snapshot);
            loaded->DeserializeStreaming(snapshot);
        } else {
            vsag::IOStreamWriter output(snapshot);
            index->Serialize(output);
            vsag::IOStreamReader input(snapshot);
            loaded->Deserialize(input);
        }
        REQUIRE(loaded->GetNumElements() == n);
        // Pyramid accounts for its components without serializing into the base size cache.
        REQUIRE(loaded->GetMemoryUsage() > 0);
        REQUIRE(loaded->InnerIndexInterface::GetMemoryUsage() == 0);
    }
    auto empty = index->ExportModel(common);
    REQUIRE(empty->GetNumElements() == 0);
    REQUIRE(empty->GetMemoryUsage() > 0);
    REQUIRE(empty->InnerIndexInterface::GetMemoryUsage() == 0);
    std::stringstream model;
    vsag::IOStreamWriter writer(model);
    empty->Serialize(writer);
    auto restored = std::make_shared<vsag::Pyramid>(param, common);
    vsag::IOStreamReader reader(model);
    restored->Deserialize(reader);
    REQUIRE(restored->Add(data).empty());
    for (const auto& name : {"site", "category"}) {
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(dim)
                         ->Float32Vectors(rows.data())
                         ->Owner(false);
        auto search = vsag::JsonType::Parse(R"({"pyramid":{"ef_search":80}})");
        search["pyramid"]["hierarchies"].SetJson(
            vsag::JsonType::Parse(fmt::format("[\"{}\"]", name)));
        for (const auto& target : {index, restored}) {
            const auto result = target->KnnSearch(query, 1, search.Dump(), nullptr);
            REQUIRE(result->GetDim() == 1);
            REQUIRE(result->GetIds()[0] == labels[0]);
        }
    }

    // Import the cold NSW graph so every root row goes through cached refinement.
    auto nsw = config;
    nsw["graph_type"].SetString("nsw");
    nsw["fast_encode_rabitq"].SetBool(true);
    const auto nsw_param = vsag::Pyramid::CheckAndMappingExternalParam(nsw, common);
    std::vector<std::string> sources(n);
    std::transform(labels.begin(), labels.end(), sources.begin(), [](int64_t id) {
        return std::to_string(id);
    });
    data->SourceID(sources.data());
    auto cold = std::make_shared<vsag::Pyramid>(nsw_param, common);
    REQUIRE(cold->Build(data).empty());
    std::stringstream cache;
    cold->ExportCache(cache);
    auto warm = std::make_shared<vsag::Pyramid>(nsw_param, common);
    warm->ImportCache(cache);
    REQUIRE(warm->Build(data).empty());
    const auto warm_stats = vsag::JsonType::Parse(warm->GetStats());
    REQUIRE(warm_stats["build_cache_hit_rate"].GetFloat() == 1.0F);
    REQUIRE(warm_stats["build_cache_restored_edges"].GetUint64() > 0);
    auto query =
        vsag::Dataset::Make()->NumElements(1)->Dim(dim)->Float32Vectors(rows.data())->Owner(false);
    const auto result = warm->KnnSearch(
        query, 1, R"({"pyramid":{"ef_search":80,"hierarchies":["category"]}})", nullptr);
    REQUIRE(result->GetDim() == 1);
    CHECK(result->GetIds()[0] == labels[0]);
}
