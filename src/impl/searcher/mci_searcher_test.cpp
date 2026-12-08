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

#include "mci_searcher.h"

#include "impl/label_table/label_table.h"
#include "searcher_test.h"

using namespace vsag;

TEST_CASE("MCISearcher traverses base extras delta and tombstones before and after flush",
          "[ut][MCISearcher][mci][flush]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_L2SQR;
    auto quantizer =
        QuantizerParameter::GetQuantizerParameterByJson(JsonType::Parse(R"({"type":"fp32"})"));
    auto io = IOParameter::GetIOParameterByJson(JsonType::Parse(R"({"type":"memory_io"})"));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_L2SQR>, FixedLayout<MemoryIO>>>(
        quantizer, io, common);
    std::vector<float> vectors{0, 1, 2, 3, 4};
    std::vector<InnerIdType> ids{0, 1, 2, 3, 4};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());
    auto cliques = std::make_shared<CliqueDataCell>(allocator.get());
    Vector<InnerIdType> offsets({0, 2, 4}, allocator.get());
    Vector<InnerIdType> members({0, 1, 1, 2}, allocator.get());
    Vector<InnerIdType> inverse_offsets({0, 1, 3, 4}, allocator.get());
    Vector<InnerIdType> inverse({0, 0, 1, 1}, allocator.get());
    cliques->Assign(
        std::move(offsets), std::move(members), std::move(inverse_offsets), std::move(inverse), 3);
    REQUIRE(cliques->AppendNodeToClique(4, 0, 5, 3));
    Vector<InnerIdType> delta({2, 3, 4}, allocator.get());
    cliques->AppendNewClique(delta, 5);
    Vector<InnerIdType> removed(allocator.get());
    removed.push_back(1);
    auto snapshot = cliques->PrepareDelete(removed, 2, 3);
    cliques->CommitDelete(removed, snapshot.retired_clique_ids, 5);
    cliques->MarkAvailable(5);

    const bool flush = GENERATE(false, true);
    if (flush) {
        cliques->Flush(5);
    }
    const bool use_raw = GENERATE(false, true);
    const bool bitmap = GENERATE(false, true);
    const bool pending_delete = GENERATE(false, true);
    bool used_raw = false;
    Vector<InnerIdType> seeds(allocator.get());
    seeds.push_back(0);
    LabelTable labels(allocator.get());
    MCISearcherParam params;
    params.packed_filter = GENERATE(false, true);
    params.batch_distance = GENERATE(false, true);
    params.seed_count = 1;
    params.seed_inner_ids = &seeds;
    params.precise_vectors = use_raw ? vectors.data() : nullptr;
    params.dim = 1;
    params.precise_vector_stride = 1;
    params.metric = common.metric_;
    params.used_precise_float_csr = &used_raw;
    std::vector<uint8_t> valid_bitmap(5, 7);  // Nonzero bytes are valid, including the tombstone.
    bool used_bitmap = false;
    params.valid_bitmap = bitmap ? valid_bitmap.data() : nullptr;
    params.valid_bitmap_size = valid_bitmap.size();
    params.used_bitmap_fast_path = &used_bitmap;
    for (InnerIdType id = 0; id < 5; ++id) {
        labels.Insert(id, id);
    }
    // Model a label deletion that is visible before its MCI snapshot is updated.
    if (pending_delete) {
        REQUIRE(labels.MarkRemove(3) == 1);
    }
    params.deleted_ids_filter = labels.GetDeletedIdsReadView();
    InnerSearchParam search;
    search.ef = 8;
    search.topk = 5;
    // The same seed and node 4 recur across physical spans. The callback must see each
    // candidate once, in traversal order, including label 3 before the deletion filter runs.
    class RecordingFilter : public Filter {
    public:
        mutable std::vector<InnerIdType> checked;
        bool reject_four{false};
        [[nodiscard]] bool
        CheckValid(int64_t id) const override {
            checked.push_back(static_cast<InnerIdType>(id));
            return not reject_four or id != 4;
        }
    };
    auto predicate = std::make_shared<RecordingFilter>();
    search.is_inner_id_allowed = predicate;
    params.revalidate_predicate = true;
    const float query = 0.25F;
    SearchStatistics stats;
    QueryContext ctx{.alloc = allocator.get(), .stats = &stats};
    auto result = MCISearcher(common).Search(cliques, flatten, &query, search, params, &ctx);
    REQUIRE(used_raw == use_raw);
    REQUIRE(used_bitmap == bitmap);
    REQUIRE(result->Size() == (pending_delete ? 3 : 4));
    REQUIRE(stats.dist_cmp.load() == result->Size());
    REQUIRE(stats.hops.load() == 2);
    const std::vector<InnerIdType> visited{0, 4, 2, 3};
    REQUIRE(predicate->checked == visited);
    std::vector<InnerIdType> found;
    while (not result->Empty()) {
        const auto id = result->Top().second;
        REQUIRE(result->Top().first == (vectors[id] - query) * (vectors[id] - query));
        found.push_back(id);
        result->Pop();
    }
    const std::vector<InnerIdType> expected =
        pending_delete ? std::vector<InnerIdType>{4, 2, 0} : std::vector<InnerIdType>{4, 3, 2, 0};
    REQUIRE(found == expected);

    // Seed both parents so the base extra and the delta row each offer ID 4, even
    // when the predicate rejects it. Packed filtering must match the visited epoch.
    seeds.push_back(2);
    params.seed_count = 2;
    predicate->checked.clear();
    predicate->reject_four = true;
    SearchStatistics rejected_stats;
    ctx.stats = &rejected_stats;
    auto rejected = MCISearcher(common).Search(cliques, flatten, &query, search, params, &ctx);
    REQUIRE(predicate->checked == std::vector<InnerIdType>{0, 2, 4, 3});
    REQUIRE(rejected_stats.hops.load() == 2);
    REQUIRE(rejected_stats.dist_cmp.load() == (pending_delete ? 2 : 3));
    while (not rejected->Empty()) {
        REQUIRE(rejected->Top().second != 4);
        rejected->Pop();
    }
}

TEST_CASE("MCISearcher threshold results backfill past non-finite traversal seeds",
          "[ut][MCISearcher][threshold][nonfinite]") {
    auto allocator = SafeAllocator::FactoryDefaultAllocator();
    IndexCommonParam common;
    common.dim_ = 1;
    common.allocator_ = allocator;
    common.metric_ = MetricType::METRIC_TYPE_IP;

    constexpr const char* param_template = R"({{"type": "{}"}})";
    auto quantizer_param = QuantizerParameter::GetQuantizerParameterByJson(
        JsonType::Parse(fmt::format(param_template, "fp32")));
    auto io_param = IOParameter::GetIOParameterByJson(
        JsonType::Parse(fmt::format(param_template, "memory_io")));
    auto flatten = std::make_shared<
        FlattenDataCell<FP32Quantizer<MetricType::METRIC_TYPE_IP>, FixedLayout<MemoryIO>>>(
        quantizer_param, io_param, common);
    flatten->SetQuantizer(
        std::make_shared<FP32Quantizer<MetricType::METRIC_TYPE_IP>>(1, allocator.get()));
    flatten->SetIO(std::make_unique<MemoryIO>(allocator.get()));

    std::vector<float> vectors = {std::numeric_limits<float>::max(), 0.0F};
    std::vector<InnerIdType> ids = {0, 1};
    flatten->Train(vectors.data(), ids.size());
    flatten->BatchInsertVector(vectors.data(), ids.size(), ids.data());

    auto cliques = std::make_shared<CliqueDataCell>(allocator.get());
    Vector<InnerIdType> p_maxc(allocator.get());
    Vector<InnerIdType> maxcs(allocator.get());
    Vector<InnerIdType> p_node_to_cid(allocator.get());
    Vector<InnerIdType> node_to_cids(allocator.get());
    p_maxc.insert(p_maxc.end(), {0, 2});
    maxcs.insert(maxcs.end(), {0, 1});
    p_node_to_cid.insert(p_node_to_cid.end(), {0, 1, 2});
    node_to_cids.insert(node_to_cids.end(), {0, 0});
    cliques->Assign(std::move(p_maxc),
                    std::move(maxcs),
                    std::move(p_node_to_cid),
                    std::move(node_to_cids),
                    ids.size());

    InnerSearchParam search_param;
    search_param.ef = 1;
    search_param.topk = 1;
    search_param.distance_threshold = 1.0F;
    Vector<InnerIdType> seeds(allocator.get());
    seeds.push_back(0);

    const bool use_precise_csr = GENERATE(false, true);
    bool used_precise_csr = false;
    MCISearcherParam mci_param;
    mci_param.seed_count = 1;
    mci_param.seed_inner_ids = &seeds;
    mci_param.precise_vectors = use_precise_csr ? vectors.data() : nullptr;
    mci_param.dim = 1;
    mci_param.precise_vector_stride = 1;
    mci_param.metric = MetricType::METRIC_TYPE_IP;
    mci_param.used_precise_float_csr = &used_precise_csr;

    const float query = std::numeric_limits<float>::max();
    auto result =
        MCISearcher(common).Search(cliques, flatten, &query, search_param, mci_param, nullptr);

    REQUIRE(used_precise_csr == use_precise_csr);
    REQUIRE(result->Size() == 1);
    REQUIRE(result->Top().second == 1);
    REQUIRE(result->Top().first == 1.0F);
}
