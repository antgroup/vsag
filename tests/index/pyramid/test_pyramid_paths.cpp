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

#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <future>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>
#include <vector>

#include "vsag/vsag.h"

namespace {

using HierarchyPaths = std::vector<std::pair<std::string, std::vector<std::string>>>;

constexpr int64_t PATH_TEST_DIM = 2;
enum class PathStorage { DefaultOmitted, Enabled };
enum class PathLayout { Unnamed, SiteAndCategory };

std::string
MakePyramidParameters(const std::string& graph_type, PathStorage storage, PathLayout layout) {
    nlohmann::json index_param = {
        {"max_degree", 4},
        {"alpha", 1.2},
        {"ef_construction", 8},
        {"graph_type", graph_type},
        {"graph_iter_turn", 1},
        {"neighbor_sample_rate", 0.2},
        {"base_quantization_type", "fp32"},
        {"use_reorder", false},
        {"index_min_size", 100},
        {"no_build_levels", {0, 1, 2, 3}},
    };
    if (storage == PathStorage::Enabled) {
        index_param["store_paths"] = true;
    }
    if (layout == PathLayout::SiteAndCategory) {
        index_param["hierarchies"] = {"site", "category"};
    }
    return nlohmann::json({{"dtype", "float32"},
                           {"metric_type", "l2"},
                           {"dim", PATH_TEST_DIM},
                           {"index_param", std::move(index_param)}})
        .dump();
}

vsag::IndexPtr
MakePyramidIndex(const std::string& graph_type,
                 PathStorage storage,
                 PathLayout layout = PathLayout::Unnamed) {
    auto index =
        vsag::Factory::CreateIndex("pyramid", MakePyramidParameters(graph_type, storage, layout));
    REQUIRE(index.has_value());
    return index.value();
}

vsag::DatasetPtr
MakeDataset(const std::vector<int64_t>& ids, const HierarchyPaths& hierarchy_paths) {
    auto* vectors = new float[ids.size() * PATH_TEST_DIM];
    auto* raw_ids = new int64_t[ids.size()];
    for (uint64_t offset = 0; offset < ids.size(); ++offset) {
        vectors[offset * PATH_TEST_DIM] = static_cast<float>(offset);
        vectors[offset * PATH_TEST_DIM + 1] = static_cast<float>(offset + 1);
        raw_ids[offset] = ids[offset];
    }

    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(static_cast<int64_t>(ids.size()))
        ->Dim(PATH_TEST_DIM)
        ->Float32Vectors(vectors)
        ->Ids(raw_ids)
        ->Owner(true);
    for (const auto& [hierarchy_name, paths] : hierarchy_paths) {
        REQUIRE(paths.size() == ids.size());
        auto* raw_paths = new std::string[paths.size()];
        for (uint64_t offset = 0; offset < paths.size(); ++offset) {
            raw_paths[offset] = paths[offset];
        }
        dataset->Paths(hierarchy_name, raw_paths);
    }
    return dataset;
}

struct UnnamedPathRow {
    int64_t id;
    std::string path;
};

// A batch supplies the desired order for either ingest or retrieval.
struct UnnamedPathBatch {
    std::vector<int64_t> ids;
    std::vector<std::string> paths;

    UnnamedPathBatch(std::initializer_list<UnnamedPathRow> rows) {
        for (const auto& row : rows) {
            ids.push_back(row.id);
            paths.push_back(row.path);
        }
    }

    vsag::DatasetPtr
    Dataset() const {
        return MakeDataset(ids, {{"", paths}});
    }
};

vsag::DatasetPtr
GetData(const vsag::IndexPtr& index, const std::vector<int64_t>& ids) {
    auto result = index->GetDataByIds(ids.data(), static_cast<int64_t>(ids.size()));
    REQUIRE(result.has_value());
    return result.value();
}

vsag::DatasetPtr
GetDataWithFlag(const vsag::IndexPtr& index,
                const std::vector<int64_t>& ids,
                uint64_t selected_data_flag) {
    auto result = index->GetDataByIdsWithFlag(
        ids.data(), static_cast<int64_t>(ids.size()), selected_data_flag);
    REQUIRE(result.has_value());
    return result.value();
}

void
RequirePaths(const std::string* actual, const std::vector<std::string>& expected) {
    REQUIRE(actual != nullptr);
    for (uint64_t offset = 0; offset < expected.size(); ++offset) {
        REQUIRE(actual[offset] == expected[offset]);
    }
}

void
RequirePathRows(const vsag::DatasetPtr& dataset,
                const std::string& hierarchy_name,
                const std::vector<std::vector<std::string>>& expected) {
    std::vector<std::vector<std::string>> actual;
    REQUIRE(dataset->GetPaths(hierarchy_name, actual));
    REQUIRE(actual == expected);
}

}  // namespace

TEST_CASE("Pyramid does not retain paths by default", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("nsw", PathStorage::DefaultOmitted);
    // CheckFeature discovers the opt-in retrieval capability. The inherited legacy call remains
    // callable for compatibility and omits paths while path storage is disabled.
    REQUIRE_FALSE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_DATA_BY_IDS));
    auto base = MakeDataset({10, 20}, {{"", {"a", "b"}}});

    REQUIRE(index->Build(base).has_value());
    auto data = GetData(index, {20, 10});

    REQUIRE(data->GetPaths() == nullptr);
}

TEST_CASE("Pyramid retains unnamed paths for NSW Build", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("nsw", PathStorage::Enabled);
    const UnnamedPathRow alpha{101, "alpha"};
    const UnnamedPathRow root{42, ""};
    const UnnamedPathRow beta{900, "beta/gamma"};
    auto base = UnnamedPathBatch{alpha, root, beta}.Dataset();

    REQUIRE(index->Build(base).has_value());
    const UnnamedPathBatch request{beta, alpha, root};
    auto data = GetDataWithFlag(index, request.ids, DATA_FLAG_PATH);

    RequirePaths(data->GetPaths(), request.paths);
    REQUIRE(data->GetIds() == nullptr);
}

TEST_CASE("Pyramid retains unnamed paths for ODescent Build", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("odescent", PathStorage::Enabled);
    REQUIRE(index->CheckFeature(vsag::IndexFeature::SUPPORT_GET_DATA_BY_IDS));
    const UnnamedPathRow one{7, "one"};
    const UnnamedPathRow two{3, "two"};
    const UnnamedPathRow three{11, "three"};
    auto base = UnnamedPathBatch{one, two, three}.Dataset();

    REQUIRE(index->Build(base).has_value());
    const UnnamedPathBatch request{two, three, one};
    auto data = GetDataWithFlag(index, request.ids, DATA_FLAG_ID | DATA_FLAG_PATH);

    RequirePaths(data->GetPaths(), request.paths);
    REQUIRE(data->GetIds() != nullptr);
    REQUIRE(data->GetIds()[0] == two.id);
    REQUIRE(data->GetIds()[1] == three.id);
    REQUIRE(data->GetIds()[2] == one.id);
}

TEST_CASE("Pyramid stores structured path rows", "[ft][pyramid][paths][multi_path]") {
    for (const std::string graph_type : {"nsw", "odescent", "pipnn"}) {
        CAPTURE(graph_type);
        auto index = MakePyramidIndex(graph_type, PathStorage::Enabled);
        constexpr int64_t multiple_id = 1;
        constexpr int64_t single_id = 2;
        constexpr int64_t root_id = 3;
        const std::vector<std::string> multiple_paths{"left", "right"};
        const std::vector<std::string> single_path{"single"};
        const std::vector<std::string> root_path{""};
        auto base = MakeDataset({multiple_id, single_id, root_id}, {});
        base->Paths("",
                    std::vector<std::vector<std::string>>{multiple_paths, single_path, root_path});

        REQUIRE(index->Build(base).has_value());
        const auto single = GetDataWithFlag(index, {single_id}, DATA_FLAG_PATH);
        RequirePaths(single->GetPaths(), single_path);
        RequirePathRows(single, "", {single_path});

        const auto multiple = GetDataWithFlag(index, {multiple_id}, DATA_FLAG_PATH);
        REQUIRE(multiple->GetPaths() == nullptr);
        RequirePathRows(multiple, "", {multiple_paths});

        const auto root = GetDataWithFlag(index, {root_id}, DATA_FLAG_PATH);
        RequirePaths(root->GetPaths(), root_path);
        RequirePathRows(root, "", {root_path});

        const auto all = GetDataWithFlag(index, {root_id, multiple_id, single_id}, DATA_FLAG_PATH);
        REQUIRE(all->GetPaths() == nullptr);
        RequirePathRows(all, "", {root_path, multiple_paths, single_path});

        auto added = MakeDataset({4, 5}, {});
        added->Paths("", std::vector<std::vector<std::string>>{{"added"}, {"added/a", "added/b"}});
        REQUIRE(index->Add(added).has_value());
        RequirePaths(GetDataWithFlag(index, {4}, DATA_FLAG_PATH)->GetPaths(), {"added"});
        const auto added_multiple = GetDataWithFlag(index, {5}, DATA_FLAG_PATH);
        REQUIRE(added_multiple->GetPaths() == nullptr);
        RequirePathRows(added_multiple, "", {{"added/a", "added/b"}});
    }
}

TEST_CASE("Pyramid Clone retains paths", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("nsw", PathStorage::Enabled);
    REQUIRE(index->Build(MakeDataset({4, 8}, {{"", {"left", "right"}}})).has_value());

    auto clone = index->Clone();
    REQUIRE(clone.has_value());
    RequirePaths(GetDataWithFlag(clone.value(), {8, 4}, DATA_FLAG_PATH)->GetPaths(),
                 {"right", "left"});
}

TEST_CASE("Pyramid Add stores paths for allocated inner IDs", "[ft][pyramid][paths]") {
    const auto verify = [](const std::string& graph_type) {
        CAPTURE(graph_type);
        auto index = MakePyramidIndex(graph_type, PathStorage::Enabled);
        const UnnamedPathRow original{10, "original"};
        const UnnamedPathRow duplicate{original.id, "duplicate-path"};
        const UnnamedPathRow first{20, "path-20"};
        const UnnamedPathRow second{30, "path-30"};
        REQUIRE(index->Build(UnnamedPathBatch{original}.Dataset()).has_value());

        auto add_result = index->Add(UnnamedPathBatch{first, duplicate, second}.Dataset());
        REQUIRE(add_result.has_value());
        REQUIRE(add_result.value() == std::vector<int64_t>{duplicate.id});

        const UnnamedPathBatch request{first, second, original};
        auto data = GetDataWithFlag(index, request.ids, DATA_FLAG_PATH);
        RequirePaths(data->GetPaths(), request.paths);
    };

    verify("nsw");
    verify("odescent");
}

TEST_CASE("Pyramid concurrent Add keeps paths aligned with IDs", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("nsw", PathStorage::Enabled);
    REQUIRE(index->Build(MakeDataset({10}, {{"", {"original"}}})).has_value());
    const UnnamedPathRow first_start{20, "first/20"};
    const UnnamedPathRow first_end{21, "first/21"};
    const UnnamedPathRow second_start{30, "second/30"};
    const UnnamedPathRow second_end{31, "second/31"};
    auto first = UnnamedPathBatch{first_start, first_end}.Dataset();
    auto second = UnnamedPathBatch{second_start, second_end}.Dataset();

    auto first_result =
        std::async(std::launch::async, [index, first]() { return index->Add(first); });
    auto second_result =
        std::async(std::launch::async, [index, second]() { return index->Add(second); });
    REQUIRE(first_result.get().has_value());
    REQUIRE(second_result.get().has_value());

    const UnnamedPathBatch interleaved{second_end, first_start, second_start, first_end};
    auto data = GetDataWithFlag(index, interleaved.ids, DATA_FLAG_PATH);
    RequirePaths(data->GetPaths(), interleaved.paths);
}

TEST_CASE("Pyramid returns only complete named hierarchy paths", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("nsw", PathStorage::Enabled, PathLayout::SiteAndCategory);
    auto base = MakeDataset(
        {1, 2}, {{"site", {"us/ca", "uk/london"}}, {"category", {"tech/ai", "science/physics"}}});
    REQUIRE(index->Build(base).has_value());
    REQUIRE(index->Add(MakeDataset({3}, {{"site", {"jp/tokyo"}}})).has_value());

    auto complete = GetDataWithFlag(index, {2, 1}, DATA_FLAG_PATH);
    REQUIRE(complete->GetPaths() == nullptr);
    RequirePaths(complete->GetPaths("site"), {"uk/london", "us/ca"});
    RequirePaths(complete->GetPaths("category"), {"science/physics", "tech/ai"});

    auto partial = GetDataWithFlag(index, {1, 3}, DATA_FLAG_PATH);
    RequirePaths(partial->GetPaths("site"), {"us/ca", "jp/tokyo"});
    REQUIRE(partial->GetPaths("category") == nullptr);
}

TEST_CASE("Pyramid returns paths only when selected", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("nsw", PathStorage::Enabled);
    REQUIRE(index->Build(MakeDataset({1, 2}, {{"", {"a", "b"}}})).has_value());

    const std::vector<int64_t> lookup_order{2, 1};
    auto all_standard_data = GetData(index, lookup_order);
    REQUIRE(all_standard_data->GetIds() != nullptr);
    REQUIRE(all_standard_data->GetPaths() == nullptr);

    auto ids_only = GetDataWithFlag(index, lookup_order, DATA_FLAG_ID);
    REQUIRE(ids_only->GetIds() != nullptr);
    REQUIRE(ids_only->GetPaths() == nullptr);

    auto paths_only = GetDataWithFlag(index, lookup_order, DATA_FLAG_PATH);
    REQUIRE(paths_only->GetIds() == nullptr);
    RequirePaths(paths_only->GetPaths(), {"b", "a"});
}

TEST_CASE("Pyramid rejects selected paths when storage is disabled", "[ft][pyramid][paths]") {
    auto index = MakePyramidIndex("nsw", PathStorage::DefaultOmitted);
    REQUIRE(index->Build(MakeDataset({1}, {{"", {"a"}}})).has_value());

    const int64_t id = 1;
    auto ids_only = index->GetDataByIdsWithFlag(&id, 1, DATA_FLAG_ID);
    REQUIRE(ids_only.has_value());
    REQUIRE(ids_only.value()->GetIds()[0] == id);

    auto result = index->GetDataByIdsWithFlag(&id, 1, DATA_FLAG_PATH);
    REQUIRE_FALSE(result.has_value());
    REQUIRE(result.error().type == vsag::ErrorType::INVALID_ARGUMENT);
}
