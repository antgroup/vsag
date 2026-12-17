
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

#include "dataset_impl.h"

#include "allocator/memory_record_allocator.h"
#include "framework/test_budget_context.h"
#include "impl/allocator/default_allocator.h"
#include "search_metrics_internal.h"
#include "unittest.h"
#include "vsag/dataset.h"
#include "vsag/engine.h"
#include "vsag_exception.h"
TEST_CASE("Dataset Implement Test", "[ut][dataset]") {
    vsag::DefaultAllocator allocator;
    SECTION("allocator") {
        auto dataset = vsag::Dataset::Make();
        auto* data = static_cast<float*>(allocator.Allocate(sizeof(float) * 1));
        dataset->Float32Vectors(data)->Owner(true, &allocator);
    }

    SECTION("move preserves allocator and result metadata") {
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            auto source = std::make_shared<vsag::DatasetImpl>();
            auto* data = static_cast<float*>(tracked_allocator.Allocate(sizeof(float)));
            source->Float32Vectors(data)->Owner(true, &tracked_allocator);
            source->Reasoning(R"({"reason":"moved"})");
            vsag::SearchResultMetrics metrics;
            metrics.distance_evaluations = 7;
            source->SetSearchMetricsInternal(metrics);

            vsag::DatasetImpl moved(std::move(*source));
            CHECK(moved.GetFloat32Vectors() == data);
            CHECK(moved.GetReasoning() == R"({"reason":"moved"})");
            REQUIRE(moved.GetSearchMetricsInternal().has_value());
            CHECK(moved.GetSearchMetricsInternal()->distance_evaluations == 7);
            CHECK(source->GetFloat32Vectors() == nullptr);
            CHECK(source->GetReasoning() == "{}");
            CHECK_FALSE(source->GetSearchMetricsInternal().has_value());
            CHECK(source->GetStatistics() == "{}");
        }
        CHECK(tracked_allocator.GetCurrentMemory() == 0);
    }

    SECTION("delete") {
        auto dataset = vsag::Dataset::Make();
        auto* data = new float[1];
        dataset->Float32Vectors(data);
    }

    SECTION("default") {
        auto dataset = vsag::Dataset::Make();
        auto* data = new float[1];
        dataset->Float32Vectors(data)->Owner(false);
        delete[] data;
    }

    SECTION("extra_info") {
        auto dataset = vsag::Dataset::Make();
        std::string extra_info = "0123456789";
        int64_t extra_info_size = 2;
        dataset->ExtraInfoSize(extra_info_size)->ExtraInfos(extra_info.c_str())->Owner(false);

        REQUIRE(dataset->GetExtraInfoSize() == extra_info_size);
        auto* get_result = dataset->GetExtraInfos();
        REQUIRE(get_result[6] == '6');
    }

    SECTION("sparse vector") {
        uint32_t size = 100;
        uint32_t max_dim = 256;
        uint32_t max_id = 1000000;
        float min_val = -100;
        float max_val = 100;
        int seed = 114514;

        // generate data
        std::vector<vsag::SparseVector> sparse_vectors =
            fixtures::GenerateSparseVectors(size, max_dim, max_id, min_val, max_val, seed);
        auto dataset = vsag::Dataset::Make();
        dataset->SparseVectors(fixtures::CopyVector(sparse_vectors))
            ->NumElements(size)
            ->Owner(true);

        // validate data
        auto sparse_vectors_ptr = dataset->GetSparseVectors();
        for (int i = 0; i < dataset->GetNumElements(); i++) {
            uint32_t dim = sparse_vectors_ptr[i].len_;
            REQUIRE(dim <= max_dim);
            for (int d = 0; d < dim; d++) {
                REQUIRE(sparse_vectors_ptr[i].ids_[d] < max_id);
                REQUIRE(min_val < sparse_vectors_ptr[i].vals_[d]);
                REQUIRE(sparse_vectors_ptr[i].vals_[d] < max_val);
            }
        }
    }

    SECTION("sparse vector with allocator") {
        uint32_t size = 100;
        uint32_t max_dim = 256;
        uint32_t max_id = 1000000;
        float min_val = -100;
        float max_val = 100;
        int seed = 114514;

        // generate data
        vsag::Vector<vsag::SparseVector> sparse_vectors = fixtures::GenerateSparseVectors(
            &allocator, size, max_dim, max_id, min_val, max_val, seed);
        auto dataset = vsag::Dataset::Make();
        dataset->SparseVectors(fixtures::CopyVector(sparse_vectors, &allocator))
            ->NumElements(size)
            ->Owner(true, &allocator);

        // validate data
        auto sparse_vectors_ptr = dataset->GetSparseVectors();
        for (int i = 0; i < dataset->GetNumElements(); i++) {
            uint32_t dim = sparse_vectors_ptr[i].len_;
            REQUIRE(dim < max_dim);
            for (int d = 0; d < dim; d++) {
                REQUIRE(sparse_vectors_ptr[i].ids_[d] < max_id);
                REQUIRE(min_val < sparse_vectors_ptr[i].vals_[d]);
                REQUIRE(sparse_vectors_ptr[i].vals_[d] < max_val);
            }
        }
    }

    SECTION("sparse vector with token sequence ownership") {
        // Build sparse vectors that each carry an original tokenized
        // document, then transfer ownership to the Dataset and verify the
        // destructor releases token_sequence_ buffers without leaks/crashes.
        constexpr uint32_t kNumElements = 4;
        auto* sparse_vectors = new vsag::SparseVector[kNumElements];
        for (uint32_t i = 0; i < kNumElements; ++i) {
            sparse_vectors[i].len_ = 2;
            sparse_vectors[i].ids_ = new uint32_t[2]{1u + i, 5u + i};
            sparse_vectors[i].vals_ = new float[2]{0.5f, 0.25f};
            sparse_vectors[i].token_seq_len_ = 3;
            sparse_vectors[i].token_sequence_ = new uint32_t[3]{i, i + 1, i};
        }
        // Element 2 represents the "no original document" case.
        delete[] sparse_vectors[2].token_sequence_;
        sparse_vectors[2].token_seq_len_ = 0;
        sparse_vectors[2].token_sequence_ = nullptr;

        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(kNumElements)->SparseVectors(sparse_vectors)->Owner(true, nullptr);

        const auto* readback = dataset->GetSparseVectors();
        REQUIRE(readback[0].token_seq_len_ == 3);
        REQUIRE(readback[0].token_sequence_[2] == 0);
        REQUIRE(readback[1].token_sequence_[1] == 2);
        REQUIRE(readback[2].token_seq_len_ == 0);
        REQUIRE(readback[2].token_sequence_ == nullptr);
    }

    SECTION("sparse vector token sequence deep copy") {
        constexpr uint32_t kNumElements = 3;
        auto* sparse_vectors = new vsag::SparseVector[kNumElements];
        for (uint32_t i = 0; i < kNumElements; ++i) {
            sparse_vectors[i].len_ = 1;
            sparse_vectors[i].ids_ = new uint32_t[1]{i + 10};
            sparse_vectors[i].vals_ = new float[1]{static_cast<float>(i)};
            sparse_vectors[i].token_seq_len_ = 4;
            sparse_vectors[i].token_sequence_ =
                new uint32_t[4]{i, i + 1, i + 2, i};  // duplicate term ids preserved
        }
        auto original = vsag::Dataset::Make();
        original->NumElements(kNumElements)->SparseVectors(sparse_vectors)->Owner(true, nullptr);

        auto copy = original->DeepCopy();
        const auto* src = original->GetSparseVectors();
        const auto* dst = copy->GetSparseVectors();
        for (uint32_t i = 0; i < kNumElements; ++i) {
            REQUIRE(dst[i].token_seq_len_ == src[i].token_seq_len_);
            REQUIRE(dst[i].token_sequence_ != src[i].token_sequence_);
            REQUIRE(std::memcmp(dst[i].token_sequence_,
                                src[i].token_sequence_,
                                src[i].token_seq_len_ * sizeof(uint32_t)) == 0);
        }
    }
}

vsag::DatasetPtr
CreateTestDataset(int num_elements = 777,
                  int dim = 38,
                  int64_t extra_info_size = 13,
                  vsag::Allocator* allocator = nullptr) {
    auto base = vsag::Dataset::Make();
    auto vecs = fixtures::generate_vectors(num_elements, dim, false, fixtures::RandomValue(0, 564));
    auto distances =
        fixtures::generate_vectors(num_elements, dim, false, fixtures::RandomValue(0, 564));
    auto vecs_int8 =
        fixtures::generate_int8_codes(num_elements, dim, fixtures::RandomValue(0, 564));
    auto attr_sets = fixtures::generate_attributes(num_elements);
    std::string* paths = new std::string[num_elements];
    for (int i = 0; i < num_elements; ++i) {
        paths[i] = fixtures::create_random_string(false);
    }
    std::string* source_ids = new std::string[num_elements];
    for (int i = 0; i < num_elements; ++i) {
        source_ids[i] = fixtures::create_random_string(false);
    }
    std::vector<int64_t> ids(num_elements);

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<uint32_t> dist(1, 5);

    std::vector<uint32_t> vector_counts(num_elements);
    uint64_t total_vectors = 0;
    for (uint64_t i = 0; i < num_elements; ++i) {
        vector_counts[i] = dist(gen);
        total_vectors += vector_counts[i];
    }

    std::iota(ids.begin(), ids.end(), 0);
    base->Dim(dim)
        ->Ids(fixtures::CopyVector(ids, allocator))
        ->Paths(paths)
        ->SourceID(source_ids)
        ->AttributeSets(attr_sets)
        ->NumElements(num_elements)
        ->Distances(fixtures::CopyVector(distances, allocator))
        ->VectorCounts(fixtures::CopyVector(vector_counts, allocator))
        ->Owner(true, allocator);
    base->Float32Vectors(fixtures::CopyVector(vecs, allocator))
        ->Int8Vectors(fixtures::CopyVector(vecs_int8, allocator));
    if (allocator != nullptr) {
        base->SparseVectors(fixtures::CopyVector(
            fixtures::GenerateSparseVectors(allocator, num_elements, dim), allocator));
    } else {
        base->SparseVectors(
            fixtures::CopyVector(fixtures::GenerateSparseVectors(num_elements, dim), allocator));
    }
    auto extro_infos = fixtures::generate_extra_infos(num_elements, extra_info_size);
    base->ExtraInfoSize(extra_info_size)->ExtraInfos(fixtures::CopyVector(extro_infos, allocator));
    return base;
}

bool
EqualDataset(const vsag::DatasetPtr& data1, const vsag::DatasetPtr& data2) {
    if (data1->GetNumElements() != data2->GetNumElements()) {
        return false;
    }
    if (data1->GetDim() != data2->GetDim()) {
        return false;
    }
    auto num_element = data1->GetNumElements();
    auto dim = data1->GetDim();
    if (memcmp(data1->GetIds(), data2->GetIds(), sizeof(int64_t) * num_element) != 0) {
        return false;
    }
    if (memcmp(data1->GetFloat32Vectors(),
               data2->GetFloat32Vectors(),
               sizeof(float) * num_element * dim) != 0) {
        return false;
    }
    if (memcmp(data1->GetInt8Vectors(),
               data2->GetInt8Vectors(),
               sizeof(int8_t) * num_element * dim) != 0) {
        return false;
    }
    if (memcmp(data1->GetDistances(), data2->GetDistances(), sizeof(float) * num_element * dim) !=
        0) {
        return false;
    }

    if (memcmp(data1->GetVectorCounts(),
               data2->GetVectorCounts(),
               sizeof(uint32_t) * num_element) != 0) {
        return false;
    }

    auto path1 = data1->GetPaths();
    auto path2 = data2->GetPaths();
    if (path1 != nullptr && path2 != nullptr) {
        for (int i = 0; i < num_element; ++i) {
            if (path1[i] != path2[i]) {
                return false;
            }
        }
    } else if (path1 != nullptr || path2 != nullptr) {
        return false;
    }

    auto sid1 = data1->GetSourceID();
    auto sid2 = data2->GetSourceID();
    if (sid1 != nullptr && sid2 != nullptr) {
        for (int i = 0; i < num_element; ++i) {
            if (sid1[i] != sid2[i]) {
                return false;
            }
        }
    } else if (sid1 != nullptr || sid2 != nullptr) {
        return false;
    }

    auto attr_sets1 = data1->GetAttributeSets();
    auto attr_sets2 = data2->GetAttributeSets();
    if (attr_sets1 != nullptr && attr_sets2 != nullptr) {
        if (attr_sets1->attrs_.size() != attr_sets2->attrs_.size()) {
            return false;
        }
        for (int i = 0; i < attr_sets1->attrs_.size(); ++i) {
            const auto& attrs1 = attr_sets1->attrs_[i];
            const auto& attrs2 = attr_sets2->attrs_[i];
            if (not attrs1->Equal(attrs2)) {
                return false;
            }
        }
    } else if (attr_sets1 != nullptr || attr_sets2 != nullptr) {
        return false;
    }

    auto sparse_vectors1 = data1->GetSparseVectors();
    auto sparse_vectors2 = data2->GetSparseVectors();
    if (sparse_vectors1 != nullptr && sparse_vectors2 != nullptr) {
        for (int i = 0; i < num_element; ++i) {
            if (sparse_vectors1[i].len_ != sparse_vectors2[i].len_) {
                return false;
            }
            if (memcmp(sparse_vectors1[i].vals_,
                       sparse_vectors2[i].vals_,
                       sizeof(float) * sparse_vectors1[i].len_) != 0) {
                return false;
            }
            if (memcmp(sparse_vectors1[i].ids_,
                       sparse_vectors2[i].ids_,
                       sizeof(uint32_t) * sparse_vectors1[i].len_) != 0) {
                return false;
            }
        }
    } else if (sparse_vectors1 != nullptr || sparse_vectors2 != nullptr) {
        return false;
    }
    if (data1->GetExtraInfoSize() != data2->GetExtraInfoSize()) {
        return false;
    }
    if (data1->GetExtraInfoSize() > 0 &&
        memcmp(data1->GetExtraInfos(),
               data2->GetExtraInfos(),
               sizeof(char) * data1->GetExtraInfoSize() * num_element) != 0) {
        return false;
    }
    return true;
}

template <typename T>
bool
AreAllPointersDifferent(T* original, T* copy, uint64_t num_elements) {
    for (uint64_t i = 0; i < num_elements; ++i) {
        if (std::memcmp(original + i, copy + i, sizeof(T)) == 0) {
            return false;
        }
    }
    return true;
}

bool
ArePathArraysDeepCopied(const std::string* original,
                        const std::string* copy,
                        uint64_t num_elements) {
    if (num_elements == 0) {
        return true;
    }
    if (original == nullptr || copy == nullptr || original == copy) {
        return false;
    }
    for (uint64_t i = 0; i < num_elements; ++i) {
        if (original[i] != copy[i]) {
            return false;
        }
    }
    return true;
}

std::string*
CopyPathArray(const std::vector<std::string>& paths) {
    auto* path_array = new std::string[paths.size()];
    for (uint64_t i = 0; i < paths.size(); ++i) {
        path_array[i] = paths[i];
    }
    return path_array;
}

std::vector<std::string>
GetElementPaths(const vsag::DatasetPtr& dataset,
                const std::string& hierarchy_name,
                uint64_t element_index) {
    uint64_t path_count = 0;
    const auto* paths = vsag::GetDatasetPaths(*dataset, hierarchy_name, element_index, path_count);
    REQUIRE(paths != nullptr);
    REQUIRE(path_count > 0);
    return {paths, paths + path_count};
}

vsag::DatasetPtr
MakeDatasetWithNamedPaths(
    const std::vector<std::string>& default_paths,
    const std::vector<std::pair<std::string, std::vector<std::string>>>& hierarchy_paths) {
    auto dataset = vsag::Dataset::Make();
    dataset->NumElements(static_cast<int64_t>(default_paths.size()))
        ->Dim(1)
        ->Paths(CopyPathArray(default_paths))
        ->Owner(true);
    for (const auto& [hierarchy_name, paths] : hierarchy_paths) {
        dataset->Paths(hierarchy_name, CopyPathArray(paths));
    }
    return dataset;
}

TEST_CASE("Dataset Copy and Append Test", "[ut][Dataset]") {
    const auto identity = fixtures::budget::CurrentCaseIdentity(__FILE__);
    auto policy = fixtures::budget::CurrentPolicy();
    policy.cap_points = 4000000;
    const auto seed = fixtures::budget::CaseSeed(identity.name, policy.seed);
    const auto desired_original = fixtures::budget::SampleInclusive(seed, 1000, 2000);
    const auto desired_append = fixtures::budget::SampleInclusive(seed + 1, 1000, 2000);
    const auto desired_dim = fixtures::budget::SampleInclusive(seed + 2, 100, 200);
    std::vector<std::vector<fixtures::budget::RunSpec>> candidates;
    for (uint64_t limit : {100, 125, 150, 175, 200}) {
        fixtures::budget::Workload original_work;
        original_work.dim = std::min(desired_dim, limit);
        original_work.num = desired_original;
        original_work.min_dim = 100;
        original_work.min_num = 1000;
        // Both allocator choices, all SECTION/GENERATE paths, their source allocations
        // and deep copies share this complete-case allowance.
        original_work.data_runs = 14;
        auto append_work = original_work;
        append_work.num = desired_append;
        append_work.data_runs = 4;
        candidates.push_back({{"original-and-copies", original_work}, {"append", append_work}});
    }
    const auto plan = fixtures::budget::PlanCase(identity, policy, candidates);
    plan.Log(std::cout);
    const auto num_elements = static_cast<int>(plan.Runs()[0].workload.num);
    const auto append_num_elements = static_cast<int>(plan.Runs()[1].workload.num);
    const auto dim = static_cast<int>(plan.Runs()[0].workload.dim);

    auto use_allocator = GENERATE(true, false);
    std::shared_ptr<vsag::Allocator> allocator =
        use_allocator ? vsag::Engine::CreateDefaultAllocator() : nullptr;
    int64_t extra_info_size = 13;
    auto original = CreateTestDataset(num_elements, dim, extra_info_size, allocator.get());
    SECTION("Deep Copy") {
        auto use_copy_allocator = GENERATE(true, false);
        std::shared_ptr<vsag::Allocator> copy_allocator =
            use_copy_allocator ? vsag::Engine::CreateDefaultAllocator() : nullptr;
        auto copy = original->DeepCopy(copy_allocator.get());
        REQUIRE(EqualDataset(original, copy));
        REQUIRE(AreAllPointersDifferent(
            original->GetSparseVectors(), copy->GetSparseVectors(), num_elements));

        REQUIRE(AreAllPointersDifferent(
            original->GetAttributeSets(), copy->GetAttributeSets(), num_elements));

        REQUIRE(ArePathArraysDeepCopied(original->GetPaths(), copy->GetPaths(), num_elements));

        REQUIRE(
            ArePathArraysDeepCopied(original->GetSourceID(), copy->GetSourceID(), num_elements));
    }
    SECTION("Append") {
        auto copy = original->DeepCopy();
        auto append_dataset = CreateTestDataset(append_num_elements, dim);
        original->Append(append_dataset);
        REQUIRE(original->GetNumElements() == num_elements + append_num_elements);
        original->NumElements(num_elements);
        REQUIRE(EqualDataset(original, copy));
        original->NumElements(num_elements + append_num_elements);
        auto sub_original = vsag::Dataset::Make();
        sub_original->Dim(dim)
            ->Ids(original->GetIds() + num_elements)
            ->SparseVectors(original->GetSparseVectors() + num_elements)
            ->Float32Vectors(original->GetFloat32Vectors() + num_elements * dim)
            ->Int8Vectors(original->GetInt8Vectors() + num_elements * dim)
            ->Distances(original->GetDistances() + num_elements * dim)
            ->Paths(original->GetPaths() + num_elements)
            ->SourceID(original->GetSourceID() + num_elements)
            ->AttributeSets(original->GetAttributeSets() + num_elements)
            ->VectorCounts(original->GetVectorCounts() + num_elements)
            ->NumElements(append_num_elements)
            ->ExtraInfoSize(extra_info_size)
            ->ExtraInfos(original->GetExtraInfos() + num_elements * extra_info_size)
            ->Owner(false);
        REQUIRE(EqualDataset(sub_original, append_dataset));
    }
}

TEST_CASE("Dataset Named Paths Test", "[ut][dataset]") {
    SECTION("named path setter and getter") {
        std::string default_paths[2] = {"root/a", "root/b"};
        std::string site_paths[2] = {"site/a", "site/b"};
        std::string taxonomy_paths[2] = {"taxonomy/a", "taxonomy/b"};
        std::string replacement_default_paths[2] = {"root/c", "root/d"};

        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)->Dim(1)->Owner(false);
        dataset->Paths(default_paths)->Paths("site", site_paths)->Paths("taxonomy", taxonomy_paths);

        REQUIRE(dataset->GetPaths() == default_paths);
        REQUIRE(dataset->GetPaths("") == default_paths);
        REQUIRE(dataset->GetPaths("site") == site_paths);
        REQUIRE(dataset->GetPaths("taxonomy") == taxonomy_paths);
        REQUIRE(dataset->GetPaths("missing") == nullptr);

        dataset->Paths("", replacement_default_paths);
        REQUIRE(dataset->GetPaths() == replacement_default_paths);
        REQUIRE(dataset->GetPaths("") == replacement_default_paths);
        REQUIRE(dataset->GetPaths("site") == site_paths);
    }

    SECTION("deep copy preserves named paths") {
        auto original = MakeDatasetWithNamedPaths(
            {"root/a", "root/b"},
            {{"site", {"site/a", "site/b"}}, {"taxonomy", {"taxonomy/a", "taxonomy/b"}}});

        auto copy = original->DeepCopy();

        REQUIRE(ArePathArraysDeepCopied(original->GetPaths(), copy->GetPaths(), 2));
        REQUIRE(ArePathArraysDeepCopied(original->GetPaths("site"), copy->GetPaths("site"), 2));
        REQUIRE(
            ArePathArraysDeepCopied(original->GetPaths("taxonomy"), copy->GetPaths("taxonomy"), 2));
    }

    SECTION("append preserves named paths") {
        auto dataset = MakeDatasetWithNamedPaths(
            {"root/a", "root/b"},
            {{"site", {"site/a", "site/b"}}, {"taxonomy", {"taxonomy/a", "taxonomy/b"}}});
        auto append_dataset = MakeDatasetWithNamedPaths(
            {"root/c"}, {{"site", {"site/c"}}, {"taxonomy", {"taxonomy/c"}}});

        dataset->Append(append_dataset);

        REQUIRE(dataset->GetNumElements() == 3);
        REQUIRE(dataset->GetPaths()[2] == "root/c");
        REQUIRE(dataset->GetPaths("site")[2] == "site/c");
        REQUIRE(dataset->GetPaths("taxonomy")[2] == "taxonomy/c");
    }

    SECTION("append requires matching named paths") {
        auto dataset = MakeDatasetWithNamedPaths({"root/a"}, {{"site", {"site/a"}}});
        auto append_dataset = MakeDatasetWithNamedPaths({"root/b"}, {});

        REQUIRE_THROWS(dataset->Append(append_dataset));
    }

    SECTION("append rejects extra named paths on appended dataset") {
        auto dataset = MakeDatasetWithNamedPaths({"root/a"}, {});
        auto append_dataset = MakeDatasetWithNamedPaths({"root/b"}, {{"site", {"site/b"}}});

        REQUIRE_THROWS(dataset->Append(append_dataset));
    }

    SECTION("append handles aliased named path arrays") {
        auto* shared_paths = CopyPathArray({"shared/a", "shared/b"});
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)
            ->Dim(1)
            ->Paths(shared_paths)
            ->Paths("site", shared_paths)
            ->Paths("taxonomy", shared_paths)
            ->Owner(true);
        auto append_dataset = MakeDatasetWithNamedPaths(
            {"root/c"}, {{"site", {"site/c"}}, {"taxonomy", {"taxonomy/c"}}});

        dataset->Append(append_dataset);

        REQUIRE(dataset->GetNumElements() == 3);
        REQUIRE(dataset->GetPaths()[0] == "shared/a");
        REQUIRE(dataset->GetPaths("site")[0] == "shared/a");
        REQUIRE(dataset->GetPaths("taxonomy")[0] == "shared/a");
        REQUIRE(dataset->GetPaths()[2] == "root/c");
        REQUIRE(dataset->GetPaths("site")[2] == "site/c");
        REQUIRE(dataset->GetPaths("taxonomy")[2] == "taxonomy/c");
    }

    SECTION("structured paths represent one or many paths") {
        std::vector<std::vector<std::string>> paths = {{"tag/a", "tag/b"}, {"tag/c"}, {""}};
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(3)->Dim(1)->Paths("tag", paths);
        paths[0][0] = "changed";

        REQUIRE(dataset->GetPaths("tag") == nullptr);
        REQUIRE(GetElementPaths(dataset, "tag", 0) == std::vector<std::string>{"tag/a", "tag/b"});
        REQUIRE(GetElementPaths(dataset, "tag", 1) == std::vector<std::string>{"tag/c"});
        REQUIRE(GetElementPaths(dataset, "tag", 2) == std::vector<std::string>{""});

        std::vector<std::vector<std::string>> copied_paths;
        REQUIRE(dataset->GetPaths("tag", copied_paths));
        REQUIRE(copied_paths ==
                std::vector<std::vector<std::string>>{{"tag/a", "tag/b"}, {"tag/c"}, {""}});

        uint64_t path_count = 1;
        REQUIRE(vsag::GetDatasetPaths(*dataset, "missing", 0, path_count) == nullptr);
        REQUIRE(path_count == 0);
        REQUIRE_FALSE(dataset->GetPaths("missing", copied_paths));
        REQUIRE(copied_paths.empty());
    }

    SECTION("common getter preserves legacy empty path semantics") {
        std::string paths[2] = {"tag/a", ""};
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)->Dim(1)->Paths("tag", paths)->Owner(false);

        REQUIRE(GetElementPaths(dataset, "tag", 0) == std::vector<std::string>{"tag/a"});
        REQUIRE(GetElementPaths(dataset, "tag", 1) == std::vector<std::string>{""});

        std::vector<std::vector<std::string>> copied_paths;
        REQUIRE(dataset->GetPaths("tag", copied_paths));
        REQUIRE(copied_paths == std::vector<std::vector<std::string>>{{"tag/a"}, {""}});
    }

    SECTION("structured paths validate row and outer sizes") {
        auto empty_row = vsag::Dataset::Make();
        empty_row->NumElements(2);
        REQUIRE_THROWS(
            empty_row->Paths("tag", std::vector<std::vector<std::string>>{{"tag/a"}, {}}));

        auto after_count = vsag::Dataset::Make();
        after_count->NumElements(2);
        REQUIRE_THROWS(after_count->Paths("tag", std::vector<std::vector<std::string>>{{"tag/a"}}));

        auto before_count = vsag::Dataset::Make();
        before_count->Paths("tag", std::vector<std::vector<std::string>>{{"tag/a"}});
        REQUIRE_THROWS(before_count->NumElements(2));
    }

    SECTION("structured paths can be replaced while updating element count") {
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)->Paths("tag",
                                       std::vector<std::vector<std::string>>{{"tag/a"}, {"tag/b"}});

        dataset->NumElements(3);
        uint64_t path_count = 0;
        REQUIRE_THROWS(vsag::GetDatasetPaths(*dataset, "tag", 0, path_count));
        dataset->Paths("tag", std::vector<std::vector<std::string>>{{"tag/a"}, {"tag/b"}, {""}});

        REQUIRE(GetElementPaths(dataset, "tag", 2) == std::vector<std::string>{""});
    }

    SECTION("structured paths replace an owned legacy buffer") {
        auto* legacy_paths = CopyPathArray({"tag/a", "tag/b"});
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)->Paths("tag", legacy_paths)->Owner(true);

        dataset->Paths("tag", std::vector<std::vector<std::string>>{{"tag/c", "tag/d"}, {""}});

        REQUIRE(GetElementPaths(dataset, "tag", 0) == std::vector<std::string>{"tag/c", "tag/d"});
        REQUIRE(GetElementPaths(dataset, "tag", 1) == std::vector<std::string>{""});
    }

    SECTION("deep copy preserves structured paths") {
        auto original = vsag::Dataset::Make();
        original->NumElements(2)->Dim(1)->Paths(
            "tag", std::vector<std::vector<std::string>>{{"tag/a", "tag/b"}, {""}});

        auto copy = original->DeepCopy();
        original->Paths("tag", std::vector<std::vector<std::string>>{{"replacement"}, {"other"}});

        REQUIRE(GetElementPaths(copy, "tag", 0) == std::vector<std::string>{"tag/a", "tag/b"});
        REQUIRE(GetElementPaths(copy, "tag", 1) == std::vector<std::string>{""});
    }

    SECTION("append combines structured paths") {
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)->Dim(1)->Paths(
            "tag", std::vector<std::vector<std::string>>{{"tag/a", "tag/b"}, {""}});
        auto appended = vsag::Dataset::Make();
        appended->NumElements(1)->Dim(1)->Paths("tag",
                                                std::vector<std::vector<std::string>>{{"tag/c"}});

        dataset->Append(appended);

        REQUIRE(dataset->GetNumElements() == 3);
        REQUIRE(GetElementPaths(dataset, "tag", 0) == std::vector<std::string>{"tag/a", "tag/b"});
        REQUIRE(GetElementPaths(dataset, "tag", 1) == std::vector<std::string>{""});
        REQUIRE(GetElementPaths(dataset, "tag", 2) == std::vector<std::string>{"tag/c"});
    }

    SECTION("append promotes mixed legacy and structured paths") {
        auto* legacy_paths = CopyPathArray({"tag/a", ""});
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)->Dim(1)->Paths("tag", legacy_paths)->Owner(true);
        auto appended = vsag::Dataset::Make();
        appended->NumElements(1)->Dim(1)->Paths(
            "tag", std::vector<std::vector<std::string>>{{"tag/b", "tag/c"}});

        dataset->Append(appended);

        REQUIRE(dataset->GetPaths("tag") == nullptr);
        REQUIRE(GetElementPaths(dataset, "tag", 0) == std::vector<std::string>{"tag/a"});
        REQUIRE(GetElementPaths(dataset, "tag", 1) == std::vector<std::string>{""});
        REQUIRE(GetElementPaths(dataset, "tag", 2) == std::vector<std::string>{"tag/b", "tag/c"});
    }

    SECTION("append promotes structured and legacy paths in reverse order") {
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(2)->Dim(1)->Paths(
            "tag", std::vector<std::vector<std::string>>{{"tag/a", "tag/b"}, {""}});
        auto* legacy_paths = CopyPathArray({"tag/c"});
        auto appended = vsag::Dataset::Make();
        appended->NumElements(1)->Dim(1)->Paths("tag", legacy_paths)->Owner(true);

        dataset->Append(appended);

        REQUIRE(GetElementPaths(dataset, "tag", 0) == std::vector<std::string>{"tag/a", "tag/b"});
        REQUIRE(GetElementPaths(dataset, "tag", 1) == std::vector<std::string>{""});
        REQUIRE(GetElementPaths(dataset, "tag", 2) == std::vector<std::string>{"tag/c"});
    }
}

TEST_CASE("Dataset Named UInt32 Metadata Test", "[ut][dataset]") {
    {
        auto* shared_metadata = new uint32_t[2]{3, 5};
        auto aliased = vsag::Dataset::Make();
        aliased->NumElements(2)
            ->Dim(1)
            ->VectorCounts(shared_metadata)
            ->UInt32Metadata("host_id", shared_metadata)
            ->UInt32Metadata("tenant_id", shared_metadata)
            ->Owner(true);
    }

    auto* first_host_ids = new uint32_t[2]{3, 5};
    auto first = vsag::Dataset::Make();
    first->NumElements(2)
        ->Dim(1)
        ->VectorCounts(first_host_ids)
        ->UInt32Metadata("host_id", first_host_ids)
        ->Owner(true);

    REQUIRE(first->GetUInt32Metadata("host_id") == first_host_ids);
    REQUIRE(first->GetUInt32Metadata("missing") == nullptr);

    auto copy = first->DeepCopy();
    REQUIRE(copy->GetUInt32Metadata("host_id") != first_host_ids);
    REQUIRE(copy->GetUInt32Metadata("host_id")[0] == 3);
    REQUIRE(copy->GetUInt32Metadata("host_id")[1] == 5);

    auto* appended_host_ids = new uint32_t[2]{7, 11};
    auto* appended_vector_counts = new uint32_t[2]{13, 17};
    auto appended = vsag::Dataset::Make();
    appended->NumElements(2)
        ->Dim(1)
        ->VectorCounts(appended_vector_counts)
        ->UInt32Metadata("host_id", appended_host_ids)
        ->Owner(true);
    first->Append(appended);
    REQUIRE(first->GetNumElements() == 4);
    REQUIRE(first->GetUInt32Metadata("host_id")[2] == 7);
    REQUIRE(first->GetUInt32Metadata("host_id")[3] == 11);
    REQUIRE(first->GetVectorCounts()[2] == 13);
    REQUIRE(first->GetVectorCounts()[3] == 17);

    auto slice = vsag::Dataset::Make();
    slice->NumElements(2)
        ->Dim(1)
        ->UInt32Metadata("host_id", first->GetUInt32Metadata("host_id") + 1)
        ->Owner(false);
    REQUIRE(slice->GetUInt32Metadata("host_id")[0] == 5);
    REQUIRE(slice->GetUInt32Metadata("host_id")[1] == 7);

    auto missing_metadata = vsag::Dataset::Make()->NumElements(1)->Dim(1)->Owner(false);
    REQUIRE_THROWS(first->Append(missing_metadata));

    auto null_metadata = vsag::Dataset::Make();
    null_metadata->NumElements(2)->UInt32Metadata("host_id", nullptr)->Owner(true);
    auto null_metadata_copy = null_metadata->DeepCopy();
    REQUIRE(null_metadata_copy->GetUInt32Metadata("host_id") == nullptr);
}

TEST_CASE("Dataset Named Int64 Metadata Test", "[ut][dataset]") {
    {
        auto* shared_metadata = new int64_t[2]{3, 5};
        auto aliased = vsag::Dataset::Make();
        aliased->NumElements(2)
            ->Dim(1)
            ->Ids(shared_metadata)
            ->Int64Metadata("publish_time_stamp", shared_metadata)
            ->Int64Metadata("updated_time_stamp", shared_metadata)
            ->Owner(true);
    }

    auto* first_timestamps = new int64_t[2]{3, 5};
    auto first = vsag::Dataset::Make();
    first->NumElements(2)
        ->Dim(1)
        ->Ids(first_timestamps)
        ->Int64Metadata("publish_time_stamp", first_timestamps)
        ->Owner(true);

    REQUIRE(first->GetInt64Metadata("publish_time_stamp") == first_timestamps);
    REQUIRE(first->GetInt64Metadata("missing") == nullptr);

    auto copy = first->DeepCopy();
    REQUIRE(copy->GetInt64Metadata("publish_time_stamp") != first_timestamps);
    REQUIRE(copy->GetInt64Metadata("publish_time_stamp")[0] == 3);
    REQUIRE(copy->GetInt64Metadata("publish_time_stamp")[1] == 5);

    auto* appended_ids = new int64_t[2]{7, 11};
    auto* appended_timestamps = new int64_t[2]{13, 17};
    auto appended = vsag::Dataset::Make();
    appended->NumElements(2)
        ->Dim(1)
        ->Ids(appended_ids)
        ->Int64Metadata("publish_time_stamp", appended_timestamps)
        ->Owner(true);
    first->Append(appended);
    REQUIRE(first->GetNumElements() == 4);
    REQUIRE(first->GetIds()[2] == 7);
    REQUIRE(first->GetIds()[3] == 11);
    REQUIRE(first->GetInt64Metadata("publish_time_stamp")[2] == 13);
    REQUIRE(first->GetInt64Metadata("publish_time_stamp")[3] == 17);

    auto slice = vsag::Dataset::Make();
    slice->NumElements(2)
        ->Dim(1)
        ->Int64Metadata("publish_time_stamp", first->GetInt64Metadata("publish_time_stamp") + 1)
        ->Owner(false);
    REQUIRE(slice->GetInt64Metadata("publish_time_stamp")[0] == 5);
    REQUIRE(slice->GetInt64Metadata("publish_time_stamp")[1] == 13);

    auto missing_metadata = vsag::Dataset::Make()->NumElements(1)->Dim(1)->Owner(false);
    REQUIRE_THROWS(first->Append(missing_metadata));

    auto null_metadata = vsag::Dataset::Make();
    null_metadata->NumElements(2)->Int64Metadata("publish_time_stamp", nullptr)->Owner(true);
    auto null_metadata_copy = null_metadata->DeepCopy();
    REQUIRE(null_metadata_copy->GetInt64Metadata("publish_time_stamp") == nullptr);
}

TEST_CASE("Dataset Valids Test", "[ut][dataset]") {
    SECTION("absent by default and null setter value") {
        auto dataset = vsag::Dataset::Make()->NumElements(2)->Dim(1)->Owner(true);
        REQUIRE(dataset->GetValids() == nullptr);
        dataset->Valids(nullptr);
        REQUIRE(dataset->GetValids() == nullptr);
        auto copy = dataset->DeepCopy();
        REQUIRE(copy->GetValids() == nullptr);
    }

    SECTION("owner true releases the buffer with the default path") {
        auto* valids = new bool[3]{true, false, true};
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(1)->Dim(3)->Valids(valids)->Owner(true);
        REQUIRE(dataset->GetValids() == valids);
        REQUIRE_FALSE(dataset->GetValids()[1]);
    }

    SECTION("owner true releases the buffer with the allocator") {
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            auto* valids = static_cast<bool*>(tracked_allocator.Allocate(sizeof(bool) * 3));
            valids[0] = true;
            valids[1] = false;
            valids[2] = true;
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(1)->Dim(3)->Valids(valids)->Owner(true, &tracked_allocator);
            REQUIRE(tracked_allocator.GetCurrentMemory() > 0);
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);
    }

    SECTION("owner false leaves the buffer untouched") {
        bool valids[3] = {true, false, true};
        {
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(1)->Dim(3)->Valids(valids)->Owner(false);
            REQUIRE(dataset->GetValids() == valids);
        }
        REQUIRE(valids[0]);
        REQUIRE_FALSE(valids[1]);
        REQUIRE(valids[2]);
    }

    SECTION("DeepCopy duplicates the buffer") {
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            auto* valids = new bool[4]{true, false, false, true};
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(2)->Dim(2)->Valids(valids)->Owner(true);
            auto copy = dataset->DeepCopy(&tracked_allocator);
            REQUIRE(copy->GetValids() != nullptr);
            REQUIRE(copy->GetValids() != dataset->GetValids());
            for (int i = 0; i < 4; ++i) {
                REQUIRE(copy->GetValids()[i] == valids[i]);
            }
            REQUIRE(tracked_allocator.GetCurrentMemory() > 0);
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);
    }

    SECTION("Append concatenates valids when both sides have them") {
        auto first = vsag::Dataset::Make();
        first->NumElements(1)->Dim(2)->Valids(new bool[2]{true, false})->Owner(true);
        auto second = vsag::Dataset::Make();
        second->NumElements(2)->Dim(2)->Valids(new bool[4]{false, true, true, true})->Owner(true);
        first->Append(second);
        REQUIRE(first->GetNumElements() == 3);
        const bool expected[6] = {true, false, false, true, true, true};
        REQUIRE(first->GetValids() != nullptr);
        for (int i = 0; i < 6; ++i) {
            REQUIRE(first->GetValids()[i] == expected[i]);
        }
    }

    SECTION("Append of a zero-element dataset keeps the existing valids") {
        auto first = vsag::Dataset::Make();
        first->NumElements(1)->Dim(2)->Valids(new bool[2]{true, false})->Owner(true);
        auto second = vsag::Dataset::Make();
        second->NumElements(0)->Dim(2)->Valids(new bool[2]{false, false})->Owner(true);
        const auto* before = first->GetValids();
        first->Append(second);
        REQUIRE(first->GetNumElements() == 1);
        REQUIRE(first->GetValids() != nullptr);
        REQUIRE(first->GetValids() == before);
        REQUIRE(first->GetValids()[0]);
        REQUIRE_FALSE(first->GetValids()[1]);
    }

    SECTION("Append with valids on only one side throws before mutating") {
        auto with_valids = vsag::Dataset::Make();
        with_valids->NumElements(1)
            ->Dim(2)
            ->Ids(new int64_t[1]{1})
            ->Valids(new bool[2]{true, false})
            ->Owner(true);
        auto without_valids = vsag::Dataset::Make();
        without_valids->NumElements(1)->Dim(2)->Ids(new int64_t[1]{2})->Owner(true);

        REQUIRE_THROWS_AS(with_valids->Append(without_valids), vsag::VsagException);
        REQUIRE(with_valids->GetNumElements() == 1);
        REQUIRE(with_valids->GetIds()[0] == 1);
        REQUIRE(with_valids->GetValids()[0]);

        REQUIRE_THROWS_AS(without_valids->Append(with_valids), vsag::VsagException);
        REQUIRE(without_valids->GetNumElements() == 1);
        REQUIRE(without_valids->GetIds()[0] == 2);
        REQUIRE(without_valids->GetValids() == nullptr);
    }
}

TEST_CASE("Dataset Named String Metadata Test", "[ut][dataset]") {
    {
        auto* shared_metadata = new std::string[2]{"a.example", "b.example"};
        auto aliased = vsag::Dataset::Make();
        aliased->NumElements(2)
            ->Dim(1)
            ->Paths(shared_metadata)
            ->StringMetadata("host", shared_metadata)
            ->StringMetadata("tenant", shared_metadata)
            ->SourceID(shared_metadata)
            ->Owner(true);
    }

    auto* first_hosts = new std::string[2]{"a.example", "b.example"};
    auto first = vsag::Dataset::Make();
    first->NumElements(2)->Dim(1)->StringMetadata("host", first_hosts)->Owner(true);

    REQUIRE(first->GetStringMetadata("host") == first_hosts);
    REQUIRE(first->GetStringMetadata("missing") == nullptr);

    auto copy = first->DeepCopy();
    REQUIRE(copy->GetStringMetadata("host") != first_hosts);
    REQUIRE(copy->GetStringMetadata("host")[0] == "a.example");
    REQUIRE(copy->GetStringMetadata("host")[1] == "b.example");

    auto* appended_hosts = new std::string[2]{"c.example", ""};
    auto appended = vsag::Dataset::Make();
    appended->NumElements(2)->Dim(1)->StringMetadata("host", appended_hosts)->Owner(true);
    first->Append(appended);
    REQUIRE(first->GetNumElements() == 4);
    REQUIRE(first->GetStringMetadata("host")[2] == "c.example");
    REQUIRE(first->GetStringMetadata("host")[3].empty());

    auto slice = vsag::Dataset::Make();
    slice->NumElements(2)
        ->Dim(1)
        ->StringMetadata("host", first->GetStringMetadata("host") + 1)
        ->Owner(false);
    REQUIRE(slice->GetStringMetadata("host")[0] == "b.example");
    REQUIRE(slice->GetStringMetadata("host")[1] == "c.example");

    auto missing_metadata = vsag::Dataset::Make()->NumElements(1)->Dim(1)->Owner(false);
    REQUIRE_THROWS(first->Append(missing_metadata));

    auto null_metadata = vsag::Dataset::Make();
    null_metadata->NumElements(2)->StringMetadata("host", nullptr)->Owner(true);
    auto null_metadata_copy = null_metadata->DeepCopy();
    REQUIRE(null_metadata_copy->GetStringMetadata("host") == nullptr);
}

TEST_CASE("Dataset MultiVector Basic Test", "[ut][dataset]") {
    SECTION("MultiVectorDim default is 0") {
        auto dataset = vsag::Dataset::Make();
        REQUIRE(dataset->GetMultiVectorDim() == 0);
    }

    SECTION("MultiVectorDim setter/getter round-trip") {
        auto dataset = vsag::Dataset::Make();
        dataset->MultiVectorDim(128);
        REQUIRE(dataset->GetMultiVectorDim() == 128);
    }

    SECTION("MultiVectors getter returns nullptr by default") {
        auto dataset = vsag::Dataset::Make();
        REQUIRE(dataset->GetMultiVectors() == nullptr);
    }

    SECTION("MultiVectors setter/getter round-trip") {
        constexpr int64_t num_elements = 10;
        constexpr int64_t mv_dim = 16;

        auto* multi_vectors = new vsag::MultiVector[num_elements];
        for (int64_t i = 0; i < num_elements; ++i) {
            multi_vectors[i].len_ = 3;
            multi_vectors[i].vectors_ = new float[3 * mv_dim];
            for (int j = 0; j < 3 * mv_dim; ++j) {
                multi_vectors[i].vectors_[j] = static_cast<float>(i * 100 + j);
            }
        }

        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(num_elements)->MultiVectorDim(mv_dim)->MultiVectors(multi_vectors);

        REQUIRE(dataset->GetMultiVectors() == multi_vectors);
        REQUIRE(dataset->GetMultiVectors()[0].len_ == 3);
        REQUIRE(dataset->GetMultiVectors()[0].vectors_[0] == 0.0f);
        REQUIRE(dataset->GetMultiVectors()[1].vectors_[0] == 100.0f);

        dataset->Owner(true, nullptr);
    }

    SECTION("Owner(true) destructor releases MultiVector without crash") {
        constexpr int64_t num_elements = 5;
        constexpr int64_t mv_dim = 8;

        auto* multi_vectors = new vsag::MultiVector[num_elements];
        for (int64_t i = 0; i < num_elements; ++i) {
            multi_vectors[i].len_ = 2;
            multi_vectors[i].vectors_ = new float[2 * mv_dim];
        }
        multi_vectors[2].len_ = 0;
        delete[] multi_vectors[2].vectors_;
        multi_vectors[2].vectors_ = nullptr;

        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(num_elements)
            ->MultiVectorDim(mv_dim)
            ->MultiVectors(multi_vectors)
            ->Owner(true, nullptr);
    }

    SECTION("Owner(true) with allocator releases MultiVector without crash") {
        vsag::DefaultAllocator allocator;
        constexpr int64_t num_elements = 5;
        constexpr int64_t mv_dim = 8;

        auto* multi_vectors = static_cast<vsag::MultiVector*>(
            allocator.Allocate(num_elements * sizeof(vsag::MultiVector)));
        for (int64_t i = 0; i < num_elements; ++i) {
            multi_vectors[i].len_ = 2;
            multi_vectors[i].vectors_ =
                static_cast<float*>(allocator.Allocate(2 * mv_dim * sizeof(float)));
        }

        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(num_elements)
            ->MultiVectorDim(mv_dim)
            ->MultiVectors(multi_vectors)
            ->Owner(true, &allocator);
    }
}

TEST_CASE("Dataset MultiVector Append Test", "[ut][dataset]") {
    constexpr int64_t mv_dim = 16;

    auto use_allocator = GENERATE(true, false);
    std::shared_ptr<vsag::Allocator> allocator =
        use_allocator ? vsag::Engine::CreateDefaultAllocator() : nullptr;

    auto make_multi_vector_dataset = [&](int64_t num_elements, uint32_t len_per_doc) {
        vsag::MultiVector* multi_vectors = nullptr;
        if (allocator) {
            multi_vectors = static_cast<vsag::MultiVector*>(
                allocator->Allocate(num_elements * sizeof(vsag::MultiVector)));
        } else {
            multi_vectors = new vsag::MultiVector[num_elements];
        }
        for (int64_t i = 0; i < num_elements; ++i) {
            multi_vectors[i].len_ = len_per_doc;
            uint64_t num_floats = static_cast<uint64_t>(len_per_doc) * mv_dim;
            if (allocator) {
                multi_vectors[i].vectors_ =
                    static_cast<float*>(allocator->Allocate(num_floats * sizeof(float)));
            } else {
                multi_vectors[i].vectors_ = new float[num_floats];
            }
            for (uint64_t j = 0; j < num_floats; ++j) {
                multi_vectors[i].vectors_[j] = static_cast<float>(i * 1000 + j);
            }
        }
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(num_elements)
            ->Dim(mv_dim)
            ->MultiVectorDim(mv_dim)
            ->MultiVectors(multi_vectors)
            ->Owner(true, allocator.get());
        return dataset;
    };

    SECTION("Append preserves data") {
        constexpr int64_t n1 = 10;
        constexpr int64_t n2 = 7;
        constexpr uint32_t len = 3;

        auto ds1 = make_multi_vector_dataset(n1, len);
        auto ds2 = make_multi_vector_dataset(n2, len);

        const vsag::MultiVector* mv2_before = ds2->GetMultiVectors();
        std::vector<float> mv2_first_vec(mv_dim * len);
        std::memcpy(mv2_first_vec.data(), mv2_before[0].vectors_, mv_dim * len * sizeof(float));

        ds1->Append(ds2);

        REQUIRE(ds1->GetNumElements() == n1 + n2);
        REQUIRE(ds1->GetMultiVectors() != nullptr);

        const vsag::MultiVector* result_mv = ds1->GetMultiVectors();
        for (int64_t i = 0; i < n1; ++i) {
            REQUIRE(result_mv[i].len_ == len);
            REQUIRE(result_mv[i].vectors_[0] == static_cast<float>(i * 1000));
        }
        for (int64_t i = 0; i < n2; ++i) {
            REQUIRE(result_mv[n1 + i].len_ == len);
            REQUIRE(std::memcmp(result_mv[n1 + i].vectors_,
                                mv2_before[i].vectors_,
                                len * mv_dim * sizeof(float)) == 0);
        }
    }

    SECTION("Append with variable-length MultiVectors") {
        constexpr int64_t n1 = 5;
        constexpr int64_t n2 = 3;

        auto make_varlen_dataset = [&](int64_t num_elements, int seed) {
            std::mt19937 gen(seed);
            std::uniform_int_distribution<uint32_t> len_dist(1, 6);

            vsag::MultiVector* multi_vectors = nullptr;
            if (allocator) {
                multi_vectors = static_cast<vsag::MultiVector*>(
                    allocator->Allocate(num_elements * sizeof(vsag::MultiVector)));
            } else {
                multi_vectors = new vsag::MultiVector[num_elements];
            }
            for (int64_t i = 0; i < num_elements; ++i) {
                uint32_t len = len_dist(gen);
                multi_vectors[i].len_ = len;
                uint64_t num_floats = static_cast<uint64_t>(len) * mv_dim;
                if (allocator) {
                    multi_vectors[i].vectors_ =
                        static_cast<float*>(allocator->Allocate(num_floats * sizeof(float)));
                } else {
                    multi_vectors[i].vectors_ = new float[num_floats];
                }
                for (uint64_t j = 0; j < num_floats; ++j) {
                    multi_vectors[i].vectors_[j] = static_cast<float>(seed * 10000 + i * 100 + j);
                }
            }
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(num_elements)
                ->Dim(mv_dim)
                ->MultiVectorDim(mv_dim)
                ->MultiVectors(multi_vectors)
                ->Owner(true, allocator.get());
            return dataset;
        };

        auto ds1 = make_varlen_dataset(n1, 42);
        auto ds2 = make_varlen_dataset(n2, 99);

        std::vector<uint32_t> expected_lens(n1 + n2);
        for (int64_t i = 0; i < n1; ++i) {
            expected_lens[i] = ds1->GetMultiVectors()[i].len_;
        }
        for (int64_t i = 0; i < n2; ++i) {
            expected_lens[n1 + i] = ds2->GetMultiVectors()[i].len_;
        }

        ds1->Append(ds2);

        REQUIRE(ds1->GetNumElements() == n1 + n2);
        const vsag::MultiVector* result_mv = ds1->GetMultiVectors();
        for (int64_t i = 0; i < n1 + n2; ++i) {
            REQUIRE(result_mv[i].len_ == expected_lens[i]);
            REQUIRE(result_mv[i].vectors_ != nullptr);
        }
    }

    SECTION("Append mismatch MultiVectorDim throws") {
        auto ds1 = make_multi_vector_dataset(5, 2);

        auto* mv2 = new vsag::MultiVector[3];
        for (int i = 0; i < 3; ++i) {
            mv2[i].len_ = 2;
            mv2[i].vectors_ = new float[2 * 32];
        }
        auto ds2 = vsag::Dataset::Make();
        ds2->NumElements(3)->Dim(mv_dim)->MultiVectorDim(32)->MultiVectors(mv2)->Owner(true,
                                                                                       nullptr);

        REQUIRE_THROWS(ds1->Append(ds2));
    }

    SECTION("Append this has MultiVectors but other does not throws") {
        auto ds1 = make_multi_vector_dataset(5, 2);
        auto ds2 = vsag::Dataset::Make();
        ds2->NumElements(3)->Dim(mv_dim)->Owner(false);

        REQUIRE_THROWS(ds1->Append(ds2));
    }
}

TEST_CASE("Dataset MultiVector DeepCopy Test", "[ut][dataset]") {
    constexpr int64_t num_elements = 50;
    constexpr int64_t mv_dim = 32;

    bool use_allocator = GENERATE(true, false);
    std::shared_ptr<vsag::Allocator> allocator =
        use_allocator ? vsag::Engine::CreateDefaultAllocator() : nullptr;

    std::mt19937 gen(42);
    std::uniform_int_distribution<uint32_t> len_dist(1, 8);
    std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);

    vsag::MultiVector* multi_vectors = nullptr;
    if (allocator) {
        multi_vectors = static_cast<vsag::MultiVector*>(
            allocator->Allocate(num_elements * sizeof(vsag::MultiVector)));
    } else {
        multi_vectors = new vsag::MultiVector[num_elements];
    }

    for (int64_t i = 0; i < num_elements; ++i) {
        uint32_t len = len_dist(gen);
        multi_vectors[i].len_ = len;
        uint64_t num_floats = static_cast<uint64_t>(len) * mv_dim;
        if (allocator) {
            multi_vectors[i].vectors_ =
                static_cast<float*>(allocator->Allocate(num_floats * sizeof(float)));
        } else {
            multi_vectors[i].vectors_ = new float[num_floats];
        }
        for (uint64_t j = 0; j < num_floats; ++j) {
            multi_vectors[i].vectors_[j] = val_dist(gen);
        }
    }

    vsag::DatasetPtr dataset = vsag::Dataset::Make();
    dataset->NumElements(num_elements)
        ->Dim(mv_dim)
        ->MultiVectorDim(mv_dim)
        ->MultiVectors(multi_vectors)
        ->Owner(true, allocator.get());

    SECTION("DeepCopy preserves data") {
        bool use_copy_allocator = GENERATE(true, false);
        std::shared_ptr<vsag::Allocator> copy_allocator =
            use_copy_allocator ? vsag::Engine::CreateDefaultAllocator() : nullptr;

        vsag::DatasetPtr copy = dataset->DeepCopy(copy_allocator.get());

        REQUIRE(copy->GetNumElements() == num_elements);
        REQUIRE(copy->GetMultiVectorDim() == mv_dim);
        REQUIRE(copy->GetMultiVectors() != nullptr);
        REQUIRE(copy->GetMultiVectors() != dataset->GetMultiVectors());

        const vsag::MultiVector* src_mv = dataset->GetMultiVectors();
        const vsag::MultiVector* dst_mv = copy->GetMultiVectors();
        for (int64_t i = 0; i < num_elements; ++i) {
            REQUIRE(dst_mv[i].len_ == src_mv[i].len_);
            REQUIRE(dst_mv[i].vectors_ != src_mv[i].vectors_);
            uint64_t num_floats = static_cast<uint64_t>(src_mv[i].len_) * mv_dim;
            REQUIRE(std::memcmp(
                        dst_mv[i].vectors_, src_mv[i].vectors_, num_floats * sizeof(float)) == 0);
        }
    }

    SECTION("DeepCopy with zero-length MultiVector element") {
        multi_vectors[0].len_ = 0;
        if (allocator) {
            allocator->Deallocate(multi_vectors[0].vectors_);
        } else {
            delete[] multi_vectors[0].vectors_;
        }
        multi_vectors[0].vectors_ = nullptr;

        vsag::DatasetPtr copy = dataset->DeepCopy(nullptr);
        const vsag::MultiVector* dst_mv = copy->GetMultiVectors();
        REQUIRE(dst_mv[0].len_ == 0);
        REQUIRE(dst_mv[0].vectors_ == nullptr);
        REQUIRE(dst_mv[1].len_ == dataset->GetMultiVectors()[1].len_);
    }
}

namespace {

class StubDataset : public vsag::Dataset {
public:
    using vsag::Dataset::GetPaths;
    using vsag::Dataset::Owner;
    using vsag::Dataset::Paths;

    vsag::DatasetPtr
    Owner(bool /*is_owner*/, vsag::Allocator* /*allocator*/) override {
        return shared_from_this();
    }

    vsag::DatasetPtr
    Append(const vsag::DatasetPtr& /*other*/) override {
        return shared_from_this();
    }

    vsag::DatasetPtr
    DeepCopy(vsag::Allocator* /*allocator*/ = nullptr) const override {
        return nullptr;
    }

    vsag::DatasetPtr
    NumElements(int64_t num_elements) override {
        num_elements_ = num_elements;
        return shared_from_this();
    }

    int64_t
    GetNumElements() const override {
        return num_elements_;
    }

    vsag::DatasetPtr
    Dim(int64_t dim) override {
        dim_ = dim;
        return shared_from_this();
    }

    int64_t
    GetDim() const override {
        return dim_;
    }

    vsag::DatasetPtr
    Ids(const int64_t* /*ids*/) override {
        return shared_from_this();
    }

    const int64_t*
    GetIds() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    Distances(const float* /*dists*/) override {
        return shared_from_this();
    }

    const float*
    GetDistances() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    Int8Vectors(const int8_t* /*vectors*/) override {
        return shared_from_this();
    }

    const int8_t*
    GetInt8Vectors() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    Float32Vectors(const float* /*vectors*/) override {
        return shared_from_this();
    }

    const float*
    GetFloat32Vectors() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    Float16Vectors(const uint16_t* /*vectors*/) override {
        return shared_from_this();
    }

    const uint16_t*
    GetFloat16Vectors() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    SparseVectors(const vsag::SparseVector* /*sparse_vectors*/) override {
        return shared_from_this();
    }

    const vsag::SparseVector*
    GetSparseVectors() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    AttributeSets(const vsag::AttributeSet* /*attr_sets*/) override {
        return shared_from_this();
    }

    const vsag::AttributeSet*
    GetAttributeSets() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    Paths(const std::string* paths) override {
        paths_ = paths;
        return shared_from_this();
    }

    vsag::DatasetPtr
    Paths(const std::string& /*hierarchy_name*/, const std::string* paths) override {
        paths_ = paths;
        return shared_from_this();
    }

    const std::string*
    GetPaths() const override {
        return paths_;
    }

    const std::string*
    GetPaths(const std::string& /*hierarchy_name*/) const override {
        return paths_;
    }

    vsag::DatasetPtr
    UInt32Metadata(const std::string& /*name*/, const uint32_t* /*values*/) override {
        return shared_from_this();
    }

    const uint32_t*
    GetUInt32Metadata(const std::string& /*name*/) const override {
        return nullptr;
    }

    vsag::DatasetPtr
    StringMetadata(const std::string& /*name*/, const std::string* /*values*/) override {
        return shared_from_this();
    }

    const std::string*
    GetStringMetadata(const std::string& /*name*/) const override {
        return nullptr;
    }

    vsag::DatasetPtr
    ExtraInfos(const char* /*extra_info*/) override {
        return shared_from_this();
    }

    const char*
    GetExtraInfos() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    ExtraInfoSize(int64_t extra_info_size) override {
        extra_info_size_ = extra_info_size;
        return shared_from_this();
    }

    int64_t
    GetExtraInfoSize() const override {
        return extra_info_size_;
    }

    vsag::DatasetPtr
    Statistics(const std::string& /*stats*/) override {
        return shared_from_this();
    }

    std::string
    GetStatistics() const override {
        return "{}";
    }

    std::vector<std::string>
    GetStatistics(const std::vector<std::string>& /*stat_keys*/) const override {
        return {};
    }

    vsag::DatasetPtr
    Reasoning(const std::string& /*reasoning_json*/) override {
        return shared_from_this();
    }

    const std::string&
    GetReasoning() const override {
        static const std::string empty = "{}";
        return empty;
    }

    vsag::DatasetPtr
    VectorCounts(const uint32_t* /*counts*/) override {
        return shared_from_this();
    }

    const uint32_t*
    GetVectorCounts() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    MultiVectors(const vsag::MultiVector* /*multi_vectors*/) override {
        return shared_from_this();
    }

    const vsag::MultiVector*
    GetMultiVectors() const override {
        return nullptr;
    }

    vsag::DatasetPtr
    MultiVectorDim(int64_t dim) override {
        mv_dim_ = dim;
        return shared_from_this();
    }

    int64_t
    GetMultiVectorDim() const override {
        return mv_dim_;
    }

    vsag::DatasetPtr
    SourceID(const std::string* /*source_id*/) override {
        return shared_from_this();
    }

    const std::string*
    GetSourceID() const override {
        return nullptr;
    }

private:
    int64_t num_elements_{0};
    int64_t dim_{0};
    int64_t extra_info_size_{0};
    int64_t mv_dim_{0};
    const std::string* paths_{nullptr};
};

}  // namespace

TEST_CASE("Dataset base fallbacks and DatasetImpl edge cases", "[ut][dataset]") {
    SECTION("non-DatasetImpl base fallbacks and GetDatasetPaths") {
        auto stub = std::make_shared<StubDataset>();
        stub->NumElements(2)->Dim(2);

        REQUIRE_THROWS_AS(stub->Paths("h", std::vector<std::vector<std::string>>{{"a"}, {"b"}}),
                          vsag::VsagException);
        REQUIRE_THROWS_AS(stub->Int64Metadata("m", nullptr), vsag::VsagException);
        REQUIRE(stub->GetInt64Metadata("m") == nullptr);
        REQUIRE_THROWS_AS(stub->Valids(nullptr), vsag::VsagException);
        REQUIRE(stub->GetValids() == nullptr);

        std::vector<std::vector<std::string>> out_paths;
        REQUIRE_FALSE(stub->GetPaths("h", out_paths));
        uint64_t path_count = 99;
        REQUIRE(vsag::GetDatasetPaths(*stub, "h", 0, path_count) == nullptr);
        REQUIRE(path_count == 0);

        std::string legacy_paths[2]{"root/a", "root/b"};
        stub->Paths("h", legacy_paths);
        REQUIRE(stub->GetPaths("h", out_paths));
        REQUIRE(out_paths.size() == 2);
        REQUIRE(out_paths[0] == std::vector<std::string>{"root/a"});
        REQUIRE(out_paths[1] == std::vector<std::string>{"root/b"});

        const auto* row_paths = vsag::GetDatasetPaths(*stub, "h", 1, path_count);
        REQUIRE(row_paths != nullptr);
        REQUIRE(path_count == 1);
        REQUIRE(*row_paths == "root/b");
        REQUIRE_THROWS_AS(vsag::GetDatasetPaths(*stub, "h", 2, path_count), vsag::VsagException);

        stub->NumElements(-1);
        REQUIRE_THROWS_AS(stub->GetPaths("h", out_paths), vsag::VsagException);
        REQUIRE_THROWS_AS(vsag::GetDatasetPaths(*stub, "h", 0, path_count), vsag::VsagException);
    }

    SECTION("DatasetImpl GetPaths and CopyPaths error branches") {
        auto ds = std::make_shared<vsag::DatasetImpl>();
        std::string legacy[2]{"a", "b"};
        ds->NumElements(2)->Dim(1)->Paths("h", legacy)->Owner(false);
        uint64_t count = 0;
        REQUIRE_THROWS_AS(ds->GetPaths("h", 2, count), vsag::VsagException);

        ds->NumElements(-1);
        std::vector<std::vector<std::string>> copied;
        REQUIRE_THROWS_AS(ds->CopyPaths("h", copied), vsag::VsagException);

        auto null_path_ds = std::make_shared<vsag::DatasetImpl>();
        null_path_ds->NumElements(1)
            ->Dim(1)
            ->Paths("h", static_cast<const std::string*>(nullptr))
            ->Owner(false);
        REQUIRE_FALSE(null_path_ds->CopyPaths("h", copied));

        auto mp_ds = std::make_shared<vsag::DatasetImpl>();
        mp_ds->NumElements(2)->Dim(1)->Paths("h",
                                             std::vector<std::vector<std::string>>{{"a"}, {"b"}});
        REQUIRE_THROWS_AS(mp_ds->GetPaths("h", 2, count), vsag::VsagException);
        mp_ds->NumElements(3);
        REQUIRE_THROWS_AS(mp_ds->CopyPaths("h", copied), vsag::VsagException);
    }

    SECTION(
        "DeepCopy edge cases: fp16, null paths, zero count, sparse token_sequence with allocator") {
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            uint16_t fp16_data[2] = {0x3C00, 0x4000};
            auto fp16_ds = vsag::Dataset::Make();
            fp16_ds->NumElements(1)
                ->Dim(2)
                ->Float16Vectors(fp16_data)
                ->Paths("empty_h", static_cast<const std::string*>(nullptr))
                ->Owner(false);
            auto fp16_copy = fp16_ds->DeepCopy(&tracked_allocator);
            REQUIRE(fp16_copy->GetFloat16Vectors() != nullptr);
            REQUIRE(fp16_copy->GetFloat16Vectors()[0] == 0x3C00);
            REQUIRE(fp16_copy->GetFloat16Vectors()[1] == 0x4000);
            REQUIRE(fp16_copy->GetPaths("empty_h") == nullptr);

            int64_t dummy_id = 1;
            vsag::SparseVector dummy_sv;
            vsag::MultiVector dummy_mv;
            auto zero_ds = vsag::Dataset::Make();
            zero_ds->NumElements(0)
                ->Dim(2)
                ->MultiVectorDim(2)
                ->Ids(&dummy_id)
                ->SparseVectors(&dummy_sv)
                ->MultiVectors(&dummy_mv)
                ->Owner(false);
            auto zero_copy = zero_ds->DeepCopy(&tracked_allocator);
            REQUIRE(zero_copy->GetIds() == nullptr);
            REQUIRE(zero_copy->GetSparseVectors() == nullptr);
            REQUIRE(zero_copy->GetMultiVectors() == nullptr);

            uint32_t sv_ids[2] = {1, 3};
            float sv_vals[2] = {0.5F, 1.5F};
            uint32_t sv_tokens[3] = {3, 1, 3};
            vsag::SparseVector sv;
            sv.len_ = 2;
            sv.ids_ = sv_ids;
            sv.vals_ = sv_vals;
            sv.token_seq_len_ = 3;
            sv.token_sequence_ = sv_tokens;
            auto sparse_ds = vsag::Dataset::Make();
            sparse_ds->NumElements(1)->Dim(4)->SparseVectors(&sv)->Owner(false);
            auto sparse_copy = sparse_ds->DeepCopy(&tracked_allocator);
            REQUIRE(sparse_copy->GetSparseVectors() != nullptr);
            REQUIRE(sparse_copy->GetSparseVectors()[0].token_seq_len_ == 3);
            REQUIRE(sparse_copy->GetSparseVectors()[0].token_sequence_[2] == 3);
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);
    }

    SECTION("Destructor deduplicates aliased metadata with and without allocator") {
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            auto* u32_shared =
                static_cast<uint32_t*>(tracked_allocator.Allocate(2 * sizeof(uint32_t)));
            u32_shared[0] = 10;
            u32_shared[1] = 20;
            auto* i64_shared =
                static_cast<int64_t*>(tracked_allocator.Allocate(2 * sizeof(int64_t)));
            i64_shared[0] = 100;
            i64_shared[1] = 200;

            auto ds = vsag::Dataset::Make();
            ds->NumElements(2)
                ->UInt32Metadata("u1", u32_shared)
                ->UInt32Metadata("u2", u32_shared)
                ->Int64Metadata("i1", i64_shared)
                ->Int64Metadata("i2", i64_shared)
                ->Owner(true, &tracked_allocator);
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);

        auto* u32_raw = new uint32_t[2]{1, 2};
        auto* i64_raw = new int64_t[2]{3, 4};
        auto ds_raw = vsag::Dataset::Make();
        ds_raw->NumElements(2)
            ->UInt32Metadata("u1", u32_raw)
            ->UInt32Metadata("u2", u32_raw)
            ->Int64Metadata("i1", i64_raw)
            ->Int64Metadata("i2", i64_raw)
            ->Owner(true);
    }

    SECTION("Append validation, StubDataset paths, retired paths, and allocate_and_copy guards") {
        auto non_owner = vsag::Dataset::Make()->NumElements(1)->Dim(2)->Owner(false);
        auto other_basic = vsag::Dataset::Make()->NumElements(1)->Dim(2)->Owner(false);
        REQUIRE_THROWS_AS(non_owner->Append(other_basic), vsag::VsagException);

        auto owner_dim2 = vsag::Dataset::Make()->NumElements(1)->Dim(2)->Owner(true);
        auto diff_dim = vsag::Dataset::Make()->NumElements(1)->Dim(3)->Owner(false);
        REQUIRE_THROWS_AS(owner_dim2->Append(diff_dim), vsag::VsagException);

        auto diff_extra =
            vsag::Dataset::Make()->NumElements(1)->Dim(2)->ExtraInfoSize(4)->Owner(false);
        REQUIRE_THROWS_AS(owner_dim2->Append(diff_extra), vsag::VsagException);

        // allocate_and_copy guards: old_dest == nullptr && old_count > 0; old_dest != nullptr && old_count == 0
        int64_t other_id = 7;
        auto other_with_id =
            vsag::Dataset::Make()->NumElements(1)->Dim(2)->Ids(&other_id)->Owner(false);
        auto null_id_owner =
            vsag::Dataset::Make()->NumElements(1)->Dim(2)->Ids(nullptr)->Owner(true);
        REQUIRE_THROWS_AS(null_id_owner->Append(other_with_id), vsag::VsagException);

        auto zero_count_owner =
            vsag::Dataset::Make()->NumElements(0)->Dim(2)->Ids(new int64_t[1]{5})->Owner(true);
        REQUIRE_THROWS_AS(zero_count_owner->Append(other_with_id), vsag::VsagException);

        // Append with StubDataset paths (non-DatasetImpl other)
        auto with_paths = vsag::Dataset::Make()
                              ->NumElements(1)
                              ->Dim(2)
                              ->Paths("h", new std::string[1]{"p0"})
                              ->Owner(true);
        auto stub_with_paths = std::make_shared<StubDataset>();
        std::string stub_path_arr[1]{"p1"};
        stub_with_paths->NumElements(1)->Dim(2)->Paths("h", stub_path_arr);
        REQUIRE_NOTHROW(with_paths->Append(stub_with_paths));
        REQUIRE(with_paths->GetNumElements() == 2);
        REQUIRE(with_paths->GetPaths("h")[1] == "p1");

        auto stub_no_paths_zero = std::make_shared<StubDataset>();
        stub_no_paths_zero->NumElements(0)->Dim(2);
        REQUIRE_THROWS_AS(with_paths->Append(stub_no_paths_zero), vsag::VsagException);

        auto stub_no_paths_one = std::make_shared<StubDataset>();
        stub_no_paths_one->NumElements(1)->Dim(2);
        REQUIRE_THROWS_AS(with_paths->Append(stub_no_paths_one), vsag::VsagException);

        // Null legacy paths on this/other skipped cleanly, and retired_paths_ cleaned during Append
        auto retired_ds = vsag::Dataset::Make()
                              ->NumElements(1)
                              ->Dim(2)
                              ->Paths("null_h", static_cast<const std::string*>(nullptr))
                              ->Paths(new std::string[1]{"old_p"})
                              ->Paths(new std::string[1]{"cur_p"})
                              ->Owner(true);
        std::string other_p[1]{"next_p"};
        auto other_with_null_h =
            vsag::Dataset::Make()
                ->NumElements(1)
                ->Dim(2)
                ->Paths("other_null_h", static_cast<const std::string*>(nullptr))
                ->Paths(other_p)
                ->Owner(false);
        REQUIRE_NOTHROW(retired_ds->Append(other_with_null_h));
        REQUIRE(retired_ds->GetNumElements() == 2);
        REQUIRE(retired_ds->GetPaths()[0] == "cur_p");
        REQUIRE(retired_ds->GetPaths()[1] == "next_p");

        // Mismatched metadata / fields in Append
        std::string sm_val[1]{"s"};
        auto other_sm = vsag::Dataset::Make()
                            ->NumElements(1)
                            ->Dim(2)
                            ->StringMetadata("sm", sm_val)
                            ->Owner(false);
        REQUIRE_THROWS_AS(owner_dim2->Append(other_sm), vsag::VsagException);

        int64_t i64_val[1]{9};
        auto other_i64 = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(2)
                             ->Int64Metadata("im", i64_val)
                             ->Owner(false);
        REQUIRE_THROWS_AS(owner_dim2->Append(other_i64), vsag::VsagException);

        uint32_t u32_val[1]{9};
        auto other_u32 = vsag::Dataset::Make()
                             ->NumElements(1)
                             ->Dim(2)
                             ->UInt32Metadata("um", u32_val)
                             ->Owner(false);
        REQUIRE_THROWS_AS(owner_dim2->Append(other_u32), vsag::VsagException);

        auto* sv_arr = new vsag::SparseVector[1];
        sv_arr[0].len_ = 1;
        sv_arr[0].ids_ = new uint32_t[1]{1};
        sv_arr[0].vals_ = new float[1]{1.0F};
        auto with_sv =
            vsag::Dataset::Make()->NumElements(1)->Dim(2)->SparseVectors(sv_arr)->Owner(true);
        REQUIRE_THROWS_AS(with_sv->Append(other_basic), vsag::VsagException);

        auto with_attrs = vsag::Dataset::Make()
                              ->NumElements(1)
                              ->Dim(2)
                              ->AttributeSets(new vsag::AttributeSet[1])
                              ->Owner(true);
        REQUIRE_THROWS_AS(with_attrs->Append(other_basic), vsag::VsagException);

        auto with_src = vsag::Dataset::Make()
                            ->NumElements(1)
                            ->Dim(2)
                            ->SourceID(new std::string[1]{"src0"})
                            ->Owner(true);
        REQUIRE_THROWS_AS(with_src->Append(other_basic), vsag::VsagException);
    }
}

TEST_CASE("Dataset FP16 multi-vector ownership and copy semantics", "[ut][dataset]") {
    auto allocator = GENERATE(false, true) ? vsag::Engine::CreateDefaultAllocator() : nullptr;
    uint16_t words[] = {0x0001, 0x8000, 0x3C00, 0x7E01};
    vsag::MultiVector16 records[] = {{2, words}, {0, nullptr}};
    auto view = vsag::Dataset::Make()
                    ->Owner(false)
                    ->NumElements(2)
                    ->Dim(2)
                    ->MultiVectorDim(2)
                    ->Float16MultiVectors(records);
    REQUIRE(view->GetFloat16MultiVectors() == records);
    REQUIRE(view->GetMultiVectors() == nullptr);
    auto owned = view->DeepCopy(allocator.get());
    auto* copy = owned->GetFloat16MultiVectors();
    REQUIRE(copy != records);
    REQUIRE(copy[0].vectors_ != words);
    REQUIRE(std::memcmp(copy[0].vectors_, words, sizeof(words)) == 0);
    REQUIRE(copy[1].len_ == 0);
    REQUIRE(copy[1].vectors_ == nullptr);
    owned->Append(view);
    REQUIRE(owned->GetNumElements() == 4);
    REQUIRE(owned->GetMultiVectorDim() == 2);
    copy = owned->GetFloat16MultiVectors();
    for (auto i : {0, 2}) {
        REQUIRE(copy[i].len_ == 2);
        REQUIRE(copy[i].vectors_ != words);
        REQUIRE(std::memcmp(copy[i].vectors_, words, sizeof(words)) == 0);
    }
    REQUIRE(copy[3].vectors_ == nullptr);
    view->MultiVectorDim(3);
    REQUIRE_THROWS(owned->Append(view));
    REQUIRE(owned->GetNumElements() == 4);
}

TEST_CASE("Dataset FP16 multi-vector destructor releases owned buffers", "[ut][dataset]") {
    uint16_t words[] = {0x0001, 0x8000, 0x3C00, 0x7E01};
    vsag::MultiVector16 records[] = {{2, words}, {0, nullptr}};
    auto view = vsag::Dataset::Make()
                    ->Owner(false)
                    ->NumElements(2)
                    ->Dim(2)
                    ->MultiVectorDim(2)
                    ->Float16MultiVectors(records);

    SECTION("allocator path releases all allocations on destruction") {
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            auto owned = view->DeepCopy(&tracked_allocator);
            REQUIRE(tracked_allocator.GetCurrentMemory() > 0);
            REQUIRE(owned->GetNumElements() == 2);
            REQUIRE(owned->GetFloat16MultiVectors() != records);
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);
    }

    SECTION("default delete[] path releases owned buffers cleanly") {
        auto* owned_records = new vsag::MultiVector16[2];
        owned_records[0] = {2, new uint16_t[4]{0x0001, 0x8000, 0x3C00, 0x7E01}};
        owned_records[1] = {0, nullptr};
        {
            auto owned = vsag::Dataset::Make()
                             ->NumElements(2)
                             ->Dim(2)
                             ->MultiVectorDim(2)
                             ->Float16MultiVectors(owned_records)
                             ->Owner(true, nullptr);
            REQUIRE(owned->GetFloat16MultiVectors() == owned_records);
        }
    }
}

TEST_CASE("Dataset Binary Vectors Test", "[ut][dataset][binary]") {
    // 13 bits per vector: ceil(13 / 8) = 2 bytes per row, the last byte has 3 padding bits.
    constexpr int64_t dim = 13;
    constexpr int64_t row_bytes = 2;
    constexpr int64_t count = 5;
    auto fill = [](uint8_t* bytes, int64_t rows, uint8_t seed) {
        for (int64_t i = 0; i < rows * row_bytes; ++i) {
            bytes[i] = static_cast<uint8_t>(seed + 37 * i);
        }
    };

    SECTION("setter and getter") {
        std::vector<uint8_t> bytes(count * row_bytes);
        fill(bytes.data(), count, 1);
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(count)->Dim(dim)->BinaryVectors(bytes.data())->Owner(false);
        REQUIRE(dataset->GetBinaryVectors() == bytes.data());
        REQUIRE(dataset->GetFloat32Vectors() == nullptr);
        REQUIRE(dataset->GetInt8Vectors() == nullptr);
        REQUIRE(vsag::Dataset::Make()->GetBinaryVectors() == nullptr);
    }

    SECTION("owner releases binary vectors with its allocator") {
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            auto* bytes = static_cast<uint8_t*>(tracked_allocator.Allocate(count * row_bytes));
            fill(bytes, count, 3);
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(count)->Dim(dim)->BinaryVectors(bytes)->Owner(true,
                                                                               &tracked_allocator);
            REQUIRE(tracked_allocator.GetCurrentMemory() > 0);
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);
    }

    SECTION("owner releases binary vectors with delete[]") {
        // Sanitizer builds report a leak or an allocation mismatch if ownership is wrong.
        auto* bytes = new uint8_t[count * row_bytes];
        fill(bytes, count, 5);
        auto dataset = vsag::Dataset::Make();
        dataset->NumElements(count)->Dim(dim)->BinaryVectors(bytes)->Owner(true);
        REQUIRE(dataset->GetBinaryVectors() == bytes);
    }

    SECTION("deep copy copies ceil(dim / 8) bytes per row") {
        auto use_allocator = GENERATE(true, false);
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            std::vector<uint8_t> bytes(count * row_bytes);
            fill(bytes.data(), count, 7);
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(count)->Dim(dim)->BinaryVectors(bytes.data())->Owner(false);
            auto copy = dataset->DeepCopy(use_allocator ? &tracked_allocator : nullptr);
            REQUIRE(copy->GetNumElements() == count);
            REQUIRE(copy->GetDim() == dim);
            REQUIRE(copy->GetBinaryVectors() != nullptr);
            REQUIRE(copy->GetBinaryVectors() != bytes.data());
            REQUIRE(std::equal(bytes.begin(), bytes.end(), copy->GetBinaryVectors()));
            if (use_allocator) {
                REQUIRE(tracked_allocator.GetCurrentMemory() > 0);
            }
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);
    }

    SECTION("append concatenates packed rows") {
        auto use_allocator = GENERATE(true, false);
        fixtures::MemoryRecordAllocator tracked_allocator;
        {
            constexpr int64_t extra = 3;
            uint8_t* first = nullptr;
            if (use_allocator) {
                first = static_cast<uint8_t*>(tracked_allocator.Allocate(count * row_bytes));
            } else {
                first = new uint8_t[count * row_bytes];
            }
            fill(first, count, 11);
            std::vector<uint8_t> expected(first, first + count * row_bytes);
            auto dataset = vsag::Dataset::Make();
            dataset->NumElements(count)->Dim(dim)->BinaryVectors(first)->Owner(
                true, use_allocator ? &tracked_allocator : nullptr);

            std::vector<uint8_t> second(extra * row_bytes);
            fill(second.data(), extra, 13);
            expected.insert(expected.end(), second.begin(), second.end());
            auto other = vsag::Dataset::Make();
            other->NumElements(extra)->Dim(dim)->BinaryVectors(second.data())->Owner(false);

            dataset->Append(other);
            REQUIRE(dataset->GetNumElements() == count + extra);
            REQUIRE(std::equal(expected.begin(), expected.end(), dataset->GetBinaryVectors()));

            auto without_binary = vsag::Dataset::Make();
            std::vector<float> floats(dim);
            without_binary->NumElements(1)->Dim(dim)->Float32Vectors(floats.data())->Owner(false);
            REQUIRE_THROWS(dataset->Append(without_binary));
        }
        REQUIRE(tracked_allocator.GetCurrentMemory() == 0);
    }
}
