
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

#pragma once

#include <fmt/format.h>

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fstream>
#include <functional>
#include <iostream>
#include <shared_mutex>
#include <unordered_set>
#include <utility>

#include "allocator/random_allocator.h"
#include "functest.h"
#include "vsag/dataset.h"
#include "vsag/errors.h"
#include "vsag/logger.h"
#include "vsag/options.h"
#include "vsag/vsag.h"

namespace fixtures {
inline vsag::DatasetPtr
get_one_query(const vsag::DatasetPtr& queries, int i) {
    vsag::DatasetPtr query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(queries->GetDim())->Owner(false);

    if (queries->GetSparseVectors() != nullptr) {
        query->SparseVectors(queries->GetSparseVectors() + i);
    }

    if (queries->GetMultiVectors() != nullptr) {
        query->MultiVectors(queries->GetMultiVectors() + i);
        query->MultiVectorDim(queries->GetMultiVectorDim());
    }

    if (queries->GetFloat32Vectors() != nullptr) {
        query->Float32Vectors(queries->GetFloat32Vectors() + i * queries->GetDim());
    }

    if (queries->GetInt8Vectors() != nullptr) {
        query->Int8Vectors(queries->GetInt8Vectors() + i * queries->GetDim());
    }
    if (queries->GetFloat16Vectors() != nullptr) {
        query->Float16Vectors(queries->GetFloat16Vectors() + i * queries->GetDim());
    }
    if (queries->GetPaths() != nullptr) {
        query->Paths(queries->GetPaths() + i);
    }
    return query;
}

inline int64_t
get_missing_id(const vsag::DatasetPtr& base) {
    std::unordered_set<int64_t> existing_ids(base->GetIds(),
                                             base->GetIds() + base->GetNumElements());
    int64_t missing_id = 0;
    while (existing_ids.count(missing_id) != 0) {
        ++missing_id;
    }
    return missing_id;
}

class TestIndex {
public:
    using IndexPtr = vsag::IndexPtr;
    using DatasetPtr = vsag::DatasetPtr;
    TestIndex() {
        vsag::Options::Instance().logger()->SetLevel(vsag::Logger::Level::kDEBUG);
    }

public:
    using KnnHitCounter = std::function<int64_t(uint64_t, const DatasetPtr&)>;

    static IndexPtr
    TestFactory(const std::string& name,
                const std::string& build_param,
                bool expect_success = true) {
        auto new_index = vsag::Factory::CreateIndex(name, build_param);
        REQUIRE(new_index.has_value() == expect_success);
        return new_index.value();
    }

    static std::vector<int64_t>
    TestBuildDuplicateIndex(const IndexPtr& index,
                            const TestDatasetPtr& dataset,
                            const std::string& duplicate_pos,
                            bool expect_success = true);

    static void
    TestBuildIndex(const IndexPtr& index,
                   const TestDatasetPtr& dataset,
                   bool expected_success = true);

    static void
    TestAddIndex(const IndexPtr& index,
                 const TestDatasetPtr& dataset,
                 bool expected_success = true);

    static void
    TestMarkRemoveIndex(const IndexPtr& index,
                        const TestDatasetPtr& dataset,
                        const std::string& search_param,
                        bool expected_success = true);

    static void
    TestRemoveIndex(const IndexPtr& index,
                    const TestDatasetPtr& dataset,
                    bool expected_success = true);

    static void
    TestRecoverRemoveIndex(const IndexPtr& index,
                           const TestDatasetPtr& dataset,
                           const std::string& search_parameters);

    static void
    TestUpdateId(const IndexPtr& index,
                 const TestDatasetPtr& dataset,
                 const std::string& search_param,
                 bool expected_success = true);

    static void
    TestUpdateVector(const IndexPtr& index,
                     const TestDatasetPtr& dataset,
                     const std::string& search_param,
                     bool expected_success = true);

    static void
    TestUpdateVectorSparse(const IndexPtr& index,
                           const TestDatasetPtr& dataset,
                           bool expected_success = true);

    static void
    TestContinueAdd(const IndexPtr& index,
                    const TestDatasetPtr& dataset,
                    bool expected_success = true);

    static void
    TestTrainAndAdd(const IndexPtr& index,
                    const TestDatasetPtr& dataset,
                    bool expected_success = true);

    static void
    TestContinueAddIgnoreRequire(const IndexPtr& index,
                                 const TestDatasetPtr& dataset,
                                 float build_ratio = 0.5);

    static float
    TestKnnSearch(const IndexPtr& index,
                  const TestDatasetPtr& dataset,
                  const std::string& search_param,
                  float expected_recall = 0.99,
                  bool expected_success = true,
                  const KnnHitCounter& count_knn_hits = {});

    static void
    TestConcurrentKnnRangeAndFilter(const IndexPtr& index,
                                    const TestDatasetPtr& dataset,
                                    const std::string& search_param,
                                    float recall,
                                    bool support_filter_obj = false) {
        TestConcurrentKnnSearch(index, dataset, search_param, recall, true);
        TestRangeSearch(index, dataset, search_param, recall, 10, true);
        TestRangeSearch(index, dataset, search_param, recall / 2.0, 5, true);
        TestFilterSearch(index, dataset, search_param, recall, true, support_filter_obj);
    }

    static void
    TestKnnSearchCompare(const IndexPtr& index_weak,
                         const IndexPtr& index_strong,
                         const TestDatasetPtr& dataset,
                         const std::string& search_param,
                         bool expected_success = true);

    static float
    TestKnnSearchIter(const IndexPtr& index,
                      const TestDatasetPtr& dataset,
                      const std::string& search_param,
                      float expected_recall = 0.99,
                      bool expected_success = true,
                      bool use_ex_filter = false);

    static void
    TestSearchAllocator(const IndexPtr& index,
                        const TestDatasetPtr& dataset,
                        const std::string& search_param,
                        float expected_recall = 0.99,
                        bool expected_success = true,
                        const KnnHitCounter& count_knn_hits = {});

    static void
    TestSearchWithDirtyVector(const IndexPtr& index,
                              const TestDatasetPtr& dataset,
                              const std::string& search_param,
                              bool expected_success = true);

    static float
    TestRangeSearch(const IndexPtr& index,
                    const TestDatasetPtr& dataset,
                    const std::string& search_param,
                    float expected_recall = 0.99,
                    int64_t limited_size = -1,
                    bool expected_success = true);

    static void
    TestFilterSearch(const IndexPtr& index,
                     const TestDatasetPtr& dataset,
                     const std::string& search_param,
                     float expected_recall = 0.99,
                     bool expected_success = true,
                     bool support_filter_obj = false,
                     const KnnHitCounter& count_knn_hits = {});

    static void
    TestStoredDistanceConsistency(const IndexPtr& index, const TestDatasetPtr& dataset);

    static void
    TestCalcDistanceById(const IndexPtr& index,
                         const TestDatasetPtr& dataset,
                         float error = 1e-5,
                         bool expected_success = true,
                         bool is_sparse = false);

    static void
    TestBatchCalcDistanceById(const IndexPtr& index,
                              const TestDatasetPtr& dataset,
                              float error = 1e-5,
                              bool expected_success = true,
                              bool is_sparse = false);

    static void
    TestMultiQueryBatchCalcDistanceById(const IndexPtr& index,
                                        const TestDatasetPtr& dataset,
                                        float error = 1e-5,
                                        bool expected_success = true,
                                        bool is_sparse = false,
                                        bool expect_all_missing_on_failure = false);

    static void
    TestCalcDistanceByIdAfterRemove(const IndexPtr& index, const TestDatasetPtr& dataset);

    static void
    TestGetMinAndMaxId(const IndexPtr& index,
                       const TestDatasetPtr& dataset,
                       bool expected_success = true);

    static void
    TestSerializeFile(const IndexPtr& index_from,
                      const IndexPtr& index_to,
                      const TestDatasetPtr& dataset,
                      const std::string& search_param,
                      bool expected_success = true);

    static void
    TestSerializeBinarySet(const IndexPtr& index_from,
                           const IndexPtr& index_to,
                           const TestDatasetPtr& dataset,
                           const std::string& search_param,
                           bool expected_success = true);

    static void
    TestSerializeWriteFunc(const IndexPtr& index_from,
                           const IndexPtr& index_to,
                           const TestDatasetPtr& dataset,
                           const std::string& search_param,
                           bool expected_success = true);

    static void
    TestSerializeReaderSet(const IndexPtr& index_from,
                           const IndexPtr& index_to,
                           const TestDatasetPtr& dataset,
                           const std::string& search_param,
                           const std::string& index_name,
                           bool expected_success = true);

    template <typename CreateIndex>
    static void
    TestPersistenceRoundTrips(const IndexPtr& index,
                              const TestDatasetPtr& dataset,
                              const std::string& search_param,
                              const std::string& index_name,
                              CreateIndex create_index,
                              bool write_func) {
        auto restored = create_index();
        TestSerializeFile(index, restored, dataset, search_param, true);
        restored = create_index();
        TestSerializeBinarySet(index, restored, dataset, search_param, true);
        restored = create_index();
        TestSerializeReaderSet(index, restored, dataset, search_param, index_name, true);
        if (write_func) {
            restored = create_index();
            TestSerializeWriteFunc(index, restored, dataset, search_param, true);
        }
    }

    static void
    TestConcurrentKnnSearch(const IndexPtr& index,
                            const TestDatasetPtr& dataset,
                            const std::string& search_param,
                            float expected_recall = 0.99,
                            bool expected_success = true,
                            const KnnHitCounter& count_knn_hits = {});
    static IndexPtr
    TestMergeIndex(const std::string& name,
                   const std::string& build_param,
                   const TestDatasetPtr& dataset,
                   int32_t split_num = 1,
                   bool expect_success = true);

    static IndexPtr
    TestMergeIndexWithSameModel(const IndexPtr& model,
                                const TestDatasetPtr& dataset,
                                int32_t split_num = 1,
                                bool expect_success = true);

    static void
    TestConcurrentAdd(const IndexPtr& index,
                      const TestDatasetPtr& dataset,
                      bool expected_success = true);

    static void
    TestConcurrentAddSearchRemove(const IndexPtr& index,
                                  const TestDatasetPtr& dataset,
                                  const std::string& search_param,
                                  bool expected_success = true);
    static void
    TestConcurrentAddSearch(const IndexPtr& index,
                            const TestDatasetPtr& dataset,
                            const std::string& search_param,
                            float expected_recall,
                            bool expected_success = true);
    static void
    TestDuplicateAdd(const IndexPtr& index, const TestDatasetPtr& dataset);

    static void
    TestEstimateMemory(const std::string& index_name,
                       const std::string& build_param,
                       const TestDatasetPtr& dataset);

    static void
    TestGetMemoryUsage(const std::string& index_name,
                       const std::string& build_param,
                       const TestDatasetPtr& dataset);

    static void
    TestCheckIdExist(const IndexPtr& index,
                     const TestDatasetPtr& dataset,
                     bool expected_success = true);

    static void
    TestGetExtraInfoById(const IndexPtr& index,
                         const TestDatasetPtr& dataset,
                         int64_t extra_info_size);

    static void
    TestUpdateExtraInfo(const IndexPtr& index,
                        const TestDatasetPtr& dataset,
                        int64_t extra_info_size);

    static void
    TestGetRawVectorByIds(const IndexPtr& index,
                          const TestDatasetPtr& dataset,
                          bool expected_success = true);

    static void
    TestKnnSearchExFilter(const IndexPtr& index,
                          const TestDatasetPtr& dataset,
                          const std::string& search_param,
                          float expected_recall = 0.99,
                          bool expected_success = true);
    static void
    TestClone(const IndexPtr& index,
              const TestDatasetPtr& dataset,
              const std::string& search_param);

    static void
    TestExportModel(const IndexPtr& index,
                    const IndexPtr& index2,
                    const TestDatasetPtr& dataset,
                    const std::string& search_param);

    static void
    TestWithAttr(const IndexPtr& index,
                 const TestDatasetPtr& dataset,
                 const std::string& search_param,
                 bool with_update = true);

    static void
    TestSearchOvertime(const IndexPtr& index,
                       const TestDatasetPtr& dataset,
                       const std::string& search_param);

    static void
    TestExportIDs(const IndexPtr& index, const TestDatasetPtr& dataset);

    static void
    TestGetDataById(const IndexPtr& index, const TestDatasetPtr& dataset);

    static void
    TestGetDataByIdWithFlag(const IndexPtr& index, const TestDatasetPtr& dataset);

    static void
    TestIndexStatus(const IndexPtr& index);

    static void
    TestIndexDetailData(const IndexPtr& index);

    constexpr static float RECALL_THRESHOLD = 0.85F;
};

}  // namespace fixtures
