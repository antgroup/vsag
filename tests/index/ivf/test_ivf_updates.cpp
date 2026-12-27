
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

#include "ivf_case_matrix.h"

static void
TestIVFMarkRemove(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource, resource->test_cases, [&](const IVFDenseBuildInput& input, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const auto search_param =
                    fmt::format(fixtures::ivf_search_param_tmp, input.ScanBuckets(250));
                auto index = input.Create();
                auto dataset = input.MakeDataset();
                TestIndex::TestMarkRemoveIndex(index, dataset, search_param, true);
                IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
            });
        });
}

IVF_PR_DAILY_CASE("IVF Mark Remove", "[ft][remove][ivf]", TestIVFMarkRemove)

static void
TestIVFAdd(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(
        resource, resource->test_cases, [&](const IVFDenseBuildInput& input, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const auto search_param =
                    fmt::format(fixtures::ivf_search_param_tmp, input.ScanBuckets(200));
                auto index = input.Create();
                auto dataset = input.MakeDataset();
                IVFTestIndex::TestAddIndex(index, dataset, true);
                if (index->CheckFeature(vsag::SUPPORT_ADD_FROM_EMPTY)) {
                    IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                }
            });
        });
}

IVF_PR_DAILY_CASE("IVF Add", "[ft][build][ivf]", TestIVFAdd)

static void
RunIVFMerge(const fixtures::IVFResourcePtr& resource, int buckets_per_data) {
    using namespace fixtures;
    ForEachIVFCase(
        resource, resource->test_cases, [&](const IVFDenseBuildInput& input, float recall) {
            RunWithGeneratedBlockSizeLimit([&] {
                const auto search_param =
                    fmt::format(fixtures::ivf_search_param_tmp, input.ScanBuckets(200));
                auto model =
                    input.Create(/*residual=*/false, /*build_threads=*/1, buckets_per_data);
                auto dataset = input.MakeDataset();
                auto ret = model->Train(dataset->base_);
                REQUIRE(ret.has_value());
                auto merge_index =
                    IVFTestIndex::TestMergeIndexWithSameModel(model, dataset, 5, true);
                if (model->CheckFeature(vsag::SUPPORT_MERGE_INDEX)) {
                    IVFTestIndex::TestGeneral(merge_index, dataset, search_param, recall);
                }
            });
        });
}

static void
TestIVFMerge(const fixtures::IVFResourcePtr& resource) {
    RunIVFMerge(resource, 1);
}

IVF_PR_DAILY_CASE("IVF Merge", "[ft][merge][ivf]", TestIVFMerge)

static void
TestIVFMergeMultiBucketsPerData(const fixtures::IVFResourcePtr& resource) {
    RunIVFMerge(resource, 2);
}

IVF_PR_DAILY_CASE("IVF Merge Multi Buckets Per Data",
                  "[ft][merge][ivf]",
                  TestIVFMergeMultiBucketsPerData)

static void
TestIVFConcurrentAdd(const fixtures::IVFResourcePtr& resource) {
    using namespace fixtures;
    ForEachIVFCase(resource,
                   resource->test_cases,
                   AdjustIVFRecall,
                   [&](const IVFDenseBuildInput& input, float recall) {
                       if (input.quantizer == "pqfs,fp16") {
                           return;
                       }
                       RunWithGeneratedBlockSizeLimit([&] {
                           const auto search_param =
                               fmt::format(fixtures::ivf_search_param_tmp, input.ScanBuckets(200));
                           auto index = input.Create();
                           auto dataset = input.MakeDataset();
                           IVFTestIndex::TestConcurrentAdd(index, dataset, true);
                           if (index->CheckFeature(vsag::SUPPORT_ADD_CONCURRENT)) {
                               IVFTestIndex::TestGeneral(index, dataset, search_param, recall);
                           }
                       });
                   });
}

IVF_PR_DAILY_CASE("IVF Concurrent Add", "[ft][build][concurrent][ivf]", TestIVFConcurrentAdd)
