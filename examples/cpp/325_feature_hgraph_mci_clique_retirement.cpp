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

#include <vsag/filter.h>
#include <vsag/vsag.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int64_t kDim = 160;
constexpr int64_t kSnapshotRows = 152;
constexpr const char* kParameters = R"({
    "dtype": "float32", "metric_type": "l2", "dim": 160,
    "index_param": {
        "use_mci": true, "mci_knng_source": "hgraph", "mci_mcs": 160,
        "base_quantization_type": "fp32", "max_degree": 48, "ef_construction": 200,
        "mci_single_add_degree": 98, "mci_incremental_clique_max": 50,
        "mci_clique_retirement_interval": 1
    }
})";

// One-hot vectors keep the example deterministic. Each distinct pair has squared L2 distance 2.
std::array<float, kDim>
vector_for(int64_t id) {
    std::array<float, kDim> values{};
    values.at(id) = 1.0F;
    return values;
}

void
add_one(const vsag::IndexPtr& index, int64_t id) {
    auto values = vector_for(id);
    auto row = vsag::Dataset::Make();
    row->NumElements(1)->Dim(kDim)->Ids(&id)->Float32Vectors(values.data())->Owner(false);
    auto added = index->Add(row);
    if (!added) {
        throw std::runtime_error(added.error().message);
    }
    if (!added.value().empty()) {
        throw std::runtime_error("Add rejected ID " + std::to_string(id));
    }
}

class EveryEighth : public vsag::Filter {
public:
    explicit EveryEighth(int64_t total) : total_(total) {
        for (int64_t id = 0; id < total; id += 8) {
            ids_.push_back(id);
        }
    }

    bool
    CheckValid(int64_t id) const override {
        return id >= 0 && id < total_ && id % 8 == 0;
    }

    float
    ValidRatio() const override {
        return static_cast<float>(ids_.size()) / static_cast<float>(total_);
    }

    void
    GetValidIds(const int64_t** ids, int64_t& count) const override {
        *ids = ids_.data();
        count = static_cast<int64_t>(ids_.size());
    }

private:
    int64_t total_;
    std::vector<int64_t> ids_;
};

vsag::IndexPtr
create_index(vsag::Engine& engine) {
    auto created = engine.CreateIndex("hgraph", kParameters);
    if (!created) {
        throw std::runtime_error(created.error().message);
    }
    return created.value();
}

}  // namespace

int
main() try {
    vsag::init();
    vsag::Resource resources;
    vsag::Engine engine(&resources);
    auto index = create_index(engine);
    for (int64_t id = 0; id < kSnapshotRows; ++id) {
        add_one(index, id);
    }

    // Each Add has retired eligible cliques. Serialize compacts the two live CSR maps.
    std::stringstream snapshot(std::ios::in | std::ios::out | std::ios::binary);
    auto saved = index->Serialize(snapshot);
    if (!saved) {
        throw std::runtime_error(saved.error().message);
    }
    index.reset();
    auto restored = create_index(engine);
    snapshot.seekg(0);
    auto loaded = restored->Deserialize(snapshot);
    if (!loaded) {
        throw std::runtime_error(loaded.error().message);
    }
    if (restored->GetNumElements() != kSnapshotRows) {
        throw std::runtime_error("unexpected number of rows in the snapshot");
    }
    add_one(restored, kSnapshotRows);

    auto query_values = vector_for(kSnapshotRows);
    auto query = vsag::Dataset::Make();
    query->NumElements(1)->Dim(kDim)->Float32Vectors(query_values.data())->Owner(false);
    auto filter = std::make_shared<EveryEighth>(restored->GetNumElements());
    const std::string search = R"({"hgraph":{"ef_search":32,"use_mci":true,
        "use_hybrid_traversal":false,"hgraph_valid_ratio_threshold":1.0,
        "brute_force_threshold":0.0,"mci_seed_ratio":4.0}})";
    auto result = restored->KnnSearch(query, 1, search, filter);
    if (!result) {
        throw std::runtime_error(result.error().message);
    }
    if (result.value()->GetDim() != 1 || result.value()->GetIds()[0] != kSnapshotRows) {
        throw std::runtime_error("expected the row added after restoring the snapshot");
    }
    std::cout << "Restored " << kSnapshotRows << " rows and added ID " << kSnapshotRows
              << ". Filtered nearest ID = " << result.value()->GetIds()[0] << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
