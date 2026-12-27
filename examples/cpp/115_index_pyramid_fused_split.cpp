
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

#include <unistd.h>
#include <vsag/vsag.h>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
constexpr int64_t K_DIM = 64;
constexpr int64_t K_COUNT = 2048;
constexpr int64_t K_QUERIES = 16;
constexpr int64_t K_TOP_K = 10;

template <typename T>
T
checked(tl::expected<T, vsag::Error> result) {
    if (!result) {
        throw std::runtime_error(result.error().message);
    }
    if constexpr (!std::is_void_v<T>) {
        return std::move(result).value();
    }
}

struct TempDirectory {
    std::string path = (std::filesystem::temp_directory_path() / "vsag-fused-XXXXXX").string();

    TempDirectory() {
        if (::mkdtemp(path.data()) == nullptr) {
            throw std::runtime_error("Could not create temporary directory for supplement codes");
        }
    }

    ~TempDirectory() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

vsag::IndexPtr
load(const nlohmann::json& config, std::stringstream& snapshot) {
    auto index = checked(vsag::Factory::CreateIndex("pyramid", config.dump()));
    snapshot.clear();
    snapshot.seekg(0);
    checked(index->Deserialize(snapshot));
    const auto stats = nlohmann::json::parse(index->GetStats());
    const auto& root = stats.at("root_graphs").at("default");
    if (root.at("rabitq_fused_layout") != "external_supplement" ||
        index->GetNumElements() != K_COUNT) {
        throw std::runtime_error("Loaded index has an unexpected layout or vector count");
    }
    return index;
}
}  // namespace

int
main() try {
    vsag::init();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    std::vector<float> vectors((K_COUNT + K_QUERIES) * K_DIM);
    for (auto& value : vectors) {
        value = uniform(rng);
    }
    std::vector<int64_t> ids(K_COUNT);
    std::iota(ids.begin(), ids.end(), int64_t{1000});
    std::vector<std::string> paths(K_COUNT, "catalog");
    auto base = vsag::Dataset::Make()
                    ->NumElements(K_COUNT)
                    ->Dim(K_DIM)
                    ->Float32Vectors(vectors.data())
                    ->Ids(ids.data())
                    ->Paths(paths.data())
                    ->Owner(false);

    const auto config = nlohmann::json::parse(R"({
        "dtype": "float32", "metric_type": "l2", "dim": 64,
        "index_param": {
            "graph_type": "pipnn", "root_graph_type": "multi_layer",
            "graph_storage_type": "flat", "max_degree": 65, "no_build_levels": [1],
            "index_min_size": 8, "build_thread_count": 4,
            "base_io_type": "block_memory_io", "use_reorder": true,
            "base_quantization_type": "rabitq", "precise_quantization_type": "rabitq",
            "rabitq_bits_per_dim_base": 3, "rabitq_bits_per_dim_precise": 5,
            "rabitq_bits_per_dim_query": 32, "rabitq_use_fht": true,
            "rabitq_fused_datacell": true, "rabitq_fused_layout": "external_supplement"
        }
    })");
    std::stringstream snapshot(std::ios::in | std::ios::out | std::ios::binary);
    {
        auto index = checked(vsag::Factory::CreateIndex("pyramid", config.dump()));
        if (!checked(index->Build(base)).empty()) {
            throw std::runtime_error("Build returned rejected IDs");
        }
        checked(index->Serialize(snapshot));
    }

    // Both loads start from the same snapshot. Only the 5-bit supplement changes backend.
    TempDirectory temp;
    const auto backing = std::filesystem::path(temp.path) / "supplement.codes";
    auto disk_config = config;
    disk_config["index_param"]["base_supplement_io_type"] = "async_io";
    disk_config["index_param"]["base_supplement_file_path"] = backing.string();
    auto memory = load(config, snapshot);
    auto disk = load(disk_config, snapshot);
    if (std::filesystem::file_size(backing) == 0) {
        throw std::runtime_error("Disk supplement file is empty");
    }

    const std::string search = R"({"pyramid":{"ef_search":128,"rabitq_one_bit_search":true}})";
    for (int64_t i = 0; i < K_QUERIES; ++i) {
        // Omitting query paths searches the fused root graph.
        auto query = vsag::Dataset::Make()
                         ->NumElements(1)
                         ->Dim(K_DIM)
                         ->Float32Vectors(vectors.data() + (K_COUNT + i) * K_DIM)
                         ->Owner(false);
        auto ram_result = checked(memory->KnnSearch(query, K_TOP_K, search));
        auto disk_result = checked(disk->KnnSearch(query, K_TOP_K, search));
        if (ram_result->GetDim() != K_TOP_K || disk_result->GetDim() != K_TOP_K) {
            throw std::runtime_error("Expected ten neighbors for query " + std::to_string(i));
        }
        for (int64_t rank = 0; rank < K_TOP_K; ++rank) {
            if (ram_result->GetIds()[rank] != disk_result->GetIds()[rank] ||
                !std::isfinite(ram_result->GetDistances()[rank]) ||
                ram_result->GetDistances()[rank] != disk_result->GetDistances()[rank]) {
                throw std::runtime_error("Results differ for query " + std::to_string(i) +
                                         " at rank " + std::to_string(rank + 1));
            }
        }
    }
    std::cout << "Verified external_supplement on both loads and identical top-10 IDs and "
                 "distances for "
              << K_QUERIES << " queries.\n";
    return EXIT_SUCCESS;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return EXIT_FAILURE;
}
