// Copyright 2024-present the vsag project
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

#include <cstdint>
#include <fstream>
#include <iostream>

#include "vsag/dataset.h"
#include "vsag/vsag.h"

// Companion to test_package.js. Link against the same VSAG revision as the addon.
int
main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: persistence <node-input> <cpp-output>\n";
        return 1;
    }
    constexpr int64_t large = (int64_t{1} << 53) + 1;
    const auto config = R"({"dtype":"float32","metric_type":"l2","dim":4,
        "index_param":{"base_quantization_type":"fp32","max_degree":16,"ef_construction":50}})";
    float vectors[] = {1, 2, 3, 4, 4, 3, 2, 1};
    std::ifstream input(argv[1], std::ios::binary);
    auto imported = vsag::Factory::CreateIndex("hgraph", config);
    if (not input or not imported.has_value() or
        not imported.value()->Deserialize(input).has_value()) {
        std::cerr << "Failed to load the Node.js index\n";
        return 1;
    }
    auto query = vsag::Dataset::Make();
    query->Owner(false)->Dim(4)->NumElements(1)->Float32Vectors(vectors);
    auto result = imported.value()->KnnSearch(query, 2, R"({"hgraph":{"ef_search":50}})");
    if (not result.has_value() or result.value()->GetDim() != 2 or
        result.value()->GetIds()[0] != large or result.value()->GetIds()[1] != 10 or
        result.value()->GetDistances()[0] != 0 or result.value()->GetDistances()[1] != 20) {
        std::cerr << "Unexpected C++ search result for the Node.js index\n";
        return 1;
    }

    // Swap labels to make the reverse direction independent of the imported snapshot.
    int64_t ids[] = {10, large};
    auto data = vsag::Dataset::Make();
    data->Owner(false)->Dim(4)->NumElements(2)->Ids(ids)->Float32Vectors(vectors);
    auto fresh = vsag::Factory::CreateIndex("hgraph", config);
    if (not fresh.has_value()) {
        std::cerr << fresh.error().message << '\n';
        return 1;
    }
    auto built = fresh.value()->Build(data);
    if (not built.has_value() or not built.value().empty()) {
        std::cerr << "Failed to build the C++ index\n";
        return 1;
    }
    std::ofstream output(argv[2], std::ios::binary);
    if (not output or not fresh.value()->Serialize(output).has_value()) {
        std::cerr << "Failed to serialize the C++ index\n";
        return 1;
    }
    output.close();
    return output.fail() ? 1 : 0;
}
