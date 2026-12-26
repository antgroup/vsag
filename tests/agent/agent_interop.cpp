// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "vsag/person_agent.h"

namespace {

std::vector<float>
vector_for(uint64_t i) {
    std::vector<float> values(67);
    values.at(i) = static_cast<float>(i) + 0.25F;
    values.back() = -0.5F;
    return values;
}

void
write_and_exit(vsag::PersonAgent& agent) {
    std::vector<std::vector<float>> vectors;
    std::vector<std::string> ids;
    std::vector<std::string> texts;
    std::vector<std::string> metadata;
    for (uint64_t i = 0; i < 64; ++i) {
        const auto n = std::to_string(i);
        vectors.push_back(vector_for(i));
        ids.push_back("row-" + n);
        texts.push_back("绿茶 " + n);
        metadata.push_back(R"({"state":{"labels":["茶",true],"n":)" + n + "}}");
    }
    if (agent.AddBatch(vectors, ids, texts, metadata).size() != vectors.size()) {
        throw std::runtime_error("Incomplete batch");
    }
    // Skip the destructor, worker join and any explicit flush.
    std::_Exit(0);
}

void
read_and_extend(vsag::PersonAgent& agent) {
    const auto rows = agent.List();
    if (rows.size() != 65 || rows.front().id != "python" || rows.front().text != "增量" ||
        rows.front().metadata != R"({"source":"python"})" || rows.back().text != "绿茶 0" ||
        agent.SearchVector(vector_for(64), 1).at(0).memory.id != "python" ||
        agent.SearchVector(vector_for(23), 1).at(0).memory.id != "row-23") {
        throw std::runtime_error("Failed to recover the Python snapshot and tail");
    }
    if (!agent.Compact()) {
        throw std::runtime_error("Expected a new checkpoint");
    }
    agent.Add(vector_for(65), "native", "收尾", R"({"source":"cpp"})");
    agent.WaitForBackground();
}

}  // namespace

int
main(int argc, char** argv) {
    try {
        constexpr char loopback[] = "http://127.0.0.1:";
        if (argc != 3 || std::strncmp(argv[1], loopback, sizeof(loopback) - 1) != 0) {
            throw std::invalid_argument("Run through tests/agent/interop.py");
        }
        const vsag::OSSConfig config{"test-bucket", "cn-hangzhou", "interop", argv[1]};
        vsag::PersonAgent agent(config);
        const std::string stage = argv[2];
        if (stage == "write") {
            write_and_exit(agent);
        } else if (stage == "extend") {
            read_and_extend(agent);
        } else {
            throw std::invalid_argument("Unknown stage");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
