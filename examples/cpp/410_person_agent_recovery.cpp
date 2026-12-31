// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

// Run "410_person_agent_recovery crash", then "410_person_agent_recovery recover".
// Set OSS_BUCKET, OSS_REGION, OSS_PREFIX, OSS_ACCESS_KEY_ID and OSS_ACCESS_KEY_SECRET.
// Use a fresh private prefix for each demo. OSS_ENDPOINT and OSS_SESSION_TOKEN are optional.

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "vsag/person_agent.h"

namespace {
std::string
required(const char* name) {
    const char* value = std::getenv(name);
    if (value == nullptr || *value == '\0') {
        throw std::invalid_argument(std::string("Set ") + name);
    }
    return value;
}

void
write_memories(vsag::PersonAgent& agent) {
    // Each batch aligns vectors, stable IDs, original text and JSON metadata by row.
    const auto drinks = agent.AddBatch({{0.9F, 0.1F, 0}, {0, 1, 0}},
                                       {"tea", "coffee"},
                                       {"喜欢喝绿茶", "咖啡不加糖"},
                                       {R"({"kind":"drink"})", R"({"kind":"drink"})"});
    const auto foods = agent.AddBatch({{0, 0, 1}, {0, 0.1F, 0.9F}},
                                      {"rice", "noodles"},
                                      {"午餐吃米饭", "晚餐吃面条"},
                                      {R"({"kind":"food"})", R"({"kind":"food"})"});
    std::cout << "Confirmed " << drinks.size() + foods.size() << " rows in two batches\n";

    // Both batches are durable. Wait here to demonstrate a write after snapshot publication.
    agent.WaitForBackground();
    const auto tail = agent.Add({1, 0, 0}, "oolong", "最近喜欢乌龙茶", R"({"kind":"drink"})");
    std::cout << "Confirmed log entry " << tail.id << '\n' << std::flush;
}

void
recover_memories(vsag::PersonAgent& agent) {
    // The first read loads the latest published snapshot and replays its remaining log.
    const auto rows = agent.List();
    std::cout << "Recovered " << rows.size() << " rows\n";
    for (const auto& row : rows) {
        std::cout << row.id << " | " << row.text.value_or("") << " | " << row.metadata << '\n';
    }

    // The best match comes from the log, the next one from the snapshot.
    const auto hits = agent.SearchVector({1, 0, 0}, 2, R"({"kind":"drink"})");
    if (rows.size() != 5 || hits.size() != 2 || hits[0].memory.id != "oolong" ||
        hits[1].memory.id != "tea") {
        throw std::runtime_error(
            "Expected the five demo rows. Check OSS_PREFIX and run write first.");
    }
    for (const auto& hit : hits) {
        std::cout << "Match " << hit.memory.id << " score=" << hit.score << '\n';
    }
}
}  // namespace

int
main(int argc, char** argv) {
    try {
        const std::string mode = argc == 2 ? argv[1] : "";
        if (mode != "write" && mode != "crash" && mode != "recover") {
            std::cout << "Usage: 410_person_agent_recovery write|crash|recover\n";
            return argc == 1 ? EXIT_SUCCESS : EXIT_FAILURE;
        }
        auto prefix = required("OSS_PREFIX");
        if (prefix.back() != '/') {
            prefix += '/';
        }
        const auto* endpoint = std::getenv("OSS_ENDPOINT");
        const vsag::OSSConfig oss{required("OSS_BUCKET"),
                                  required("OSS_REGION"),
                                  prefix + "person-agent-demo",
                                  endpoint != nullptr ? endpoint : ""};
        vsag::PersonAgentOptions options;
        options.model = "demo-3d";
        // Small thresholds make two batches trigger one automatic background snapshot.
        options.segment_events = 2;
        options.compact_after_segments = 2;
        vsag::PersonAgent agent(oss, options);
        if (mode == "recover") {
            recover_memories(agent);
        } else {
            write_memories(agent);
            if (mode == "crash") {
                // Demo only. Skip the destructor and any outstanding index upload.
                std::_Exit(EXIT_SUCCESS);
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
