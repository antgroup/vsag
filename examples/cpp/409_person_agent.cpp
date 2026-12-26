// Copyright 2026 the vsag project
// SPDX-License-Identifier: Apache-2.0

#include <iostream>

#include "vsag/person_agent.h"

// Run with a dedicated prefix. Credentials come from the OSS environment variables.
int
main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "Usage: 409_person_agent BUCKET REGION PREFIX\n";
        return 1;
    }
    try {
        const vsag::OSSConfig oss{argv[1], argv[2], argv[3], {}};
        {
            vsag::PersonAgent agent(oss);
            auto rows = agent.AddBatch({{1, 0}, {0, 1}},
                                       {"tea", "rice"},
                                       {"绿茶", "米饭"},
                                       {R"({"kind":"drink"})", R"({"kind":"food"})"});
            std::cout << "Committed " << rows.size() << " memories\n";
        }
        vsag::PersonAgent reader(oss);
        for (const auto& hit : reader.SearchVector({1, 0}, 1, R"({"kind":"drink"})")) {
            std::cout << hit.memory.id << " " << hit.memory.text.value_or("") << " " << hit.score
                      << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
