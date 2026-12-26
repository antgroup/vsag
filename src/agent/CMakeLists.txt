# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

find_package (OpenSSL REQUIRED COMPONENTS Crypto)
find_package (CURL 7.55 REQUIRED)
find_package (Threads REQUIRED)

add_library (vsag_agent SHARED journal.cpp memory_index.cpp oss_store.cpp person_agent.cpp)
add_library (vsag::agent ALIAS vsag_agent)
set_target_properties (vsag_agent PROPERTIES EXPORT_NAME agent CXX_VISIBILITY_PRESET default)
target_link_libraries (vsag_agent
    PUBLIC vsag
    PRIVATE OpenSSL::Crypto CURL::libcurl Threads::Threads nlohmann_json::nlohmann_json coverage_config)
# Invalid vectors must be rejected even in optimized builds.
target_compile_options (vsag_agent PRIVATE -fno-fast-math)
