# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

find_package (Threads REQUIRED)

if (ENABLE_PERSON_AGENT)
    find_package (OpenSSL REQUIRED COMPONENTS Crypto)
endif ()

# Both frontends share the persistence engine. Only the standalone C++ client
# needs libcurl and OSS signing. Python supplies its own AgentStore callbacks.
add_library (vsag_agent_core OBJECT encoding.cpp journal.cpp memory_index.cpp person_agent.cpp)
set_target_properties (vsag_agent_core PROPERTIES
    POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET default)
target_link_libraries (vsag_agent_core PRIVATE vsag_src_common Threads::Threads coverage_config)
if (ENABLE_PYBINDS AND NOT APPLE)
    # Manylinux and the standalone C archive cannot depend on a system libcrypto.
    # This CC0 header is private to the agent's checksum implementation.
    include (FetchContent)
    set (lonesha256_pin 2ea4379778788a56c471a931f85f5e5a5d5adb82)
    set (lonesha256_urls https://github.com/BareRose/lonesha256/archive/${lonesha256_pin}.tar.gz)
    vsag_resolve_thirdparty_override (LONESHA256 ${lonesha256_pin} lonesha256_urls)
    FetchContent_Declare (lonesha256
        URL ${lonesha256_urls}
        URL_HASH SHA256=9799298915899084417e66c0445395a4b5ea9259dd333c3104818d76b9b4a572
        DOWNLOAD_NO_PROGRESS 1 INACTIVITY_TIMEOUT 5 TIMEOUT 30)
    FetchContent_MakeAvailable (lonesha256)
    target_include_directories (vsag_agent_core SYSTEM PRIVATE ${lonesha256_SOURCE_DIR})
    target_compile_definitions (vsag_agent_core PRIVATE VSAG_AGENT_PORTABLE_SHA256)
elseif (NOT APPLE)
    target_link_libraries (vsag_agent_core PRIVATE OpenSSL::Crypto)
endif ()
# Invalid vectors must be rejected even in optimized builds.
target_compile_options (vsag_agent_core PRIVATE -fno-fast-math)

if (ENABLE_PYBINDS)
    target_sources (vsag_c PRIVATE agent_c_api.cpp)
    target_link_libraries (vsag_c PRIVATE vsag_agent_core)
endif ()

if (NOT ENABLE_PERSON_AGENT)
    return ()
endif ()
find_package (CURL 7.55 REQUIRED)
add_library (vsag_agent SHARED oss_store.cpp)
add_library (vsag::agent ALIAS vsag_agent)
set_target_properties (vsag_agent PROPERTIES EXPORT_NAME agent CXX_VISIBILITY_PRESET default)
target_link_libraries (vsag_agent
    PUBLIC vsag
    PRIVATE vsag_agent_core OpenSSL::Crypto CURL::libcurl coverage_config)
target_compile_options (vsag_agent PRIVATE -fno-fast-math)
