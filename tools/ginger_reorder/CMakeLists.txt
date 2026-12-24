# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Adapted from the static dependency setup in google/ginger python/CMakeLists.txt.
cmake_minimum_required(VERSION 3.24)
project(vsag_ginger_reorder LANGUAGES C CXX)

set(GINGER_SOURCE_DIR "" CACHE PATH "Path to a google/ginger checkout")
if(NOT EXISTS "${GINGER_SOURCE_DIR}/ginger/reordering/recursive_graph_partitioning.h")
    message(FATAL_ERROR "Set GINGER_SOURCE_DIR to the root of a google/ginger checkout")
endif()

# Keep Ginger and its static dependencies private to this library.
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)
set(BUILD_SHARED_LIBS OFF)
set(FETCHCONTENT_TRY_FIND_PACKAGE_MODE NEVER)
option(GINGER_ENABLE_MARCH_NATIVE "Tune Ginger for the build host" OFF)
set(GINGER_BUILD_TESTING OFF)
set(GINGER_BUILD_EXAMPLES OFF)
set(GINGER_BUILD_BENCHMARKS OFF)
add_subdirectory("${GINGER_SOURCE_DIR}" ginger EXCLUDE_FROM_ALL)

add_library(rgp SHARED rgp.cpp)
target_link_libraries(rgp PRIVATE ginger::ginger)
target_compile_options(rgp PRIVATE -funsigned-char)
if(GINGER_ENABLE_MARCH_NATIVE)
    target_compile_options(rgp PRIVATE -march=native)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(exports "${CMAKE_CURRENT_BINARY_DIR}/rgp.map")
    file(WRITE "${exports}" "{ global: vsag_ginger_rgp; local: *; };\n")
    target_link_options(rgp PRIVATE "LINKER:--exclude-libs,ALL" "LINKER:--version-script=${exports}" "LINKER:-z,defs")
endif()
