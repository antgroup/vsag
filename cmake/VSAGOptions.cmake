# Copyright 2024-present the vsag project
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

include_guard (GLOBAL)

# Build options.
option (ENABLE_JEMALLOC "Whether to link jemalloc to all executables" OFF)
option (ENABLE_ASAN "Whether to turn AddressSanitizer ON or OFF" OFF)
option (ENABLE_COVERAGE "Whether to turn unit test coverage ON or OFF" OFF)
option (ENABLE_FUZZ_TEST "Whether to turn Fuzz Test ON or OFF" OFF)
option (ENABLE_WERROR "Whether to error on warnings" ON)
option (ENABLE_TSAN "Whether to turn Thread Sanitizer ON or OFF" OFF)
option (ENABLE_FRAME_POINTER "Whether to build with -fno-omit-frame-pointer" ON)
option (ENABLE_THIN_LTO "Whether to build with thin lto -flto=thin" OFF)
option (ENABLE_CCACHE "Whether to enable ccache" OFF)
option (ENABLE_INTEL_MKL "Enable intel-mkl (x86 platform only)" OFF)
option (ENABLE_CXX11_ABI "Use CXX11 ABI" ON)
option (ENABLE_LIBCXX "Use libc++ instead of libstdc++" OFF)
option (ENABLE_TOOLS "Whether compile vsag tools" OFF)
option (ENABLE_EXAMPLES "Whether compile examples" OFF)
option (ENABLE_TESTS "Whether compile vsag tests" OFF)
option (ENABLE_PYBINDS "Whether compile Python bindings" OFF)
option (ENABLE_NODE_BINDS "Whether compile Node.js bindings" OFF)
option (ENABLE_PERSON_AGENT "Build the optional C++ OSS personal memory library" OFF)
option (ENABLE_CUDA "Whether to build the optional CUDA backend (requires an NVIDIA toolkit)" OFF)
# SASS for each entry, PTX only for the newest so a later device can JIT from it.
set (VSAG_CUDA_ARCHITECTURES "75-real;80-real;86-real;89-real;90" CACHE STRING
     "CUDA architectures to generate code for when ENABLE_CUDA is ON")
option (ENABLE_LIBAIO "Whether to enable libaio support" ON)
option (ENABLE_LIBURING "Whether to enable liburing support" OFF)
option (ENABLE_SOVERSION "Whether to set SO version on the shared library" ON)
option (DISABLE_SSE_FORCE "Force disable sse and higher instructions" OFF)
option (DISABLE_AVX_FORCE "Force disable avx and higher instructions" OFF)
option (DISABLE_AVX2_FORCE "Force disable avx2 and higher instructions" OFF)
option (DISABLE_AVX512_FORCE "Force disable avx512 instructions" OFF)
option (DISABLE_AVX512VPOPCNTDQ_FORCE "Force disable avx512vpopcntdq instructions" OFF)
option (DISABLE_AMX_FORCE "Force disable Intel AMX instructions" OFF)
option (DISABLE_NEON_FORCE "Force disable neon instructions" OFF)
option (DISABLE_SVE_FORCE "Force disable sve instructions" OFF)

# Zero leaves scheduling to the build tool's global --parallel limit.
set (VSAG_DATACELL_COMPILE_JOBS "0" CACHE STRING
     "Shared Ninja compile limit for datacell and RaBitQ factories; 0 inherits global parallelism.")
if (NOT "${VSAG_DATACELL_COMPILE_JOBS}" MATCHES "^(0|[1-9][0-9]*)$")
    message (FATAL_ERROR "VSAG_DATACELL_COMPILE_JOBS must be 0 or a positive integer")
endif ()
if (NOT VSAG_DATACELL_COMPILE_JOBS STREQUAL "0" AND NOT CMAKE_GENERATOR MATCHES "Ninja")
    message (FATAL_ERROR "VSAG_DATACELL_COMPILE_JOBS requires Ninja; use 0 and global --parallel for other generators")
endif ()

set (NUM_BUILDING_JOBS "4" CACHE STRING "Default compilation parallelism for third-party builds.")
set (BUILD_INFO_DIR "${CMAKE_BINARY_DIR}/.vsag-build-info" CACHE PATH "Metadata directory for ExternalProject state.")
set (DOWNLOAD_DIR "${CMAKE_BINARY_DIR}/.vsag-downloads" CACHE PATH "Download cache directory for ExternalProject archives.")
set (BUILDING_PATH "" CACHE STRING "Optional PATH prefix for third-party build tools.")

# Policy for resolving third-party dependencies from the host system instead of
# building bundled copies.
#   AUTO (default) - use a system / pre-existing copy when one is found, fall back
#                    to the bundled build otherwise.
#   ON             - require a system copy; fail configuration if none is found.
#   OFF            - always build the bundled copy, ignoring system packages.
# Per-dependency overrides (e.g. VSAG_USE_SYSTEM_OPENBLAS) take precedence when
# set to a non-empty value; otherwise they inherit VSAG_USE_SYSTEM_DEPS.
set (VSAG_USE_SYSTEM_DEPS "AUTO" CACHE STRING
     "Policy for system third-party dependencies: AUTO, ON, or OFF.")
set_property (CACHE VSAG_USE_SYSTEM_DEPS PROPERTY STRINGS AUTO ON OFF)

set (VSAG_USE_SYSTEM_OPENBLAS "" CACHE STRING
     "Override VSAG_USE_SYSTEM_DEPS for OpenBLAS: AUTO, ON, OFF, or empty to inherit.")
set_property (CACHE VSAG_USE_SYSTEM_OPENBLAS PROPERTY STRINGS "" AUTO ON OFF)

set (VSAG_USE_SYSTEM_FMT "" CACHE STRING
     "Override VSAG_USE_SYSTEM_DEPS for fmt: AUTO, ON, OFF, or empty to inherit.")
set_property (CACHE VSAG_USE_SYSTEM_FMT PROPERTY STRINGS "" AUTO ON OFF)

set (_default_aclocal_path "")
if (DEFINED ENV{ACLOCAL_PATH} AND NOT "$ENV{ACLOCAL_PATH}" STREQUAL "")
    set (_default_aclocal_path "$ENV{ACLOCAL_PATH}")
endif ()
set (ACLOCAL_PATH "${_default_aclocal_path}" CACHE STRING "Optional ACLOCAL_PATH for third-party builds.")
unset (_default_aclocal_path)

file (MAKE_DIRECTORY "${BUILD_INFO_DIR}")
file (MAKE_DIRECTORY "${DOWNLOAD_DIR}")
