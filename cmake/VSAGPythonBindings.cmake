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

option (VSAG_ENABLE_NODELETE
        "Keep libvsag_c resident across dlclose (-Wl,-z,nodelete) when supported by the linker"
        ON)

if (NOT ENABLE_PYBINDS)
    return ()
endif ()

# pyvsag loads this library through cffi, so it only needs the C ABI: no Python headers and no
# dependency on the Python version. Only the vsag_* C symbols are exported.
#
# The dependency-free evaluation core (tools/eval) is compiled in as well, so pyvsag.eval measures
# with exactly the code of the eval_performance tool.
include (${PROJECT_SOURCE_DIR}/tools/eval/eval_core_sources.cmake)
add_library (vsag_c SHARED
    $<TARGET_OBJECTS:vsag_objects>
    ${VSAG_EVAL_CORE_SRCS}
    ${VSAG_EVAL_CORE_DIR}/vsag_eval_c_api.cpp)
add_dependencies (vsag_c version)
target_link_libraries (vsag_c PRIVATE vsag_src_common ${VSAG_DEP_LIBS} coverage_config)
vsag_link_openmp_private (vsag_c)
maybe_add_dependencies (vsag_c antlr4 roaring)
if (VSAG_BLAS_BACKEND STREQUAL "openblas")
    maybe_add_dependencies (vsag_c openblas)
elseif (VSAG_BLAS_BACKEND STREQUAL "mkl")
    maybe_add_dependencies (vsag_c mkl)
endif ()
if (APPLE)
    # This also localizes the statically linked libomp's weak C++ symbols in macOS wheels.
    target_link_options (vsag_c PRIVATE
        -Wl,-exported_symbol,_vsag_*)
else ()
    target_link_options (vsag_c PRIVATE
        -static-libgcc
        -Wl,--version-script=${PROJECT_SOURCE_DIR}/cmake/vsag_c.map)
    if (VSAG_ENABLE_NODELETE)
        # Complements RTLD_NODELETE in pyvsag._lib (which also covers macOS dyld and custom
        # PYVSAG_LIBRARY builds): ELF DF_1_NODELETE keeps libvsag_c.so mapped if CPython or
        # another cffi consumer dlcloses the handle before late cyclic GC finalizers or
        # static/TLS runtime destructors finish. Embedders requiring an unloadable library
        # can configure -DVSAG_ENABLE_NODELETE=OFF.
        include (CheckLinkerFlag)
        check_linker_flag (CXX "-Wl,-z,nodelete" VSAG_LINKER_SUPPORTS_Z_NODELETE)
        if (VSAG_LINKER_SUPPORTS_Z_NODELETE)
            target_link_options (vsag_c PRIVATE -Wl,-z,nodelete)
        endif ()
    endif ()
endif ()
