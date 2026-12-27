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

set (name openblas)
set (source_dir ${CMAKE_CURRENT_BINARY_DIR}/${name}/source)
set (install_dir ${CMAKE_CURRENT_BINARY_DIR}/${name}/install)

# Legacy switch kept for backward compatibility: USE_SYSTEM_OPENBLAS=ON keeps
# its previous "try system, fall back to bundled" semantics, i.e. it maps to
# AUTO (not ON) when the new override is empty.
option (USE_SYSTEM_OPENBLAS "(deprecated) Try system OpenBLAS, fall back to bundled" OFF)

vsag_get_system_dep_policy (OPENBLAS _openblas_policy)
if (USE_SYSTEM_OPENBLAS AND "${VSAG_USE_SYSTEM_OPENBLAS}" STREQUAL ""
        AND _openblas_policy STREQUAL "OFF")
    set (_openblas_policy "AUTO")
endif ()

set (_openblas_system_paths
    /usr/lib
    /usr/lib64
    /usr/lib/x86_64-linux-gnu
    /usr/lib/aarch64-linux-gnu
    /usr/local/lib
    /usr/local/lib64
    /opt/homebrew/lib
    /opt/homebrew/opt/openblas/lib
    /usr/local/opt/openblas/lib)
set (_openblas_system_includes
    /usr/include
    /usr/include/openblas
    /usr/include/x86_64-linux-gnu
    /usr/include/aarch64-linux-gnu
    /usr/local/include
    /usr/local/include/openblas
    /opt/homebrew/include
    /opt/homebrew/opt/openblas/include
    /usr/local/opt/openblas/include)

set (OPENBLAS_FOUND FALSE)
set (_openblas_uses_imported_target FALSE)
set (OPENBLAS_INCLUDE_DIRS "")

if (NOT _openblas_policy STREQUAL "OFF")
    # 1) Reuse an existing OpenBLAS::OpenBLAS target if a parent project already
    #    provided one.
    if (TARGET OpenBLAS::OpenBLAS)
        set (OPENBLAS_FOUND TRUE)
        set (_openblas_uses_imported_target TRUE)
        set (BLAS_LIBRARIES OpenBLAS::OpenBLAS)
        message (STATUS "Using pre-existing OpenBLAS::OpenBLAS target")
    endif ()

    # 2) Try find_package(OpenBLAS CONFIG ...) which is what modern OpenBLAS
    #    installs ship.
    if (NOT OPENBLAS_FOUND)
        find_package (OpenBLAS CONFIG QUIET)
        if (TARGET OpenBLAS::OpenBLAS)
            set (OPENBLAS_FOUND TRUE)
            set (_openblas_uses_imported_target TRUE)
            set (BLAS_LIBRARIES OpenBLAS::OpenBLAS)
            message (STATUS "Found OpenBLAS via find_package(OpenBLAS CONFIG)")
        endif ()
    endif ()

    # 3) Fall back to a manual search for libopenblas + cblas.h + lapacke.h.
    #    Search VSAG's known list first, then fall through to CMake's default
    #    paths (including CMAKE_PREFIX_PATH, multiarch dirs, etc.) so users on
    #    less common architectures can point us at a system install.
    if (NOT OPENBLAS_FOUND)
        find_library (OPENBLAS_LIB
            NAMES openblas
            PATHS ${_openblas_system_paths})
        find_path (OPENBLAS_INCLUDE
            NAMES cblas.h
            PATHS ${_openblas_system_includes})
        find_path (LAPACKE_INCLUDE
            NAMES lapacke.h
            PATHS ${_openblas_system_includes})

        if (OPENBLAS_LIB AND OPENBLAS_INCLUDE AND LAPACKE_INCLUDE)
            set (OPENBLAS_FOUND TRUE)
            message (STATUS "Found system OpenBLAS library: ${OPENBLAS_LIB}")
            message (STATUS "Found OpenBLAS include directory: ${OPENBLAS_INCLUDE}")
            message (STATUS "Found LAPACKE include directory: ${LAPACKE_INCLUDE}")

            find_library (LAPACKE_LIB
                NAMES lapacke
                PATHS ${_openblas_system_paths})
            if (LAPACKE_LIB)
                message (STATUS "Found LAPACKE library: ${LAPACKE_LIB}")
            else ()
                message (STATUS
                         "LAPACKE library not found as separate library; "
                         "assuming it is bundled inside OpenBLAS")
            endif ()

            set (OPENBLAS_INCLUDE_DIRS ${OPENBLAS_INCLUDE})
            if (NOT "${OPENBLAS_INCLUDE}" STREQUAL "${LAPACKE_INCLUDE}")
                list (APPEND OPENBLAS_INCLUDE_DIRS ${LAPACKE_INCLUDE})
            endif ()

            set (BLAS_LIBRARIES ${OPENBLAS_LIB})
            if (LAPACKE_LIB)
                list (APPEND BLAS_LIBRARIES ${LAPACKE_LIB})
            endif ()
        endif ()
    endif ()

    # Discovery is done; honour the policy.
    if (NOT OPENBLAS_FOUND AND _openblas_policy STREQUAL "ON")
        message (STATUS "  OPENBLAS_LIB: ${OPENBLAS_LIB}")
        message (STATUS "  OPENBLAS_INCLUDE: ${OPENBLAS_INCLUDE}")
        message (STATUS "  LAPACKE_INCLUDE: ${LAPACKE_INCLUDE}")
        vsag_fail_missing_system_dep (OPENBLAS OpenBLAS OpenBLAS::OpenBLAS)
    endif ()
endif ()

# Clang links LLVM's libomp. Some distributions (e.g. Ubuntu 24.04 libomp-20-dev) install the
# libomp.so development link only under the LLVM prefix, which the linker does not search for a
# bare -lomp, so prefer the copy next to the selected compiler.
set (_vsag_clang_openmp omp)
if (NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    get_filename_component (_vsag_cxx_path "${CMAKE_CXX_COMPILER}" REALPATH)
    get_filename_component (_vsag_cxx_dir "${_vsag_cxx_path}" DIRECTORY)
    find_library (VSAG_CLANG_OPENMP_LIBRARY NAMES omp HINTS "${_vsag_cxx_dir}/../lib")
    if (VSAG_CLANG_OPENMP_LIBRARY)
        set (_vsag_clang_openmp "${VSAG_CLANG_OPENMP_LIBRARY}")
    endif ()
endif ()

if (OPENBLAS_FOUND)
    # Append non-Apple runtime libraries when the system path resolves to raw
    # libraries; the imported CONFIG target already pulls transitive deps in.
    if (NOT _openblas_uses_imported_target AND NOT APPLE)
        list (APPEND BLAS_LIBRARIES gfortran)
        if (CMAKE_CXX_COMPILER_ID MATCHES "Clang")
            list (PREPEND BLAS_LIBRARIES ${_vsag_clang_openmp})
        else ()
            list (PREPEND BLAS_LIBRARIES gomp)
        endif ()
    endif ()

    if (NOT TARGET ${name})
        add_custom_target (${name})
    endif ()
    message (STATUS "Using system OpenBLAS as BLAS backend")
else ()
    set (BLAS_LIBRARIES ${install_dir}/lib/libopenblas.a)
    if (NOT APPLE AND CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        list (PREPEND BLAS_LIBRARIES ${_vsag_clang_openmp})
    elseif (NOT APPLE)
        list (PREPEND BLAS_LIBRARIES gomp)
    endif ()
    set (OPENBLAS_INCLUDE_DIRS ${install_dir}/include)
    message (STATUS "Enable bundled OpenBLAS as BLAS backend")
endif ()

add_library (vsag_openblas_headers INTERFACE)
if (OPENBLAS_INCLUDE_DIRS)
    target_include_directories (vsag_openblas_headers INTERFACE ${OPENBLAS_INCLUDE_DIRS})
endif ()
if (_openblas_uses_imported_target)
    target_link_libraries (vsag_openblas_headers INTERFACE OpenBLAS::OpenBLAS)
endif ()

# Publish BLAS_LIBRARIES in the cache so downstream / superbuild consumers see
# the same variable shape on both BLAS backends (the MKL path does the same).
set (BLAS_LIBRARIES "${BLAS_LIBRARIES}" CACHE STRING
     "Final list of BLAS libraries to link against." FORCE)

if (NOT OPENBLAS_FOUND)
    # Build OpenBLAS from source
    message (STATUS "Building OpenBLAS from source")

    set (openblas_urls
        https://github.com/OpenMathLib/OpenBLAS/releases/download/v0.3.34/OpenBLAS-0.3.34.tar.gz
        https://sourceforge.net/projects/openblas/files/v0.3.34/OpenBLAS-0.3.34.tar.gz/download
    )
    vsag_resolve_thirdparty_override (OPENBLAS v0.3.34 openblas_urls)

    # OpenBLAS build tools (getarch) require strict FP semantics; -Ofast
    # (which implies -ffast-math) breaks CPU detection. Replace with -O2.
    string (REPLACE "-Ofast" "-O2" _openblas_c_flags "${VSAG_THIRDPARTY_C_FLAGS}")
    string (REPLACE "-ffast-math" "" _openblas_c_flags "${_openblas_c_flags}")
    # GCC 15 defaults to GNU C23, where an empty parameter list means that a function takes
    # no arguments. OpenBLAS' f2c-generated LAPACK sources use empty parameter lists with the
    # pre-C23 "unspecified arguments" meaning, so compile the bundled release as GNU C17.
    if (CMAKE_C_COMPILER_ID STREQUAL "GNU" AND CMAKE_C_COMPILER_VERSION VERSION_GREATER_EQUAL 15)
        string (APPEND _openblas_c_flags
                " -std=gnu17 -Wno-error=incompatible-pointer-types")
    endif ()
    string (REPLACE "-Ofast" "-O2" _openblas_cxx_flags "${VSAG_THIRDPARTY_CXX_FLAGS}")
    string (REPLACE "-ffast-math" "" _openblas_cxx_flags "${_openblas_cxx_flags}")
    string (STRIP "${_openblas_c_flags}" _openblas_c_flags)
    string (STRIP "${_openblas_cxx_flags}" _openblas_cxx_flags)

    # The compiler is an absolute path, so the PATH-based ccache shims cannot intercept it.
    set (_openblas_cc_launcher_envs)
    if (ENABLE_CCACHE AND CCACHE_PROGRAM)
        list (APPEND _openblas_cc_launcher_envs "CC=${CCACHE_PROGRAM} ${CMAKE_C_COMPILER}")
    endif ()

    set (_openblas_target_arg)
    if (DEFINED ENV{VSAG_OPENBLAS_TARGET} AND NOT "$ENV{VSAG_OPENBLAS_TARGET}" STREQUAL "")
        string (STRIP "$ENV{VSAG_OPENBLAS_TARGET}" _openblas_target)
        if (NOT _openblas_target MATCHES "^[A-Za-z0-9_]+$")
            message (FATAL_ERROR
                     "VSAG_OPENBLAS_TARGET must contain only letters, digits, or underscores; "
                     "got '$ENV{VSAG_OPENBLAS_TARGET}'.")
        endif ()
        list (APPEND _openblas_target_arg "TARGET=${_openblas_target}")
    endif ()

    ExternalProject_Add (
        ${name}
        URL ${openblas_urls}
        URL_HASH SHA256=cd7e129868320cc2d033afa920e31202dfe0b8066a5b66661900ccc0f197dfed
        DOWNLOAD_NAME OpenBLAS-v0.3.34.tar.gz
        PREFIX ${CMAKE_CURRENT_BINARY_DIR}/${name}
        TMP_DIR ${BUILD_INFO_DIR}
        STAMP_DIR ${BUILD_INFO_DIR}
        DOWNLOAD_DIR ${DOWNLOAD_DIR}
        SOURCE_DIR ${source_dir}
        CONFIGURE_COMMAND ""
        BUILD_COMMAND
            ${common_configure_envs}
            ${_openblas_cc_launcher_envs}
            "CFLAGS=${_openblas_c_flags} -D_DEFAULT_SOURCE -D_GNU_SOURCE"
            "CXXFLAGS=${_openblas_cxx_flags} -D_DEFAULT_SOURCE -D_GNU_SOURCE"
            OMP_NUM_THREADS=1
            PATH=/usr/lib/ccache:$ENV{PATH}
            LD_LIBRARY_PATH=/opt/alibaba-cloud-compiler/lib64/:$ENV{LD_LIBRARY_PATH}
            make USE_THREAD=0 USE_LOCKING=1 ${_openblas_target_arg} DYNAMIC_ARCH=1
                 NOFORTRAN=1 -j${NUM_BUILDING_JOBS}
        INSTALL_COMMAND
            make ${_openblas_target_arg} DYNAMIC_ARCH=1 NOFORTRAN=1 PREFIX=${install_dir}
                 install
        BUILD_IN_SOURCE 1
        LOG_CONFIGURE TRUE
        LOG_BUILD TRUE
        LOG_INSTALL TRUE
        LOG_MERGED_STDOUTERR TRUE
        LOG_OUTPUT_ON_FAILURE TRUE
        DOWNLOAD_NO_PROGRESS 1
        INACTIVITY_TIMEOUT 5
        TIMEOUT 30

        BUILD_BYPRODUCTS
            ${install_dir}/lib/libopenblas.a
    )

    if (NOT APPLE)
        set (OPENBLAS_LIBRARY_DIRS ${install_dir}/lib ${install_dir}/lib64)
    else ()
        set (OPENBLAS_LIBRARY_DIRS ${install_dir}/lib)
    endif ()

    file (GLOB LIB_DIR_EXIST CHECK_DIRECTORIES LIST_DIRECTORIES true ${install_dir}/lib)
    if (LIB_DIR_EXIST)
        file (GLOB LIB_FILES ${install_dir}/lib/lib*.a)
        foreach (lib_file ${LIB_FILES})
            install (FILES ${lib_file}
                     DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
        endforeach ()
    endif ()

    if (NOT APPLE)
        file (GLOB LIB64_DIR_EXIST CHECK_DIRECTORIES LIST_DIRECTORIES true ${install_dir}/lib64)
        if (LIB64_DIR_EXIST)
            file (GLOB LIB64_FILES ${install_dir}/lib64/lib*.a)
            foreach (lib64_file ${LIB64_FILES})
                install (FILES ${lib64_file}
                         DESTINATION ${CMAKE_INSTALL_PREFIX}/lib)
            endforeach ()
        endif ()
    endif ()
else ()
    set (OPENBLAS_LIBRARY_DIRS "")
endif ()
