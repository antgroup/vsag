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

"""Loads libvsag_c through cffi (ABI mode) using the public C header."""

import os
import re
import sys
import threading

import cffi

_PKG_DIR = os.path.dirname(os.path.realpath(__file__))
_HEADER_NAME = "vsag_c_api.h"
EXPECTED_C_API_VERSION = 3
# Mirrors VSAG_FILE_IO_PREFIX in the C header: the C ABI reports file-I/O failures
# through a message prefix (not a dedicated error code), so the Python side routes
# them to OSError by matching this exact prefix ("file I/O: ").
FILE_IO_PREFIX = "file I/O: "


def _find_header():
    candidates = [
        os.path.join(_PKG_DIR, "_" + _HEADER_NAME),
        os.path.join(_PKG_DIR, "..", "..", "include", "vsag", _HEADER_NAME),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise ImportError("pyvsag cannot find the C API header " + _HEADER_NAME)


def _find_library():
    override = os.environ.get("PYVSAG_LIBRARY")
    if override:
        return override
    suffix = "dylib" if sys.platform == "darwin" else "so"
    path = os.path.join(_PKG_DIR, "libvsag_c." + suffix)
    if os.path.exists(path):
        return path
    raise ImportError(
        "pyvsag cannot find libvsag_c; set PYVSAG_LIBRARY to its path when running from a "
        "source tree"
    )


def _cdef_from_header(path):
    with open(path, encoding="utf-8") as header:
        text = header.read()
    # The C++ guards around extern "C" are not valid cdef input.
    text = re.sub(r"#ifdef __cplusplus.*?#endif", "", text, flags=re.DOTALL)
    # cffi understands integer #define constants but not other preprocessor lines.
    lines = [
        line
        for line in text.splitlines()
        if not line.startswith("#") or re.match(r"#define\s+\w+\s+-?\d+\s*$", line)
    ]
    return "\n".join(lines)


ffi = cffi.FFI()
ffi.cdef(_cdef_from_header(_find_header()))
_LIBRARY_PATH = _find_library()
_handle = None
_load_lock = threading.Lock()


def _load():
    """Open libvsag_c on first use and check its C API version."""
    global _handle
    if _handle is not None:
        return _handle
    with _load_lock:
        if _handle is None:
            # Keep libvsag_c mapped across interpreter shutdown so late cyclic ffi.gc
            # finalizers (which CPython runs after clearing module globals) never jump into
            # unmapped code. Python index teardown runs on the caller/GC thread (not a native
            # pool worker), so ~DefaultThreadPool() joins its workers synchronously; if native
            # code ever drops a shared DefaultThreadPool from inside a worker task, its
            # DeferredWorkerReaper static destructor flushes deferred joins before DSO unload
            # while RTLD_NODELETE / ELF DF_1_NODELETE (-Wl,-z,nodelete) keeps libvsag_c
            # resident across interpreter shutdown (covering glibc/musl/dyld and PYVSAG_LIBRARY).
            flags = getattr(ffi, "RTLD_LAZY", 0) | getattr(ffi, "RTLD_NODELETE", 0)
            handle = ffi.dlopen(_LIBRARY_PATH, flags)
            version = handle.vsag_c_api_version()
            if version != EXPECTED_C_API_VERSION:
                raise ImportError(
                    "pyvsag is incompatible with the loaded libvsag_c "
                    "(C API version %d, expected %d)" % (version, EXPECTED_C_API_VERSION)
                )
            _handle = handle
    return _handle


class _LazyLibrary:
    """The cffi library object, opened on first attribute access.

    libvsag_c prints its start-up banner while it is loaded. Deferring the load keeps
    ``import pyvsag`` silent, so a caller such as ``pyvsag-analyze-index`` can route native
    output before the library starts. Looked-up attributes are cached on the proxy.
    """

    def __getattr__(self, name):
        value = getattr(_load(), name)
        setattr(self, name, value)
        return value


lib = _LazyLibrary()
