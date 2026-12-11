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

"""Reads the metadata footer of a serialized VSAG index file."""

import os

from .._index import _take_json
from .._lib import ffi, lib

__all__ = ["inspect_file"]


def inspect_file(path):
    """Describe the serialized index at ``path`` without rebuilding it.

    Args:
        path: Path of a file written by ``Index.save``.

    Returns:
        A dict with the metadata recorded by the file, including ``index_name``,
        ``build_params`` (a JSON string), ``dim``, ``data_type``, ``metric_type``,
        ``extra_info_size``, ``vsag_version`` and ``metadata_complete``. Fields the file does
        not record are ``None``.

    Raises:
        RuntimeError: If the file is missing or its footer cannot be read.
        ValueError: If the argument is invalid.
    """
    out = ffi.new("char**")
    err = lib.vsag_inspect_index_file(os.fsencode(path), out)
    return _take_json(err, out, "inspect failed")
