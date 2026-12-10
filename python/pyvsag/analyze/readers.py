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

"""Dataset readers and writers for the index-diagnosis CLI.

The formats mirror the ones the C++ analysis tools read and write:

* ``npy`` - a single ``numpy`` array (2-D, or 1-D for a single row).
* ``fvecs`` / ``bvecs`` / ``ivecs`` - rows of ``[int32 dim][dim values]``.
* ``vsag_dense`` - ``uint32 rows``, ``uint32 dim``, then ``rows * dim`` values.
  This is the layout ``load_dense_query`` in ``tools/analyze_index`` expects.
* ``vsag_sparse`` - a CSR matrix, the layout ``load_sparse_query`` expects.
* ``vsag_groundtruth`` - ``uint32 rows``, ``uint32 dim``, int32 ids, float32
  distances, the layout ``load_ground_truth`` / ``save_ground_truth`` use in
  ``src/analyzer/sindi_analyzer.cpp``.

All VSAG layouts are little-endian and written as raw structs. Every reader
validates the header and the exact file size, so a truncated or malformed file
fails with a :class:`ValueError` that names the file and the violated invariant
instead of a low-level struct or numpy error.
"""

import os
import struct
from dataclasses import dataclass

import numpy as np

__all__ = [
    "DENSE_LAYOUT",
    "FORMATS",
    "SPARSE_LAYOUT",
    "SparseMatrix",
    "detect_format",
    "dtype_to_codec",
    "read_groundtruth",
    "read_vectors",
    "write_groundtruth",
    "write_vectors",
]

FORMATS = ("npy", "fvecs", "bvecs", "ivecs", "vsag_dense", "vsag_sparse", "vsag_groundtruth")

DENSE_LAYOUT = (
    "uint32 rows, uint32 dim, then rows*dim float32 (or int8) values, all little-endian"
)
SPARSE_LAYOUT = (
    "int64 rows, int64 cols, int64 nnz, int64 indptr[rows+1], int32 indices[nnz], "
    "float32 values[nnz], all little-endian"
)
_GROUNDTRUTH_LAYOUT = (
    "uint32 rows, uint32 dim, int32 ids[rows*dim], float32 distances[rows*dim], all little-endian"
)

_U32_MAX = 2**32 - 1
_I32_MAX = 2**31 - 1
_I32_MIN = -(2**31)

_NPY_MAGIC = b"\x93NUMPY"

# pyvsag dtype -> canonical codec understood by this module.
_CODEC_ALIASES = {
    "float32": ("float32", "fp32", "f32", "float"),
    "float16": ("float16", "fp16", "f16", "half"),
    "bfloat16": ("bfloat16", "bf16", "bfloat"),
    "int8": ("int8", "i8"),
    "sparse": ("sparse",),
}
_DTYPE_TO_CODEC = {
    alias: codec for codec, aliases in _CODEC_ALIASES.items() for alias in aliases
}
CODECS = tuple(_CODEC_ALIASES)

# ``kind`` accepted by :func:`read_vectors` -> canonical format name.
_KIND_ALIASES = {
    "npy": "npy",
    "fvecs": "fvecs",
    "bvecs": "bvecs",
    "ivecs": "ivecs",
    "dense": "vsag_dense",
    "vsag_dense": "vsag_dense",
    "sparse": "vsag_sparse",
    "csr": "vsag_sparse",
    "vsag_sparse": "vsag_sparse",
}

# Codec -> dtype the file must store ("None" means the sparse reader is required).
_CODEC_DTYPE = {
    "float32": np.dtype(np.float32),
    "float16": np.dtype(np.float32),
    "bfloat16": np.dtype(np.float32),
    "int8": np.dtype(np.int8),
}


@dataclass(eq=False)
class SparseMatrix:
    """A CSR matrix as stored by the ``vsag_sparse`` layout.

    Attributes:
        indptr: int64 row offsets with ``rows + 1`` entries, starting at 0 and
            ending at ``nnz``.
        indices: int32 column index of every stored value.
        values: float32 value of every stored entry.
        shape: ``(rows, cols)``.
    """

    indptr: np.ndarray
    indices: np.ndarray
    values: np.ndarray
    shape: tuple

    @property
    def rows(self):
        return self.shape[0]

    @property
    def cols(self):
        return self.shape[1]

    @property
    def nnz(self):
        return int(self.indices.size)

    def __eq__(self, other):
        if not isinstance(other, SparseMatrix):
            return NotImplemented
        return (
            self.shape == other.shape
            and np.array_equal(self.indptr, other.indptr)
            and np.array_equal(self.indices, other.indices)
            and np.array_equal(self.values, other.values)
        )

    def __repr__(self):
        return "SparseMatrix(shape=%r, nnz=%d)" % (self.shape, self.nnz)


def _check_regular_file(path):
    """Raise a clear error when ``path`` is missing or not a regular file."""
    if not os.path.exists(path):
        raise FileNotFoundError("no such file: %s" % (path,))
    if not os.path.isfile(path):
        raise ValueError("%s: not a regular file" % (path,))
    return path


def _fail(path, message):
    raise ValueError("%s: %s" % (path, message))


def _read_header(path, size):
    """Read exactly ``size`` leading bytes, or fail with a truncated-header message."""
    with open(path, "rb") as handle:
        header = handle.read(size)
    if len(header) != size:
        _fail(
            path,
            "truncated header: expected %d bytes, file has %d" % (size, len(header)),
        )
    return header


def _check_header_shape(path, rows, dim, label):
    """Validate a uint32 ``(rows, dim)`` header shared by the dense and ground truth layouts."""
    if rows > _I32_MAX or dim > _I32_MAX:
        _fail(
            path,
            "invalid %s header: negative or oversized shape (%d, %d)" % (label, rows, dim),
        )
    if rows == 0 or dim == 0:
        _fail(path, "invalid %s header: shape (%d, %d) is empty" % (label, rows, dim))


def _fromfile(path, handle, dtype, count, what):
    try:
        array = np.fromfile(handle, dtype=dtype, count=count)
    except (OSError, ValueError) as exc:
        _fail(path, "cannot read %s: %s" % (what, exc))
    if array.size != count:
        _fail(
            path,
            "truncated %s: expected %d elements, read %d" % (what, count, array.size),
        )
    return array


def _sniff_layout(path):
    """Return the set of VSAG layouts whose size exactly matches the file on disk."""
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        header = handle.read(24)
    if header[: len(_NPY_MAGIC)] == _NPY_MAGIC:
        return {"npy"}
    if len(header) < 8:
        _fail(path, "truncated header: file has %d bytes" % (size,))

    candidates = set()
    rows, dim = struct.unpack("<II", header[:8])
    if 0 < rows <= _I32_MAX and 0 < dim <= _I32_MAX:
        elements = rows * dim
        if size == 8 + 4 * elements or size == 8 + elements:
            candidates.add("vsag_dense")
        if size == 8 + 8 * elements:
            candidates.add("vsag_groundtruth")
    if len(header) >= 24:
        rows64, cols64, nnz64 = struct.unpack("<qqq", header[:24])
        if rows64 >= 0 and cols64 >= 0 and nnz64 >= 0:
            if size == 24 + 8 * (rows64 + 1) + 8 * nnz64:
                candidates.add("vsag_sparse")
    return candidates


def detect_format(path):
    """Return the dataset format of ``path``.

    ``.npy``, ``.fvecs``, ``.bvecs``, ``.ivecs``, ``.gt`` and ``.csr`` are trusted
    from the extension. Other files (notably ``.bin``) are sniffed by header and
    exact file size; when the bytes fit more than one layout a :class:`ValueError`
    asks the caller to pass an explicit ``kind`` to :func:`read_vectors`.
    """
    _check_regular_file(path)
    extension = os.path.splitext(path)[1].lower()
    by_extension = {
        ".npy": "npy",
        ".fvecs": "fvecs",
        ".bvecs": "bvecs",
        ".ivecs": "ivecs",
        ".gt": "vsag_groundtruth",
        ".csr": "vsag_sparse",
    }
    if extension in by_extension:
        return by_extension[extension]

    candidates = _sniff_layout(path)
    if len(candidates) == 1:
        return candidates.pop()
    if not candidates:
        _fail(
            path,
            "unrecognized layout: the header and size %d match neither %s nor %s"
            % (os.path.getsize(path), DENSE_LAYOUT, SPARSE_LAYOUT),
        )
    _fail(
        path,
        "ambiguous layout, the file matches %s; pass kind=\"dense\" or kind=\"sparse\""
        % ", ".join(sorted(candidates)),
    )


def dtype_to_codec(dtype):
    """Map a pyvsag dtype string to ``float32``, ``float16``, ``bfloat16``, ``int8`` or ``sparse``."""
    if isinstance(dtype, str):
        codec = _DTYPE_TO_CODEC.get(dtype.strip().lower())
        if codec is not None:
            return codec
    raise ValueError(
        "unknown dtype %r; valid values are %s"
        % (dtype, ", ".join("'%s'" % name for name in CODECS))
    )


def _normalize_kind(path, kind):
    canonical = _KIND_ALIASES.get(str(kind).strip().lower())
    if canonical is None:
        _fail(
            path,
            "unknown kind %r; valid values are %s"
            % (kind, ", ".join("'%s'" % name for name in sorted(_KIND_ALIASES))),
        )
    return canonical


def _read_npy(path):
    try:
        array = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError) as exc:
        _fail(path, "cannot read npy file: %s" % (exc,))
    if not isinstance(array, np.ndarray):
        close = getattr(array, "close", None)
        if close is not None:
            close()
        _fail(path, "npz archives are not supported; expected a single .npy array")
    if array.ndim == 1:
        array = array.reshape(1, array.shape[0])
    if array.ndim != 2:
        _fail(path, "npy array must be 2-dimensional, got %d dimensions" % (array.ndim,))
    if array.shape[0] == 0 or array.shape[1] == 0:
        _fail(path, "npy array is empty: shape %r" % (array.shape,))
    return np.ascontiguousarray(array)


def _read_row_format(path, value_dtype, value_code, label):
    """Read an fvecs/bvecs/ivecs file: fixed-size rows of ``[int32 dim][dim values]``."""
    size = os.path.getsize(path)
    dim = struct.unpack("<i", _read_header(path, 4))[0]
    if dim <= 0:
        _fail(path, "invalid %s header: negative or zero dim %d" % (label, dim))
    stride = 4 + value_dtype.itemsize * dim
    if size < stride or size % stride != 0:
        _fail(
            path,
            "truncated or inconsistent %s payload: file size %d is not a whole number of "
            "%d-byte rows (dim=%d)" % (label, size, stride, dim),
        )
    rows = size // stride
    record = np.dtype([("dim", "<i4"), ("values", value_code, (dim,))])
    with open(path, "rb") as handle:
        records = _fromfile(path, handle, record, rows, "%s rows" % label)
    mismatched = np.nonzero(records["dim"] != dim)[0]
    if mismatched.size:
        row = int(mismatched[0])
        _fail(
            path,
            "inconsistent %s row dimensions: row %d declares dim %d, expected %d"
            % (label, row, int(records["dim"][row]), dim),
        )
    return np.ascontiguousarray(records["values"], dtype=value_dtype)


def _read_vsag_dense(path, target, codec=None):
    """Read a VSAG dense ``.bin`` file; ``target`` is the required on-disk dtype or ``None``."""
    size = os.path.getsize(path)
    rows, dim = struct.unpack("<II", _read_header(path, 8))
    _check_header_shape(path, rows, dim, "dense")
    elements = rows * dim
    if target is not None:
        needed = 8 + elements * target.itemsize
        if size != needed:
            _fail(
                path,
                "dtype mismatch or truncated payload: the %r index dtype requires %s data, so "
                "rows=%d dim=%d needs %d bytes but the file has %d bytes (%s)"
                % (codec, target.name, rows, dim, needed, size, DENSE_LAYOUT),
            )
        file_dtype = target
    elif size == 8 + 4 * elements:
        file_dtype = np.dtype(np.float32)
    elif size == 8 + elements:
        file_dtype = np.dtype(np.int8)
    else:
        _fail(
            path,
            "truncated or oversized dense payload: header declares rows=%d dim=%d needing %d "
            "float32 bytes (%s) but the file has %d bytes"
            % (rows, dim, 8 + 4 * elements, DENSE_LAYOUT, size),
        )
    on_disk = np.dtype("<f4") if file_dtype == np.dtype(np.float32) else np.dtype("i1")
    with open(path, "rb") as handle:
        handle.seek(8)
        array = _fromfile(path, handle, on_disk, elements, "dense payload")
    return np.ascontiguousarray(array.reshape(rows, dim), dtype=file_dtype)


def _read_vsag_sparse(path):
    """Read a CSR matrix stored in the ``vsag_sparse`` layout."""
    size = os.path.getsize(path)
    rows, cols, nnz = struct.unpack("<qqq", _read_header(path, 24))
    if rows < 0 or cols < 0 or nnz < 0:
        _fail(
            path,
            "invalid sparse header: negative rows=%d cols=%d nnz=%d" % (rows, cols, nnz),
        )
    needed = 24 + 8 * (rows + 1) + 8 * nnz
    if size != needed:
        _fail(
            path,
            "truncated or oversized sparse matrix: header declares rows=%d cols=%d nnz=%d "
            "needing %d bytes (%s) but the file has %d bytes"
            % (rows, cols, nnz, needed, SPARSE_LAYOUT, size),
        )
    with open(path, "rb") as handle:
        handle.seek(24)
        indptr = _fromfile(path, handle, "<i8", rows + 1, "sparse indptr")
        indices = _fromfile(path, handle, "<i4", nnz, "sparse indices")
        values = _fromfile(path, handle, "<f4", nnz, "sparse values")
    indptr = np.ascontiguousarray(indptr, dtype=np.int64)
    indices = np.ascontiguousarray(indices, dtype=np.int32)
    values = np.ascontiguousarray(values, dtype=np.float32)

    if indptr[0] != 0:
        _fail(path, "invalid indptr: first entry is %d but must be 0" % (int(indptr[0]),))
    if indptr[-1] != nnz:
        _fail(
            path,
            "invalid indptr: last entry is %d but must equal nnz %d"
            % (int(indptr[-1]), nnz),
        )
    if np.any(np.diff(indptr) < 0):
        _fail(path, "invalid indptr: offsets are not non-decreasing (monotonicity violated)")
    if np.any(indptr < 0) or np.any(indptr > nnz):
        _fail(path, "invalid indptr: offsets must stay within [0, nnz=%d]" % (nnz,))
    if nnz and (np.any(indices < 0) or np.any(indices >= cols)):
        _fail(
            path,
            "invalid CSR column index: indices must satisfy 0 <= index < cols (%d)" % (cols,),
        )
    return SparseMatrix(indptr=indptr, indices=indices, values=values, shape=(rows, cols))


def read_vectors(path, *, kind=None, dtype=None, dim=None):
    """Load a dense or sparse vector dataset from ``path``.

    Args:
        path: dataset file.
        kind: force the format (``"npy"``, ``"fvecs"``, ``"bvecs"``, ``"ivecs"``,
            ``"dense"`` or ``"sparse"``); guessed from :func:`detect_format`
            when omitted.
        dtype: pyvsag index dtype (see :func:`dtype_to_codec`). Dense files must
            store ``float32`` for float indexes and ``int8`` for ``int8``
            indexes; a ``"sparse"`` index dtype requires a CSR file.
        dim: expected dimension of every vector.

    Returns:
        A ``(rows, dim)`` array, or a :class:`SparseMatrix` for sparse datasets.
    """
    _check_regular_file(path)
    format_name = _normalize_kind(path, kind) if kind is not None else detect_format(path)
    if format_name == "vsag_groundtruth":
        _fail(path, "ground truth files are read with read_groundtruth(), not read_vectors()")

    codec = dtype_to_codec(dtype) if dtype is not None else None
    target = _CODEC_DTYPE.get(codec) if codec is not None else None

    if format_name == "vsag_sparse":
        if codec is not None and codec != "sparse":
            _fail(
                path,
                "sparse CSR dataset is not compatible with the %r index dtype" % (codec,),
            )
        matrix = _read_vsag_sparse(path)
        if dim is not None and matrix.shape[1] != int(dim):
            _fail(
                path,
                "dim mismatch: file stores %d columns, expected %d"
                % (matrix.shape[1], int(dim)),
            )
        return matrix
    if codec == "sparse":
        _fail(path, "sparse index dtype requires a .csr file, got the %s format" % (format_name,))

    if format_name == "npy":
        array = _read_npy(path)
    elif format_name == "fvecs":
        array = _read_row_format(path, np.dtype(np.float32), "<f4", "fvecs")
    elif format_name == "bvecs":
        array = _read_row_format(path, np.dtype(np.uint8), "u1", "bvecs")
    elif format_name == "ivecs":
        array = _read_row_format(path, np.dtype(np.int32), "<i4", "ivecs")
    elif format_name == "vsag_dense":
        array = _read_vsag_dense(path, target, codec)
    else:  # pragma: no cover - detect_format/_normalize_kind only return known formats
        _fail(path, "unsupported format %r" % (format_name,))

    if target is not None and array.dtype != target:
        _fail(
            path,
            "dtype mismatch: file stores %s but the %r index dtype needs %s"
            % (array.dtype.name, codec, target.name),
        )
    if dim is not None and array.shape[1] != int(dim):
        _fail(
            path,
            "dim mismatch: file stores %d-dimensional vectors, expected %d"
            % (array.shape[1], int(dim)),
        )
    return array


def read_groundtruth(path):
    """Read a VSAG ground truth file and return ``(ids int64, distances float32)``.

    Both arrays have shape ``(rows, k)`` where ``rows`` is the number of queries
    and ``k`` the number of neighbours stored per query.
    """
    _check_regular_file(path)
    size = os.path.getsize(path)
    rows, dim = struct.unpack("<II", _read_header(path, 8))
    _check_header_shape(path, rows, dim, "ground truth")
    total = rows * dim
    needed = 8 + 8 * total
    if size != needed:
        _fail(
            path,
            "truncated or oversized ground truth payload: header declares rows=%d dim=%d "
            "needing %d bytes (%s) but the file has %d bytes"
            % (rows, dim, needed, _GROUNDTRUTH_LAYOUT, size),
        )
    with open(path, "rb") as handle:
        handle.seek(8)
        ids = _fromfile(path, handle, "<i4", total, "ground truth ids")
        distances = _fromfile(path, handle, "<f4", total, "ground truth distances")
    return (
        np.ascontiguousarray(ids.astype(np.int64).reshape(rows, dim)),
        np.ascontiguousarray(distances.reshape(rows, dim), dtype=np.float32),
    )


def _shape_for_write(path, array, name):
    array = np.asarray(array)
    if array.ndim != 2:
        _fail(path, "%s must be a 2-dimensional array, got %d dimensions" % (name, array.ndim))
    if array.shape[0] == 0 or array.shape[1] == 0:
        _fail(path, "%s shape %r is empty" % (name, array.shape))
    if array.shape[0] > _U32_MAX or array.shape[1] > _U32_MAX:
        _fail(path, "%s shape %r exceeds the uint32 file header" % (name, array.shape))
    return array


def write_groundtruth(path, ids, distances):
    """Write ``(ids, distances)`` in the VSAG ground truth layout ``[rows][dim][ids][distances]``."""
    id_array = _shape_for_write(path, ids, "ids")
    distance_array = _shape_for_write(path, distances, "distances")
    if id_array.shape != distance_array.shape:
        _fail(
            path,
            "ids shape %r and distances shape %r differ"
            % (id_array.shape, distance_array.shape),
        )
    if id_array.dtype.kind not in "iu":
        _fail(path, "ids must be integers, got dtype %s" % (id_array.dtype.name,))
    if id_array.size and (int(id_array.min()) < _I32_MIN or int(id_array.max()) > _I32_MAX):
        _fail(path, "ids must fit in int32, the ground truth layout stores int32 ids")
    try:
        distances32 = np.ascontiguousarray(distance_array, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        _fail(path, "distances must be numeric: %s" % (exc,))
    rows, dim = id_array.shape
    with open(path, "wb") as handle:
        handle.write(struct.pack("<II", rows, dim))
        np.ascontiguousarray(id_array, dtype="<i4").tofile(handle)
        distances32.astype("<f4", copy=False).tofile(handle)


def write_vectors(path, vectors, *, dtype="float32"):
    """Write ``vectors`` in the VSAG dense ``.bin`` layout for ``float32`` or ``int8`` data."""
    codec = dtype_to_codec(dtype)
    if codec == "sparse":
        _fail(path, "sparse data must be stored as CSR; write_vectors only writes dense vectors")
    if codec not in ("float32", "int8"):
        _fail(
            path,
            "write_vectors supports dtype 'float32' or 'int8', got %r" % (dtype,),
        )
    array = _shape_for_write(path, vectors, "vectors")
    rows, dim = array.shape
    if codec == "int8":
        if array.dtype.kind not in "iuf":
            _fail(path, "vectors must be numeric to write int8 data, got %s" % (array.dtype.name,))
        if array.size:
            if np.any(array != np.rint(array)):
                _fail(path, "vectors are not integral and cannot be written as int8 without loss")
            if int(array.min()) < -128 or int(array.max()) > 127:
                _fail(path, "vectors do not fit in int8")
        payload = np.ascontiguousarray(array, dtype=np.int8)
    else:
        if array.dtype.kind not in "iuf":
            _fail(path, "vectors must be numeric, got dtype %s" % (array.dtype.name,))
        payload = np.ascontiguousarray(array, dtype=np.float32)
    with open(path, "wb") as handle:
        handle.write(struct.pack("<II", rows, dim))
        payload.astype("<f4" if codec == "float32" else "i1", copy=False).tofile(handle)
