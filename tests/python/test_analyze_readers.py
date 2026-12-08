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

"""Tests for pyvsag.analyze.readers, the dataset layer of the index-diagnosis CLI."""

import re
import struct

import numpy as np
import pytest

from pyvsag.analyze import readers
from pyvsag.analyze.readers import (
    DENSE_LAYOUT,
    SPARSE_LAYOUT,
    SparseMatrix,
    detect_format,
    dtype_to_codec,
    read_groundtruth,
    read_vectors,
    write_groundtruth,
    write_vectors,
)

DIM = 4
VECTORS = np.arange(20, dtype=np.float32).reshape(5, DIM) / 10.0
INT8_VECTORS = np.array([[1, -2, 3, 0], [-4, 5, -6, 7], [8, 9, -10, 11]], dtype=np.int8)
IDS = np.array([[10, 11, 12], [20, 21, 22]], dtype=np.int64)
DISTANCES = np.array([[0.5, 0.25, 0.125], [1.5, 1.25, 1.125]], dtype=np.float32)

SPARSE_ROW_COUNT = 3
SPARSE_COL_COUNT = 4
SPARSE_INDPTR = np.array([0, 2, 3, 5], dtype=np.int64)
SPARSE_INDICES = np.array([0, 2, 1, 0, 2], dtype=np.int32)
SPARSE_VALUES = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)


def _row_bytes(array, code):
    """Serialize rows as ``[int32 dim][dim values]``."""
    return b"".join(
        struct.pack("<i", row.size) + np.ascontiguousarray(row, dtype=code).tobytes()
        for row in array
    )


def _sparse_bytes(indptr, indices, values, *, rows=SPARSE_ROW_COUNT, cols=SPARSE_COL_COUNT,
                  nnz=None):
    """Serialize a CSR matrix in the VSAG sparse layout, header values overridable."""
    nnz = len(indices) if nnz is None else nnz
    return b"".join(
        [
            struct.pack("<qqq", rows, cols, nnz),
            np.ascontiguousarray(indptr, dtype="<i8").tobytes(),
            np.ascontiguousarray(indices, dtype="<i4").tobytes(),
            np.ascontiguousarray(values, dtype="<f4").tobytes(),
        ]
    )


def _write_valid_sparse(path):
    path.write_bytes(_sparse_bytes(SPARSE_INDPTR, SPARSE_INDICES, SPARSE_VALUES))
    return path


def _expect_value_error(path, pattern, function=read_vectors):
    with pytest.raises(ValueError) as info:
        function(str(path))
    message = str(info.value)
    assert str(path) in message, message
    assert re.search(pattern, message), message
    return message


# --------------------------------------------------------------------------- dense vectors


def test_write_then_read_dense_float32(tmp_path):
    path = tmp_path / "base.bin"
    write_vectors(str(path), VECTORS)
    assert detect_format(str(path)) == "vsag_dense"
    array = read_vectors(str(path))
    assert array.shape == VECTORS.shape
    assert array.dtype == np.float32
    np.testing.assert_array_equal(array, VECTORS)


def test_write_then_read_dense_int8(tmp_path):
    path = tmp_path / "base_int8.bin"
    write_vectors(str(path), INT8_VECTORS, dtype="int8")
    array = read_vectors(str(path), dtype="int8")
    assert array.dtype == np.int8
    np.testing.assert_array_equal(array, INT8_VECTORS)
    # Without an explicit dtype the size decides between float32 and int8 payloads.
    np.testing.assert_array_equal(read_vectors(str(path)), INT8_VECTORS)


def test_write_vectors_layout_is_little_endian(tmp_path):
    path = tmp_path / "base.bin"
    write_vectors(str(path), np.array([[1.0, 2.0]], dtype=np.float32))
    assert path.read_bytes() == struct.pack("<II", 1, 2) + struct.pack("<ff", 1.0, 2.0)


def test_write_vectors_rejects_bad_input(tmp_path):
    path = tmp_path / "out.bin"
    with pytest.raises(ValueError, match="2-dimensional"):
        write_vectors(str(path), np.zeros(DIM, dtype=np.float32))
    with pytest.raises(ValueError, match="valid values are"):
        write_vectors(str(path), VECTORS, dtype="float64")
    with pytest.raises(ValueError, match="float32' or 'int8"):
        write_vectors(str(path), VECTORS, dtype="float16")
    with pytest.raises(ValueError, match="CSR"):
        write_vectors(str(path), VECTORS, dtype="sparse")
    with pytest.raises(ValueError, match="integral"):
        write_vectors(str(path), VECTORS + 0.5, dtype="int8")
    with pytest.raises(ValueError, match="int8"):
        write_vectors(str(path), VECTORS * 1000.0, dtype="int8")


def test_dense_dim_option_is_checked(tmp_path):
    path = tmp_path / "base.bin"
    write_vectors(str(path), VECTORS)
    np.testing.assert_array_equal(read_vectors(str(path), dim=DIM), VECTORS)
    _expect_value_error(path, "dim mismatch", lambda p: read_vectors(p, dim=DIM + 1))


def test_dense_dtype_mismatch_is_rejected(tmp_path):
    path = tmp_path / "base.bin"
    write_vectors(str(path), VECTORS)
    message = _expect_value_error(
        path,
        "dtype mismatch",
        lambda p: read_vectors(p, dtype="int8"),
    )
    assert "requires int8 data" in message


def test_dense_rejects_negative_dim_header(tmp_path):
    path = tmp_path / "negative.bin"
    path.write_bytes(struct.pack("<II", 3, 0xFFFFFFFF) + b"\0" * 12)
    message = _expect_value_error(path, "negative")
    assert DENSE_LAYOUT in message


def test_dense_rejects_zero_rows(tmp_path):
    path = tmp_path / "empty.bin"
    path.write_bytes(struct.pack("<II", 0, DIM))
    _expect_value_error(path, "empty")


def test_dense_rejects_wrong_file_length(tmp_path):
    path = tmp_path / "short.bin"
    path.write_bytes(struct.pack("<II", 2, 3) + b"\0" * 8)
    message = _expect_value_error(
        path, "truncated or oversized dense payload", lambda p: read_vectors(p, kind="dense")
    )
    assert DENSE_LAYOUT in message


# --------------------------------------------------------------------------- ground truth


def test_groundtruth_roundtrip(tmp_path):
    path = tmp_path / "gt.gt"
    write_groundtruth(str(path), IDS, DISTANCES)
    assert detect_format(str(path)) == "vsag_groundtruth"
    ids, distances = read_groundtruth(str(path))
    assert ids.shape == IDS.shape and ids.dtype == np.int64
    assert distances.shape == DISTANCES.shape and distances.dtype == np.float32
    np.testing.assert_array_equal(ids, IDS)
    np.testing.assert_array_equal(distances, DISTANCES)


def test_groundtruth_single_row_roundtrip(tmp_path):
    path = tmp_path / "gt_one.gt"
    write_groundtruth(str(path), IDS[:1], DISTANCES[:1])
    ids, distances = read_groundtruth(str(path))
    assert ids.shape == (1, IDS.shape[1])
    np.testing.assert_array_equal(ids, IDS[:1])
    np.testing.assert_array_equal(distances, DISTANCES[:1])


def test_write_groundtruth_rejects_out_of_int32_range(tmp_path):
    path = tmp_path / "gt.gt"
    with pytest.raises(ValueError, match="int32"):
        write_groundtruth(str(path), np.array([[2**31]], dtype=np.int64), np.zeros((1, 1)))
    with pytest.raises(ValueError, match="integers"):
        write_groundtruth(str(path), IDS.astype(np.float64), DISTANCES)
    with pytest.raises(ValueError, match="differ"):
        write_groundtruth(str(path), IDS, DISTANCES[:, :2])


def test_groundtruth_rejects_bad_header_and_length(tmp_path):
    path = tmp_path / "bad_header.gt"
    path.write_bytes(struct.pack("<II", 2, 0) + b"\0" * 16)
    _expect_value_error(path, "empty", read_groundtruth)

    path = tmp_path / "short.gt"
    path.write_bytes(struct.pack("<II", 2, 3) + b"\0" * 8)
    _expect_value_error(path, "truncated or oversized ground truth payload", read_groundtruth)


def test_read_vectors_refuses_groundtruth(tmp_path):
    path = tmp_path / "gt.gt"
    write_groundtruth(str(path), IDS, DISTANCES)
    _expect_value_error(path, "read_groundtruth")


# --------------------------------------------------------------------------- row formats


@pytest.mark.parametrize(
    "extension,dtype,code",
    [(".fvecs", np.float32, "<f4"), (".bvecs", np.uint8, "u1"), (".ivecs", np.int32, "<i4")],
)
def test_row_format_roundtrip(tmp_path, extension, dtype, code):
    path = tmp_path / ("vectors" + extension)
    expected = np.arange(12, dtype=np.int64).reshape(3, DIM).astype(dtype)
    path.write_bytes(_row_bytes(expected, code))
    array = read_vectors(str(path))
    assert array.shape == expected.shape
    assert array.dtype == dtype
    np.testing.assert_array_equal(array, expected)
    assert detect_format(str(path)) == extension[1:]


@pytest.mark.parametrize(
    "extension,dtype,code",
    [(".fvecs", np.float32, "<f4"), (".bvecs", np.uint8, "u1"), (".ivecs", np.int32, "<i4")],
)
def test_row_format_single_row(tmp_path, extension, dtype, code):
    path = tmp_path / ("one" + extension)
    expected = np.array([[1, 2, 3, 4]], dtype=dtype)
    path.write_bytes(_row_bytes(expected, code))
    array = read_vectors(str(path))
    assert array.shape == (1, DIM)
    assert array.dtype == dtype
    np.testing.assert_array_equal(array, expected)


def test_row_format_rejects_inconsistent_dims(tmp_path):
    path = tmp_path / "mixed.fvecs"
    first = _row_bytes(np.zeros((1, DIM), dtype=np.float32), "<f4")
    second = _row_bytes(np.zeros((1, DIM + 1), dtype=np.float32), "<f4")
    path.write_bytes(first + second)
    _expect_value_error(path, "file size .* is not a whole number of")


def test_row_format_rejects_negative_dim(tmp_path):
    path = tmp_path / "negative.fvecs"
    path.write_bytes(struct.pack("<i", -4) + b"\0" * 16)
    _expect_value_error(path, "negative or zero dim")


# --------------------------------------------------------------------------- npy


def test_npy_roundtrip(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, VECTORS)
    array = read_vectors(str(path))
    assert detect_format(str(path)) == "npy"
    np.testing.assert_array_equal(array, VECTORS)

    single = tmp_path / "single.npy"
    np.save(single, VECTORS[0])
    assert read_vectors(str(single)).shape == (1, DIM)


def test_npy_dtype_check(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, VECTORS.astype(np.float64))
    _expect_value_error(path, "dtype mismatch", lambda p: read_vectors(p, dtype="float32"))


# --------------------------------------------------------------------------- sparse CSR


def test_sparse_reader(tmp_path):
    path = _write_valid_sparse(tmp_path / "queries.csr")
    assert detect_format(str(path)) == "vsag_sparse"
    matrix = read_vectors(str(path))
    assert isinstance(matrix, SparseMatrix)
    assert matrix.shape == (SPARSE_ROW_COUNT, SPARSE_COL_COUNT)
    assert matrix.nnz == len(SPARSE_VALUES)
    assert matrix.indptr.dtype == np.int64 and matrix.indptr.shape == (SPARSE_ROW_COUNT + 1,)
    assert matrix.indices.dtype == np.int32
    assert matrix.values.dtype == np.float32
    np.testing.assert_array_equal(matrix.indptr, SPARSE_INDPTR)
    np.testing.assert_array_equal(matrix.indices, SPARSE_INDICES)
    np.testing.assert_array_equal(matrix.values, SPARSE_VALUES)
    assert read_vectors(str(path), dtype="sparse").shape == matrix.shape
    assert read_vectors(str(path), dim=SPARSE_COL_COUNT).shape == matrix.shape
    _expect_value_error(path, "dim mismatch", lambda p: read_vectors(p, dim=SPARSE_COL_COUNT + 1))


def test_sparse_bin_trusts_size(tmp_path):
    path = tmp_path / "queries.bin"
    _write_valid_sparse(path)
    assert detect_format(str(path)) == "vsag_sparse"
    assert read_vectors(str(path)).shape == (SPARSE_ROW_COUNT, SPARSE_COL_COUNT)


@pytest.mark.parametrize(
    "payload_bytes,pattern",
    [
        pytest.param(
            lambda: _sparse_bytes(SPARSE_INDPTR, SPARSE_INDICES, SPARSE_VALUES)[:-4],
            "truncated or oversized sparse matrix",
            id="truncated",
        ),
        pytest.param(
            lambda: _sparse_bytes(
                np.array([1, 2, 3, 5], dtype=np.int64), SPARSE_INDICES, SPARSE_VALUES
            ),
            "must be 0",
            id="indptr-not-zero",
        ),
        pytest.param(
            lambda: _sparse_bytes(
                np.array([0, 3, 2, 5], dtype=np.int64), SPARSE_INDICES, SPARSE_VALUES
            ),
            "monotonic",
            id="indptr-not-monotonic",
        ),
        pytest.param(
            lambda: _sparse_bytes(
                SPARSE_INDPTR,
                np.array([0, 9, 1, 0, 2], dtype=np.int32),
                SPARSE_VALUES,
            ),
            "column index",
            id="index-out-of-range",
        ),
        pytest.param(
            lambda: _sparse_bytes(
                np.array([0, 2, 3, 4], dtype=np.int64), SPARSE_INDICES, SPARSE_VALUES
            ),
            "must equal nnz",
            id="indptr-last-not-nnz",
        ),
        pytest.param(
            lambda: _sparse_bytes(SPARSE_INDPTR, SPARSE_INDICES, SPARSE_VALUES, nnz=6),
            "nnz=6",
            id="header-nnz-mismatch",
        ),
    ],
)
def test_sparse_reader_rejects_malformed_files(tmp_path, payload_bytes, pattern):
    path = tmp_path / "broken.csr"
    path.write_bytes(payload_bytes())
    message = _expect_value_error(path, pattern)
    if "truncated or oversized" in message:
        assert SPARSE_LAYOUT in message


def test_sparse_reader_rejects_negative_header(tmp_path):
    path = tmp_path / "negative.csr"
    path.write_bytes(struct.pack("<qqq", -1, 2, 0))
    _expect_value_error(path, "negative")


def test_sparse_and_dense_kinds_are_not_interchangeable(tmp_path):
    path = _write_valid_sparse(tmp_path / "queries.csr")
    _expect_value_error(
        path,
        "not compatible",
        lambda p: read_vectors(p, dtype="float32"),
    )
    dense = tmp_path / "base.bin"
    write_vectors(str(dense), VECTORS)
    _expect_value_error(dense, "requires a .csr", lambda p: read_vectors(p, dtype="sparse"))


# --------------------------------------------------------------------------- format detection


@pytest.mark.parametrize(
    "extension,expected",
    [
        (".npy", "npy"),
        (".fvecs", "fvecs"),
        (".bvecs", "bvecs"),
        (".ivecs", "ivecs"),
        (".gt", "vsag_groundtruth"),
        (".csr", "vsag_sparse"),
    ],
)
def test_detect_format_by_extension(tmp_path, extension, expected):
    path = tmp_path / ("data" + extension)
    path.write_bytes(b"\0" * 64)
    assert detect_format(str(path)) == expected


def test_detect_format_rejects_unknown_content(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"\0" * 16)
    _expect_value_error(path, "unrecognized layout")
    with pytest.raises(ValueError, match="unrecognized layout"):
        detect_format(str(path))


def test_detect_format_reports_ambiguous_bin(tmp_path, monkeypatch):
    path = tmp_path / "data.bin"
    path.write_bytes(b"\0" * 64)
    monkeypatch.setattr(readers, "_sniff_layout", lambda _path: {"vsag_dense", "vsag_sparse"})
    with pytest.raises(ValueError, match='kind="dense" or kind="sparse"'):
        detect_format(str(path))


def test_read_vectors_kind_forces_format(tmp_path):
    path = tmp_path / "data.bin"
    write_vectors(str(path), VECTORS)
    np.testing.assert_array_equal(read_vectors(str(path), kind="dense"), VECTORS)
    _expect_value_error(path, "unknown kind", lambda p: read_vectors(p, kind="parquet"))


# --------------------------------------------------------------------------- dtypes and files


@pytest.mark.parametrize(
    "alias,codec",
    [
        ("float32", "float32"),
        ("FP32", "float32"),
        ("f32", "float32"),
        ("float", "float32"),
        ("float16", "float16"),
        ("fp16", "float16"),
        ("bfloat16", "bfloat16"),
        ("bf16", "bfloat16"),
        ("int8", "int8"),
        ("sparse", "sparse"),
    ],
)
def test_dtype_to_codec_accepts_aliases(alias, codec):
    assert dtype_to_codec(alias) == codec


@pytest.mark.parametrize("alias", ["float64", "uint8", "", None, 32])
def test_dtype_to_codec_rejects_unknown_values(alias):
    with pytest.raises(ValueError, match="valid values are"):
        dtype_to_codec(alias)


@pytest.mark.parametrize(
    "function",
    [
        pytest.param(lambda p: read_vectors(p), id="read_vectors"),
        pytest.param(lambda p: read_groundtruth(p), id="read_groundtruth"),
        pytest.param(lambda p: detect_format(p), id="detect_format"),
    ],
)
def test_missing_file_raises_file_not_found(tmp_path, function):
    with pytest.raises(FileNotFoundError, match="no such file"):
        function(str(tmp_path / "missing.bin"))
