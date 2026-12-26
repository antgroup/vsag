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

"""Helpers for reading sparse-vector HDF5 datasets produced by the
``eval_performance`` C++ tool.

The eval tool stores sparse vectors in a custom layout that does **not**
match the typical ``(N, D)`` HDF5 dense matrix layout. This module decodes
that layout into Python-friendly structures.

On-disk layout (see ``tools/eval/eval_dataset.cpp`` for the reference
implementation):

* File-level attribute ``type``:
    - ``"dense"`` (or attribute missing, for compatibility with public
      datasets): ``/train`` and ``/test`` are ``(N, D)`` matrices of
      ``INT8`` or ``FLOAT32``.
    - ``"sparse"``: ``/train`` and ``/test`` are one-dimensional
      ``INT8`` (``H5T_INTEGER`` of size 1) datasets that hold a raw byte
      stream. The stored ``int8`` dtype is a transport detail; the bytes
      are actually a packed sequence of records:

        ``uint32 len | uint32 ids[len] | float32 vals[len]``

      concatenated back-to-back, one record per vector. ``len == 0`` is
      allowed and occupies only the 4-byte length field.

* File-level attribute ``distance``: for sparse datasets only ``"ip"`` is
  supported by the C++ eval tool; the value here is returned as-is.

The decoder verifies that the byte stream is fully consumed; a malformed
file raises :class:`ValueError`.
"""

from __future__ import annotations

import math
import struct
from collections.abc import Iterable, Mapping
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

__all__ = [
    "load_sparse_hdf5",
    "decode_sparse_bytes",
    "build_term_vocabulary",
    "term_weights_to_csr",
]

# Each record header is a single little-endian uint32 storing the number
# of non-zero entries in the vector.
_LEN_STRUCT = struct.Struct("<I")
_LEN_SIZE = _LEN_STRUCT.size  # 4


def decode_sparse_bytes(buffer: Any) -> List[Dict[int, float]]:
    """Decode a raw eval-format sparse byte stream into a list of dicts.

    Args:
        buffer: Any object that supports the buffer protocol and exposes
            a contiguous byte view (``bytes``, ``bytearray``,
            ``memoryview``, or a contiguous 1-D ``numpy.ndarray``). The
            buffer is reinterpreted as raw bytes via
            ``memoryview(...).cast("B")`` and read without copying.

    Returns:
        A list where each element is ``{feature_index: value}`` for one
        sparse vector. Keys are returned in ascending order (the eval
        tool also stores them ordered after parsing).

    Raises:
        ValueError: If the byte stream is truncated or has trailing bytes
            that cannot be parsed as a complete record, or if ``buffer``
            cannot be cast to a contiguous byte view.
    """
    try:
        # Force a byte-granular view: for ndarrays / typed memoryviews
        # whose ``itemsize`` is > 1, ``len(view)`` would otherwise be an
        # element count rather than a byte count, which would mis-parse
        # the stream.
        view = memoryview(buffer).cast("B")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "decode_sparse_bytes requires a contiguous byte buffer "
            "(bytes, bytearray, or a contiguous int8/uint8 ndarray)"
        ) from exc
    total = view.nbytes
    pos = 0
    result: List[Dict[int, float]] = []

    while pos < total:
        if pos + _LEN_SIZE > total:
            raise ValueError(
                f"sparse stream truncated at offset {pos}: expected 4-byte length header"
            )
        (length,) = _LEN_STRUCT.unpack_from(view, pos)
        pos += _LEN_SIZE

        if length == 0:
            result.append({})
            continue

        ids_size = length * 4
        vals_size = length * 4
        if pos + ids_size + vals_size > total:
            raise ValueError(
                f"sparse stream truncated at offset {pos}: "
                f"expected {ids_size + vals_size} bytes for len={length}"
            )

        # Use explicit little-endian dtypes so the decode is correct on
        # big-endian hosts (``np.uint32`` / ``np.float32`` are native-
        # endian, while the on-disk layout is always little-endian).
        ids = np.frombuffer(view, dtype="<u4", count=length, offset=pos)
        pos += ids_size
        vals = np.frombuffer(view, dtype="<f4", count=length, offset=pos)
        pos += vals_size

        # Build dict; sorting by key keeps the output stable regardless
        # of input order (the C++ side also sorts on load).
        is_sorted = length <= 1 or bool(np.all(ids[:-1] <= ids[1:]))
        if is_sorted:
            result.append({int(k): float(v) for k, v in zip(ids, vals)})
        else:
            order = np.argsort(ids, kind="stable")
            result.append({int(ids[i]): float(vals[i]) for i in order})

    return result


def load_sparse_hdf5(
    path: str,
    splits: Sequence[str] = ("train", "test"),
    *,
    require_sparse: bool = True,
) -> Dict[str, Any]:
    """Load an eval-format HDF5 file containing sparse vectors.

    Args:
        path: Path to the ``.hdf5`` file produced by the eval tool.
        splits: Which sparse splits to decode. Defaults to both
            ``"train"`` and ``"test"``. Pass e.g. ``("test",)`` to skip
            decoding the (usually much larger) base set.
        require_sparse: If ``True`` (default), raise :class:`ValueError`
            when the file is not marked as sparse. Set to ``False`` to
            allow loading dense files (in which case the requested
            ``splits`` are returned as numpy arrays instead of dict
            lists).

    Returns:
        A dict with the following keys:

        * ``"type"``: ``"sparse"`` or ``"dense"`` (the value of the file's
          ``type`` attribute; ``"dense"`` is also returned when the
          attribute is absent, for backwards compatibility).
        * ``"distance"``: value of the ``distance`` attribute, or
          ``None`` if missing.
        * For each requested split (e.g. ``"train"``, ``"test"``): a
          ``list[dict[int, float]]`` for sparse files, or a
          ``numpy.ndarray`` for dense files (when
          ``require_sparse=False``).
        * ``"neighbors"``: ``numpy.ndarray`` of shape ``(Q, K)``,
          ``int64``, if the dataset exists.
        * ``"distances"``: ``numpy.ndarray`` of shape ``(Q, K)``,
          ``float32``, if the dataset exists.

    Raises:
        ImportError: If ``h5py`` is not installed.
        ValueError: If the file is not sparse and ``require_sparse`` is
            ``True``, or if a sparse byte stream is malformed.

    Example:
        >>> from pyvsag.sparse import load_sparse_hdf5
        >>> data = load_sparse_hdf5("sparse.hdf5")
        >>> data["type"]
        'sparse'
        >>> data["train"][0]
        {0: 1.0, 3: 2.0}
    """
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - import-time guard
        raise ImportError(
            "load_sparse_hdf5 requires the 'h5py' package; "
            "install it with `pip install h5py`."
        ) from exc

    out: Dict[str, Any] = {}
    with h5py.File(path, "r") as f:
        # ``type`` attribute. Older public datasets omit it and are
        # implicitly dense.
        vec_type = _read_str_attr(f, "type")
        if vec_type is None:
            vec_type = "dense"
        elif vec_type not in ("dense", "sparse"):
            raise ValueError(
                f"{path!r} has unknown type attribute {vec_type!r}; "
                "expected 'dense' or 'sparse'."
            )
        out["type"] = vec_type
        out["distance"] = _read_str_attr(f, "distance")

        if vec_type != "sparse" and require_sparse:
            raise ValueError(
                f"{path!r} is not a sparse dataset (type={vec_type!r}); "
                "pass require_sparse=False to load dense files."
            )

        for split in splits:
            if split not in f:
                continue
            dset = f[split]
            if vec_type == "sparse":
                # Sparse splits are 1-D INT8 byte streams. ``dset[()]``
                # materializes the dataset as a numpy ndarray (one copy
                # out of HDF5); decode_sparse_bytes then reinterprets
                # that buffer as bytes without an additional copy.
                out[split] = decode_sparse_bytes(dset[()])
            else:
                out[split] = dset[()]

        for name in ("neighbors", "distances"):
            if name in f:
                out[name] = f[name][()]

    return out


def _read_str_attr(h5obj, name: str) -> Optional[str]:
    """Read a string attribute, normalizing the various forms h5py may
    return (``str``, ``bytes``, ``numpy.bytes_``, ``numpy.str_``, 0-d
    arrays, or 1-element arrays) into a plain Python ``str``."""
    if name not in h5obj.attrs:
        return None
    value = h5obj.attrs[name]
    # Unwrap 0-d / single-element numpy arrays first; ``.item()`` yields
    # a Python ``str`` or ``bytes`` (numpy scalars also support it).
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(
                f"attribute {name!r} is not a scalar string (shape={value.shape})"
            )
        value = value.item()
    elif isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


#: Sparse term IDs must fit the ``uint32`` arrays the pyvsag bindings expect.
_MAX_TERM_ID = (1 << 32) - 1

#: Weights are emitted as ``float32``; anything larger would overflow to inf.
_MAX_WEIGHT_F32 = float(np.finfo(np.float32).max)

_UNKNOWN_TERM_POLICIES = ("error", "ignore")


def _check_document(document: Any, position: int) -> None:
    """Reject anything that is not a term->weight mapping."""
    if not isinstance(document, Mapping):
        raise TypeError(
            f"documents[{position}] must be a mapping of str to float, "
            f"got {type(document).__name__}"
        )


def _check_term(term: Any, position: int) -> None:
    """Reject empty and non-string term keys."""
    if not isinstance(term, str):
        raise TypeError(
            f"documents[{position}] has a non-string term key {term!r}; "
            "term keys must be str"
        )
    if not term:
        raise ValueError(f"documents[{position}] has an empty term string")


def _check_weight(weight: Any, position: int, term: str) -> float:
    """Reject non-numeric, boolean and non-finite weights."""
    if isinstance(weight, bool) or not isinstance(
        weight, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            f"documents[{position}][{term!r}] must be a real number, "
            f"got {type(weight).__name__}"
        )
    try:
        value = float(weight)
    except OverflowError as exc:
        # A huge Python int (e.g. 10**400) cannot even become a float; report
        # it through the documented ValueError contract, not OverflowError.
        raise ValueError(
            f"documents[{position}][{term!r}]={weight!r} is outside the "
            "float32 range and would overflow to inf"
        ) from exc
    if not math.isfinite(value):
        raise ValueError(
            f"documents[{position}][{term!r}] must be finite, got {value!r}"
        )
    # Weights are emitted as float32; reject values that would overflow to
    # inf in that cast instead of silently producing a non-finite weight.
    if abs(value) > _MAX_WEIGHT_F32:
        raise ValueError(
            f"documents[{position}][{term!r}]={value!r} is outside the "
            "float32 range and would overflow to inf"
        )
    return value


def build_term_vocabulary(documents: Iterable[Mapping[str, float]]) -> Dict[str, int]:
    """Assign every distinct term a stable, ``uint32``-compatible ID.

    IDs are handed out in lexicographic term order starting at zero, so the
    mapping depends only on the set of terms and never on the insertion order
    of the dictionaries (or on the order of ``documents``).

    Args:
        documents: Iterable of ``{term: weight}`` mappings (a one-shot
            iterator is fine; it is materialized once). Only the keys are
            read here; weights are validated by :func:`term_weights_to_csr`.

    Returns:
        ``dict[str, int]`` mapping each term to an ID in ``[0, len(vocabulary))``.

    Raises:
        TypeError: If a document is not a mapping, or a term key is not ``str``.
        ValueError: If a term key is the empty string.

    Example:
        >>> from pyvsag.sparse import build_term_vocabulary
        >>> build_term_vocabulary([{"vector": 1.0, "search": 0.8}])
        {'search': 0, 'vector': 1}
    """
    terms = set()
    for position, document in enumerate(list(documents)):
        _check_document(document, position)
        for term in document:
            _check_term(term, position)
            terms.add(term)
    return {term: term_id for term_id, term in enumerate(sorted(terms))}


def term_weights_to_csr(
    documents: Iterable[Mapping[str, float]],
    vocabulary: Mapping[str, int],
    *,
    unknown_terms: str = "error",
) -> tuple:
    """Convert term->weight mappings into the CSR arrays pyvsag expects.

    Reuse the vocabulary built for the indexed documents when converting
    queries, so both sides share the same term IDs.

    Args:
        documents: Iterable of ``{term: weight}`` mappings, one per vector
            (a one-shot iterator is fine; it is materialized once). An empty
            mapping produces a zero-length row; note that the native SINDI
            build/add paths skip zero-length rows and report them through
            the failed-ID list, so such a document is not indexed.
        vocabulary: ``dict[str, int]`` as returned by
            :func:`build_term_vocabulary` (or any equivalent mapping).
        unknown_terms: What to do with a term that is absent from
            ``vocabulary``. ``"error"`` (default) raises and names the terms;
            ``"ignore"`` drops them without changing the IDs of known terms.

    Returns:
        A three-tuple of contiguous arrays:
        ``(index_pointers uint32, indices uint32, values float32)``.
        ``index_pointers`` has length ``len(documents) + 1`` and always starts
        with ``0``. Within each row, terms are emitted in ascending term-ID
        order.

    Raises:
        TypeError: If a document is not a mapping, a term key is not ``str``, a
            weight is not a real number, or a vocabulary ID is not an integer.
        ValueError: If ``unknown_terms`` is not a supported policy, a term key
            is empty, a weight is not finite, a vocabulary ID is outside the
            ``uint32`` range, a weight is outside the ``float32`` range, or
            a document contains a term missing from ``vocabulary`` while
            ``unknown_terms="error"``. Note SINDI itself additionally
            requires ``term_id_limit`` in ``(0, 50_000_000]``, so keep the
            vocabulary within that bound when building an index.

    Example:
        >>> from pyvsag.sparse import build_term_vocabulary, term_weights_to_csr
        >>> documents = [{"vector": 1.0, "search": 0.8}, {}, {"database": 0.9}]
        >>> vocabulary = build_term_vocabulary(documents)
        >>> index_pointers, indices, values = term_weights_to_csr(documents, vocabulary)
        >>> index_pointers.tolist()
        [0, 2, 2, 3]
    """
    if unknown_terms not in _UNKNOWN_TERM_POLICIES:
        raise ValueError(
            f"unknown_terms must be one of {list(_UNKNOWN_TERM_POLICIES)}, "
            f"got {unknown_terms!r}"
        )
    if not isinstance(vocabulary, Mapping):
        raise TypeError(
            f"vocabulary must be a mapping of str to int, "
            f"got {type(vocabulary).__name__}"
        )

    term_ids: Dict[str, int] = {}
    for term, term_id in vocabulary.items():
        if not isinstance(term, str):
            raise TypeError(f"vocabulary has a non-string term key {term!r}")
        if not term:
            raise ValueError("vocabulary has an empty term string")
        if isinstance(term_id, bool) or not isinstance(term_id, (int, np.integer)):
            raise TypeError(
                f"vocabulary[{term!r}] must be an integer, "
                f"got {type(term_id).__name__}"
            )
        value = int(term_id)
        if value < 0 or value > _MAX_TERM_ID:
            raise ValueError(
                f"vocabulary[{term!r}] = {value} is outside the uint32 term-ID "
                f"range [0, {_MAX_TERM_ID}]"
            )
        term_ids[term] = value

    index_pointers: List[int] = [0]
    indices: List[int] = []
    values: List[float] = []

    for position, document in enumerate(list(documents)):
        _check_document(document, position)
        row: List[tuple] = []
        missing: List[str] = []
        for term, weight in document.items():
            _check_term(term, position)
            numeric_weight = _check_weight(weight, position, term)
            term_id = term_ids.get(term)
            if term_id is None:
                if unknown_terms == "error":
                    missing.append(term)
                continue
            row.append((term_id, numeric_weight))
        if missing:
            raise ValueError(
                f"documents[{position}] contains terms missing from the "
                f"vocabulary: {sorted(missing)}; build the vocabulary from the "
                "indexed documents, or pass unknown_terms='ignore' to drop them"
            )
        # Ascending term-ID order is what the pyvsag CSR overloads expect.
        row.sort(key=lambda item: item[0])
        for term_id, numeric_weight in row:
            indices.append(term_id)
            values.append(numeric_weight)
        index_pointers.append(len(indices))

    return (
        np.array(index_pointers, dtype=np.uint32),
        np.array(indices, dtype=np.uint32),
        np.array(values, dtype=np.float32),
    )
