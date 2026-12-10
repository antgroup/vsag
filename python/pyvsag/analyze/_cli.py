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

"""Implementation of the ``pyvsag-analyze-index`` command line tool.

The tool loads a serialized index, collects the static analysis
(:meth:`pyvsag.Index.get_stats`), optionally runs the query analysis
(:meth:`pyvsag.Index.analyze`), assembles a diagnosis report through
:func:`pyvsag.analyze.build_report` and renders it in one of
:data:`pyvsag.analyze.FORMATS`.

The rendered report is the only content written to stdout. The native library logs
through ``DefaultLogger``, whose INFO/DEBUG records go to stdout, and the start-up
banner is emitted as soon as ``pyvsag`` is imported, before any command line code can
run. The descriptors are therefore swapped with :func:`os.dup2` right after the
arguments are parsed (so ``--help`` still reaches the real stdout) and the swap is
deliberately never undone: the C++ stream buffers are flushed when the interpreter
exits, long after :func:`main` returns, so restoring stdout would let those buffered
records land on it. All native output, including that late flush, ends up on stderr.
"""

import argparse
import json
import os
import sys

import numpy as np

from .. import Index, set_logger_off
from ._inspect import inspect_file
from .readers import SparseMatrix, read_groundtruth, read_vectors
from .render import FORMATS, render_report
from .report import build_report

QUERY_DATA_TYPES = ("auto", "dense", "sparse", "npy", "fvecs", "bvecs", "ivecs")

#: Errors the command reports as ``pyvsag-analyze-index: <message>`` instead of a traceback.
REPORTED_ERRORS = (
    OSError,
    ValueError,
    RuntimeError,
    TypeError,
    NotImplementedError,
    ImportError,
)

_DESCRIPTION = (
    "Analyze a serialized VSAG index and print a diagnosis report: static structure and "
    "health, plus recall and latency when a query dataset is given."
)


def _build_parser():
    """Return the argument parser of the tool."""
    parser = argparse.ArgumentParser(prog="pyvsag-analyze-index", description=_DESCRIPTION)
    parser.add_argument(
        "--index_path",
        "--index-path",
        "-i",
        dest="index_path",
        required=True,
        help="path of the serialized VSAG index file",
    )
    parser.add_argument(
        "--build_parameter",
        "--build-parameter",
        "-bp",
        dest="build_parameter",
        help=(
            "build parameter JSON for reopening the index; only needed for files whose "
            "footer does not record enough metadata"
        ),
    )
    parser.add_argument(
        "--query_path",
        "--query-path",
        "-qp",
        dest="query_path",
        help="query dataset path; without it only the static analysis runs",
    )
    parser.add_argument(
        "--query_data_type",
        "--query-data-type",
        dest="query_data_type",
        choices=QUERY_DATA_TYPES,
        default="auto",
        help=(
            "query dataset layout: 'auto' detects it, 'dense' is the VSAG "
            "(uint32 rows, uint32 dim, values...) layout, 'sparse' is CSR"
        ),
    )
    parser.add_argument(
        "--base_path",
        "--base-path",
        dest="base_path",
        help=(
            "base dataset: exact ground truth for the search analysis, or the base of the "
            "static analysis when no query is given (SINDI only)"
        ),
    )
    parser.add_argument(
        "--groundtruth_path",
        "--groundtruth-path",
        dest="groundtruth_path",
        help="existing ground truth file (uint32 rows, uint32 k, int32 ids, float32 distances)",
    )
    parser.add_argument(
        "--save_groundtruth_path",
        "--save-groundtruth-path",
        dest="save_groundtruth_path",
        help="write the ground truth the analyzer generated to this path",
    )
    parser.add_argument(
        "--search_parameter",
        "--search-parameter",
        "-sp",
        dest="search_parameter",
        help=(
            "search parameter JSON, for example '{\"hgraph\": {\"ef_search\": 128}}'; it is "
            "also passed to the SINDI static analysis run with --base_path"
        ),
    )
    parser.add_argument(
        "--topk",
        "--top-k",
        "-k",
        dest="topk",
        type=int,
        default=100,
        help="neighbors kept per query (default: 100)",
    )
    parser.add_argument(
        "--max_queries",
        "--max-queries",
        dest="max_queries",
        type=int,
        default=None,
        help="analyze only the first N queries",
    )
    parser.add_argument(
        "--format",
        dest="format",
        choices=FORMATS,
        default="json",
        help="report format (default: json)",
    )
    parser.add_argument(
        "--output",
        "-o",
        dest="output",
        help="write the report to this file instead of stdout",
    )
    parser.add_argument(
        "--quiet",
        "-q",
        dest="quiet",
        action="store_true",
        help="turn the native VSAG logger off",
    )
    return parser


def _json_object(parser, option, value):
    """Parse ``value`` as a JSON object, or fail with a message naming ``option``."""
    if value is None:
        return None
    try:
        parsed = json.loads(value)
    except ValueError as error:
        parser.error("%s must be a JSON object: %s" % (option, error))
    if not isinstance(parsed, dict):
        parser.error(
            "%s must be a JSON object, got %s" % (option, type(parsed).__name__)
        )
    return parsed


def _validate(parser, args):
    """Validate the parsed arguments and return the parsed JSON options."""
    args.build_parameter = _json_object(parser, "--build_parameter", args.build_parameter)
    args.search_parameter = _json_object(parser, "--search_parameter", args.search_parameter)
    if args.topk < 1:
        parser.error("--topk must be a positive integer, got %d" % (args.topk,))
    if args.max_queries is not None and args.max_queries < 1:
        parser.error("--max_queries must be a positive integer, got %d" % (args.max_queries,))
    if args.query_path is None:
        for option in ("--groundtruth_path", "--save_groundtruth_path", "--max_queries"):
            if getattr(args, option.replace("--", "").replace("-", "_")) is not None:
                parser.error("%s requires --query_path" % (option,))
        if args.base_path is None and args.search_parameter is not None:
            parser.error("--search_parameter requires --query_path or --base_path")
    return args


def _redirect_native_stdout():
    """Point the process stdout at stderr and return the original stdout descriptor.

    The library logs INFO records to stdout and prints its start-up banner while
    ``pyvsag`` is imported. Keeping descriptor 1 on stderr for the rest of the process
    (including the C++ buffer flush at interpreter exit) keeps the report the only
    stdout content; :func:`_write_all` writes it to the descriptor returned here.
    """
    try:
        sys.stdout.flush()
    except (OSError, ValueError):
        pass
    saved = os.dup(1)
    os.dup2(2, 1)
    return saved


def _write_all(descriptor, payload):
    """Write every byte of ``payload`` to ``descriptor``, tolerating partial writes."""
    view = memoryview(payload)
    while view:
        written = os.write(descriptor, view)
        view = view[written:]


def _slice_sparse(matrix, limit):
    """Return the first ``limit`` rows of a CSR :class:`SparseMatrix`."""
    if limit >= matrix.rows:
        return matrix
    end = int(matrix.indptr[limit])
    return SparseMatrix(
        indptr=np.ascontiguousarray(matrix.indptr[: limit + 1]),
        indices=np.ascontiguousarray(matrix.indices[:end]),
        values=np.ascontiguousarray(matrix.values[:end]),
        shape=(limit, matrix.cols),
    )


def _bfloat16_bits(values):
    """Return the raw bfloat16 bit patterns of the float32 ``values``.

    The conversion rounds to nearest, ties to even, on the 16 dropped bits (the same rule as
    :c:func:`float` to ``bfloat16_t``). NaNs keep their exponent and get the quiet bit set, so a
    float32 NaN whose mantissa lives entirely in the dropped bits does not turn into infinity.
    """
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    nan = (bits & 0x7F800000) == 0x7F800000
    nan &= (bits & 0x007FFFFF) != 0
    rounded = np.where(nan, (bits >> 16) | 0x0040, rounded)
    return np.ascontiguousarray(rounded, dtype=np.uint16)


def _native_dense_queries(index, queries):
    """Return ``queries`` in the raw layout :meth:`pyvsag.Index.analyze` requires.

    :func:`read_vectors` always decodes float16 and bfloat16 datasets to float32, but
    ``analyze`` takes half precision vectors as ``numpy.float16`` and bfloat16 vectors as the
    raw bit patterns in a ``numpy.uint16`` matrix.
    """
    dtype = getattr(index, "_dtype", None)
    if dtype == "float16":
        return queries if queries.dtype == np.dtype(np.float16) else queries.astype(np.float16)
    if dtype == "bfloat16":
        return queries if queries.dtype == np.dtype(np.uint16) else _bfloat16_bits(queries)
    return queries


def _query_argument(index, args):
    """Return ``(queries, truncated)`` for the query dataset of the run."""
    kind = None if args.query_data_type == "auto" else args.query_data_type
    queries = read_vectors(
        args.query_path,
        kind=kind,
        dtype=getattr(index, "_dtype", None),
        dim=getattr(index, "_dim", None),
    )
    sparse = isinstance(queries, SparseMatrix)
    if sparse:
        total = queries.rows
    else:
        total = int(queries.shape[0])
        queries = np.ascontiguousarray(queries)
    limit = args.max_queries
    truncated = limit is not None and limit < total
    if truncated:
        if sparse:
            queries = _slice_sparse(queries, limit)
        else:
            queries = np.ascontiguousarray(queries[:limit])
    if sparse:
        return queries, truncated
    return _native_dense_queries(index, queries), truncated


def _index_info(index, path):
    """Return the index information block of the report."""
    info = {}
    try:
        info = inspect_file(path)
    except (OSError, ValueError, RuntimeError):
        info = {}
    if not isinstance(info, dict):  # pragma: no cover - inspect_file returns a dict
        info = {}

    def pick(key, fallback):
        value = info.get(key)
        if value is None or (key == "index_name" and not value):
            return fallback
        return value

    return {
        "index_name": pick("index_name", getattr(index, "_name", "") or ""),
        "path": path,
        "dim": pick("dim", getattr(index, "_dim", None)),
        "data_type": pick("data_type", getattr(index, "_dtype", None)),
        "metric_type": info.get("metric_type"),
        "vsag_version": info.get("vsag_version"),
    }


def _groundtruth_argument(path, truncated, limit):
    """Return the ground truth to pass to ``analyze``: a path, or sliced ``(ids, distances)``."""
    if path is None or not truncated:
        return path
    ids, distances = read_groundtruth(path)
    return (
        np.ascontiguousarray(ids[:limit]),
        np.ascontiguousarray(distances[:limit]),
    )


def _analyze(index, args):
    """Return the analysis dict of the run, or None for a static-only report."""
    if args.query_path is None:
        return None
    queries, truncated = _query_argument(index, args)
    limit = args.max_queries
    groundtruth = _groundtruth_argument(args.groundtruth_path, truncated, limit)
    if isinstance(queries, SparseMatrix):
        query_argument = (queries.indptr, queries.indices, queries.values)
    else:
        query_argument = queries
    return index.analyze(
        query_argument,
        args.topk,
        args.search_parameter,
        groundtruth=groundtruth,
        base=args.base_path,
        save_groundtruth=args.save_groundtruth_path,
    )


_BASE_PATH_WARNING = (
    "pyvsag-analyze-index: warning: --base_path is only used by SINDI static analysis and for "
    "search analysis; ignoring it for the static analysis of this %s index\n"
)


def _static_stats(index, args):
    """Return the static analysis of ``index``, using ``--base_path`` for SINDI only.

    ``--base_path`` without ``--query_path`` mirrors the C++ ``analyze_index`` tool: SINDI
    computes the base-dependent static metrics, every other index ignores the option and gets a
    note on stderr instead of a silently different report.
    """
    if args.base_path is None:
        return index.get_stats()
    name = getattr(index, "_name", "") or ""
    if name.lower() == "sindi":
        return index.get_stats(base=args.base_path, parameters=args.search_parameter)
    sys.stderr.write(_BASE_PATH_WARNING % (name or "unknown",))
    return index.get_stats()


def _run(args, stdout_descriptor):
    """Load the index, analyze it and write the report; return the exit status."""
    if args.quiet:
        set_logger_off()
    index = Index.from_file(args.index_path, args.build_parameter)
    stats = _static_stats(index, args)
    analysis = _analyze(index, args)
    report = build_report(stats=stats, analysis=analysis, index=_index_info(index, args.index_path))
    text = render_report(report, args.format)
    payload = (text.rstrip("\n") + "\n").encode("utf-8")
    if args.output is not None:
        with open(args.output, "wb") as stream:
            stream.write(payload)
    else:
        _write_all(stdout_descriptor, payload)
    return 0


def main(argv=None):
    """Run the command line tool and return its exit status.

    ``argv`` defaults to ``sys.argv[1:]``. Unexpected failures while loading the index,
    reading a dataset or running the analysis are reported as
    ``pyvsag-analyze-index: <message>`` on stderr and return ``1``; argument errors exit
    with status ``2`` through :mod:`argparse`.

    This function is meant to run as a process entry point: it permanently redirects the
    process stdout descriptor to stderr (see :func:`_redirect_native_stdout`) so that
    native VSAG log output stays off stdout, and writes the report to the original
    descriptor. Code that embeds the diagnosis report in a larger program should call
    :func:`pyvsag.analyze.build_report` and :func:`pyvsag.analyze.render_report` instead,
    because after :func:`main` returns the process stdout still points at stderr.
    """
    parser = _build_parser()
    try:
        # ``--help`` and parse failures exit through argparse before the swap, so the help
        # text still reaches the real stdout; everything after it is routed as documented.
        args = parser.parse_args(argv)
        stdout_descriptor = _redirect_native_stdout()
        args = _validate(parser, args)
        return _run(args, stdout_descriptor)
    except REPORTED_ERRORS as error:
        sys.stderr.write("pyvsag-analyze-index: %s\n" % (error,))
        return 1
