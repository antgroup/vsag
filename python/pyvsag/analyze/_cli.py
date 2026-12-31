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

The tool loads a serialized HGraph index, collects the static analysis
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
import contextlib
import glob
import json
import os
import re
import stat
import sys
import tempfile

import numpy as np

from .. import Index, set_logger_off
from .._hdf5 import HDF5_METRICS
from .._index import _matching_identity, _parse_name, _SaveDestination
from . import _gt_cache
from ._inspect import inspect_file
from .ai import AIError, AIConfigError, build_request, encode_body, explain, load_config
from .i18n import LANGS, label, normalize_lang
from .readers import _normalize_kind as _canonical_kind
from .readers import (
    detect_format,
    read_groundtruth,
    read_vectors,
    write_groundtruth,
    write_vectors,
)
from .render import FORMATS, render_report
from .report import build_report

QUERY_DATA_TYPES = ("auto", "dense", "npy", "fvecs", "bvecs", "ivecs")

#: Default number of queries ``pyvsag analyze`` samples from ``--base_path``.
DEFAULT_SAMPLE = 200

#: Default seed of the base-query sampling.
DEFAULT_SEED = 0

#: Environment variable that names the report language when ``--lang`` is not given.
REPORT_LANG_ENV = "VSAG_REPORT_LANG"

#: Index types the tool analyzes; any other index is rejected before it is loaded.
_SUPPORTED_INDEXES = ("hgraph",)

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
    "Analyze a serialized HGraph index and print a diagnosis report: static structure and "
    "health, plus recall and latency when a query dataset is given. Indexes of other types "
    "are not supported."
)


_LEGACY_PROG = "pyvsag-analyze-index"
_MODERN_PROG = "pyvsag analyze"

#: Report format inferred from the ``--output`` extension in the modern profile.
_FORMAT_EXTENSIONS = (
    (".json", "json"),
    (".md", "markdown"),
    (".markdown", "markdown"),
    (".html", "html"),
    (".htm", "html"),
    (".txt", "text"),
)


def _build_parser(profile="legacy", prog=None):
    """Return the argument parser of the tool for ``profile`` ("legacy" or "modern")."""
    modern = profile == "modern"
    if prog is None:
        prog = _MODERN_PROG if modern else _LEGACY_PROG
    parser = argparse.ArgumentParser(prog=prog, description=_DESCRIPTION)
    parser.profile = profile
    parser.add_argument(
        "index_positional",
        nargs="?",
        metavar="INDEX",
        help="path of the serialized HGraph index file (alternative to --index_path)",
    )
    parser.add_argument(
        "--index_path",
        "--index-path",
        "-i",
        dest="index_path",
        help="path of the serialized HGraph index file",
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
    query_options = ["--query_path", "--query-path", "--query", "-qp"]
    if modern:
        query_options.append("-q")
    parser.add_argument(
        *query_options,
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
            "(uint32 rows, uint32 dim, values...) layout; bvecs/ivecs "
            "integers are converted to the index dtype when every value fits exactly"
        ),
    )
    base_help = (
        "base dataset: exact ground truth for the search analysis; requires --query_path, "
        "and is ignored by the static analysis when no query is given"
    )
    if modern:
        base_help = (
            "base dataset: exact ground truth for the search analysis; in pyvsag analyze, "
            "without --query_path N queries are sampled from it (--sample, --seed)"
        )
    parser.add_argument(
        "--dataset",
        "-d",
        dest="dataset",
        help=(
            "ann-benchmarks HDF5 file: queries come from 'test', base from 'train' and "
            "ground truth from 'neighbors' (+ 'distances') unless overridden"
        ),
    )
    parser.add_argument(
        "--base_path",
        "--base-path",
        "--base",
        "-b",
        dest="base_path",
        help=base_help,
    )
    parser.add_argument(
        "--groundtruth_path",
        "--groundtruth-path",
        "--groundtruth",
        "--gt",
        "-g",
        dest="groundtruth_path",
        help="existing ground truth file (uint32 rows, uint32 k, int32 ids, float32 distances)",
    )
    parser.add_argument(
        "--save_groundtruth_path",
        "--save-groundtruth-path",
        "--save-gt",
        dest="save_groundtruth_path",
        help="write the ground truth the analyzer generated to this path",
    )
    if modern:
        parser.add_argument(
            "--no-cache",
            dest="no_cache",
            action="store_true",
            help="do not read or write the exact ground truth cache",
        )
    parser.add_argument(
        "--search_parameter",
        "--search-parameter",
        "-sp",
        dest="search_parameter",
        help="search parameter JSON, for example '{\"hgraph\": {\"ef_search\": 128}}'",
    )
    parser.add_argument(
        "--ef",
        dest="ef",
        type=int,
        default=None,
        metavar="N",
        help=(
            "shorthand for --search_parameter '{\"hgraph\": {\"ef_search\": N}}'; "
            "requires --query_path and cannot be combined with --search_parameter"
        ),
    )
    default_topk = 10 if modern else 100
    parser.add_argument(
        "--topk",
        "--top-k",
        "-k",
        dest="topk",
        type=int,
        default=default_topk,
        help="neighbors kept per query (default: %d)" % (default_topk,),
    )
    parser.add_argument(
        "--max_queries",
        "--max-queries",
        dest="max_queries",
        type=int,
        default=None,
        help="analyze only the first N queries",
    )
    if modern:
        parser.add_argument(
            "--sample",
            dest="sample",
            type=int,
            default=None,
            metavar="N",
            help=(
                "without --query_path, analyze N queries sampled from --base_path "
                "(default: %d)" % (DEFAULT_SAMPLE,)
            ),
        )
        parser.add_argument(
            "--seed",
            dest="seed",
            type=int,
            default=None,
            metavar="S",
            help="random seed of --sample (default: %d)" % (DEFAULT_SEED,),
        )
    missed_help = (
        "attribute every missed reference neighbor of the sampled queries to a cause "
        "(HGraph only); independent of --max_queries, which limits the analyzed queries"
    )
    if modern:
        missed_help += " (on by default when a query dataset is given)"
    parser.add_argument(
        "--missed_recall",
        "--missed-recall",
        "--missed",
        "-m",
        dest="missed_recall",
        action="store_const",
        const=True,
        default=None,
        help=missed_help,
    )
    parser.add_argument(
        "--no-missed",
        dest="missed_recall",
        action="store_const",
        const=False,
        help="turn missed-recall attribution off",
    )
    parser.add_argument(
        "--missed_recall_max_queries",
        "--missed-recall-max-queries",
        dest="missed_recall_max_queries",
        type=int,
        default=None,
        metavar="N",
        help=(
            "attribute at most N sampled queries (default: 100); "
            "requires missed-recall attribution"
        ),
    )
    parser.add_argument(
        "--missed_recall_max_details",
        "--missed-recall-max-details",
        dest="missed_recall_max_details",
        type=int,
        default=None,
        metavar="M",
        help=(
            "keep at most M missed-neighbor samples in the report (default: 20); "
            "requires missed-recall attribution"
        ),
    )
    format_help = (
        "report format; default: inferred from --output, 'text' on a terminal, otherwise 'json'"
        if modern
        else "report format (default: json)"
    )
    parser.add_argument(
        "--format",
        "-f",
        dest="format",
        choices=FORMATS,
        default=None,
        help=format_help,
    )
    parser.add_argument(
        "--lang",
        dest="lang",
        type=lambda value: value.strip().lower(),
        choices=LANGS,
        default=None,
        help=(
            "language of the report labels and finding texts: 'en' or 'zh' (default: the "
            "%s environment variable when set, else 'en'); finding codes, metric names, "
            "cause names and parameter names stay in English" % REPORT_LANG_ENV
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        dest="output",
        help="write the report to this file instead of stdout",
    )
    quiet_options = ["--quiet"]
    if not modern:
        quiet_options.append("-q")
    parser.add_argument(
        *quiet_options,
        dest="quiet",
        action="store_true",
        help="turn the native VSAG logger off",
    )
    parser.add_argument(
        "--ai",
        dest="ai",
        action="store_true",
        help=(
            "add an AI analysis of the report (opt-in; sends the sanitized report to the "
            "configured OpenAI-compatible endpoint)"
        ),
    )
    parser.add_argument(
        "--ai-dry-run",
        "--ai_dry_run",
        dest="ai_dry_run",
        action="store_true",
        help=(
            "write the request the AI analysis would send instead of the report; "
            "contact nobody (implies --ai)"
        ),
    )
    parser.add_argument(
        "--yes",
        "-y",
        dest="yes",
        action="store_true",
        help="send the AI request without asking for confirmation",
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


#: Analysis paths that the search parameter JSON must not carry, with the option to use instead.
#: The CLI validates the files behind these options (for example the ground truth header), which
#: a path nested in ``--search_parameter`` would bypass.
_ANALYZE_PATH_OPTIONS = (
    ("base_path", "--base_path"),
    ("groundtruth_path", "--groundtruth_path"),
    ("save_groundtruth_path", "--save_groundtruth_path"),
)


_INPUT_OPTIONS = (
    ("index_path", "--index_path"),
    ("query_path", "--query_path"),
    ("base_path", "--base_path"),
    ("groundtruth_path", "--groundtruth_path"),
    ("dataset", "--dataset"),
)
_OUTPUT_OPTIONS = (("output", "--output"), ("save_groundtruth_path", "--save_groundtruth_path"))


def _same_file(first, second):
    """Return whether two paths name the same file, through symbolic or hard links."""
    if os.path.realpath(first) == os.path.realpath(second):
        return True
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


def _check_output_aliases(parser, args):
    """Reject an output path that is another output or one of the input files."""
    outputs = [(option, getattr(args, key)) for key, option in _OUTPUT_OPTIONS]
    outputs = [(option, path) for option, path in outputs if path is not None]
    inputs = [(option, getattr(args, key, None)) for key, option in _INPUT_OPTIONS]
    inputs = [(option, path) for option, path in inputs if path is not None]
    config = getattr(args, "_ai_config", None)
    if config is not None and config.path:
        inputs.append(("the AI config file", config.path))
    for position, (option, path) in enumerate(outputs):
        for other_option, other in outputs[position + 1 :] + inputs:
            if _same_file(path, other):
                parser.error("%s and %s must not name the same file" % (option, other_option))


def _record_input_identities(args):
    """Remember the files the inputs name now, so later checks still see them if renamed."""
    args.protected_inputs = []
    for key, option in _INPUT_OPTIONS:
        path = getattr(args, key, None)
        if path is None:
            continue
        try:
            info = os.stat(path)
        except OSError:
            info = None
        args.protected_inputs.append((option, path, info))
        if isinstance(args.save_groundtruth_path, _SaveDestination):
            args.save_groundtruth_path.protect(option, path)
    config = getattr(args, "_ai_config", None)
    if config is not None and config.path:
        try:
            config_info = os.stat(config.path)
        except OSError:
            config_info = None
        args.protected_inputs.append(("the AI config file", config.path, config_info))
        if isinstance(args.save_groundtruth_path, _SaveDestination):
            args.save_groundtruth_path.protect("the AI config file", config.path)


def _resolve_index(parser, args):
    """Resolve the index path from the positional argument or ``--index_path``."""
    positional = args.index_positional
    option = args.index_path
    if positional is None and option is None:
        parser.error("the index path is required (INDEX or --index_path)")
    if positional is not None and option is not None:
        parser.error("give the index path either as INDEX or with --index_path, not both")
    args.index_path = option if option is not None else positional


def _stream_is_terminal(stream):
    """Return whether ``stream`` is an interactive terminal."""
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _stdout_is_terminal():
    """Return whether the process stdout is an interactive terminal."""
    return _stream_is_terminal(getattr(sys, "stdout", None))


def _validate_ai(parser, args):
    """Validate the AI options, check for a terminal and load the AI configuration."""
    args._ai_config = None
    if getattr(args, "ai_dry_run", False):
        args.ai = True
    if not getattr(args, "ai", False):
        return
    stdin_tty = getattr(args, "_stdin_is_terminal", None)
    if stdin_tty is None:
        stdin_tty = _stream_is_terminal(getattr(sys, "stdin", None))
    stderr_tty = getattr(args, "_stderr_is_terminal", None)
    if stderr_tty is None:
        stderr_tty = _stream_is_terminal(getattr(sys, "stderr", None))
    if not args.ai_dry_run and not getattr(args, "yes", False):
        if not (stdin_tty and stderr_tty):
            parser.error(
                "--ai requires an interactive terminal for confirmation; pass --yes to "
                "send without confirmation"
            )
    config = load_config(require=not args.ai_dry_run)
    for warning in config.warnings:
        sys.stderr.write("%s: warning: %s\n" % (parser.prog, warning))
    args._ai_config = config


def _known_paths(args):
    """Return the paths the CLI knows about, for path redaction in the AI context."""
    paths = []
    for key in (
        "index_path",
        "query_path",
        "base_path",
        "groundtruth_path",
        "dataset",
        "output",
        "save_groundtruth_path",
    ):
        value = getattr(args, key, None)
        if value is None:
            continue
        try:
            value = os.fspath(value)
        except TypeError:
            continue
        if isinstance(value, str) and value:
            paths.append(value)
    return paths


def _confirm_ai_request(request, config):
    """Ask for confirmation on stderr; return whether the request may be sent."""
    body = encode_body(config.model, request.get("messages"))
    endpoint = request.get("endpoint") or "(endpoint not configured)"
    model = request.get("model") or "(model not configured)"
    sys.stderr.write(
        "Send %d bytes to %s with model %s? [y/N] " % (len(body), endpoint, model)
    )
    sys.stderr.flush()
    try:
        answer = sys.stdin.readline()
    except (AttributeError, OSError, ValueError):
        answer = ""
    return answer.strip().lower() in ("y", "yes")


def _record_ai_error(report, prog, error):
    message = str(error)
    report.ai = {"status": "error", "error": message}
    sys.stderr.write("%s: warning: AI analysis failed: %s\n" % (prog, message))


def _run_ai(report, args):
    """Confirm and run the AI analysis, storing the result (or error) in ``report.ai``."""
    prog = getattr(args, "_prog", _LEGACY_PROG)
    config = args._ai_config
    try:
        request = build_request(report, config, known_paths=_known_paths(args))
    except AIError as error:
        _record_ai_error(report, prog, error)
        return
    if not getattr(args, "yes", False):
        if not _confirm_ai_request(request, config):
            sys.stderr.write("%s: %s\n" % (prog, label("AI analysis skipped.", report.lang)))
            return
    try:
        report.ai = explain(report, config, request=request)
    except AIError as error:
        _record_ai_error(report, prog, error)
    except AIConfigError as error:
        _record_ai_error(report, prog, error)


def _infer_format(path):
    """Return the report format named by the extension of ``path`` (json if unknown)."""
    lowered = path.lower()
    for suffix, fmt in _FORMAT_EXTENSIONS:
        if lowered.endswith(suffix):
            return fmt
    return "json"


def _resolve_format(parser, args):
    """Resolve ``args.format`` from the explicit flag, the output extension or the terminal."""
    if args.format is not None:
        return
    if getattr(parser, "profile", "legacy") != "modern":
        args.format = "json"
        return
    if args.output is not None:
        args.format = _infer_format(args.output)
        return
    terminal = getattr(args, "_stdout_is_terminal", None)
    if terminal is None:
        terminal = _stdout_is_terminal()
    args.format = "text" if terminal else "json"


def _samples_queries(profile, args):
    """Return whether the run samples its queries from ``--base_path``."""
    return (
        profile == "modern"
        and args.query_path is None
        and args.base_path is not None
        and getattr(args, "dataset", None) is None
    )


def _resolve_missed_recall(parser, args, profile, nested):
    """Resolve the missed-recall switch and validate the caps against it."""
    embedded = isinstance(nested, dict) and "missed_recall" in nested
    explicit = args.missed_recall
    caps = (
        ("--missed_recall_max_queries", args.missed_recall_max_queries),
        ("--missed_recall_max_details", args.missed_recall_max_details),
    )
    if embedded:
        if explicit is not None:
            flag = "--missed_recall" if explicit else "--no-missed"
            parser.error(
                "--search_parameter already sets analyze.missed_recall; "
                "do not also pass %s" % (flag,)
            )
        named = [option for option, value in caps if value is not None]
        if named:
            parser.error(
                "--search_parameter already sets analyze.missed_recall; set the caps inside "
                "analyze.missed_recall instead of %s" % (", ".join(named),)
            )
        # Leave the embedded setting alone; the CLI keyword must stay out of the way.
        args.missed_recall = False
        return
    if explicit is not None:
        args.missed_recall = explicit
    elif profile == "modern":
        args.missed_recall = (
            args.query_path is not None
            or args.dataset is not None
            or _samples_queries(profile, args)
        )
    else:
        args.missed_recall = False
    for option, value in caps:
        if value is not None and not args.missed_recall:
            parser.error("%s requires missed-recall attribution (--missed_recall)" % (option,))


def _report_lang(parser, option_value):
    """Return the effective report language: ``--lang`` > ``VSAG_REPORT_LANG`` > ``"en"``.

    The environment variable is only consulted when ``--lang`` was not given, so an explicit
    flag overrides an invalid environment value without an error.  An invalid environment
    value is an argument error (exit status 2) naming the variable.
    """
    if option_value is not None:
        return normalize_lang(option_value)
    env_value = os.environ.get(REPORT_LANG_ENV)
    if env_value is None:
        return "en"
    try:
        return normalize_lang(env_value)
    except ValueError as error:
        parser.error("%s: %s" % (REPORT_LANG_ENV, error))
    return "en"  # pragma: no cover - parser.error exits


def _require_h5py(parser):
    """Import and return ``h5py``, or fail as an argument error when it is missing."""
    try:
        import h5py
    except ImportError:
        parser.error(
            "reading HDF5 datasets requires h5py; install it with "
            "'pip install pyvsag[hdf5]' or 'pip install h5py'"
        )
    return h5py


def _validate(parser, args):
    """Validate the parsed arguments and return the parsed JSON options."""
    profile = getattr(parser, "profile", "legacy")
    args._prog = parser.prog
    args._parser = parser
    _resolve_index(parser, args)
    _validate_ai(parser, args)
    h5py_module = _require_h5py(parser) if args.dataset is not None else None
    args.build_parameter = _json_object(parser, "--build_parameter", args.build_parameter)
    args.search_parameter = _json_object(parser, "--search_parameter", args.search_parameter)
    args.lang = _report_lang(parser, args.lang)
    if args.topk < 1:
        parser.error("--topk must be a positive integer, got %d" % (args.topk,))
    if args.max_queries is not None and args.max_queries < 1:
        parser.error("--max_queries must be a positive integer, got %d" % (args.max_queries,))
    sampled = False
    if profile == "modern":
        if args.sample is not None and args.sample < 1:
            parser.error("--sample must be a positive integer, got %d" % (args.sample,))
        if args.seed is not None and args.seed < 0:
            parser.error("--seed must be a non-negative integer, got %d" % (args.seed,))
        for option, value in (("--sample", args.sample), ("--seed", args.seed)):
            if value is not None and args.dataset is not None:
                parser.error("%s cannot be combined with --dataset" % (option,))
            if value is not None and (args.query_path is not None or args.base_path is None):
                parser.error("%s requires --base_path without --query_path" % (option,))
        if args.sample is None:
            args.sample = DEFAULT_SAMPLE
        if args.seed is None:
            args.seed = DEFAULT_SEED
        sampled = _samples_queries(profile, args)
    args._sampled_queries = sampled
    if args.ef is not None:
        if args.ef < 1:
            parser.error("--ef must be a positive integer, got %d" % (args.ef,))
        if args.search_parameter is not None:
            parser.error(
                "--ef and --search_parameter cannot be combined; set ef_search inside "
                "--search_parameter"
            )
    nested = (args.search_parameter or {}).get("analyze")
    if isinstance(nested, dict):
        for key, option in _ANALYZE_PATH_OPTIONS:
            if key in nested:
                parser.error(
                    "--search_parameter must not set analyze.%s; use %s instead" % (key, option)
                )
    _resolve_missed_recall(parser, args, profile, nested)
    if args.missed_recall_max_queries is not None and args.missed_recall_max_queries < 1:
        parser.error(
            "--missed_recall_max_queries must be a positive integer, got %d"
            % (args.missed_recall_max_queries,)
        )
    if args.missed_recall_max_details is not None and args.missed_recall_max_details < 0:
        parser.error(
            "--missed_recall_max_details must be a non-negative integer, got %d"
            % (args.missed_recall_max_details,)
        )
    if args.query_path is None and args.dataset is None:
        if sampled:
            if args.groundtruth_path is not None:
                parser.error("--groundtruth_path requires --query_path")
        else:
            if args.missed_recall:
                parser.error("--missed_recall requires --query_path")
            for option in ("--groundtruth_path", "--save_groundtruth_path", "--max_queries"):
                if getattr(args, option.replace("--", "").replace("-", "_")) is not None:
                    parser.error("%s requires --query_path" % (option,))
            if args.ef is not None:
                parser.error("--ef requires --query_path")
            if args.search_parameter is not None:
                parser.error("--search_parameter requires --query_path")
    if args.ef is not None:
        args.search_parameter = {"hgraph": {"ef_search": args.ef}}
    if args.groundtruth_path is not None and args.save_groundtruth_path is not None:
        parser.error(
            "--save_groundtruth_path saves a generated ground truth and cannot be combined "
            "with --groundtruth_path"
        )
    if (
        args.dataset is not None
        and args.save_groundtruth_path is not None
        and args.groundtruth_path is None
        and args.query_path is None
        and args.base_path is None
    ):
        with h5py_module.File(args.dataset, "r") as file:
            neighbors = file["neighbors"] if "neighbors" in file else None
            if (
                neighbors is not None
                and len(neighbors.shape) == 2
                and neighbors.shape[1] >= args.topk
            ):
                parser.error(
                    "--save_groundtruth_path saves a generated ground truth and cannot be "
                    "combined with the ground truth stored in the dataset ('neighbors')"
                )
    if args.save_groundtruth_path is not None:
        # Pin the directory once, so the alias check, the analysis and the publication use the
        # same directory even if it is renamed or replaced by a link while the index loads.
        try:
            args.save_groundtruth_path = _SaveDestination(args.save_groundtruth_path)
        except (OSError, ValueError) as error:
            parser.error("--save_groundtruth_path: %s" % (error,))
    _resolve_format(parser, args)
    _check_output_aliases(parser, args)
    _record_input_identities(args)
    args._gt_cache = (
        profile == "modern"
        and args.dataset is None
        and args.base_path is not None
        and args.groundtruth_path is None
        and not getattr(args, "no_cache", False)
    )
    return args


def _redirect_native_stdout():
    """Point the process stdout at stderr and return the original stdout descriptor.

    The library logs INFO records to stdout and prints its start-up banner when it is
    loaded. ``pyvsag`` opens it lazily on first use, so calling this before any native
    call also routes the banner, even with unbuffered stdio (``python -u``).
    Keeping descriptor 1 on stderr for the rest of the process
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


def _write_report(args, payload):
    """Write the report to ``--output`` unless the opened file is an input or the ground truth.

    The paths were compared before the analysis, but a link can change since then, an input
    can be renamed onto the output name, and a case-insensitive filesystem can map distinct
    names to one file. The output is therefore opened without truncation and compared by
    identity, against both the files the inputs named during validation and the files they
    name now, before anything is written.
    """
    flags = os.O_WRONLY | os.O_CREAT | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(args.output, flags, 0o666)
    try:
        opened = os.fstat(descriptor)
        protected = getattr(args, "protected_inputs", None)
        if protected is None:
            protected = [
                (option, getattr(args, key, None), None) for key, option in _INPUT_OPTIONS
            ]
        protected = [entry for entry in protected if entry[1] is not None]
        if args.save_groundtruth_path is not None:
            published = getattr(args.save_groundtruth_path, "published", None)
            protected.append(("--save_groundtruth_path", args.save_groundtruth_path, published))
        option = _matching_identity(opened, protected)
        if option is not None:
            raise ValueError(
                "--output %s names the same file as %s; the report was not written"
                % (args.output, option)
            )
        if stat.S_ISREG(opened.st_mode):
            os.ftruncate(descriptor, 0)
        _write_all(descriptor, payload)
    finally:
        os.close(descriptor)


def _bfloat16_bits(values):
    """Return the raw bfloat16 bit patterns of the float32 ``values``.

    The conversion rounds to nearest, ties to even, on the 16 dropped bits (the same rule as
    :c:func:`float` to ``bfloat16_t``). NaNs keep their exponent and get the quiet bit set, so a
    float32 NaN whose mantissa lives entirely in the dropped bits does not turn into infinity.
    Finite values above the largest bfloat16 (about ``3.3895e38``), up to ``FLT_MAX``, round to
    infinity, as the library's own float to bfloat16 conversion does.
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


def _prepare_queries(index, queries, max_queries):
    """Return ``(queries, truncated)`` after ``--max_queries`` and the index conversion."""
    total = int(queries.shape[0])
    queries = np.ascontiguousarray(queries)
    limit = max_queries
    truncated = limit is not None and limit < total
    if truncated:
        queries = np.ascontiguousarray(queries[:limit])
    return _native_dense_queries(index, queries), truncated


def _query_argument(index, args):
    """Return ``(queries, truncated)`` for the query dataset of the run."""
    kind = None if args.query_data_type == "auto" else args.query_data_type
    queries = read_vectors(
        args.query_path,
        kind=kind,
        dtype=getattr(index, "_dtype", None),
        dim=getattr(index, "_dim", None),
    )
    return _prepare_queries(index, queries, args.max_queries)


_INT8_QUERY_ERROR = (
    "query-based analysis is not supported for int8 indexes (the Python binding has no "
    "int8 query path); run without the query and base options for the static report"
)


#: ``.npy`` base dtypes cast to float32 on read (float64 is rounded to float32 precision).
_CASTABLE_NPY_BASE_DTYPES = tuple(
    np.dtype(name) for name in ("float16", "float64", "int8", "uint8")
)


_FINITE_CHECK_ROWS = 4096


def _all_finite(array):
    """Return whether ``array`` has no NaN or infinite values, checked in row blocks."""
    for start in range(0, array.shape[0], _FINITE_CHECK_ROWS):
        if not np.isfinite(array[start : start + _FINITE_CHECK_ROWS]).all():
            return False
    return True


def _read_float32_base(path, dim):
    """Return ``(array, native)`` for the base file at ``path``.

    ``array`` is the base as a float32 matrix, the native analyzer's base format.
    ``.npy`` files storing float16, int8 or uint8 are cast to float32 exactly and
    float64 files are rounded to float32 precision; ``.bvecs``/``.ivecs`` integers
    are converted only when every value is exact in float32. Any other stored dtype
    (for example a ``uint16`` bfloat16 bit pattern) is rejected rather than
    reinterpreted, and so is a base with NaN or infinite values after the
    conversion (including float64 values beyond the float32 range). ``native`` tells
    whether the native analyzer reads ``path`` directly (the VSAG dense layout).
    """
    format_name = detect_format(path)
    if format_name != "npy":
        kind = "dense" if format_name == "vsag_dense" else format_name
        array = read_vectors(path, kind=kind, dtype="float32", dim=dim)
    else:
        array = read_vectors(path, kind="npy", dim=dim)
        stored = array.dtype.newbyteorder("=")
        if stored != np.dtype(np.float32) and stored not in _CASTABLE_NPY_BASE_DTYPES:
            raise ValueError(
                "%s: dtype mismatch: the base stores %s, but the analyzer base must be "
                "float32 (float16, float64, int8 and uint8 .npy files are converted)"
                % (path, array.dtype.name)
            )
        with np.errstate(over="ignore"):
            array = np.ascontiguousarray(array, dtype=np.float32)
    if not _all_finite(array):
        raise ValueError(
            "%s: the base has NaN, infinite or out-of-float32-range values, which the "
            "analyzer base cannot represent" % (path,)
        )
    return array, format_name == "vsag_dense"


def _analyzer_base(path, dim, decoded, stack):
    """Return a base path the native analyzer can read.

    The native analyzer only reads the VSAG dense layout. ``path`` is returned
    unchanged when it already uses it; otherwise the float32 base (``decoded`` when
    the caller already read it) is written once to a temporary VSAG dense file that
    lives as long as ``stack``.
    """
    if decoded is None:
        decoded, native = _read_float32_base(path, dim)
        if native:
            return path
    directory = stack.enter_context(tempfile.TemporaryDirectory(prefix="vsag-analyze-base-"))
    target = os.path.join(directory, "base.bin")
    write_vectors(target, decoded)
    return target


def _sample_queries(index, args):
    """Return ``(queries, truncated, sample, decoded)`` for queries sampled from ``--base_path``.

    The whole base file is loaded into memory as float32 (the native analyzer's
    base format), then ``min(--sample, base rows)`` rows are drawn without
    replacement in seeded random order and converted to the index dtype.
    ``sample`` records the sampling in the report metadata: the number of rows
    drawn, the seed and the base row count. The same seed always yields the same
    queries in the same order. The order stays random so that ``--max_queries``
    and the missed-recall query cap take a random subset rather than the lowest
    base rows. ``decoded`` is the float32 base
    when the native analyzer cannot read ``--base_path`` directly (hand it to
    :func:`_analyzer_base`), or None when it can.
    """
    base, native = _read_float32_base(args.base_path, getattr(index, "_dim", None))
    total = int(base.shape[0])
    count = min(args.sample, total)
    picked = np.random.default_rng(args.seed).choice(total, size=count, replace=False)
    queries = np.ascontiguousarray(base[picked])
    limit = args.max_queries
    truncated = limit is not None and limit < count
    if truncated:
        queries = np.ascontiguousarray(queries[:limit])
    sample = {"count": count, "seed": args.seed, "base_rows": total}
    decoded = None if native else base
    return _native_dense_queries(index, queries), truncated, sample, decoded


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


def _missed_recall_argument(args):
    """Return the ``missed_recall`` value for ``analyze``, or None when it is off."""
    if not args.missed_recall:
        return None
    options = {}
    if args.missed_recall_max_queries is not None:
        options["max_queries"] = args.missed_recall_max_queries
    if args.missed_recall_max_details is not None:
        options["max_details"] = args.missed_recall_max_details
    return options or True


def _prog_name(args):
    """Return the program name used in stderr prefixes."""
    return getattr(args, "_prog", _MODERN_PROG)


def _cache_input_paths(args):
    """Return the files the cache key covers, by role."""
    return {"index": args.index_path, "base": args.base_path, "queries": args.query_path}


def _stat_identity(path):
    """Return the cheap identity of ``path`` the cache checkpoints compare."""
    info = os.stat(path)
    return (
        os.path.realpath(path),
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
    )


def _cache_input_identities(args):
    return {
        role: _stat_identity(path)
        for role, path in _cache_input_paths(args).items()
        if path is not None
    }


def _pin_cache_inputs(args):
    """Fingerprint the cached inputs before the index is loaded.

    The cache key uses these fingerprints, and the cache is only read or written while
    the files keep the same path, inode, size and mtime, so a file replaced during the
    run never files one index's ground truth under another index's key.
    """
    if not getattr(args, "_gt_cache", False):
        return
    identities = _cache_input_identities(args)
    args._gt_inputs = {
        role: _gt_cache.fingerprint(path) if path is not None else None
        for role, path in _cache_input_paths(args).items()
    }
    # A file rewritten while it was hashed would pair old bytes with a new identity.
    if _cache_input_identities(args) != identities:
        args._gt_inputs = None
    args._gt_identities = identities


_CACHE_INPUTS_CHANGED = (
    "%s: warning: an input file changed during the analysis; not %s the ground truth "
    "cache\n"
)


def _cache_inputs_unchanged(args, action):
    """Return whether the cached inputs are pinned and still match their pinned identity.

    Inputs are pinned by :func:`_pin_cache_inputs`; a caller that never pinned them
    (or pinned them while a file was changing) gets no caching.
    """
    if getattr(args, "_gt_inputs", None) is None:
        if hasattr(args, "_gt_inputs"):
            sys.stderr.write(_CACHE_INPUTS_CHANGED % (_prog_name(args), action))
        return False
    try:
        unchanged = _cache_input_identities(args) == args._gt_identities
    except OSError:
        unchanged = False
    if not unchanged:
        sys.stderr.write(_CACHE_INPUTS_CHANGED % (_prog_name(args), action))
    return unchanged


def _cache_inputs_storable(args):
    """Return whether the cached inputs may be stored under their pinned key.

    Besides the cheap identity check, the content fingerprints are taken again: a store
    runs at most once per run, and it is the one step that makes a wrong entry durable
    (for example after an in-place rewrite that restores the size and mtime).
    """
    if not _cache_inputs_unchanged(args, "writing"):
        return False
    try:
        unchanged = all(
            _gt_cache.fingerprint(path) == args._gt_inputs[role]
            for role, path in _cache_input_paths(args).items()
            if path is not None
        )
    except OSError:
        unchanged = False
    if not unchanged:
        sys.stderr.write(_CACHE_INPUTS_CHANGED % (_prog_name(args), "writing"))
    return unchanged


def _groundtruth_cache_key(index, args, sample):
    """Return the cache key of the exact ground truth this run needs."""
    pinned = args._gt_inputs
    layouts = {"base": detect_format(args.base_path)}
    if sample is not None:
        queries = {"sample": sample["count"], "seed": sample["seed"]}
    else:
        queries = pinned["queries"]
        layouts["queries"] = _query_layout(args)
    return _gt_cache.cache_key(
        index=pinned["index"],
        base=pinned["base"],
        queries=queries,
        k=args.topk,
        metric=_index_info(index, args.index_path).get("metric_type"),
        dtype=getattr(index, "_dtype", None),
        max_queries=args.max_queries,
        layouts=layouts,
    )


def _query_layout(args):
    """Return the layout the query file is decoded with (``--query_data_type`` or detected)."""
    if args.query_data_type == "auto":
        return detect_format(args.query_path)
    # The same canonicalization read_vectors applies, so aliases hash as the decoded layout.
    return _canonical_kind(args.query_path, args.query_data_type)


def _publish_cached_groundtruth(destination, ids, distances, rows, analysis):
    """Write cached ground truth to the destination of ``--save_groundtruth_path``."""
    destination.check_regular()
    staging = destination.reserve_staging()
    try:
        write_groundtruth(staging.path, ids, distances)
        destination.publish(staging, rows, analysis)
    finally:
        staging.remove()


def _drop_skipped_save(analysis):
    """Forget a skipped save of the internal ground truth cache target."""
    if not isinstance(analysis, dict):
        return
    meta = analysis.get("_analysis")
    if not isinstance(meta, dict):
        return
    skipped = meta.get("skipped")
    if isinstance(skipped, dict):
        skipped.pop("save_groundtruth_path", None)


def _hdf5_candidates(name, holder, prefix_variable):
    """Return the paths HDF5 may resolve storage file ``name`` of file ``holder`` to.

    Besides the name itself, a relative name may be resolved against the directory of
    the holding file and the prefixes of environment variable ``prefix_variable``
    (``${ORIGIN}`` standing for that directory), and HDF5 may also look up the base
    name of an absolute one there. Returning a superset is safe: these paths are only
    protected from being written.
    """
    name = os.fsdecode(name)
    origin = os.path.dirname(holder)
    prefixes = [origin]
    for prefix in os.environ.get(prefix_variable, "").split(os.pathsep):
        if prefix:
            prefixes.append(prefix.replace("${ORIGIN}", origin))
    tail = os.path.basename(name) if os.path.isabs(name) else name
    paths = [name]
    if tail != name:
        paths.append(tail)
    paths += [os.path.join(prefix, tail) for prefix in prefixes]
    return paths


def _hdf5_printf_parts(name):
    """Split virtual source ``name`` on its ``%b`` block specifiers, as HDF5 does.

    ``%%`` stands for a literal ``%`` and is never part of a specifier. Returns the
    literal parts between specifiers; a single part means ``name`` has no pattern.
    """
    parts = [""]
    index = 0
    while index < len(name):
        pair = name[index : index + 2]
        if pair == "%%":
            parts[-1] += "%"
            index += 2
        elif pair == "%b":
            parts.append("")
            index += 2
        else:
            parts[-1] += name[index]
            index += 1
    return parts


def _hdf5_matching_datasets(file, name):
    """Return the datasets of HDF5 ``file`` that virtual source dataset ``name`` maps.

    ``name`` may hold a ``%b`` block pattern, which matches every dataset path it can
    expand to.
    """
    import h5py

    literals = _hdf5_printf_parts(name)
    if len(literals) == 1:
        return [file[literals[0]]]
    literals[0] = literals[0].lstrip("/")
    pattern = re.compile("/" + "[0-9]+".join(re.escape(part) for part in literals))
    found = []

    def visit(path, item):
        if isinstance(item, h5py.Dataset) and pattern.fullmatch("/" + path):
            found.append(item)

    file.visititems(visit)
    return found


# Recorded in the traversal state when a virtual source uses a "%b" block pattern.
_HDF5_PATTERNED = "patterned virtual source"


def _hdf5_storage_files(dataset, _seen=None):
    """Return the paths of every file that stores the data of HDF5 ``dataset``.

    That is the file holding the dataset (for a dataset reached through an external
    link, the linked file), the raw files of external storage and the source files of
    a virtual dataset. The source datasets of a virtual dataset are inspected
    recursively, so their own storage files are returned too. Relative storage paths
    are expanded to every candidate :func:`_hdf5_candidates` returns.
    """
    import h5py

    holder = dataset.file.filename
    seen = set() if _seen is None else _seen
    key = (os.path.realpath(holder), dataset.name)
    if key in seen:
        return []
    seen.add(key)
    paths = [holder]
    for entry in dataset.external or ():
        paths += _hdf5_candidates(entry[0], holder, "HDF5_EXTFILE_PREFIX")
    if not dataset.is_virtual:
        return paths
    for source in dataset.virtual_sources():
        file_parts = _hdf5_printf_parts(os.fsdecode(source.file_name))
        if len(file_parts) > 1 or len(_hdf5_printf_parts(source.dset_name)) > 1:
            seen.add(_HDF5_PATTERNED)
        if file_parts == ["."]:
            names = [None]
        elif len(file_parts) == 1:
            names = _hdf5_candidates(file_parts[0], holder, "HDF5_VDS_PREFIX")
            paths += names
        else:
            # A "%b" pattern maps one source file per block; protect every match.
            patterns = _hdf5_candidates(source.file_name, holder, "HDF5_VDS_PREFIX")
            names = [
                match
                for name in patterns
                for match in glob.glob("*".join(map(glob.escape, _hdf5_printf_parts(name))))
            ]
            paths += patterns + names
        for name in names:
            try:
                if name is None:
                    for source_dataset in _hdf5_matching_datasets(dataset.file, source.dset_name):
                        paths += _hdf5_storage_files(source_dataset, seen)
                    continue
                if not os.path.isfile(name):
                    continue
                with h5py.File(name, "r") as file:
                    for source_dataset in _hdf5_matching_datasets(file, source.dset_name):
                        paths += _hdf5_storage_files(source_dataset, seen)
            except (OSError, KeyError, TypeError, ValueError):
                continue
    return paths


def _hdf5_link_files(file, path, _seen=None):
    """Return the files the external links on ``path`` in HDF5 ``file`` pass through.

    Indexing a file resolves a whole chain of external links at once (for example
    ``A/train -> B/train -> C/train``) and only exposes the final holder, so every link
    on the path is inspected before it is followed, intermediate files included.
    """
    import h5py

    seen = set() if _seen is None else _seen
    key = (os.path.realpath(file.filename), path)
    if key in seen:
        return []
    seen.add(key)
    paths = []
    parts = [part for part in path.split("/") if part]
    group = file["/"]
    for position, part in enumerate(parts):
        rest = "/".join(parts[position + 1 :])
        try:
            link = group.get(part, getlink=True)
        except (OSError, KeyError, TypeError, ValueError):
            return paths
        if isinstance(link, h5py.ExternalLink):
            target = link.path.rstrip("/") + ("/" + rest if rest else "")
            names = _hdf5_candidates(link.filename, file.filename, "HDF5_EXT_PREFIX")
            paths += names
            for name in names:
                if not os.path.exists(name):
                    continue
                try:
                    with h5py.File(name, "r") as linked:
                        paths += _hdf5_link_files(linked, target, seen)
                except (OSError, KeyError, TypeError, ValueError):
                    continue
            return paths
        if isinstance(link, h5py.SoftLink):
            target = link.path.rstrip("/") + ("/" + rest if rest else "")
            if not target.startswith("/"):
                target = group.name.rstrip("/") + "/" + target
            return paths + _hdf5_link_files(file, target, seen)
        if link is None or not rest:
            return paths
        try:
            group = group[part]
        except (OSError, KeyError, TypeError, ValueError):
            return paths
        if not isinstance(group, h5py.Group):
            return paths
    return paths


def _protect_hdf5_backing_file(args, file, name):
    """Protect the files that store HDF5 dataset ``name`` from ``--output`` and ``--save-gt``.

    A dataset can live outside the ``--dataset`` file: behind a chain of external links
    (for example the original corpus a query split links its ``train`` to), in external
    raw storage or in the sources of a virtual dataset. All those files are protected
    like the ``--dataset`` file itself.
    """
    try:
        dataset = file[name]
    except (KeyError, OSError) as error:
        # For example an external link whose target file no longer exists.
        raise ValueError(
            "cannot open HDF5 dataset '%s' in %s: %s" % (name, file.filename, error)
        ) from None
    protected = getattr(args, "protected_inputs", None)
    seen = set()
    paths = _hdf5_link_files(file, name) + _hdf5_storage_files(dataset, seen)
    if _HDF5_PATTERNED in seen:
        args.hdf5_patterned_source = name
    for path in paths:
        option = "--dataset (%s in %s)" % (name, path)
        try:
            info = os.stat(path)
        except OSError:
            info = None
        if protected is not None:
            protected.append((option, path, info))
        if isinstance(args.save_groundtruth_path, _SaveDestination):
            args.save_groundtruth_path.protect(option, path)


def _is_hdf5_file(path):
    """Return whether ``path`` is an existing HDF5 file, as HDF5's own detection reports.

    HDF5 locates the superblock itself, so a user block of any valid size is handled.
    """
    import h5py

    if not os.path.isfile(path):
        return False
    try:
        return bool(h5py.is_hdf5(path))
    except (OSError, ValueError):
        return False


def _reject_hdf5_destinations(args):
    """Refuse ``--output`` and ``--save-gt`` destinations that may store the dataset.

    The backing files of a ``--dataset`` input are protected by name, but HDF5 can
    reach further HDF5 files in ways that cannot all be enumerated (links nested in
    virtual sources, ...). Neither destination is ever meant to be an HDF5 file, so
    overwriting one is refused outright. When a dataset uses a ``%b`` patterned
    virtual source, even its non-HDF5 storage cannot be identified reliably, so any
    existing destination is refused.
    """
    patterned = getattr(args, "hdf5_patterned_source", None)
    destinations = []
    if args.output is not None:
        destinations.append(("--output", args.output))
    save = args.save_groundtruth_path
    if save is not None:
        destinations.append(("--save-gt", getattr(save, "path", save)))
    protected = set()
    for entry in getattr(args, "protected_inputs", None) or ():
        if entry[2] is not None:
            protected.add((entry[2].st_dev, entry[2].st_ino))
    for option, path in destinations:
        try:
            info = os.stat(path)
        except OSError:
            continue
        if (info.st_dev, info.st_ino) in protected:
            # A named input; the publication check reports it with a precise message.
            continue
        if patterned is not None:
            raise ValueError(
                "%s names an existing file (%s); HDF5 dataset '%s' of --dataset uses a "
                "patterned (%%b) virtual source whose storage files cannot all be "
                "identified, so existing files are never overwritten" % (option, path, patterned)
            )
        if _is_hdf5_file(path):
            raise ValueError(
                "%s names an existing HDF5 file (%s); with --dataset, HDF5 files are never "
                "overwritten because they may store the dataset" % (option, path)
            )


def _analyze_dataset(index, args, stats, info):
    """Return the analysis dict of a search run whose data comes from ``--dataset``."""
    import h5py

    prog = getattr(args, "_prog", _LEGACY_PROG)
    dim = info.get("dim")
    if dim is None:
        dim = getattr(index, "_dim", None)
    with h5py.File(args.dataset, "r") as file:
        kind = file.attrs.get("type", "dense")
        kind = kind.decode("utf-8") if isinstance(kind, bytes) else str(kind)
        if kind != "dense":
            raise ValueError("unsupported HDF5 dataset type %r: only dense is supported" % kind)
        attribute = file.attrs.get("distance")
        if attribute is not None:
            attribute = (
                attribute.decode("utf-8") if isinstance(attribute, bytes) else str(attribute)
            )
            metric = HDF5_METRICS.get(attribute)
            index_metric = info.get("metric_type")
            if metric is None:
                known = ", ".join(sorted(HDF5_METRICS))
                sys.stderr.write(
                    "%s: warning: unknown dataset distance %r (known: %s); the index metric "
                    "is not checked against it\n" % (prog, attribute, known)
                )
            elif index_metric is not None and metric != index_metric:
                sys.stderr.write(
                    "%s: warning: the dataset distance %r maps to metric %r, but the index "
                    "metric is %r\n" % (prog, attribute, metric, index_metric)
                )
        if "train" not in file:
            raise ValueError("missing required HDF5 dataset 'train' in %s" % (args.dataset,))
        for name in ("train", "test", "neighbors", "distances"):
            if name in file:
                _protect_hdf5_backing_file(args, file, name)
        _reject_hdf5_destinations(args)
        queries = None
        if args.query_path is None:
            if "test" not in file:
                raise ValueError("missing required HDF5 dataset 'test' in %s" % (args.dataset,))
            test = file["test"][...]
            if test.ndim != 2:
                raise ValueError("HDF5 dataset 'test' must be 2-dimensional")
            if dim is not None and test.shape[1] != int(dim):
                raise ValueError(
                    "the dataset has test dim %d but the index dim is %d"
                    % (test.shape[1], int(dim))
                )
            queries = test
        neighbors = None
        distances = None
        use_neighbors = False
        if args.groundtruth_path is None and "neighbors" in file:
            if args.query_path is not None or args.base_path is not None:
                sys.stderr.write(
                    "%s: warning: --dataset: ignoring stored neighbors because "
                    "--query_path/--base_path overrides the file; computing ground truth "
                    "from base\n" % (prog,)
                )
            else:
                neighbors = file["neighbors"][...]
                if neighbors.ndim != 2:
                    raise ValueError("HDF5 dataset 'neighbors' must be 2-dimensional")
                if "distances" in file:
                    candidate = file["distances"][...]
                    if candidate.shape == neighbors.shape:
                        distances = candidate
                use_neighbors = neighbors.shape[1] >= args.topk
        base = args.base_path
        if base is None and args.groundtruth_path is None and not use_neighbors:
            train_shape = file["train"].shape
            if len(train_shape) != 2:
                raise ValueError("HDF5 dataset 'train' must be 2-dimensional")
            if dim is not None and train_shape[1] != int(dim):
                raise ValueError(
                    "the dataset has train dim %d but the index dim is %d"
                    % (train_shape[1], int(dim))
                )
            count = stats.get("total_count") if isinstance(stats, dict) else None
            if count is not None and int(train_shape[0]) != int(count):
                raise ValueError(
                    "the dataset has %d train vectors but the index holds %d; "
                    "-d only applies to indexes built from train with ids 0..N-1"
                    % (train_shape[0], count)
                )
            base = np.ascontiguousarray(file["train"][...], dtype=np.float32)
    if queries is None:
        queries, truncated = _query_argument(index, args)
    else:
        queries, truncated = _prepare_queries(index, queries, args.max_queries)
    kept = int(queries.shape[0])
    groundtruth = _groundtruth_argument(args.groundtruth_path, truncated, args.max_queries)
    if neighbors is not None:
        if use_neighbors:
            if neighbors.shape[0] < kept:
                raise ValueError(
                    "HDF5 dataset 'neighbors' in %s has %d rows, fewer than the %d queries"
                    % (args.dataset, neighbors.shape[0], kept)
                )
            ids = np.ascontiguousarray(neighbors[:kept])
            if distances is not None:
                groundtruth = (ids, np.ascontiguousarray(distances[:kept]))
            else:
                groundtruth = ids
        else:
            sys.stderr.write(
                "%s: warning: the dataset stores %d neighbors per query, fewer than k=%d; "
                "computing the ground truth from train instead\n"
                % (prog, neighbors.shape[1], args.topk)
            )
    return index.analyze(
        queries,
        args.topk,
        args.search_parameter,
        groundtruth=groundtruth,
        base=base,
        save_groundtruth=args.save_groundtruth_path,
        missed_recall=_missed_recall_argument(args),
    )


def _analyze(index, args, stats, info):
    """Return the analysis dict of the run, or None for a static-only report."""
    sampled = getattr(args, "_sampled_queries", False)
    if args.dataset is None and args.query_path is None and not sampled:
        return None
    if getattr(index, "_dtype", None) == "int8":
        args._parser.error(_INT8_QUERY_ERROR)
    if args.dataset is not None:
        return _analyze_dataset(index, args, stats, info)
    if sampled:
        queries, truncated, sample, decoded_base = _sample_queries(index, args)
    else:
        queries, truncated = _query_argument(index, args)
        sample = None
        decoded_base = None
    query_count = int(queries.shape[0])
    limit = args.max_queries
    groundtruth = _groundtruth_argument(args.groundtruth_path, truncated, limit)
    extra = {}
    if sample is not None:
        extra["query_source"] = "base_sample"
        extra["query_sample"] = dict(sample)
    base = args.base_path
    save_target = args.save_groundtruth_path
    cache_key = None
    cache_hit = False
    if getattr(args, "_gt_cache", False) and _cache_inputs_unchanged(args, "reading"):
        cache_key = _groundtruth_cache_key(index, args, sample)
        cached = _gt_cache.load(cache_key, query_count, args.topk, _prog_name(args))
        if cached is None:
            extra["groundtruth_cache"] = "miss"
        else:
            ids, distances = cached
            groundtruth = (
                np.ascontiguousarray(ids[:query_count]),
                np.ascontiguousarray(distances[:query_count]),
            )
            base = None
            cache_hit = True
            extra["groundtruth_cache"] = "hit"
    missed_recall = _missed_recall_argument(args)
    with contextlib.ExitStack() as stack:
        if base is not None:
            # Decoded only on a cache miss, so a cache hit never reads the base.
            base = _analyzer_base(base, getattr(index, "_dim", None), decoded_base, stack)
            decoded_base = None
        if cache_key is not None and not cache_hit and save_target is None:
            with tempfile.TemporaryDirectory(prefix="vsag-gt-cache-") as directory:
                temp_path = os.path.join(directory, "groundtruth.gt")
                analysis = index.analyze(
                    queries,
                    args.topk,
                    args.search_parameter,
                    groundtruth=groundtruth,
                    base=base,
                    save_groundtruth=temp_path,
                    missed_recall=missed_recall,
                )
                if (
                    os.path.isfile(temp_path)
                    and os.path.getsize(temp_path) > 0
                    and _cache_inputs_storable(args)
                ):
                    _gt_cache.store(cache_key, temp_path, _prog_name(args))
                _drop_skipped_save(analysis)
        else:
            analysis = index.analyze(
                queries,
                args.topk,
                args.search_parameter,
                groundtruth=groundtruth,
                base=base,
                save_groundtruth=None if cache_hit else save_target,
                missed_recall=missed_recall,
            )
            if cache_key is not None and not cache_hit and save_target is not None:
                if getattr(save_target, "published", None) is not None and (
                    _cache_inputs_storable(args)
                ):
                    _gt_cache.store(
                        cache_key,
                        os.fspath(save_target),
                        _prog_name(args),
                        expected=save_target.published,
                    )
    if cache_hit and save_target is not None and isinstance(analysis, dict):
        _publish_cached_groundtruth(
            save_target, groundtruth[0], groundtruth[1], query_count, analysis
        )
    if isinstance(analysis, dict):
        meta = analysis.get("_analysis")
        if not isinstance(meta, dict):
            meta = {}
            analysis["_analysis"] = meta
        meta.update(extra)
        if cache_hit:
            _relabel_cached_reference(analysis)
    return analysis


def _relabel_cached_reference(analysis):
    """Report a cached ground truth as derived from ``--base_path``.

    The cache only holds ground truth computed exactly from the base, so a warm run has
    the same exact reference as a cold one; only the native source label differs.
    """
    missed = analysis.get("missed_recall")
    reference = missed.get("reference") if isinstance(missed, dict) else None
    if isinstance(reference, dict) and reference.get("source") == "groundtruth":
        reference["source"] = "base"


_BASE_PATH_WARNING = (
    "%s: warning: --base_path is only used for the search analysis (with "
    "--query_path); ignoring it for the static analysis of this %s index\n"
)


def _static_stats(index, args):
    """Return the static analysis of ``index``, warning when ``--base_path`` cannot apply.

    ``--base_path`` only feeds the search analysis. Static-only runs get a note on stderr
    instead of a silently different report.
    """
    if (
        args.base_path is None
        or args.query_path is not None
        or args.dataset is not None
        or getattr(args, "_sampled_queries", False)
    ):
        return index.get_stats()
    prog = getattr(args, "_prog", _LEGACY_PROG)
    sys.stderr.write(
        _BASE_PATH_WARNING % (prog, getattr(index, "_name", "") or "unknown")
    )
    return index.get_stats()


def _unsaved_groundtruth_reason(analysis, args):
    """Return why ``--save_groundtruth_path`` was not written, or None when it was."""
    if args.save_groundtruth_path is None or analysis is None:
        return None
    skipped = (analysis.get("_analysis") or {}).get("skipped") or {}
    return skipped.get("save_groundtruth_path")


def _check_supported_index(args):
    """Reject index types other than HGraph before the index is loaded."""
    name = ""
    if args.build_parameter is not None:
        name = _parse_name(json.dumps(args.build_parameter))
    if not name:
        # Like the native loader, an override without a type keeps the footer's index name.
        name = inspect_file(args.index_path).get("index_name") or ""
    if name.lower() not in _SUPPORTED_INDEXES:
        raise ValueError(
            "only HGraph indexes are supported; the type of %s is %s"
            % (args.index_path, name if name else "unknown")
        )


def _run(args, stdout_descriptor):
    """Load the index, analyze it and write the report; return the exit status."""
    if args.quiet:
        set_logger_off()
    _check_supported_index(args)
    _pin_cache_inputs(args)
    index = Index.from_file(args.index_path, args.build_parameter)
    stats = _static_stats(index, args)
    info = _index_info(index, args.index_path)
    analysis = _analyze(index, args, stats, info)
    if args.dataset is not None and isinstance(analysis, dict):
        meta = analysis.get("_analysis")
        if not isinstance(meta, dict):
            meta = {}
            analysis["_analysis"] = meta
        meta["dataset"] = os.path.basename(args.dataset)
    unsaved = _unsaved_groundtruth_reason(analysis, args)
    missed_recall = analysis.get("missed_recall") if isinstance(analysis, dict) else None
    report = build_report(
        stats=stats,
        analysis=analysis,
        missed_recall=missed_recall,
        index=info,
        lang=args.lang,
    )
    if getattr(args, "ai_dry_run", False):
        request = build_request(report, args._ai_config, known_paths=_known_paths(args))
        text = json.dumps(request, indent=2, ensure_ascii=False)
    else:
        if getattr(args, "ai", False):
            _run_ai(report, args)
        text = render_report(report, args.format)
    payload = (text.rstrip("\n") + "\n").encode("utf-8")
    if args.output is not None:
        _write_report(args, payload)
    else:
        _write_all(stdout_descriptor, payload)
    if unsaved is not None:
        sys.stderr.write(
            "%s: ground truth was not saved to %s: %s\n"
            % (getattr(args, "_prog", _LEGACY_PROG), args.save_groundtruth_path, unsaved)
        )
        return 1
    return 0


def main(argv=None, *, prog=None, profile="legacy"):
    """Run the command line tool and return its exit status.

    ``argv`` defaults to ``sys.argv[1:]``. Unexpected failures while loading the index,
    reading a dataset or running the analysis are reported as
    ``<prog>: <message>`` on stderr and return ``1``; argument errors exit
    with status ``2`` through :mod:`argparse`.

    ``profile`` selects the argument conventions: ``"legacy"`` matches the historical
    ``pyvsag-analyze-index`` flags (``-q`` quiet, ``k=100``, json output, missed recall opt-in),
    while ``"modern"`` (``pyvsag analyze``) gives ``-q`` to the query path, defaults ``k=10``,
    infers the format and enables missed recall when a query dataset is given.

    This function is meant to run as a process entry point: it permanently redirects the
    process stdout descriptor to stderr (see :func:`_redirect_native_stdout`) so that
    native VSAG log output stays off stdout, and writes the report to the original
    descriptor. Code that embeds the diagnosis report in a larger program should call
    :func:`pyvsag.analyze.build_report` and :func:`pyvsag.analyze.render_report` instead,
    because after :func:`main` returns the process stdout still points at stderr.
    """
    parser = _build_parser(profile=profile, prog=prog)
    try:
        # ``--help`` and parse failures exit through argparse before the swap, so the help
        # text still reaches the real stdout; everything after it is routed as documented.
        args = parser.parse_args(argv)
        # Recorded before the swap: after it, descriptor 1 points at stderr.
        args._stdout_is_terminal = _stdout_is_terminal()
        args._stdin_is_terminal = _stream_is_terminal(getattr(sys, "stdin", None))
        args._stderr_is_terminal = _stream_is_terminal(getattr(sys, "stderr", None))
        stdout_descriptor = _redirect_native_stdout()
        args = _validate(parser, args)
        try:
            return _run(args, stdout_descriptor)
        finally:
            if isinstance(args.save_groundtruth_path, _SaveDestination):
                args.save_groundtruth_path.close()
    except REPORTED_ERRORS as error:
        sys.stderr.write("%s: %s\n" % (parser.prog, error))
        return 1
