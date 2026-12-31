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

"""Tests for the ``pyvsag-analyze-index`` command line tool.

Every case runs the tool in a subprocess through ``python -m pyvsag.analyze`` with the
current environment, so the inherited ``PYTHONPATH`` and ``PYVSAG_LIBRARY`` of a source
tree run and the installed wheel layout are both covered.
"""

import argparse
import errno
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import struct
import sys
import sysconfig
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pyvsag
import pytest

from pyvsag.analyze import _cli as _cli_module
from pyvsag.analyze.readers import read_groundtruth, read_vectors, write_groundtruth, write_vectors
from pyvsag.analyze.report import normalize_missed_recall

DIM = 16
COUNT = 500
QUERY_COUNT = 8
TOPK = 10
GT_DEPTH = 10
SEED = 2024

HGRAPH_PARAMS = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": DIM,
    "index_param": {
        "base_quantization_type": "fp32",
        "max_degree": 16,
        "ef_construction": 64,
    },
}

HALF_DTYPES = (("float16", "fp16"), ("bfloat16", "bf16"))

TOP_LEVEL_KEYS = {
    "analysis_meta",
    "findings",
    "index",
    "reference",
    "report_version",
    "stats",
}


def _dataset():
    rng = np.random.default_rng(SEED)
    base = rng.standard_normal((COUNT, DIM), dtype=np.float32)
    queries = rng.standard_normal((QUERY_COUNT, DIM), dtype=np.float32)
    ids = np.arange(COUNT, dtype=np.int64)
    return base, ids, queries


def _half_params(dtype, quantization):
    return {
        "dtype": dtype,
        "metric_type": "l2",
        "dim": DIM,
        "index_param": {
            "base_quantization_type": quantization,
            "max_degree": 16,
            "ef_construction": 64,
        },
    }


def _bfloat16_bits(values):
    """Truncate float32 to bfloat16 bits, independently of the CLI conversion."""
    bits = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32) >> 16
    return bits.astype(np.uint16)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """Index file plus dense, npy, mismatched and ground truth datasets."""
    directory = tmp_path_factory.mktemp("analyze-cli")
    base, ids, queries = _dataset()
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    index.build(base, ids, COUNT, DIM)
    index.save(str(directory / "index.bin"))
    write_vectors(str(directory / "base.bin"), base)
    write_vectors(str(directory / "queries.bin"), queries)
    np.save(str(directory / "queries.npy"), queries)
    write_vectors(str(directory / "bad_queries.bin"), queries[:, : DIM // 2])
    distances = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(axis=2)
    gt_ids = np.argsort(distances, axis=1)[:, :GT_DEPTH].astype(np.int64)
    write_groundtruth(str(directory / "gt.bin"), gt_ids, np.zeros(gt_ids.shape, np.float32))
    return directory


def _cli(*args, env=None):
    environment = None
    if env is not None:
        environment = dict(os.environ)
        environment.update(env)
    return subprocess.run(
        [sys.executable, "-m", "pyvsag.analyze", *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=environment,
    )


@pytest.fixture(scope="module")
def half_workdir(tmp_path_factory):
    """float16 and bfloat16 HGraph indexes built from the same dataset, plus float32 queries."""
    directory = tmp_path_factory.mktemp("analyze-cli-half")
    base, ids, queries = _dataset()
    for dtype, quantization in HALF_DTYPES:
        vectors = base.astype(np.float16) if dtype == "float16" else _bfloat16_bits(base)
        index = pyvsag.Index("hgraph", _half_params(dtype, quantization))
        index.build(vectors, ids, COUNT, DIM)
        index.save(str(directory / (dtype + ".bin")))
    write_vectors(str(directory / "queries.bin"), queries)
    return directory


#: Runs the CLI in-process with ``Index.get_stats`` instrumented to record each call.
_RECORD_STATS_SCRIPT = """
import json
import sys

from pyvsag import Index
from pyvsag.analyze import _cli

record_path, argv = sys.argv[1], sys.argv[2:]
calls = []
original = Index.get_stats


def get_stats(self):
    calls.append({})
    return original(self)


Index.get_stats = get_stats
status = _cli.main(argv)
with open(record_path, "w", encoding="utf-8") as stream:
    json.dump({"status": status, "calls": calls}, stream)
"""


def _cli_recording_stats(record, *args):
    """Run the CLI with ``Index.get_stats`` recorded into ``record``; return the process."""
    return subprocess.run(
        [sys.executable, "-c", _RECORD_STATS_SCRIPT, str(record), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def _stats_calls(record):
    payload = json.loads(record.read_text(encoding="utf-8"))
    assert payload["status"] == 0
    return payload["calls"]


def _recall(payload):
    analysis = payload["analysis"]
    recall = analysis["recall_query"]
    assert isinstance(recall, float)
    assert 0.0 <= recall <= 1.0
    return recall


def test_static_analysis_prints_clean_json(workdir):
    result = _cli("-i", str(workdir / "index.bin"))
    assert result.returncode == 0, result.stderr
    assert "[info]" not in result.stdout
    payload = json.loads(result.stdout)
    assert set(payload) == TOP_LEVEL_KEYS
    assert "analysis" not in payload
    assert payload["index"]["index_name"] == "hgraph"
    assert payload["index"]["dim"] == DIM
    assert payload["index"]["data_type"] == "float32"
    assert payload["analysis_meta"]["analysis_type"] == "stats"


def test_quiet_keeps_stdout_clean(workdir):
    result = _cli("--index_path", str(workdir / "index.bin"), "--quiet")
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["analysis_meta"]["analysis_type"] == "stats"


def test_query_analysis_saves_and_reuses_groundtruth(workdir, tmp_path):
    saved = tmp_path / "gt_saved.bin"
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "--query_path",
        str(workdir / "queries.bin"),
        "--topk",
        str(TOPK),
        "--max_queries",
        "5",
        "--save_groundtruth_path",
        str(saved),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    _recall(payload)
    assert payload["analysis_meta"]["analysis_type"] == "search"
    assert payload["analysis_meta"]["sample_count"] == 5
    assert payload["analysis_meta"]["topk"] == TOPK
    assert saved.is_file() and saved.stat().st_size > 0

    # Same number of queries as the saved ground truth.
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "-k",
        str(TOPK),
        "--groundtruth_path",
        str(saved),
        "--max_queries",
        "5",
    )
    assert result.returncode == 0, result.stderr
    _recall(json.loads(result.stdout))

    # Fewer queries than the saved ground truth rows: the file is sliced.
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "-k",
        str(TOPK),
        "--groundtruth_path",
        str(saved),
        "--max_queries",
        "3",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    _recall(payload)
    assert payload["analysis_meta"]["sample_count"] == 3


def test_groundtruth_without_truncation(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "-k",
        str(TOPK),
        "--groundtruth_path",
        str(workdir / "gt.bin"),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    _recall(payload)
    assert payload["analysis_meta"]["sample_count"] == QUERY_COUNT


def test_npy_queries_and_explicit_data_type(workdir):
    for extra in ((), ("--query_data_type", "npy")):
        result = _cli(
            "-i",
            str(workdir / "index.bin"),
            "-qp",
            str(workdir / "queries.npy"),
            "-k",
            str(TOPK),
            *extra,
        )
        assert result.returncode == 0, result.stderr
        _recall(json.loads(result.stdout))


def test_query_analysis_reports_a_named_reference(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "-k",
        str(TOPK),
        "--format",
        "json",
    )
    assert result.returncode == 0, result.stderr
    reference = json.loads(result.stdout)["reference"]
    assert reference["type"] != "unknown"


@pytest.mark.parametrize(
    "fmt, prefix",
    [
        ("json", "{"),
        ("text", "VSAG index diagnosis report"),
        ("markdown", "# VSAG index diagnosis report"),
        ("html", "<!DOCTYPE html>"),
    ],
)
def test_each_format(workdir, fmt, prefix):
    result = _cli("-i", str(workdir / "index.bin"), "--format", fmt)
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith(prefix)
    if fmt == "json":
        json.loads(result.stdout)


def test_output_file(workdir, tmp_path):
    target = tmp_path / "report.txt"
    result = _cli(
        "-i", str(workdir / "index.bin"), "--format", "text", "--output", str(target)
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert "VSAG index diagnosis report" in target.read_text(encoding="utf-8")


def test_legacy_and_dash_spellings(workdir):
    legacy = _cli(
        "--index_path",
        str(workdir / "index.bin"),
        "--query_path",
        str(workdir / "queries.bin"),
        "--search_parameter",
        json.dumps({"hgraph": {"ef_search": 64}}),
        "--topk",
        str(TOPK),
    )
    dashed = _cli(
        "--index-path",
        str(workdir / "index.bin"),
        "--query-path",
        str(workdir / "queries.bin"),
        "--search-parameter",
        json.dumps({"hgraph": {"ef_search": 64}}),
        "--top-k",
        str(TOPK),
    )
    assert legacy.returncode == 0, legacy.stderr
    assert dashed.returncode == 0, dashed.stderr
    assert _recall(json.loads(legacy.stdout)) == _recall(json.loads(dashed.stdout))


def test_missing_index_file(tmp_path):
    result = _cli("-i", str(tmp_path / "absent.bin"))
    assert result.returncode == 1
    assert result.stdout == ""
    assert "pyvsag-analyze-index:" in result.stderr
    assert "Traceback" not in result.stderr


def test_bad_search_parameter(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "--search_parameter",
        '{"hgraph": ',
    )
    assert result.returncode != 0
    assert result.stdout == ""
    assert "--search_parameter" in result.stderr


@pytest.mark.parametrize(
    "key", ["base_path", "groundtruth_path", "save_groundtruth_path"]
)
def test_search_parameter_rejects_nested_analysis_paths(workdir, key):
    parameter = {"hgraph": {"ef_search": 64}, "analyze": {key: str(workdir / "base.bin")}}
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "--search_parameter",
        json.dumps(parameter),
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "analyze.%s" % key in result.stderr
    assert "--%s" % key in result.stderr


def test_save_groundtruth_cannot_be_combined_with_groundtruth(workdir, tmp_path):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "--groundtruth_path",
        str(workdir / "gt.bin"),
        "--save_groundtruth_path",
        str(tmp_path / "out.gt"),
    )
    assert result.returncode == 2
    assert "cannot be combined" in result.stderr
    assert not (tmp_path / "out.gt").exists()


def test_failed_groundtruth_save_exits_non_zero_and_keeps_the_file(tmp_path):
    base, ids, queries = _dataset()
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    index.build(base, ids + (1 << 31), COUNT, DIM)
    index.save(str(tmp_path / "index.bin"))
    write_vectors(str(tmp_path / "base.bin"), base)
    write_vectors(str(tmp_path / "queries.bin"), queries)
    saved = tmp_path / "saved.gt"
    saved.write_bytes(b"previous ground truth")
    result = _cli(
        "-i",
        str(tmp_path / "index.bin"),
        "-qp",
        str(tmp_path / "queries.bin"),
        "--base_path",
        str(tmp_path / "base.bin"),
        "--save_groundtruth_path",
        str(saved),
        "--quiet",
    )
    assert result.returncode == 1
    assert json.loads(result.stdout)["analysis_meta"]["analysis_type"] == "search"
    assert "ground truth was not saved to" in result.stderr
    assert saved.read_bytes() == b"previous ground truth"


def test_output_cannot_be_the_saved_groundtruth(workdir, tmp_path):
    saved = tmp_path / "saved.gt"
    saved.write_bytes(b"previous ground truth")
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "--save_groundtruth_path",
        str(saved),
        "--output",
        str(saved),
    )
    assert result.returncode == 2
    assert "--output and --save_groundtruth_path must not name the same file" in result.stderr
    assert saved.read_bytes() == b"previous ground truth"


@pytest.mark.parametrize("link", [os.link, os.symlink])
def test_output_cannot_alias_an_input(workdir, tmp_path, link):
    alias = tmp_path / "report.json"
    link(workdir / "index.bin", alias)
    size = (workdir / "index.bin").stat().st_size
    result = _cli("-i", str(workdir / "index.bin"), "--output", str(alias))
    assert result.returncode == 2
    assert "--output and --index_path must not name the same file" in result.stderr
    assert (workdir / "index.bin").stat().st_size == size


def test_groundtruth_requires_query_path(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "--groundtruth_path", str(workdir / "gt.bin"))
    assert result.returncode != 0
    assert result.stdout == ""
    assert "--query_path" in result.stderr


def test_query_dim_mismatch(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "-qp", str(workdir / "bad_queries.bin"))
    assert result.returncode == 1
    assert result.stdout == ""
    assert "dim mismatch" in result.stderr


@pytest.mark.parametrize("dtype", [dtype for dtype, _ in HALF_DTYPES])
def test_static_analysis_of_half_precision_index(half_workdir, dtype):
    result = _cli("-i", str(half_workdir / (dtype + ".bin")))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["index"]["data_type"] == dtype
    assert payload["analysis_meta"]["analysis_type"] == "stats"


@pytest.mark.parametrize("dtype", [dtype for dtype, _ in HALF_DTYPES])
def test_query_analysis_of_half_precision_index(half_workdir, dtype):
    result = _cli(
        "-i",
        str(half_workdir / (dtype + ".bin")),
        "-qp",
        str(half_workdir / "queries.bin"),
        "-k",
        str(TOPK),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["index"]["data_type"] == dtype
    assert payload["analysis_meta"]["analysis_type"] == "search"
    _recall(payload)


def test_bfloat16_bits_round_to_nearest_even_and_keep_nan():
    from pyvsag.analyze._cli import _bfloat16_bits

    values = np.array(
        [[1.0, -2.0, 0.0, 1.0 + 2.0**-8, 1.0 + 3.0 * 2.0**-8]], dtype=np.float32
    )
    bits = _bfloat16_bits(values)
    assert bits.dtype == np.uint16
    assert bits.shape == values.shape
    # 1.0, -2.0, 0.0, then two exact halfway values: ties go to the even mantissa.
    np.testing.assert_array_equal(
        bits[0], np.array([0x3F80, 0xC000, 0x0000, 0x3F80, 0x3F82], dtype=np.uint16)
    )

    specials = np.array([0x7FC00000, 0x7F800001, 0x7F800000, 0xFF800000], dtype=np.uint32)
    np.testing.assert_array_equal(
        _bfloat16_bits(specials.view(np.float32)),
        np.array([0x7FC0, 0x7FC0, 0x7F80, 0xFF80], dtype=np.uint16),
    )

    # The largest bfloat16 stays finite; values that round above it overflow to infinity.
    edges = np.array([0x7F7F0000, 0x7F7F7FFF, 0x7F7F8000, 0x7F7FFFFF, 0xFF7FFFFF], np.uint32)
    np.testing.assert_array_equal(
        _bfloat16_bits(edges.view(np.float32)),
        np.array([0x7F7F, 0x7F7F, 0x7F80, 0x7F80, 0xFF80], dtype=np.uint16),
    )


def test_query_analysis_with_base_path(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "--base_path",
        str(workdir / "base.bin"),
        "-k",
        str(TOPK),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    _recall(payload)
    assert payload["reference"]["type"] == "exact"


def test_base_path_without_query_path_warns(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "--base_path", str(workdir / "queries.bin"))
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["analysis_meta"]["analysis_type"] == "stats"
    assert "warning:" in result.stderr
    assert "--base_path is only used for the search analysis" in result.stderr


def test_search_parameter_without_query_path_requires_query_path(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "-sp", '{"hgraph": {"ef_search": 8}}')
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--search_parameter requires --query_path" in result.stderr
    # --base_path no longer makes --search_parameter meaningful without queries.
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "-sp",
        '{"hgraph": {"ef_search": 8}}',
        "--base_path",
        str(workdir / "queries.bin"),
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--search_parameter requires --query_path" in result.stderr


def test_base_path_ignored_by_static_analysis(workdir, tmp_path):
    record = tmp_path / "calls.json"
    result = _cli_recording_stats(
        record,
        "-i",
        str(workdir / "index.bin"),
        "--base_path",
        str(workdir / "queries.bin"),
        "-o",
        str(tmp_path / "report.json"),
    )
    assert result.returncode == 0, result.stderr
    assert _stats_calls(record) == [{}]
    assert "warning:" in result.stderr
    assert "--base_path is only used for the search analysis" in result.stderr


def test_help():
    result = _cli("--help")
    assert result.returncode == 0
    assert "usage: pyvsag-analyze-index" in result.stdout


def _console_script():
    """Return the installed ``pyvsag-analyze-index`` script, or None outside a wheel."""
    try:
        distribution = importlib.metadata.distribution("pyvsag")
    except importlib.metadata.PackageNotFoundError:
        return None
    names = {entry.name for entry in distribution.entry_points if entry.group == "console_scripts"}
    if "pyvsag-analyze-index" not in names:
        return None
    candidates = [
        shutil.which("pyvsag-analyze-index"),
        os.path.join(os.path.dirname(sys.executable), "pyvsag-analyze-index"),
        os.path.join(sysconfig.get_path("scripts"), "pyvsag-analyze-index"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def test_installed_console_script(workdir):
    script = _console_script()
    if script is None:
        pytest.skip("pyvsag is not installed as a wheel with console scripts")

    def run(*args):
        return subprocess.run([script, *args], capture_output=True, text=True, timeout=120)

    result = run("--help")
    assert result.returncode == 0, result.stderr
    assert "usage: pyvsag-analyze-index" in result.stdout

    result = run("-i", str(workdir / "index.bin"))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["index"]["index_name"] == "hgraph"


@pytest.mark.parametrize("target", ["index_path", "save_groundtruth_path"])
def test_report_never_overwrites_a_file_relinked_after_validation(tmp_path, target):
    files = {}
    for key in ("index_path", "save_groundtruth_path"):
        files[key] = tmp_path / (key + ".bin")
        files[key].write_bytes(b"precious " + key.encode())
    # The output passed validation, then became a link to the index or the published ground
    # truth, as with a swapped symbolic link or two names on a case-insensitive filesystem.
    output = tmp_path / "report.json"
    if target == "index_path":
        output.symlink_to(files[target])
    else:
        os.link(str(files[target]), str(output))
    args = argparse.Namespace(
        index_path=str(files["index_path"]),
        query_path=None,
        base_path=None,
        groundtruth_path=None,
        save_groundtruth_path=str(files["save_groundtruth_path"]),
        output=str(output),
    )
    with pytest.raises(ValueError, match="names the same file as"):
        _cli_module._write_report(args, b"report\n")
    for key, path in files.items():
        assert path.read_bytes() == b"precious " + key.encode()

    output.unlink()
    _cli_module._write_report(args, b"report\n")
    assert output.read_bytes() == b"report\n"


def _validated_args(tmp_path, *extra):
    parser = _cli_module._build_parser()
    args = parser.parse_args(["-i", str(tmp_path / "index.bin")] + list(extra))
    return _cli_module._validate(parser, args)


def test_report_never_truncates_an_index_rotated_onto_the_output(tmp_path):
    index_path = tmp_path / "index.bin"
    index_path.write_bytes(b"original index")
    output = tmp_path / "report.json"
    args = _validated_args(tmp_path, "--output", str(output))
    # A producer rotates the analyzed index onto the output name and installs a new index.
    os.rename(str(index_path), str(output))
    index_path.write_bytes(b"new index")
    with pytest.raises(ValueError, match="names the same file as --index_path"):
        _cli_module._write_report(args, b"report\n")
    assert output.read_bytes() == b"original index"


def test_report_never_truncates_a_published_groundtruth_rotated_onto_the_output(tmp_path):
    (tmp_path / "index.bin").write_bytes(b"index")
    destination_path = tmp_path / "gt.bin"
    output = tmp_path / "report.json"
    args = _validated_args(
        tmp_path,
        "-qp",
        str(tmp_path / "q.bin"),
        "--save_groundtruth_path",
        str(destination_path),
        "--output",
        str(output),
    )
    destination = args.save_groundtruth_path
    staging = destination.reserve_staging()
    groundtruth = struct.pack("<II", 1, 1) + b"\0" * 8
    try:
        with open(staging.path, "wb") as stream:
            stream.write(groundtruth)
        destination.publish(staging, 1, {})
    finally:
        staging.remove()
    try:
        # The published ground truth is rotated onto the output and its name is left empty.
        os.rename(str(destination_path), str(output))
        with pytest.raises(ValueError, match="names the same file as --save_groundtruth_path"):
            _cli_module._write_report(args, b"report\n")
    finally:
        destination.close()
    assert output.read_bytes() == groundtruth


def test_saved_groundtruth_never_replaces_the_current_target_of_an_input_link(tmp_path):
    snapshot_a = tmp_path / "a.bin"
    snapshot_a.write_bytes(b"snapshot a")
    latest = tmp_path / "latest"
    latest.symlink_to(snapshot_a)
    destination_path = tmp_path / "gt.bin"
    parser = _cli_module._build_parser()
    args = parser.parse_args(
        [
            "-i",
            str(latest),
            "-qp",
            str(tmp_path / "q.bin"),
            "--save_groundtruth_path",
            str(destination_path),
        ]
    )
    args = _cli_module._validate(parser, args)
    # A producer installs snapshot B at the save path and repoints latest to it.
    destination_path.write_bytes(b"snapshot b")
    latest.unlink()
    latest.symlink_to(destination_path)
    destination = args.save_groundtruth_path
    staging = destination.reserve_staging()
    report = {}
    try:
        with open(staging.path, "wb") as stream:
            stream.write(struct.pack("<II", 1, 1) + b"\0" * 8)
        destination.publish(staging, 1, report)
    finally:
        staging.remove()
        destination.close()
    assert destination_path.read_bytes() == b"snapshot b"
    assert "--index_path" in report["_analysis"]["skipped"]["save_groundtruth_path"]


def test_saved_groundtruth_never_replaces_an_index_rotated_onto_it(tmp_path):
    index_path = tmp_path / "index.bin"
    index_path.write_bytes(b"original index")
    destination_path = tmp_path / "gt.bin"
    args = _validated_args(
        tmp_path, "-qp", str(tmp_path / "q.bin"), "--save_groundtruth_path", str(destination_path)
    )
    destination = args.save_groundtruth_path
    staging = destination.reserve_staging()
    try:
        with open(staging.path, "wb") as stream:
            stream.write(struct.pack("<II", 1, 1) + b"\0" * 8)
        os.rename(str(index_path), str(destination_path))
        index_path.write_bytes(b"new index")
        report = {}
        destination.publish(staging, 1, report)
    finally:
        staging.remove()
        destination.close()
    assert destination_path.read_bytes() == b"original index"
    reason = report["_analysis"]["skipped"]["save_groundtruth_path"]
    assert "same file as --index_path" in reason


def test_saved_groundtruth_survives_a_rotation_during_publication(tmp_path, monkeypatch):
    index_path = tmp_path / "index.bin"
    index_path.write_bytes(b"original index")
    destination_path = tmp_path / "gt.bin"
    destination_path.write_bytes(b"old ground truth")
    args = _validated_args(
        tmp_path, "-qp", str(tmp_path / "q.bin"), "--save_groundtruth_path", str(destination_path)
    )
    destination = args.save_groundtruth_path
    staging = destination.reserve_staging()
    real_link = os.link

    def rotate_then_link(*link_args, **kwargs):
        # The producer rotates the index onto the destination after the old file moved aside.
        if not destination_path.exists():
            os.rename(str(index_path), str(destination_path))
        return real_link(*link_args, **kwargs)

    monkeypatch.setattr(os, "link", rotate_then_link)
    try:
        with open(staging.path, "wb") as stream:
            stream.write(struct.pack("<II", 1, 1) + b"\0" * 8)
        report = {}
        destination.publish(staging, 1, report)
    finally:
        staging.remove()
        destination.close()
    assert destination_path.read_bytes() == b"original index"
    reason = report["_analysis"]["skipped"]["save_groundtruth_path"]
    assert "another file was created" in reason
    kept = [p for p in tmp_path.iterdir() if p.name.endswith(".displaced")]
    assert [p.read_bytes() for p in kept] == [b"old ground truth"]


def test_publication_to_a_free_name_never_moves_anything(tmp_path, monkeypatch):
    destination_path = tmp_path / "gt.bin"
    (tmp_path / "index.bin").write_bytes(b"index")
    args = _validated_args(
        tmp_path, "-qp", str(tmp_path / "q.bin"), "--save_groundtruth_path", str(destination_path)
    )
    destination = args.save_groundtruth_path
    staging = destination.reserve_staging()
    groundtruth = struct.pack("<II", 1, 1) + b"\0" * 8

    def no_rename(*rename_args, **kwargs):
        raise AssertionError("a free name is published with a single link")

    try:
        with open(staging.path, "wb") as stream:
            stream.write(groundtruth)
        monkeypatch.setattr(os, "rename", no_rename)
        destination.publish(staging, 1, {})
        monkeypatch.undo()
    finally:
        staging.remove()
        destination.close()
    assert destination_path.read_bytes() == groundtruth


def test_failed_publication_never_deletes_the_previous_file(tmp_path, monkeypatch):
    destination_path = tmp_path / "gt.bin"
    destination_path.write_bytes(b"old ground truth")
    (tmp_path / "index.bin").write_bytes(b"index")
    args = _validated_args(
        tmp_path, "-qp", str(tmp_path / "q.bin"), "--save_groundtruth_path", str(destination_path)
    )
    destination = args.save_groundtruth_path
    staging = destination.reserve_staging()

    def broken_chmod(*chmod_args, **kwargs):
        raise PermissionError("chmod failed")

    try:
        with open(staging.path, "wb") as stream:
            stream.write(struct.pack("<II", 1, 1) + b"\0" * 8)
        monkeypatch.setattr(os, "chmod", broken_chmod)
        with pytest.raises(PermissionError):
            destination.publish(staging, 1, {})
        monkeypatch.undo()
    finally:
        staging.remove()
        destination.close()
    assert destination_path.read_bytes() == b"old ground truth"


def test_publication_without_hard_links_never_replaces(tmp_path, monkeypatch):
    destination_path = tmp_path / "gt.bin"
    destination_path.write_bytes(b"old ground truth")
    (tmp_path / "index.bin").write_bytes(b"index")
    args = _validated_args(
        tmp_path, "-qp", str(tmp_path / "q.bin"), "--save_groundtruth_path", str(destination_path)
    )
    destination = args.save_groundtruth_path
    staging = destination.reserve_staging()
    groundtruth = struct.pack("<II", 1, 1) + b"\0" * 8

    def no_link(*link_args, **kwargs):
        raise OSError(errno.EROFS, "read-only file system")

    report = {}
    try:
        with open(staging.path, "wb") as stream:
            stream.write(groundtruth)
        monkeypatch.setattr(os, "link", no_link)
        destination.publish(staging, 1, report)
        monkeypatch.undo()
    finally:
        staging.remove()
        destination.close()
    assert destination_path.read_bytes() == b"old ground truth"
    reason = report["_analysis"]["skipped"]["save_groundtruth_path"]
    assert "could not be linked into place" in reason and "read-only file system" in reason
    kept = list(tmp_path.glob(".gt.bin.*.groundtruth"))
    assert len(kept) == 1 and kept[0].read_bytes() == groundtruth


def test_saved_groundtruth_destination_is_fixed_at_validation(tmp_path):
    # A directory link on the save path is resolved during validation, so relinking it to the
    # index directory while the index loads cannot make the publication replace the index.
    inputs = tmp_path / "inputs"
    run = tmp_path / "run"
    inputs.mkdir()
    run.mkdir()
    index_path = inputs / "index.bin"
    index_path.write_bytes(b"precious index")
    latest = tmp_path / "latest"
    latest.symlink_to(run)
    parser = _cli_module._build_parser()
    args = parser.parse_args(
        [
            "-i",
            str(index_path),
            "-qp",
            str(tmp_path / "queries.bin"),
            "--save_groundtruth_path",
            str(latest / "index.bin"),
        ]
    )
    args = _cli_module._validate(parser, args)
    latest.unlink()
    latest.symlink_to(inputs)
    assert os.fspath(args.save_groundtruth_path) == os.path.join(os.path.realpath(run), "index.bin")
    args.save_groundtruth_path.close()


def test_single_row_fvecs_queries(workdir, tmp_path):
    _, _, queries = _dataset()
    path = tmp_path / "one.fvecs"
    row = np.concatenate([np.array([DIM], dtype=np.int32).view(np.float32), queries[0]])
    row.astype("<f4").tofile(str(path))
    result = _cli("-i", str(workdir / "index.bin"), "-qp", str(path), "-k", str(TOPK))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["analysis_meta"]["sample_count"] == 1


@pytest.mark.parametrize("max_queries", [None, "3"])
@pytest.mark.parametrize("damage", ["missing", "truncated"])
def test_bad_explicit_groundtruth_fails(workdir, tmp_path, max_queries, damage):
    index_path = workdir / "index.bin"
    query_path = workdir / "queries.bin"
    source = workdir / "gt.bin"
    groundtruth = tmp_path / "gt.bin"
    if damage == "truncated":
        groundtruth.write_bytes(source.read_bytes()[:-4])
    args = ["-i", str(index_path), "-qp", str(query_path), "-k", str(TOPK)]
    args += ["--groundtruth_path", str(groundtruth)]
    if max_queries is not None:
        args += ["--max_queries", max_queries]
    result = _cli(*args)
    assert result.returncode == 1, result.stdout
    assert "Traceback" not in result.stderr


def test_unbuffered_stdout_holds_only_the_report(workdir):
    environment = dict(os.environ, PYTHONUNBUFFERED="1")
    environment.pop("VSAG_SUPPRESS_INIT_BANNER", None)
    result = subprocess.run(
        [
            sys.executable,
            "-u",
            "-m",
            "pyvsag.analyze",
            "-i",
            str(workdir / "index.bin"),
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        env=environment,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    json.loads(result.stdout)
    assert "vsag start init" in result.stderr


def test_non_hgraph_index_is_rejected(tmp_path):
    base, ids, _ = _dataset()
    params = {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": DIM,
        "index_param": {"base_quantization_type": "fp32"},
    }
    index = pyvsag.Index("brute_force", params)
    index.build(base, ids, COUNT, DIM)
    index_path = tmp_path / "brute_force.bin"
    index.save(str(index_path))
    before = index_path.read_bytes()

    result = _cli("-i", str(index_path))
    assert result.returncode == 1, result.stdout
    assert result.stdout == ""
    assert "only HGraph indexes are supported" in result.stderr

    # An override naming another index type is rejected the same way, before the load.
    override = json.dumps(dict(params, type="ivf"))
    result = _cli("-i", str(index_path), "--build_parameter", override)
    assert result.returncode == 1, result.stdout
    assert result.stdout == ""
    assert "only HGraph indexes are supported" in result.stderr
    assert "is ivf" in result.stderr
    assert index_path.read_bytes() == before


def test_hgraph_override_without_type_is_accepted(workdir):
    # The override names no type, so the footer's index name decides, as in Index.from_file.
    override = json.dumps(HGRAPH_PARAMS)
    result = _cli("-i", str(workdir / "index.bin"), "--build_parameter", override)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["index"]
RECALL_DIM = 32
RECALL_COUNT = 2000
RECALL_QUERY_COUNT = 40
RECALL_TOPK = 10
#: A coarse quantizer plus a low ef_search keeps some reference neighbors out of the results.
RECALL_HGRAPH_PARAMS = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": RECALL_DIM,
    "index_param": {
        "base_quantization_type": "sq4_uniform",
        "max_degree": 16,
        "ef_construction": 64,
    },
}
RECALL_SEARCH = json.dumps({"hgraph": {"ef_search": 10}})


@pytest.fixture(scope="module")
def recall_workdir(tmp_path_factory):
    """A saved HGraph that misses neighbors under a low ef_search, plus queries and base."""
    directory = tmp_path_factory.mktemp("analyze-cli-missed")
    rng = np.random.default_rng(SEED + 7)
    base = rng.standard_normal((RECALL_COUNT, RECALL_DIM), dtype=np.float32)
    queries = rng.standard_normal((RECALL_QUERY_COUNT, RECALL_DIM), dtype=np.float32)
    index = pyvsag.Index("hgraph", RECALL_HGRAPH_PARAMS)
    index.build(base, np.arange(RECALL_COUNT, dtype=np.int64), RECALL_COUNT, RECALL_DIM)
    index.save(str(directory / "index.bin"))
    write_vectors(str(directory / "queries.bin"), queries)
    write_vectors(str(directory / "base.bin"), base)
    return directory


def _missed_cli(workdir, *extra):
    return _cli(
        "-i",
        str(workdir / "index.bin"),
        "-qp",
        str(workdir / "queries.bin"),
        "-k",
        str(RECALL_TOPK),
        "--search_parameter",
        RECALL_SEARCH,
        *extra,
    )


def _missed_sum(block):
    return sum(entry["count"] for entry in block["summary"].values())


def test_missed_recall_flag(recall_workdir):
    result = _missed_cli(recall_workdir, "--missed_recall")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    # The report carries the analysis' block at its root, next to a copy inside ``analysis``.
    block = payload["missed_recall"]
    assert block == normalize_missed_recall(payload["analysis"]["missed_recall"])
    assert block["queries_analyzed"] == RECALL_QUERY_COUNT
    assert block["expected_total"] == RECALL_QUERY_COUNT * RECALL_TOPK
    assert block["missed_total"] > 0
    assert _missed_sum(block) == block["missed_total"]
    assert 0 < len(block["samples"]) <= 20
    assert payload["reference"]["type"] in ("exact", "approximate")

    # Without the flag the report keeps its previous shape.
    plain = _missed_cli(recall_workdir)
    assert plain.returncode == 0, plain.stderr
    assert "missed_recall" not in json.loads(plain.stdout)


def test_missed_recall_caps_and_dashed_flags(recall_workdir):
    result = _missed_cli(
        recall_workdir,
        "--missed-recall",
        "--missed-recall-max-queries",
        "5",
        "--missed-recall-max-details",
        "2",
        "--base_path",
        str(recall_workdir / "base.bin"),
    )
    assert result.returncode == 0, result.stderr
    block = json.loads(result.stdout)["missed_recall"]
    assert block["reference"] == {"type": "exact", "source": "base"}
    assert block["queries_analyzed"] == 5
    assert block["expected_total"] == 5 * RECALL_TOPK
    assert block["missed_total"] > 0
    assert _missed_sum(block) == block["missed_total"]
    assert len(block["samples"]) <= 2
    for sample in block["samples"]:
        assert sample["query_index"] < 5


def test_missed_recall_is_independent_of_max_queries(recall_workdir):
    result = _missed_cli(recall_workdir, "--missed_recall", "--max_queries", "3")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["analysis_meta"]["sample_count"] == 3
    block = payload["missed_recall"]
    assert block["queries_analyzed"] == 3
    assert block["expected_total"] == 3 * RECALL_TOPK


@pytest.mark.parametrize(
    "extra, message",
    [
        (("--missed_recall_max_queries", "5"), "--missed_recall"),
        (("--missed_recall_max_details", "2"), "--missed_recall"),
        (("--missed_recall", "--missed_recall_max_queries", "0"), "--missed_recall_max_queries"),
        (
            ("--missed_recall", "--missed_recall_max_details", "-1"),
            "--missed_recall_max_details",
        ),
    ],
)
def test_missed_recall_flag_validation(recall_workdir, extra, message):
    result = _missed_cli(recall_workdir, *extra)
    assert result.returncode == 2
    assert result.stdout == ""
    assert message in result.stderr


def test_missed_recall_rejects_a_non_integer_cap(recall_workdir):
    # argparse rejects the value before the tool redirects the native stdout, so the import
    # banner may still be on stdout; only the exit status and the message are guaranteed.
    result = _missed_cli(recall_workdir, "--missed_recall", "--missed_recall_max_queries", "many")
    assert result.returncode == 2
    assert "--missed_recall_max_queries" in result.stderr


def test_missed_recall_requires_query_path(recall_workdir):
    result = _cli("-i", str(recall_workdir / "index.bin"), "--missed_recall")
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--query_path" in result.stderr


# -- ``pyvsag analyze`` (modern profile) and the ``pyvsag`` command -------------------------


#: Per-test-session ground truth cache, so tests never write to the real ``~/.cache``.
_SESSION_CACHE_DIR = tempfile.mkdtemp(prefix="pyvsag-analyze-cache-")


def _pyvsag_env(env=None):
    environment = dict(os.environ)
    environment["PYVSAG_CACHE_DIR"] = _SESSION_CACHE_DIR
    if env is not None:
        environment.update(env)
    return environment


def _pyvsag(*args, env=None):
    return subprocess.run(
        [sys.executable, "-m", "pyvsag", *args],
        capture_output=True,
        text=True,
        timeout=120,
        env=_pyvsag_env(env),
    )


def _pyvsag_pty(*args):
    """Run ``python -m pyvsag`` with a pseudo-terminal as stdout; return status, out, err."""
    import pty

    master, slave = pty.openpty()
    stderr_file = tempfile.TemporaryFile()
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "pyvsag", *args],
            stdout=slave,
            stderr=stderr_file,
            env=_pyvsag_env(),
        )
        os.close(slave)
        slave = None
        chunks = []
        while True:
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            chunks.append(chunk)
        status = process.wait(timeout=120)
        stderr_file.seek(0)
        stderr = stderr_file.read().decode("utf-8", "replace")
        return status, b"".join(chunks).decode("utf-8", "replace"), stderr
    finally:
        if slave is not None:
            os.close(slave)
        os.close(master)
        stderr_file.close()


def test_pyvsag_analyze_positional_query_and_default_k(workdir):
    result = _pyvsag(
        "analyze", str(workdir / "index.bin"), "-q", str(workdir / "queries.bin")
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["analysis_meta"]["analysis_type"] == "search"
    assert payload["analysis_meta"]["topk"] == 10
    _recall(payload)
    # Missed-recall attribution is on by default once a query dataset is given.
    assert "missed_recall" in payload


def test_pyvsag_analyze_missed_recall_switches(recall_workdir):
    common = (
        str(recall_workdir / "index.bin"),
        "-q",
        str(recall_workdir / "queries.bin"),
        "-k",
        str(RECALL_TOPK),
        "-sp",
        RECALL_SEARCH,
    )
    on = _pyvsag("analyze", *common)
    assert on.returncode == 0, on.stderr
    block = json.loads(on.stdout)["missed_recall"]
    assert block["missed_total"] > 0
    off = _pyvsag("analyze", *common, "--no-missed")
    assert off.returncode == 0, off.stderr
    assert "missed_recall" not in json.loads(off.stdout)
    caps = _pyvsag("analyze", *common, "--missed_recall_max_queries", "5")
    assert caps.returncode == 0, caps.stderr
    assert json.loads(caps.stdout)["missed_recall"]["queries_analyzed"] == 5
    explicit_off_caps = _pyvsag(
        "analyze", *common, "--no-missed", "--missed_recall_max_queries", "5"
    )
    assert explicit_off_caps.returncode == 2
    assert "--missed_recall" in explicit_off_caps.stderr


def test_legacy_missed_alias(recall_workdir):
    result = _cli(
        "-i",
        str(recall_workdir / "index.bin"),
        "-qp",
        str(recall_workdir / "queries.bin"),
        "-k",
        str(RECALL_TOPK),
        "-sp",
        RECALL_SEARCH,
        "--missed",
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["missed_recall"]["missed_total"] > 0


def test_pyvsag_analyze_ef_shorthand(workdir):
    common = (
        str(workdir / "index.bin"),
        "-q",
        str(workdir / "queries.bin"),
        "-k",
        str(TOPK),
        "--no-missed",
    )
    with_ef = _pyvsag("analyze", *common, "--ef", "64")
    with_json = _pyvsag("analyze", *common, "-sp", '{"hgraph": {"ef_search": 64}}')
    assert with_ef.returncode == 0, with_ef.stderr
    assert with_json.returncode == 0, with_json.stderr
    ef_payload = json.loads(with_ef.stdout)
    json_payload = json.loads(with_json.stdout)
    assert set(ef_payload["analysis"]) == set(json_payload["analysis"])
    assert ef_payload["analysis"]["recall_query"] == json_payload["analysis"]["recall_query"]
    assert ef_payload["analysis_meta"]["topk"] == json_payload["analysis_meta"]["topk"]


def test_pyvsag_analyze_argument_errors(workdir):
    index = str(workdir / "index.bin")
    query = str(workdir / "queries.bin")
    conflict = _pyvsag(
        "analyze", index, "-q", query, "--ef", "64", "-sp", '{"hgraph": {"ef_search": 8}}'
    )
    assert conflict.returncode == 2
    assert "--ef" in conflict.stderr and "--search_parameter" in conflict.stderr
    assert "pyvsag analyze: error:" in conflict.stderr
    zero = _pyvsag("analyze", index, "-q", query, "--ef", "0")
    assert zero.returncode == 2
    assert "--ef" in zero.stderr
    assert "pyvsag analyze: error:" in zero.stderr
    neither = _pyvsag("analyze")
    assert neither.returncode == 2
    assert "INDEX or --index_path" in neither.stderr
    both = _pyvsag("analyze", index, "-i", index)
    assert both.returncode == 2
    assert "not both" in both.stderr
    ef_no_query = _pyvsag("analyze", index, "--ef", "64")
    assert ef_no_query.returncode == 2
    assert "--ef requires --query_path" in ef_no_query.stderr
    missing = _pyvsag("analyze", str(workdir / "missing.bin"))
    assert missing.returncode == 1
    assert "pyvsag analyze:" in missing.stderr


def test_pyvsag_analyze_format_inference(workdir, tmp_path):
    index = str(workdir / "index.bin")
    markdown = tmp_path / "out.md"
    result = _pyvsag("analyze", index, "--quiet", "-o", str(markdown))
    assert result.returncode == 0, result.stderr
    assert result.stdout == ""
    assert markdown.read_text(encoding="utf-8").startswith("# VSAG index diagnosis report")
    unknown = tmp_path / "out.unknown"
    result = _pyvsag("analyze", index, "--quiet", "-o", str(unknown))
    assert result.returncode == 0, result.stderr
    json.loads(unknown.read_text(encoding="utf-8"))
    piped = _pyvsag("analyze", index, "--quiet")
    assert piped.returncode == 0, piped.stderr
    json.loads(piped.stdout)
    explicit = _pyvsag("analyze", index, "--quiet", "-o", str(markdown), "-f", "json")
    assert explicit.returncode == 0, explicit.stderr
    json.loads(markdown.read_text(encoding="utf-8"))


def test_pyvsag_analyze_format_follows_terminal(workdir):
    pytest.importorskip("pty")
    index = str(workdir / "index.bin")
    status, stdout, stderr = _pyvsag_pty("analyze", index, "--quiet")
    assert status == 0, stderr
    assert stdout.lstrip().startswith("VSAG index diagnosis report")
    status, stdout, stderr = _pyvsag_pty("analyze", index, "--quiet", "-f", "json")
    assert status == 0, stderr
    json.loads(stdout)


def test_pyvsag_analyze_embedded_missed_recall(recall_workdir):
    index = str(recall_workdir / "index.bin")
    query = str(recall_workdir / "queries.bin")
    common = ("-q", query, "-k", str(RECALL_TOPK))
    embedded_on = json.dumps(
        {
            "hgraph": {"ef_search": 10},
            "analyze": {"missed_recall": {"enable": True, "max_details": 2}},
        }
    )
    result = _pyvsag("analyze", index, *common, "-sp", embedded_on)
    assert result.returncode == 0, result.stderr
    block = json.loads(result.stdout)["missed_recall"]
    assert block["missed_total"] > 0
    assert len(block["samples"]) <= 2
    conflict_on = _pyvsag("analyze", index, *common, "-sp", embedded_on, "-m")
    assert conflict_on.returncode == 2
    assert "analyze.missed_recall" in conflict_on.stderr
    assert "--missed_recall" in conflict_on.stderr
    conflict_off = _pyvsag("analyze", index, *common, "-sp", embedded_on, "--no-missed")
    assert conflict_off.returncode == 2
    assert "analyze.missed_recall" in conflict_off.stderr
    assert "--no-missed" in conflict_off.stderr
    conflict_caps = _pyvsag(
        "analyze", index, *common, "-sp", embedded_on, "--missed_recall_max_queries", "5"
    )
    assert conflict_caps.returncode == 2
    assert "--missed_recall_max_queries" in conflict_caps.stderr
    embedded_off = json.dumps(
        {"hgraph": {"ef_search": 10}, "analyze": {"missed_recall": {"enable": False}}}
    )
    off = _pyvsag("analyze", index, *common, "-sp", embedded_off)
    assert off.returncode == 0, off.stderr
    assert "missed_recall" not in json.loads(off.stdout)


def test_legacy_profile_defaults_unchanged(workdir, tmp_path):
    # ``-q`` is still ``--quiet`` in the legacy profile and takes no value.
    result = _cli("-q", "-i", str(workdir / "index.bin"))
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["analysis_meta"]["analysis_type"] == "stats"
    result = _cli("-i", str(workdir / "index.bin"), "-qp", str(workdir / "queries.bin"), "--quiet")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["analysis_meta"]["topk"] == 100
    assert "missed_recall" not in payload
    target = tmp_path / "report.md"
    result = _cli("-i", str(workdir / "index.bin"), "-o", str(target))
    assert result.returncode == 0, result.stderr
    json.loads(target.read_text(encoding="utf-8"))
    missing = _cli("-i", str(workdir / "missing.bin"))
    assert missing.returncode == 1
    assert "pyvsag-analyze-index:" in missing.stderr


def test_legacy_profile_accepts_new_spellings(workdir, recall_workdir):
    result = _cli(
        str(workdir / "index.bin"),
        "--query",
        str(workdir / "queries.bin"),
        "-b",
        str(workdir / "base.bin"),
        "-k",
        str(TOPK),
        "-f",
        "text",
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("VSAG index diagnosis report")
    common = (
        str(recall_workdir / "index.bin"),
        "--query",
        str(recall_workdir / "queries.bin"),
        "-k",
        str(RECALL_TOPK),
        "-sp",
        RECALL_SEARCH,
    )
    plain = _cli(*common)
    assert plain.returncode == 0, plain.stderr
    assert "missed_recall" not in json.loads(plain.stdout)
    flagged = _cli(*common, "-m")
    assert flagged.returncode == 0, flagged.stderr
    assert "missed_recall" in json.loads(flagged.stdout)


def test_base_path_warning_only_without_query(workdir):
    index = str(workdir / "index.bin")
    base = str(workdir / "base.bin")
    static = _cli("-i", index, "--base_path", base)
    assert static.returncode == 0, static.stderr
    assert "warning:" in static.stderr
    assert "--base_path is only used for the search analysis" in static.stderr
    search = _cli(
        "-i", index, "-qp", str(workdir / "queries.bin"), "--base_path", base, "-k", str(TOPK)
    )
    assert search.returncode == 0, search.stderr
    assert "warning:" not in search.stderr
    modern = _pyvsag(
        "analyze", index, "-q", str(workdir / "queries.bin"), "-b", base, "-k", str(TOPK)
    )
    assert modern.returncode == 0, modern.stderr
    assert "warning:" not in modern.stderr


def test_pyvsag_command_dispatch():
    help_result = _pyvsag("--help")
    assert help_result.returncode == 0
    assert "usage: pyvsag" in help_result.stdout
    assert "analyze" in help_result.stdout and "eval" in help_result.stdout
    empty = _pyvsag()
    assert empty.returncode == 2
    assert empty.stdout == ""
    assert "usage: pyvsag" in empty.stderr
    unknown = _pyvsag("nope")
    assert unknown.returncode == 2
    assert "pyvsag: unknown command 'nope'" in unknown.stderr
    version = _pyvsag("--version")
    assert version.returncode == 0
    assert version.stdout.strip() == "pyvsag %s" % (pyvsag.__version__,)
    analyze_help = _pyvsag("analyze", "--help")
    assert analyze_help.returncode == 0
    assert "usage: pyvsag analyze" in analyze_help.stdout
    eval_help = _pyvsag("eval", "--help")
    assert eval_help.returncode == 0
    assert "usage: pyvsag eval" in eval_help.stdout
    eval_missing = _pyvsag("eval", "missing-job.yaml")
    assert eval_missing.returncode == 1
    assert "pyvsag eval:" in eval_missing.stderr


# ---------------------------------------------------------------------------
# Report language (--lang / VSAG_REPORT_LANG)
# ---------------------------------------------------------------------------

CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def test_lang_flag_renders_chinese_text(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "--format", "text", "--lang", "zh")
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("VSAG 索引诊断报告")
    assert CJK_RE.search(result.stdout)
    assert "索引与概要" in result.stdout
    assert "Findings" not in result.stdout


def test_lang_json_report_carries_the_language(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "--lang", "zh")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["lang"] == "zh"
    assert CJK_RE.search(result.stdout)
    assert "\\u" not in result.stdout
    english = _cli("-i", str(workdir / "index.bin"))
    assert english.returncode == 0, english.stderr
    assert "lang" not in json.loads(english.stdout)


def test_lang_env_var_renders_chinese(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "--format",
        "text",
        env={"VSAG_REPORT_LANG": "zh"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("VSAG 索引诊断报告")


def test_lang_flag_overrides_the_env_var(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "--format",
        "text",
        "--lang",
        "en",
        env={"VSAG_REPORT_LANG": "zh"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("VSAG index diagnosis report")
    assert result.stdout.isascii()


def test_invalid_lang_env_exits_with_status_two(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "--format",
        "text",
        env={"VSAG_REPORT_LANG": "fr"},
    )
    assert result.returncode == 2
    assert "VSAG_REPORT_LANG" in result.stderr
    assert result.stdout == ""


def test_lang_flag_overrides_an_invalid_env_var(workdir):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "--format",
        "text",
        "--lang",
        "ZH",
        env={"VSAG_REPORT_LANG": "fr"},
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("VSAG 索引诊断报告")


def test_unknown_lang_flag_is_rejected(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "--lang", "fr")
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


# ---------------------------------------------------------------------------
# Query sampling from the base and the ground truth cache
# ---------------------------------------------------------------------------


def _sample_cli(workdir, *extra, env=None):
    return _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "-b",
        str(workdir / "base.bin"),
        *extra,
        env=env,
    )


def _cache_cli(workdir, cache_dir, *extra):
    return _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "-q",
        str(workdir / "queries.bin"),
        "-b",
        str(workdir / "base.bin"),
        "--no-missed",
        *extra,
        env={"PYVSAG_CACHE_DIR": str(cache_dir)},
    )


def _stable_analysis(payload):
    """Return the seed-dependent parts of a diagnosis report (no timing fields).

    The reference source of the missed-recall block is left out: a cached run
    supplies the exact ground truth file ("groundtruth") while a computed run
    uses the base ("base").
    """
    stable = {}
    for key in (
        "recall_query",
        "avg_distance_query",
        "quantization_bias_ratio_query",
        "quantization_inversion_count_rate_query",
    ):
        if key in payload["analysis"]:
            stable[key] = payload["analysis"][key]
    missed = payload.get("missed_recall")
    if isinstance(missed, dict):
        stable["missed_recall"] = {
            key: value for key, value in missed.items() if key != "reference"
        }
    return stable, payload["analysis_meta"]["query_sample"]


def test_pyvsag_analyze_npy_base(workdir, tmp_path):
    base_npy = tmp_path / "base.npy"
    np.save(str(base_npy), _dataset()[0])
    reference = _sample_cli(workdir, "--sample", "5", "--no-cache", "-f", "json")
    assert reference.returncode == 0, reference.stderr
    expected = _stable_analysis(json.loads(reference.stdout))
    # Sampled queries from a .npy base, on a cache miss and with --no-cache.
    for extra in (("--no-cache",), ()):
        result = _pyvsag(
            "analyze",
            str(workdir / "index.bin"),
            "-b",
            str(base_npy),
            "--sample",
            "5",
            "-f",
            "json",
            *extra,
            env={"PYVSAG_CACHE_DIR": str(tmp_path / "cache")},
        )
        assert result.returncode == 0, result.stderr
        assert _stable_analysis(json.loads(result.stdout)) == expected
    # An explicit query file with a .npy base.
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "-q",
        str(workdir / "queries.bin"),
        "-b",
        str(base_npy),
        "--no-cache",
        "-f",
        "json",
    )
    assert result.returncode == 0, result.stderr
    assert _recall(json.loads(result.stdout)) > 0


def test_pyvsag_analyze_sample_is_deterministic(workdir):
    first = _sample_cli(workdir, "--sample", "5", "--seed", "7")
    assert first.returncode == 0, first.stderr
    second = _sample_cli(workdir, "--sample", "5", "--seed", "7")
    assert second.returncode == 0, second.stderr
    first_payload = json.loads(first.stdout)
    second_payload = json.loads(second.stdout)
    assert first_payload["analysis_meta"]["query_source"] == "base_sample"
    assert first_payload["analysis_meta"]["query_sample"] == {
        "count": 5,
        "seed": 7,
        "base_rows": COUNT,
    }
    assert first_payload["analysis_meta"]["sample_count"] == 5
    assert _stable_analysis(first_payload) == _stable_analysis(second_payload)
    # Missed-recall attribution is on by default for sampled queries.
    assert "missed_recall" in first_payload
    assert "warning:" not in first.stderr

    other = _sample_cli(workdir, "--sample", "5", "--seed", "8")
    assert other.returncode == 0, other.stderr
    other_payload = json.loads(other.stdout)
    assert other_payload["analysis_meta"]["query_sample"]["seed"] == 8

    tuned = _sample_cli(
        workdir, "--sample", "6", "--max_queries", "3", "--ef", "20", "--no-missed"
    )
    assert tuned.returncode == 0, tuned.stderr
    tuned_payload = json.loads(tuned.stdout)
    assert tuned_payload["analysis_meta"]["sample_count"] == 3
    assert tuned_payload["analysis_meta"]["query_sample"]["count"] == 6
    assert "missed_recall" not in tuned_payload


def test_pyvsag_analyze_sample_clamps_to_base_rows(workdir):
    result = _sample_cli(workdir, "--sample", str(COUNT + 50), "--seed", "3", "--no-missed")
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["analysis_meta"]["query_sample"] == {
        "count": COUNT,
        "seed": 3,
        "base_rows": COUNT,
    }
    assert payload["analysis_meta"]["sample_count"] == COUNT


def test_pyvsag_analyze_sample_validation(workdir):
    index = str(workdir / "index.bin")
    base = str(workdir / "base.bin")
    query = str(workdir / "queries.bin")
    with_query = _pyvsag("analyze", index, "-q", query, "-b", base, "--sample", "5")
    assert with_query.returncode == 2
    assert "--sample requires --base_path without --query_path" in with_query.stderr
    seed_with_query = _pyvsag("analyze", index, "-q", query, "-b", base, "--seed", "1")
    assert seed_with_query.returncode == 2
    assert "--seed requires --base_path without --query_path" in seed_with_query.stderr
    without_base = _pyvsag("analyze", index, "--sample", "5")
    assert without_base.returncode == 2
    assert "--sample requires --base_path without --query_path" in without_base.stderr
    zero = _pyvsag("analyze", index, "-b", base, "--sample", "0")
    assert zero.returncode == 2
    assert "--sample must be a positive integer" in zero.stderr
    negative_seed = _pyvsag("analyze", index, "-b", base, "--seed", "-1")
    assert negative_seed.returncode == 2
    assert "--seed must be a non-negative integer" in negative_seed.stderr
    groundtruth = _pyvsag("analyze", index, "-b", base, "-g", str(workdir / "gt.bin"))
    assert groundtruth.returncode == 2
    assert "--groundtruth_path requires --query_path" in groundtruth.stderr
    # The legacy profile does not accept the sampling options.
    legacy_sample = _cli("-i", index, "-qp", query, "--sample", "5")
    assert legacy_sample.returncode == 2
    legacy_base = _cli("-i", index, "-b", base, "--sample", "5")
    assert legacy_base.returncode == 2


def test_pyvsag_analyze_sample_summary_rows(workdir):
    for fmt in ("text", "markdown", "html"):
        english = _sample_cli(
            workdir, "--sample", "3", "--seed", "2", "-f", fmt, "--no-missed", "--no-cache"
        )
        assert english.returncode == 0, english.stderr
        assert "3 sampled from the base (seed 2)" in english.stdout
        assert "queries" in english.stdout
    chinese = _sample_cli(
        workdir,
        "--sample",
        "3",
        "--seed",
        "2",
        "-f",
        "text",
        "--lang",
        "zh",
        "--no-missed",
        "--no-cache",
    )
    assert chinese.returncode == 0, chinese.stderr
    assert "查询" in chinese.stdout
    assert "从底库抽样 3 条（seed 2）" in chinese.stdout


def test_pyvsag_analyze_groundtruth_cache_hit_and_miss(workdir, tmp_path):
    cache_dir = tmp_path / "cache"
    first = _cache_cli(workdir, cache_dir)
    assert first.returncode == 0, first.stderr
    first_payload = json.loads(first.stdout)
    assert first_payload["analysis_meta"]["groundtruth_cache"] == "miss"
    assert "warning:" not in first.stderr
    entries = list(cache_dir.glob("*.gt"))
    assert len(entries) == 1
    groundtruth = read_groundtruth(str(entries[0]))
    assert groundtruth[0].shape == (QUERY_COUNT, GT_DEPTH)

    second = _cache_cli(workdir, cache_dir)
    assert second.returncode == 0, second.stderr
    second_payload = json.loads(second.stdout)
    assert second_payload["analysis_meta"]["groundtruth_cache"] == "hit"
    assert second_payload["analysis"]["recall_query"] == first_payload["analysis"]["recall_query"]
    assert len(list(cache_dir.glob("*.gt"))) == 1

    text = _cache_cli(workdir, cache_dir, "-f", "text")
    assert text.returncode == 0, text.stderr
    assert "ground truth cache" in text.stdout
    assert "hit" in text.stdout

    no_cache_dir = tmp_path / "no-cache"
    skipped = _cache_cli(workdir, no_cache_dir, "--no-cache")
    assert skipped.returncode == 0, skipped.stderr
    assert "groundtruth_cache" not in json.loads(skipped.stdout)["analysis_meta"]
    assert not no_cache_dir.exists()


def test_pyvsag_analyze_groundtruth_cache_misses_when_base_changes(workdir, tmp_path):
    # Work on copies so the shared module fixture keeps its original base file.
    for name in ("index.bin", "base.bin", "queries.bin"):
        shutil.copy(workdir / name, tmp_path / name)
    cache_dir = tmp_path / "cache"
    first = _cache_cli(tmp_path, cache_dir)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"
    second = _cache_cli(tmp_path, cache_dir)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["analysis_meta"]["groundtruth_cache"] == "hit"

    vectors = read_vectors(str(tmp_path / "base.bin")) + 1.0
    write_vectors(str(tmp_path / "base.bin"), vectors)
    changed = _cache_cli(tmp_path, cache_dir)
    assert changed.returncode == 0, changed.stderr
    assert json.loads(changed.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"
    assert len(list(cache_dir.glob("*.gt"))) == 2


def test_pyvsag_analyze_groundtruth_cache_ignores_corrupt_entry(workdir, tmp_path):
    cache_dir = tmp_path / "cache"
    first = _cache_cli(workdir, cache_dir)
    assert first.returncode == 0, first.stderr
    entry = next(cache_dir.glob("*.gt"))
    good_size = entry.stat().st_size
    entry.write_bytes(b"garbage bytes")
    corrupt = _cache_cli(workdir, cache_dir)
    assert corrupt.returncode == 0, corrupt.stderr
    assert "warning: ignoring corrupt ground truth cache" in corrupt.stderr
    payload = json.loads(corrupt.stdout)
    assert payload["analysis_meta"]["groundtruth_cache"] == "miss"
    assert entry.stat().st_size == good_size
    assert entry.read_bytes() != b"garbage bytes"
    again = _cache_cli(workdir, cache_dir)
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout)["analysis_meta"]["groundtruth_cache"] == "hit"


def test_pyvsag_analyze_groundtruth_cache_unwritable_dir_warns(workdir, tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    result = _cache_cli(workdir, blocker / "sub")
    assert result.returncode == 0, result.stderr
    assert "warning: cannot write the ground truth cache" in result.stderr
    payload = json.loads(result.stdout)
    assert payload["analysis_meta"]["groundtruth_cache"] == "miss"


def test_pyvsag_analyze_groundtruth_cache_with_sampled_queries(workdir, tmp_path):
    cache_dir = tmp_path / "cache"
    env = {"PYVSAG_CACHE_DIR": str(cache_dir)}
    first = _sample_cli(workdir, "--sample", "4", "--seed", "5", "--no-missed", env=env)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"
    second = _sample_cli(workdir, "--sample", "4", "--seed", "5", "--no-missed", env=env)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["analysis_meta"]["groundtruth_cache"] == "hit"
    other = _sample_cli(workdir, "--sample", "4", "--seed", "6", "--no-missed", env=env)
    assert other.returncode == 0, other.stderr
    assert json.loads(other.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"
    assert len(list(cache_dir.glob("*.gt"))) == 2


def test_pyvsag_analyze_groundtruth_cache_keys_on_query_layout(workdir, tmp_path):
    queries = np.random.default_rng(3).integers(-8, 8, size=(QUERY_COUNT, DIM), dtype=np.int32)
    ivecs = tmp_path / "queries.ivecs"
    np.hstack([np.full((QUERY_COUNT, 1), DIM, dtype=np.int32), queries]).tofile(str(ivecs))
    fvecs_link = tmp_path / "queries.fvecs"
    os.symlink(str(ivecs), str(fvecs_link))
    cache_dir = tmp_path / "cache"

    def run(query_path, *extra):
        result = _pyvsag(
            "analyze",
            str(workdir / "index.bin"),
            "-q",
            str(query_path),
            "-b",
            str(workdir / "base.bin"),
            "--no-missed",
            *extra,
            env={"PYVSAG_CACHE_DIR": str(cache_dir)},
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)["analysis_meta"]["groundtruth_cache"]

    assert run(ivecs) == "miss"
    assert run(ivecs) == "hit"
    # The same bytes decode to other queries as fvecs, so neither run may reuse the entry.
    assert run(ivecs, "--query-data-type", "fvecs") == "miss"
    assert run(fvecs_link) == "hit"
    assert run(ivecs, "--query-data-type", "ivecs") == "hit"
    assert len(list(cache_dir.glob("*.gt"))) == 2


def test_pyvsag_analyze_groundtruth_cache_keys_on_base_layout(workdir, tmp_path):
    values = np.random.default_rng(4).integers(0, 16, size=(COUNT, DIM), dtype=np.int32)
    ivecs = tmp_path / "base.ivecs"
    np.hstack([np.full((COUNT, 1), DIM, dtype=np.int32), values]).tofile(str(ivecs))
    fvecs_link = tmp_path / "base.fvecs"
    os.symlink(str(ivecs), str(fvecs_link))
    cache_dir = tmp_path / "cache"

    def run(base_path):
        result = _pyvsag(
            "analyze",
            str(workdir / "index.bin"),
            "-q",
            str(workdir / "queries.bin"),
            "-b",
            str(base_path),
            "--no-missed",
            env={"PYVSAG_CACHE_DIR": str(cache_dir)},
        )
        assert result.returncode == 0, result.stderr
        return json.loads(result.stdout)["analysis_meta"]["groundtruth_cache"]

    assert run(ivecs) == "miss"
    # Same bytes and fingerprint, but decoded as fvecs: another ground truth.
    assert run(fvecs_link) == "miss"
    assert run(ivecs) == "hit"


def test_pyvsag_analyze_groundtruth_cache_misses_for_another_index(workdir, tmp_path):
    shutil.copy(workdir / "base.bin", tmp_path / "base.bin")
    shutil.copy(workdir / "queries.bin", tmp_path / "queries.bin")
    shutil.copy(workdir / "index.bin", tmp_path / "index.bin")
    base, ids, _ = _dataset()
    params = json.loads(json.dumps(HGRAPH_PARAMS))
    params["index_param"]["max_degree"] = 32
    second = pyvsag.Index("hgraph", params)
    second.build(base, ids, COUNT, DIM)
    second.save(str(tmp_path / "index2.bin"))

    cache_dir = tmp_path / "cache"
    first = _cache_cli(tmp_path, cache_dir)
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"
    again = _cache_cli(tmp_path, cache_dir)
    assert again.returncode == 0, again.stderr
    assert json.loads(again.stdout)["analysis_meta"]["groundtruth_cache"] == "hit"

    # A different index file with the same base and queries: labels differ, so the cache misses.
    other = _pyvsag(
        "analyze",
        str(tmp_path / "index2.bin"),
        "-q",
        str(tmp_path / "queries.bin"),
        "-b",
        str(tmp_path / "base.bin"),
        "--no-missed",
        env={"PYVSAG_CACHE_DIR": str(cache_dir)},
    )
    assert other.returncode == 0, other.stderr
    assert json.loads(other.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"

    # Rewriting the index file at the same path misses too.
    shutil.copy(tmp_path / "index2.bin", tmp_path / "index.bin")
    rewritten = _cache_cli(tmp_path, cache_dir)
    assert rewritten.returncode == 0, rewritten.stderr
    assert json.loads(rewritten.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"


class _RaisingParser:
    """Parser stub that records ``error`` messages and exits like argparse."""

    def __init__(self):
        self.messages = []

    def error(self, message):
        self.messages.append(message)
        raise SystemExit(2)


def test_pyvsag_analyze_rejects_int8_query_analysis(tmp_path):
    params = {
        "dtype": "int8",
        "metric_type": "ip",
        "dim": DIM,
        "index_param": {"base_quantization_type": "int8", "max_degree": 16, "ef_construction": 64},
    }
    index_path = tmp_path / "int8.index"
    pyvsag.Index("hgraph", json.dumps(params)).save(str(index_path))
    vectors = tmp_path / "vectors.npy"
    np.save(str(vectors), np.ones((4, DIM), dtype=np.int8))
    message = (
        "query-based analysis is not supported for int8 indexes (the Python binding has no "
        "int8 query path); run without the query and base options for the static report"
    )
    for extra in (("-b", str(vectors)), ("-q", str(vectors))):
        result = _pyvsag("analyze", str(index_path), *extra, "-f", "json")
        assert result.returncode == 2, result.stderr
        assert message in result.stderr
    static = _pyvsag("analyze", str(index_path), "-f", "json")
    assert static.returncode == 0, static.stderr
    h5py = pytest.importorskip("h5py")
    dataset = tmp_path / "int8.hdf5"
    rows = np.ones((4, DIM), dtype=np.float32)
    _write_hdf5(h5py, dataset, rows, rows, distance="ip")
    result = _pyvsag("analyze", str(index_path), "-d", str(dataset), "-f", "json")
    assert result.returncode == 2, result.stderr
    assert message in result.stderr


def test_pyvsag_analyze_fvecs_and_float64_base(workdir, tmp_path):
    base = _dataset()[0]
    fvecs = tmp_path / "base.fvecs"
    rows = np.hstack([np.full((base.shape[0], 1), DIM, dtype=np.int32).view(np.float32), base])
    rows.astype(np.float32).tofile(str(fvecs))
    float64_npy = tmp_path / "base64.npy"
    np.save(str(float64_npy), base.astype(np.float64))
    reference = _sample_cli(workdir, "--sample", "5", "--no-cache", "-f", "json")
    assert reference.returncode == 0, reference.stderr
    expected = _stable_analysis(json.loads(reference.stdout))
    for path in (fvecs, float64_npy):
        result = _pyvsag(
            "analyze",
            str(workdir / "index.bin"),
            "-b",
            str(path),
            "--sample",
            "5",
            "--no-cache",
            "-f",
            "json",
        )
        assert result.returncode == 0, result.stderr
        assert _stable_analysis(json.loads(result.stdout)) == expected


def test_read_float32_base_rejects_lossy_or_reinterpreted_npy(tmp_path):
    from pyvsag.analyze import _cli

    base = _dataset()[0]
    for dtype in ("uint16", "int64"):
        path = tmp_path / ("base_%s.npy" % dtype)
        np.save(str(path), np.ones((4, DIM), dtype=dtype))
        with pytest.raises(ValueError, match="dtype mismatch: the base stores %s" % dtype):
            _cli._read_float32_base(str(path), DIM)
    overflow = tmp_path / "base_overflow.npy"
    big = base.astype(np.float64)
    for value in (1e39, np.nan, np.inf):
        big[0, 0] = value
        np.save(str(overflow), big)
        with pytest.raises(ValueError, match="NaN, infinite or out-of-float32-range"):
            _cli._read_float32_base(str(overflow), DIM)
    bad = base.astype(np.float32)
    bad[1, 2] = np.nan
    for name, kind in (("bad.npy", "npy"), ("bad.fvecs", "fvecs"), ("bad.bin", "dense")):
        path = tmp_path / name
        if kind == "npy":
            np.save(str(path), bad)
        elif kind == "fvecs":
            rows = np.empty((bad.shape[0], DIM + 1), dtype=np.float32)
            rows[:, 0] = np.array([DIM], dtype=np.int32).view(np.float32)[0]
            rows[:, 1:] = bad
            rows.tofile(str(path))
        else:
            write_vectors(str(path), bad)
        with pytest.raises(ValueError, match="NaN, infinite or out-of-float32-range"):
            _cli._read_float32_base(str(path), DIM)
    swapped = tmp_path / "base_be.npy"
    np.save(str(swapped), base.astype(">f4"))
    array, native = _cli._read_float32_base(str(swapped), DIM)
    assert not native and array.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(array, base)


@pytest.mark.parametrize("dtype", [dtype for dtype, _ in HALF_DTYPES])
def test_pyvsag_analyze_samples_half_precision_index(half_workdir, tmp_path, dtype):
    base_path = tmp_path / "base.bin"
    write_vectors(str(base_path), _dataset()[0])
    result = _pyvsag(
        "analyze",
        str(half_workdir / (dtype + ".bin")),
        "-b",
        str(base_path),
        "--sample",
        "5",
        "--no-cache",
        "-f",
        "json",
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["index"]["data_type"] == dtype
    assert payload["analysis_meta"]["query_source"] == "base_sample"
    assert _recall(payload) > 0


def test_analyzer_base_decodes_only_non_dense_files(workdir, tmp_path):
    import contextlib

    from pyvsag.analyze import _cli

    dense = str(workdir / "base.bin")
    with contextlib.ExitStack() as stack:
        assert _cli._analyzer_base(dense, DIM, None, stack) == dense
    base_npy = tmp_path / "base.npy"
    np.save(str(base_npy), _dataset()[0].astype(np.float64))
    with contextlib.ExitStack() as stack:
        copy = _cli._analyzer_base(str(base_npy), DIM, None, stack)
        assert copy != str(base_npy)
        np.testing.assert_array_equal(
            read_vectors(copy, dtype="float32"), _dataset()[0].astype(np.float32)
        )
    assert not os.path.exists(copy)


@pytest.mark.parametrize(
    "change_before_lookup, preserve_stat", [(False, False), (True, False), (False, True)]
)
def test_groundtruth_cache_skipped_when_inputs_change(
    workdir, tmp_path, monkeypatch, capsys, change_before_lookup, preserve_stat
):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("PYVSAG_CACHE_DIR", str(cache_dir))
    base_path = tmp_path / "base.bin"
    shutil.copyfile(str(workdir / "base.bin"), str(base_path))
    parser = _cli_module._build_parser(profile="modern", prog="pyvsag analyze")
    args = parser.parse_args(
        [
            str(workdir / "index.bin"),
            "-q",
            str(workdir / "queries.bin"),
            "-b",
            str(base_path),
            "--no-missed",
        ]
    )
    args = _cli_module._validate(parser, args)
    _cli_module._pin_cache_inputs(args)
    index = pyvsag.Index.from_file(str(workdir / "index.bin"))

    def touch_base():
        info = os.stat(str(base_path))
        if preserve_stat:
            # An in-place rewrite that keeps the inode, size and mtime.
            with open(str(base_path), "r+b") as handle:
                handle.seek(info.st_size - 4)
                handle.write(b"\x00\x00\x80\x3f")
            os.utime(str(base_path), ns=(info.st_atime_ns, info.st_mtime_ns))
        else:
            os.utime(str(base_path), ns=(info.st_atime_ns, info.st_mtime_ns + 10**9))

    if change_before_lookup:
        touch_base()
    else:
        analyze = index.analyze

        def changing_analyze(*args, **kwargs):
            result = analyze(*args, **kwargs)
            touch_base()
            return result

        monkeypatch.setattr(index, "analyze", changing_analyze)
    analysis = _cli_module._analyze(
        index, args, index.get_stats(), _cli_module._index_info(index, args.index_path)
    )
    assert analysis["recall_query"] > 0
    assert list(cache_dir.glob("*.gt")) == []
    action = "reading" if change_before_lookup else "writing"
    assert "an input file changed during the analysis; not %s" % action in capsys.readouterr().err


def test_pyvsag_analyze_groundtruth_cache_hit_keeps_missed_recall(workdir, tmp_path):
    cache_dir = tmp_path / "cache"
    runs = []
    for _ in range(2):
        result = _pyvsag(
            "analyze",
            str(workdir / "index.bin"),
            "-q",
            str(workdir / "queries.bin"),
            "-b",
            str(workdir / "base.bin"),
            env={"PYVSAG_CACHE_DIR": str(cache_dir)},
        )
        assert result.returncode == 0, result.stderr
        runs.append(json.loads(result.stdout))
    cold, warm = runs
    assert cold["analysis_meta"]["groundtruth_cache"] == "miss"
    assert warm["analysis_meta"]["groundtruth_cache"] == "hit"
    assert cold["missed_recall"]["reference"]["source"] == "base"
    assert warm["missed_recall"] == cold["missed_recall"]


def test_groundtruth_cache_needs_pinned_inputs(workdir, tmp_path, monkeypatch, capsys):
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("PYVSAG_CACHE_DIR", str(cache_dir))
    parser = _cli_module._build_parser(profile="modern", prog="pyvsag analyze")
    args = parser.parse_args(
        [
            str(workdir / "index.bin"),
            "-q",
            str(workdir / "queries.bin"),
            "-b",
            str(workdir / "base.bin"),
            "--no-missed",
        ]
    )
    args = _cli_module._validate(parser, args)
    index = pyvsag.Index.from_file(str(workdir / "index.bin"))
    analysis = _cli_module._analyze(
        index, args, index.get_stats(), _cli_module._index_info(index, args.index_path)
    )
    assert analysis["recall_query"] > 0
    assert "groundtruth_cache" not in analysis["_analysis"]
    assert list(cache_dir.glob("*.gt")) == []
    assert "changed during the analysis" not in capsys.readouterr().err


def test_pyvsag_analyze_groundtruth_cache_with_save_groundtruth(workdir, tmp_path):
    cache_dir = tmp_path / "cache"
    saved = tmp_path / "saved.gt"
    first = _cache_cli(workdir, cache_dir, "--save-gt", str(saved))
    assert first.returncode == 0, first.stderr
    assert json.loads(first.stdout)["analysis_meta"]["groundtruth_cache"] == "miss"
    assert saved.stat().st_size > 0
    second_saved = tmp_path / "saved2.gt"
    second = _cache_cli(workdir, cache_dir, "--save-gt", str(second_saved))
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["analysis_meta"]["groundtruth_cache"] == "hit"
    assert second_saved.stat().st_size == saved.stat().st_size
    ids, distances = read_groundtruth(str(second_saved))
    assert ids.shape == (QUERY_COUNT, GT_DEPTH)
    assert distances.shape == ids.shape


def test_sampled_queries_keep_the_seeded_random_order(tmp_path):
    rows, dim = 200, 4
    base = np.repeat(np.arange(rows, dtype=np.float32)[:, None], dim, axis=1)
    path = str(tmp_path / "base.bin")
    write_vectors(path, base)
    index = argparse.Namespace(_dim=dim, _dtype="float32")
    args = argparse.Namespace(base_path=path, sample=rows, seed=11, max_queries=100)

    queries, truncated, sample, _ = _cli_module._sample_queries(index, args)

    expected = np.random.default_rng(11).choice(rows, size=rows, replace=False)[:100]
    assert truncated
    assert sample == {"count": rows, "seed": 11, "base_rows": rows}
    np.testing.assert_array_equal(queries[:, 0].astype(np.int64), expected)
    assert queries[:, 0].max() >= rows // 2


# -- ``-d/--dataset`` (ann-benchmarks HDF5) ------------------------------------------------


def _write_hdf5(h5py, path, base, queries, neighbors=None, distances=None, distance=None):
    with h5py.File(path, "w") as file:
        file.attrs["type"] = "dense"
        if distance is not None:
            file.attrs["distance"] = distance
        file.create_dataset("train", data=base)
        if queries is not None:
            file.create_dataset("test", data=queries)
        if neighbors is not None:
            file.create_dataset("neighbors", data=neighbors)
        if distances is not None:
            file.create_dataset("distances", data=distances)


@pytest.fixture(scope="module")
def dataset_workdir(tmp_path_factory):
    """Ann-benchmarks style HDF5 datasets built from the same small dataset."""
    h5py = pytest.importorskip("h5py")
    directory = tmp_path_factory.mktemp("analyze-cli-hdf5")
    base, _, queries = _dataset()
    distances = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(axis=2)
    order = np.argsort(distances, axis=1)[:, :GT_DEPTH]
    gt_ids = order.astype(np.int64)
    gt_dist = np.take_along_axis(distances, order, axis=1).astype(np.float32)
    _write_hdf5(
        h5py,
        str(directory / "data.hdf5"),
        base,
        queries,
        neighbors=gt_ids,
        distances=gt_dist,
        distance="euclidean",
    )
    _write_hdf5(
        h5py,
        str(directory / "short.hdf5"),
        base,
        queries,
        neighbors=gt_ids[:, :3],
        distance="euclidean",
    )
    _write_hdf5(h5py, str(directory / "mismatch.hdf5"), base[:400], queries)
    _write_hdf5(h5py, str(directory / "wrongdim.hdf5"), base[:, :8], queries[:, :8])
    _write_hdf5(
        h5py,
        str(directory / "othermetric.hdf5"),
        base,
        queries,
        neighbors=gt_ids,
        distance="angular",
    )
    _write_hdf5(
        h5py,
        str(directory / "notest.hdf5"),
        base,
        None,
        neighbors=gt_ids,
        distance="euclidean",
    )
    _write_hdf5(
        h5py,
        str(directory / "train_only.hdf5"),
        base,
        queries,
        distance="euclidean",
    )
    # train has a mismatched dim and count: it must not be read when neighbors are used.
    _write_hdf5(
        h5py,
        str(directory / "bad_train.hdf5"),
        base[:10, :8],
        queries,
        neighbors=gt_ids,
        distance="euclidean",
    )
    write_vectors(str(directory / "other.bin"), queries[4:])
    write_vectors(str(directory / "reversed.bin"), queries[::-1])
    write_vectors(str(directory / "otherbase.bin"), base[::-1])
    return directory


def test_dataset_default_mapping(workdir, dataset_workdir):
    result = _pyvsag(
        "analyze", str(workdir / "index.bin"), "-d", str(dataset_workdir / "data.hdf5")
    )
    assert result.returncode == 0, result.stderr
    assert "warning:" not in result.stderr
    payload = json.loads(result.stdout)
    assert payload["analysis_meta"]["analysis_type"] == "search"
    assert payload["analysis_meta"]["dataset"] == "data.hdf5"
    assert payload["analysis_meta"]["sample_count"] == QUERY_COUNT
    _recall(payload)
    assert "missed_recall" in payload


def test_dataset_overrides(workdir, dataset_workdir):
    index = str(workdir / "index.bin")
    data = str(dataset_workdir / "data.hdf5")
    other = str(dataset_workdir / "other.bin")
    train_only = str(dataset_workdir / "train_only.hdf5")
    reference = _pyvsag("analyze", index, "-d", train_only, "-q", other, "-k", "10")
    assert reference.returncode == 0, reference.stderr
    result = _pyvsag("analyze", index, "-d", data, "-q", other, "-k", "10")
    assert result.returncode == 0, result.stderr
    assert "ignoring stored neighbors" in result.stderr
    payload = json.loads(result.stdout)
    assert _recall(payload) == pytest.approx(_recall(json.loads(reference.stdout)))
    assert payload["analysis_meta"]["sample_count"] == 4
    assert payload["analysis_meta"]["dataset"] == "data.hdf5"

    result = _pyvsag("analyze", index, "-d", data, "--max_queries", "3", "-k", "10")
    assert result.returncode == 0, result.stderr
    assert "warning:" not in result.stderr
    payload = json.loads(result.stdout)
    _recall(payload)
    assert payload["analysis_meta"]["sample_count"] == 3

    result = _pyvsag(
        "analyze",
        index,
        "-d",
        str(dataset_workdir / "short.hdf5"),
        "-g",
        str(workdir / "gt.bin"),
        "-k",
        "10",
    )
    assert result.returncode == 0, result.stderr
    assert "warning:" not in result.stderr
    _recall(json.loads(result.stdout))


def test_dataset_query_override_ignores_neighbors(workdir, dataset_workdir):
    index = str(workdir / "index.bin")
    queries = str(dataset_workdir / "reversed.bin")
    train_only = str(dataset_workdir / "train_only.hdf5")
    reference = _pyvsag("analyze", index, "-d", train_only, "-q", queries, "-k", "10")
    assert reference.returncode == 0, reference.stderr
    result = _pyvsag(
        "analyze", index, "-d", str(dataset_workdir / "data.hdf5"), "-q", queries, "-k", "10"
    )
    assert result.returncode == 0, result.stderr
    assert "warning:" in result.stderr
    assert "ignoring stored neighbors" in result.stderr
    assert "computing ground truth from base" in result.stderr
    expected = _recall(json.loads(reference.stdout))
    assert _recall(json.loads(result.stdout)) == pytest.approx(expected)


def test_dataset_base_override_ignores_neighbors(workdir, dataset_workdir):
    index = str(workdir / "index.bin")
    base = str(dataset_workdir / "otherbase.bin")
    train_only = str(dataset_workdir / "train_only.hdf5")
    reference = _pyvsag("analyze", index, "-d", train_only, "-b", base, "-k", "10")
    assert reference.returncode == 0, reference.stderr
    result = _pyvsag(
        "analyze", index, "-d", str(dataset_workdir / "data.hdf5"), "-b", base, "-k", "10"
    )
    assert result.returncode == 0, result.stderr
    assert "warning:" in result.stderr
    assert "ignoring stored neighbors" in result.stderr
    assert "computing ground truth from base" in result.stderr
    expected = _recall(json.loads(reference.stdout))
    payload = json.loads(result.stdout)
    assert _recall(payload) == pytest.approx(expected)
    # The dataset supplies the queries, so -b neither samples queries nor uses the GT cache.
    assert "query_source" not in payload["analysis_meta"]
    assert "groundtruth_cache" not in payload["analysis_meta"]


def test_dataset_rejects_sample_and_seed(workdir, dataset_workdir):
    for option in ("--sample", "--seed"):
        result = _pyvsag(
            "analyze",
            str(workdir / "index.bin"),
            "-d",
            str(dataset_workdir / "data.hdf5"),
            "-b",
            str(dataset_workdir / "otherbase.bin"),
            option,
            "5",
        )
        assert result.returncode == 2
        assert "%s cannot be combined with --dataset" % option in result.stderr


def test_dataset_neighbors_do_not_read_train(workdir, dataset_workdir):
    index = str(workdir / "index.bin")
    result = _pyvsag(
        "analyze", index, "-d", str(dataset_workdir / "bad_train.hdf5"), "-k", "10"
    )
    assert result.returncode == 0, result.stderr
    assert "warning:" not in result.stderr
    reference = _pyvsag("analyze", index, "-d", str(dataset_workdir / "data.hdf5"), "-k", "10")
    assert reference.returncode == 0, reference.stderr
    expected = _recall(json.loads(reference.stdout))
    assert _recall(json.loads(result.stdout)) == pytest.approx(expected)


def test_dataset_fewer_neighbors_than_k(workdir, dataset_workdir):
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "-d",
        str(dataset_workdir / "short.hdf5"),
        "-k",
        "10",
    )
    assert result.returncode == 0, result.stderr
    assert "warning:" in result.stderr
    assert "fewer than k=10" in result.stderr
    payload = json.loads(result.stdout)
    _recall(payload)
    assert payload["analysis_meta"]["sample_count"] == QUERY_COUNT


def test_dataset_train_size_mismatch(workdir, dataset_workdir):
    result = _pyvsag(
        "analyze", str(workdir / "index.bin"), "-d", str(dataset_workdir / "mismatch.hdf5")
    )
    assert result.returncode == 1
    assert "the dataset has 400 train vectors but the index holds 500" in result.stderr
    assert "-d only applies to indexes built from train with ids 0..N-1" in result.stderr


def test_dataset_dim_mismatch(workdir, dataset_workdir):
    result = _pyvsag(
        "analyze", str(workdir / "index.bin"), "-d", str(dataset_workdir / "wrongdim.hdf5")
    )
    assert result.returncode == 1
    assert "the dataset has test dim 8 but the index dim is 16" in result.stderr


def test_dataset_missing_test(workdir, dataset_workdir):
    index = str(workdir / "index.bin")
    result = _pyvsag("analyze", index, "-d", str(dataset_workdir / "notest.hdf5"))
    assert result.returncode == 1
    assert "missing required HDF5 dataset 'test'" in result.stderr
    result = _pyvsag(
        "analyze",
        index,
        "-d",
        str(dataset_workdir / "notest.hdf5"),
        "-q",
        str(workdir / "queries.bin"),
        "-k",
        "10",
    )
    assert result.returncode == 0, result.stderr
    assert "ignoring stored neighbors" in result.stderr
    _recall(json.loads(result.stdout))


def test_dataset_metric_mismatch_warns(workdir, dataset_workdir):
    result = _pyvsag(
        "analyze", str(workdir / "index.bin"), "-d", str(dataset_workdir / "othermetric.hdf5")
    )
    assert result.returncode == 0, result.stderr
    assert "warning:" in result.stderr
    assert "'cosine'" in result.stderr and "'l2'" in result.stderr
    _recall(json.loads(result.stdout))


def test_dataset_missing_h5py(workdir, dataset_workdir):
    index = str(workdir / "index.bin")
    data = str(dataset_workdir / "data.hdf5")
    script = (
        "import sys\n"
        "sys.modules['h5py'] = None\n"
        "from pyvsag.analyze._cli import main\n"
        "raise SystemExit(main([%r, '-d', %r], prog='pyvsag analyze', profile='modern'))\n"
        % (index, data)
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=120
    )
    assert result.returncode == 2
    assert "pyvsag analyze: error:" in result.stderr
    assert "pip install pyvsag[hdf5]" in result.stderr


def test_legacy_dataset_option(workdir, dataset_workdir):
    result = _cli(
        "-i", str(workdir / "index.bin"), "-d", str(dataset_workdir / "data.hdf5"), "-k", "10"
    )
    assert result.returncode == 0, result.stderr
    assert "--base_path is only used" not in result.stderr
    assert "warning:" not in result.stderr
    payload = json.loads(result.stdout)
    _recall(payload)
    assert payload["analysis_meta"]["dataset"] == "data.hdf5"
    assert "missed_recall" not in payload


def test_dataset_save_groundtruth_conflicts_with_neighbors(workdir, dataset_workdir, tmp_path):
    index = str(workdir / "index.bin")
    result = _pyvsag(
        "analyze",
        index,
        "-d",
        str(dataset_workdir / "data.hdf5"),
        "--save-gt",
        str(tmp_path / "gt1.bin"),
    )
    assert result.returncode == 2
    assert "--save_groundtruth_path" in result.stderr

    saved = tmp_path / "gt2.bin"
    result = _pyvsag(
        "analyze",
        index,
        "-d",
        str(dataset_workdir / "short.hdf5"),
        "-k",
        "10",
        "--save-gt",
        str(saved),
    )
    assert result.returncode == 0, result.stderr
    assert saved.is_file() and saved.stat().st_size > 0
    _recall(json.loads(result.stdout))


# --save-gt is rejected when the stored neighbors are used, so it has no stored-neighbor case.
@pytest.mark.parametrize(
    ("option", "stored_neighbors"), [("-o", False), ("-o", True), ("--save-gt", False)]
)
def test_dataset_protects_external_link_backing_file(workdir, tmp_path, option, stored_neighbors):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    original = tmp_path / "original.hdf5"
    _write_hdf5(h5py, str(original), base, queries, distance="euclidean")
    split = tmp_path / "split.hdf5"
    with h5py.File(str(split), "w") as file:
        file.attrs["type"] = "dense"
        file.attrs["distance"] = "euclidean"
        file["train"] = h5py.ExternalLink("original.hdf5", "/train")
        file.create_dataset("test", data=queries)
        if stored_neighbors:
            distances = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(axis=2)
            file.create_dataset("neighbors", data=np.argsort(distances, axis=1)[:, :GT_DEPTH])
    before = original.read_bytes()

    args = ["analyze", str(workdir / "index.bin"), "-d", str(split), option, str(original)]
    if option == "-o":
        args += ["-f", "json"]
    result = _pyvsag(*args)

    assert result.returncode == 1
    assert "names the same file as --dataset (train in" in result.stderr
    assert original.read_bytes() == before


@pytest.mark.parametrize(
    ("layout", "option"),
    [("external", "-o"), ("external", "--save-gt"), ("virtual", "-o"), ("transitive", "-o")],
)
def test_dataset_protects_hdf5_storage_files(workdir, tmp_path, layout, option):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    base = np.ascontiguousarray(base, dtype=np.float32)
    wrapper = tmp_path / "wrapper.hdf5"
    if layout in ("external", "transitive"):
        storage = tmp_path / "raw.bin"
        base.tofile(str(storage))
    else:
        storage = tmp_path / "source.hdf5"
        with h5py.File(str(storage), "w") as file:
            file.create_dataset("x", data=base)
    if layout == "transitive":
        # The virtual train maps source.hdf5:/x, whose own data lives in raw.bin.
        with h5py.File(str(tmp_path / "source.hdf5"), "w") as file:
            file.create_dataset(
                "x", shape=base.shape, dtype="f4", external=[(str(storage), 0, base.nbytes)]
            )
    with h5py.File(str(wrapper), "w") as file:
        file.attrs["type"] = "dense"
        file.attrs["distance"] = "euclidean"
        if layout == "external":
            file.create_dataset(
                "train", shape=base.shape, dtype="f4", external=[(str(storage), 0, base.nbytes)]
            )
        else:
            source = h5py.VirtualSource("source.hdf5", "x", shape=base.shape)
            virtual = h5py.VirtualLayout(shape=base.shape, dtype="f4")
            virtual[:] = source
            file.create_virtual_dataset("train", virtual)
        file.create_dataset("test", data=queries)
    before = storage.read_bytes()

    args = ["analyze", str(workdir / "index.bin"), "-d", str(wrapper), option, str(storage)]
    if option == "-o":
        args += ["-f", "json"]
    result = _pyvsag(*args)

    assert result.returncode == 1
    assert "names the same file as --dataset (train in" in result.stderr
    assert storage.read_bytes() == before


def test_dataset_unknown_distance_warns(workdir, tmp_path):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    path = tmp_path / "typo.hdf5"
    _write_hdf5(h5py, str(path), base, queries, distance="euclidian")
    result = _pyvsag("analyze", str(workdir / "index.bin"), "-d", str(path), "--no-missed")
    assert result.returncode == 0, result.stderr
    assert "unknown dataset distance 'euclidian'" in result.stderr
    _recall(json.loads(result.stdout))


def test_dataset_short_neighbors_names_the_dataset(workdir, tmp_path):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    neighbors = np.zeros((QUERY_COUNT - 1, GT_DEPTH), dtype=np.int64)
    path = tmp_path / "short_rows.hdf5"
    _write_hdf5(h5py, str(path), base, queries, neighbors=neighbors, distance="euclidean")
    result = _pyvsag("analyze", str(workdir / "index.bin"), "-d", str(path))
    assert result.returncode == 1
    assert "HDF5 dataset 'neighbors'" in result.stderr
    assert "%d rows, fewer than the %d queries" % (QUERY_COUNT - 1, QUERY_COUNT) in result.stderr


def test_dataset_protects_intermediate_external_link_files(workdir, tmp_path):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    corpus, middle, split = (tmp_path / name for name in ("c.hdf5", "b.hdf5", "a.hdf5"))
    with h5py.File(str(corpus), "w") as file:
        file.create_dataset("train", data=base)
    for holder, target in ((middle, corpus), (split, middle)):
        with h5py.File(str(holder), "w") as file:
            file.attrs["distance"] = "euclidean"
            file["train"] = h5py.ExternalLink(target.name, "/train")
            file.create_dataset("test", data=queries)
    before = middle.read_bytes()
    result = _pyvsag(
        "analyze", str(workdir / "index.bin"), "-d", str(split), "-o", str(middle), "-f", "json"
    )
    assert result.returncode == 1
    assert "names the same file as --dataset (train in" in result.stderr
    assert middle.read_bytes() == before


def test_dataset_protects_vds_prefix_sources(workdir, tmp_path):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    base = np.ascontiguousarray(base, dtype=np.float32)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    storage = corpus_dir / "source.hdf5"
    with h5py.File(str(storage), "w") as file:
        file.create_dataset("x", data=base)
    wrapper = tmp_path / "split" / "wrapper.hdf5"
    wrapper.parent.mkdir()
    with h5py.File(str(wrapper), "w") as file:
        file.attrs["distance"] = "euclidean"
        virtual = h5py.VirtualLayout(shape=base.shape, dtype="f4")
        virtual[:] = h5py.VirtualSource("source.hdf5", "x", shape=base.shape)
        file.create_virtual_dataset("train", virtual)
        file.create_dataset("test", data=queries)
    before = storage.read_bytes()
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "-d",
        str(wrapper),
        "-o",
        str(storage),
        "-f",
        "json",
        env={"HDF5_VDS_PREFIX": str(corpus_dir)},
    )
    assert result.returncode == 1, result.stderr
    assert "names the same file as --dataset (train in" in result.stderr
    assert storage.read_bytes() == before


def test_dataset_refuses_hdf5_destinations(workdir, tmp_path):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    base = np.ascontiguousarray(base, dtype=np.float32)
    # The virtual train maps b.hdf5:/x, which links through c.hdf5:/x to d.hdf5:/x; the
    # intermediate c.hdf5 is hidden behind the source, so only the HDF5 destination check
    # protects it.
    with h5py.File(str(tmp_path / "d.hdf5"), "w") as file:
        file.create_dataset("x", data=base)
    for holder, target in (("c.hdf5", "d.hdf5"), ("b.hdf5", "c.hdf5")):
        with h5py.File(str(tmp_path / holder), "w") as file:
            file["x"] = h5py.ExternalLink(target, "/x")
    wrapper = tmp_path / "wrapper.hdf5"
    with h5py.File(str(wrapper), "w") as file:
        file.attrs["distance"] = "euclidean"
        virtual = h5py.VirtualLayout(shape=base.shape, dtype="f4")
        virtual[:] = h5py.VirtualSource("b.hdf5", "x", shape=base.shape)
        file.create_virtual_dataset("train", virtual)
        file.create_dataset("test", data=queries)
    unrelated = tmp_path / "unrelated.hdf5"
    # A user block larger than any fixed signature scan window.
    with h5py.File(str(unrelated), "w", userblock_size=4 << 20) as file:
        file.create_dataset("y", data=queries)
    index = str(workdir / "index.bin")
    for option, target in (("-o", tmp_path / "c.hdf5"), ("--save-gt", unrelated)):
        before = target.read_bytes()
        args = ["analyze", index, "-d", str(wrapper), option, str(target)]
        if option == "-o":
            args += ["-f", "json"]
        result = _pyvsag(*args)
        assert result.returncode == 1, result.stderr
        assert "names an existing HDF5 file" in result.stderr
        assert target.read_bytes() == before


def test_dataset_dangling_external_link_is_reported(workdir, tmp_path):
    h5py = pytest.importorskip("h5py")
    _, _, queries = _dataset()
    split = tmp_path / "split.hdf5"
    with h5py.File(str(split), "w") as file:
        file.attrs["distance"] = "euclidean"
        file["train"] = h5py.ExternalLink("missing.hdf5", "/train")
        file.create_dataset("test", data=queries)
    result = _pyvsag("analyze", str(workdir / "index.bin"), "-d", str(split))
    assert result.returncode == 1
    assert "cannot open HDF5 dataset 'train'" in result.stderr
    assert "Traceback" not in result.stderr


@pytest.mark.parametrize("source_name", ["x", "x[%b]", "soft-link"])
def test_dataset_protects_patterned_virtual_source_storage(workdir, tmp_path, source_name):
    linked = source_name == "soft-link"
    if linked:
        source_name = "x[%b]"
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    base = np.ascontiguousarray(base, dtype=np.float32)
    rows = base.shape[0] // 2
    dim = base.shape[1]
    # Two shards matched by the "shard-%b.h5" pattern, each storing its rows in raw files.
    for block in range(2):
        raw = tmp_path / ("raw%d.bin" % block)
        base[block * rows : (block + 1) * rows].tofile(str(raw))
        with h5py.File(str(tmp_path / ("shard-%d.h5" % block)), "w") as file:
            stored = "y" if linked else source_name.replace("%b", str(block))
            file.create_dataset(
                stored, shape=(rows, dim), dtype="f4", external=[(str(raw), 0, rows * dim * 4)]
            )
            if linked:
                # The traversal cannot see the storage behind the linked source name.
                file[source_name.replace("%b", str(block))] = h5py.SoftLink("/y")
    wrapper = tmp_path / "wrapper.hdf5"
    unlimited = h5py.h5s.UNLIMITED
    with h5py.File(str(wrapper), "w") as file:
        file.attrs["distance"] = "euclidean"
        virtual = h5py.h5s.create_simple((2 * rows, dim), (unlimited, dim))
        virtual.select_hyperslab((0, 0), (unlimited, 1), stride=(rows, 1), block=(rows, dim))
        source = h5py.h5s.create_simple((rows, dim), (unlimited, dim))
        source.select_hyperslab((0, 0), (1, 1), block=(rows, dim))
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_virtual(virtual, b"shard-%b.h5", source_name.encode(), source)
        h5py.h5d.create(file.id, b"train", h5py.h5t.NATIVE_FLOAT, virtual, dcpl=plist)
        file.create_dataset("test", data=queries)
    target = tmp_path / "raw1.bin"
    before = target.read_bytes()
    index = str(workdir / "index.bin")
    result = _pyvsag("analyze", index, "-d", str(wrapper), "-o", str(target), "-f", "json")
    assert result.returncode == 1, result.stderr
    if linked:
        assert "uses a patterned (%b) virtual source" in result.stderr
    else:
        assert "names the same file as --dataset (train in" in result.stderr
    assert target.read_bytes() == before
    fresh = tmp_path / "report.json"
    result = _pyvsag("analyze", index, "-d", str(wrapper), "-o", str(fresh), "--no-missed")
    assert result.returncode == 0, result.stderr
    _recall(json.loads(fresh.read_text(encoding="utf-8")))


def test_dataset_literal_percent_virtual_source_is_not_a_pattern(workdir, tmp_path):
    h5py = pytest.importorskip("h5py")
    base, _, queries = _dataset()
    base = np.ascontiguousarray(base, dtype=np.float32)
    rows, dim = base.shape
    raw = tmp_path / "raw.bin"
    base.tofile(str(raw))
    # "%%" is a literal "%", so these names map exactly shard%b.h5 and dataset a%b.
    with h5py.File(str(tmp_path / "shard%b.h5"), "w") as file:
        file.create_dataset(
            "a%b", shape=(rows, dim), dtype="f4", external=[(str(raw), 0, raw.stat().st_size)]
        )
    wrapper = tmp_path / "wrapper.hdf5"
    with h5py.File(str(wrapper), "w") as file:
        file.attrs["distance"] = "euclidean"
        space = h5py.h5s.create_simple((rows, dim))
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_virtual(space, b"shard%%b.h5", b"a%%b", space)
        h5py.h5d.create(file.id, b"train", h5py.h5t.NATIVE_FLOAT, space, dcpl=plist)
        file.create_dataset("test", data=queries)
    before = raw.read_bytes()
    index = str(workdir / "index.bin")
    result = _pyvsag("analyze", index, "-d", str(wrapper), "-o", str(raw), "-f", "json")
    assert result.returncode == 1, result.stderr
    assert "names the same file as --dataset (train in" in result.stderr
    assert raw.read_bytes() == before
    existing = tmp_path / "report.json"
    existing.write_text("old", encoding="utf-8")
    result = _pyvsag("analyze", index, "-d", str(wrapper), "-o", str(existing), "--no-missed")
    assert result.returncode == 0, result.stderr
    _recall(json.loads(existing.read_text(encoding="utf-8")))


def test_analyze_cli_subprocess_shutdown_stability(workdir):
    """Regression test for #3766: repeated static and query CLI exits must not SIGSEGV."""
    index_path = str(workdir / "index.bin")
    base_path = str(workdir / "base.bin")
    query_path = str(workdir / "queries.bin")
    search_param = json.dumps({"hgraph": {"ef_search": 64}})

    for _ in range(8):
        query_run = _cli(
            "--index_path",
            index_path,
            "--query_path",
            query_path,
            "--search_parameter",
            search_param,
            "--topk",
            str(TOPK),
        )
        assert query_run.returncode == 0, query_run.stderr
        assert json.loads(query_run.stdout)["analysis_meta"]["analysis_type"] == "search"

        static_run = _cli("--index_path", index_path, "--base_path", base_path)
        assert static_run.returncode == 0, static_run.stderr
        assert json.loads(static_run.stdout)["analysis_meta"]["analysis_type"] == "stats"


def test_cyclic_index_interpreter_shutdown():
    """An Index left in a reference cycle at interpreter shutdown must finalize cleanly."""
    script = (
        "import pyvsag\n"
        "class _Holder:\n"
        "    def __init__(self):\n"
        "        self.cycle = self\n"
        "        self.index = pyvsag.Index('hgraph', {\n"
        "            'dtype': 'float32',\n"
        "            'metric_type': 'l2',\n"
        "            'dim': 16,\n"
        "            'index_param': {'base_quantization_type': 'fp32'},\n"
        "        })\n"
        "holder = _Holder()\n"
    )
    for _ in range(4):
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stderr


# ---------------------------------------------------------------------------
# AI analysis (--ai, --ai-dry-run, --yes)
# ---------------------------------------------------------------------------

AI_KEY = "sk-cli-secret-key-987654"


class _AIMockServer:
    """Loopback OpenAI-compatible server recording every request it receives."""

    def __init__(self):
        self.requests = []
        self.release = threading.Event()
        self.redirect_target = "http://127.0.0.1:1/never"
        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, payload):
                data = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                try:
                    self.wfile.write(data)
                except OSError:
                    pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                try:
                    body = json.loads(raw.decode("utf-8"))
                except ValueError:
                    body = None
                owner.requests.append(
                    {"path": self.path, "headers": dict(self.headers), "body": body}
                )
                route = self.path.strip("/").split("/")[0]
                if route == "ok":
                    self._send(
                        200,
                        {
                            "model": "mock-returned-model",
                            "choices": [
                                {"message": {"content": "Suggest ef_search=200."}}
                            ],
                        },
                    )
                elif route == "error500":
                    self._send(500, {"error": {"message": "server exploded"}})
                elif route == "slow":
                    owner.release.wait(10)
                    self._send(200, {"choices": []})
                elif route == "redirect":
                    self.send_response(302)
                    self.send_header("Location", owner.redirect_target)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                else:
                    self._send(404, {"error": {"message": "unknown route"}})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def url(self, route="ok"):
        return "http://127.0.0.1:%d/%s/v1" % (self.server.server_address[1], route)

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


@pytest.fixture
def ai_server():
    mock = _AIMockServer()
    try:
        yield mock
    finally:
        mock.close()


@pytest.fixture
def ai_redirect_target():
    mock = _AIMockServer()
    try:
        yield mock
    finally:
        mock.close()


def _ai_env(config_dir, extra=None):
    """Subprocess environment isolated from the caller's AI config, proxies and cache."""
    env = {}
    for key in list(os.environ):
        if key.startswith("VSAG_AI_") or key.lower().endswith("_proxy"):
            env[key] = ""
    env["XDG_CONFIG_HOME"] = str(config_dir)
    env["NO_PROXY"] = "127.0.0.1,localhost"
    env["no_proxy"] = "127.0.0.1,localhost"
    if extra:
        env.update(extra)
    return env


def _write_ai_config(config_dir, base_url, model="mock-model", api_key=AI_KEY, mode=0o600):
    directory = config_dir / "pyvsag"
    directory.mkdir(parents=True, exist_ok=True)
    lines = ["[ai]", 'base_url = "%s"' % base_url, 'model = "%s"' % model]
    if api_key is not None:
        lines.append('api_key = "%s"' % api_key)
    path = directory / "config.toml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.chmod(str(path), mode)
    return path


@pytest.mark.parametrize("fmt", ["text", "json", "markdown", "html"])
def test_ai_e2e_all_formats(workdir, tmp_path, ai_server, fmt):
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("ok"))
    index = str(workdir / "index.bin")
    result = _pyvsag(
        "analyze",
        index,
        "--quiet",
        "--ai",
        "--yes",
        "-f",
        fmt,
        env=_ai_env(config_dir),
    )
    assert result.returncode == 0, result.stderr
    assert AI_KEY not in result.stdout
    assert AI_KEY not in result.stderr
    if fmt == "json":
        payload = json.loads(result.stdout)
        assert payload["ai"]["status"] == "ok"
        assert payload["ai"]["model"] == "mock-returned-model"
        assert "ef_search" in payload["ai"]["content"]
    elif fmt == "text":
        assert "AI analysis (generated by a model; verify independently)" in result.stdout
        assert "Model: mock-returned-model" in result.stdout
        assert "Suggest ef_search=200." in result.stdout
    elif fmt == "markdown":
        assert "## AI analysis" in result.stdout
        assert "Model: mock-returned-model" in result.stdout
        assert "Suggest ef_search=200." in result.stdout
        assert "```json" not in result.stdout
    else:
        assert '<pre class="ai">' in result.stdout
        assert "mock-returned-model" in result.stdout
        assert "Suggest ef_search=200." in result.stdout
    recorded = ai_server.requests[-1]
    assert recorded["path"] == "/ok/v1/chat/completions"
    assert recorded["headers"]["Authorization"] == "Bearer " + AI_KEY
    assert recorded["body"]["model"] == "mock-model"
    roles = [message["role"] for message in recorded["body"]["messages"]]
    assert roles == ["system", "user"]
    assert str(workdir) not in json.dumps(recorded["body"])


def test_ai_failing_endpoint_writes_error_section(workdir, tmp_path, ai_server):
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("error500"))
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "--quiet",
        "--ai",
        "--yes",
        env=_ai_env(config_dir),
    )
    assert result.returncode == 0, result.stderr
    assert "warning: AI analysis failed:" in result.stderr
    assert "HTTP 500" in result.stderr
    payload = json.loads(result.stdout)
    assert payload["ai"]["status"] == "error"
    assert "HTTP 500" in payload["ai"]["error"]
    assert AI_KEY not in result.stdout
    assert AI_KEY not in result.stderr


def test_ai_non_terminal_without_yes_fails_before_analysis(tmp_path, ai_server):
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("ok"))
    result = _pyvsag(
        "analyze",
        str(tmp_path / "missing.bin"),
        "--quiet",
        "--ai",
        env=_ai_env(config_dir),
    )
    assert result.returncode == 2
    assert "interactive terminal" in result.stderr
    assert ai_server.requests == []


def test_ai_dry_run_prints_request_and_contacts_nobody(workdir, tmp_path, ai_server):
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("ok"))
    index = str(workdir / "index.bin")
    result = _pyvsag(
        "analyze", index, "--quiet", "--ai-dry-run", env=_ai_env(config_dir)
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert set(payload) == {"endpoint", "model", "messages"}
    assert payload["endpoint"] == ai_server.url("ok") + "/chat/completions"
    assert payload["model"] == "mock-model"
    assert [message["role"] for message in payload["messages"]] == ["system", "user"]
    assert AI_KEY not in result.stdout
    assert AI_KEY not in result.stderr
    assert index not in result.stdout
    assert ai_server.requests == []


def test_ai_dry_run_works_without_configuration(workdir, tmp_path):
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "--quiet",
        "--ai_dry_run",
        env=_ai_env(tmp_path / "empty"),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["endpoint"] is None
    assert payload["model"] is None
    assert len(payload["messages"]) == 2


def test_ai_missing_config_exits_1_before_analysis(workdir, tmp_path, ai_server):
    config_dir = tmp_path / "empty"
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "--quiet",
        "--ai",
        "--yes",
        env=_ai_env(config_dir),
    )
    assert result.returncode == 1
    assert result.stderr.startswith("pyvsag analyze: ")
    assert "VSAG_AI_BASE_URL" in result.stderr
    assert "config.toml" in result.stderr
    assert ai_server.requests == []


def test_ai_redirect_is_refused(workdir, tmp_path, ai_server, ai_redirect_target):
    ai_server.redirect_target = ai_redirect_target.url("ok")
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("redirect"))
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "--quiet",
        "--ai",
        "--yes",
        env=_ai_env(config_dir),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["ai"]["status"] == "error"
    assert "redirect (HTTP 302)" in payload["ai"]["error"]
    assert ai_redirect_target.requests == []


def test_ai_permission_warning_is_printed(workdir, tmp_path, ai_server):
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("ok"), mode=0o644)
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "--quiet",
        "--ai-dry-run",
        env=_ai_env(config_dir),
    )
    assert result.returncode == 0, result.stderr
    assert "readable by other users" in result.stderr
    assert AI_KEY not in result.stderr


def test_ai_output_cannot_overwrite_the_config(workdir, tmp_path, ai_server):
    config_dir = tmp_path / "config"
    config_path = _write_ai_config(config_dir, ai_server.url("ok"))
    before = config_path.read_bytes()
    result = _pyvsag(
        "analyze",
        str(workdir / "index.bin"),
        "--quiet",
        "--ai",
        "--yes",
        "-o",
        str(config_path),
        env=_ai_env(config_dir),
    )
    assert result.returncode == 2
    assert "must not name the same file" in result.stderr
    assert config_path.read_bytes() == before
    assert ai_server.requests == []


def _run_ai_confirmation(args, answer, env, on_prompt=None):
    """Run the CLI with a PTY for stdin+stderr and a pipe for stdout."""
    import pty
    import select
    import time

    master, slave = pty.openpty()
    process = None
    try:
        process = subprocess.Popen(
            [sys.executable, "-m", "pyvsag", *args],
            stdin=slave,
            stderr=slave,
            stdout=subprocess.PIPE,
            env=_pyvsag_env(env),
        )
        os.close(slave)
        slave = None
        transcript = b""
        deadline = time.time() + 120
        while b"[y/N]" not in transcript:
            remaining = deadline - time.time()
            if remaining <= 0:
                raise AssertionError("no confirmation prompt: %r" % (transcript,))
            ready, _, _ = select.select([master], [], [], min(1.0, remaining))
            if not ready:
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            transcript += chunk
        prompt_seen = b"[y/N]" in transcript
        if prompt_seen:
            if on_prompt is not None:
                on_prompt()
            os.write(master, answer)
        while True:
            ready, _, _ = select.select([master], [], [], 5.0)
            if not ready:
                if process.poll() is not None:
                    break
                continue
            try:
                chunk = os.read(master, 65536)
            except OSError:
                break
            if not chunk:
                break
            transcript += chunk
        stdout, _ = process.communicate(timeout=120)
        return (
            process.returncode,
            stdout.decode("utf-8", "replace"),
            transcript.decode("utf-8", "replace"),
            prompt_seen,
        )
    finally:
        if slave is not None:
            os.close(slave)
        os.close(master)
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=30)


def test_ai_confirmation_accepts_after_prompt(workdir, tmp_path, ai_server):
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("ok"))
    index = str(workdir / "index.bin")

    def check_before_sending():
        assert ai_server.requests == []

    status, stdout, stderr, prompt_seen = _run_ai_confirmation(
        ("analyze", index, "--quiet", "--ai"),
        b"y\n",
        _ai_env(config_dir),
        on_prompt=check_before_sending,
    )
    assert prompt_seen, stderr
    assert status == 0, stderr
    payload = json.loads(stdout)
    assert payload["ai"]["status"] == "ok"
    assert "Send " in stderr and "bytes to " in stderr
    assert ai_server.url("ok") in stderr
    assert AI_KEY not in stderr
    assert len(ai_server.requests) == 1


def test_ai_confirmation_decline_writes_report_without_ai(workdir, tmp_path, ai_server):
    config_dir = tmp_path / "config"
    _write_ai_config(config_dir, ai_server.url("ok"))
    status, stdout, stderr, prompt_seen = _run_ai_confirmation(
        ("analyze", str(workdir / "index.bin"), "--quiet", "--ai"),
        b"n\n",
        _ai_env(config_dir),
    )
    assert prompt_seen, stderr
    assert status == 0, stderr
    payload = json.loads(stdout)
    assert "ai" not in payload
    assert "AI analysis skipped." in stderr
    assert ai_server.requests == []


def test_legacy_profile_accepts_ai_dry_run(workdir, tmp_path):
    result = _cli(
        "-i",
        str(workdir / "index.bin"),
        "--ai-dry-run",
        env=_ai_env(tmp_path / "empty"),
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(result.stdout)
    assert payload["endpoint"] is None
