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

import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import sysconfig

import numpy as np
import pyvsag
import pytest

from pyvsag.analyze.readers import write_groundtruth, write_vectors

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

SINDI_PARAMS = {
    "dim": DIM,
    "dtype": "sparse",
    "metric_type": "ip",
    "index_param": {
        "use_reorder": False,
        "doc_prune_ratio": 0.0,
        "window_size": 10000,
        "term_id_limit": DIM,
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


def _sparse_vectors(rows, nnz, seed):
    rng = np.random.default_rng(seed)
    indices = np.sort(np.argsort(rng.random((rows, DIM)), axis=1)[:, :nnz], axis=1)
    ptrs = np.arange(0, rows * nnz + 1, nnz, dtype=np.int64)
    values = rng.random(rows * nnz, dtype=np.float32) + 0.5
    return ptrs, indices.reshape(-1).astype(np.int32), values


def _write_sparse_base(path, ptrs, indices, values, rows, cols):
    """Write the sparse CSR ``analyze.base_path`` layout documented for SINDI."""
    with open(path, "wb") as stream:
        for value in (rows, cols, int(indices.size)):
            np.array(value, dtype=np.int64).tofile(stream)
        np.ascontiguousarray(ptrs, dtype=np.int64).tofile(stream)
        np.ascontiguousarray(indices, dtype=np.int32).tofile(stream)
        np.ascontiguousarray(values, dtype=np.float32).tofile(stream)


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


def _cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "pyvsag.analyze", *args],
        capture_output=True,
        text=True,
        timeout=120,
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


@pytest.fixture(scope="module")
def sindi_workdir(tmp_path_factory):
    """A saved SINDI index plus a sparse base file for its static analysis."""
    directory = tmp_path_factory.mktemp("analyze-cli-sindi")
    ptrs, indices, values = _sparse_vectors(COUNT, 4, SEED)
    index = pyvsag.Index("sindi", SINDI_PARAMS)
    index.build(ptrs, indices, values, np.arange(COUNT, dtype=np.int64))
    index.save(str(directory / "index.bin"))
    _write_sparse_base(str(directory / "base.bin"), ptrs, indices, values, COUNT, DIM)
    return directory


#: Runs the CLI in-process with ``Index.get_stats`` instrumented. ``get_stats(base=...)`` only
#: exists once the parallel binding change lands, so the base plumbing is covered with a mock.
_RECORD_STATS_SCRIPT = """
import json
import sys

from pyvsag import Index
from pyvsag.analyze import _cli

record_path, argv = sys.argv[1], sys.argv[2:]
calls = []
original = Index.get_stats


def get_stats(self, base=None, parameters=None):
    calls.append({"base": base, "parameters": parameters})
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
    assert reference["source"] == "analysis"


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
    assert "SINDI" in result.stderr


def test_search_parameter_without_query_path_needs_base(workdir):
    result = _cli("-i", str(workdir / "index.bin"), "-sp", '{"hgraph": {"ef_search": 8}}')
    assert result.returncode == 2
    assert result.stdout == ""
    assert "--search_parameter" in result.stderr


def test_base_path_reaches_sindi_static_analysis(sindi_workdir, tmp_path):
    record = tmp_path / "calls.json"
    report = tmp_path / "report.json"
    parameters = {"sindi": {"n_candidate": 100}}
    result = _cli_recording_stats(
        record,
        "-i",
        str(sindi_workdir / "index.bin"),
        "--base_path",
        str(sindi_workdir / "base.bin"),
        "--search_parameter",
        json.dumps(parameters),
        "-o",
        str(report),
    )
    assert result.returncode == 0, result.stderr
    assert _stats_calls(record) == [
        {"base": str(sindi_workdir / "base.bin"), "parameters": parameters}
    ]
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["index"]["index_name"] == "sindi"
    assert payload["analysis_meta"]["analysis_type"] == "stats"
    assert "warning:" not in result.stderr


def test_base_path_ignored_by_other_indexes_static_analysis(workdir, tmp_path):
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
    assert _stats_calls(record) == [{"base": None, "parameters": None}]
    assert "warning:" in result.stderr
    assert "SINDI" in result.stderr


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
