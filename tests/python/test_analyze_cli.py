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


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    """Index file plus dense, npy, mismatched and ground truth datasets."""
    directory = tmp_path_factory.mktemp("analyze-cli")
    base, ids, queries = _dataset()
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    index.build(base, ids, COUNT, DIM)
    index.save(str(directory / "index.bin"))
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
