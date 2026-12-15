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

"""Tests for the index diagnosis API: get_stats, analyze, supports and from_file."""

import json
import os
import stat

import numpy as np
import pyvsag
import pyvsag.analyze
import pytest

DIM = 16
COUNT = 500
QUERY_COUNT = 8
TOPK = 5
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

IVF_PARAMS = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": DIM,
    "index_param": {"buckets_count": 8, "base_quantization_type": "fp32"},
}

SEARCH_PARAMS = {
    "hgraph": json.dumps({"hgraph": {"ef_search": 64}}),
}


def _dense_dataset(seed=SEED):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((COUNT, DIM), dtype=np.float32)
    queries = rng.standard_normal((QUERY_COUNT, DIM), dtype=np.float32)
    ids = np.arange(COUNT, dtype=np.int64)
    return base, ids, queries


def _exact_ids(base, queries, k):
    """Exact l2 neighbors, as an (num_queries, k) int64 id matrix."""
    distances = ((queries[:, None, :] - base[None, :, :]) ** 2).sum(axis=2)
    return np.argsort(distances, axis=1)[:, :k].astype(np.int64)


def _write_dense_base(path, array):
    """Write the ``analyze.base_path`` dense layout."""
    with open(path, "wb") as stream:
        np.array(array.shape, dtype=np.uint32).tofile(stream)
        np.ascontiguousarray(array, dtype=np.float32).tofile(stream)


def _write_groundtruth(path, ids):
    """Write the ``analyze.groundtruth_path`` layout with zero distances."""
    with open(path, "wb") as stream:
        np.array(ids.shape, dtype=np.uint32).tofile(stream)
        np.ascontiguousarray(ids, dtype=np.int32).tofile(stream)
        np.zeros(ids.shape, dtype=np.float32).tofile(stream)


@pytest.fixture(scope="module")
def hgraph_index():
    base, ids, _ = _dense_dataset()
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    index.build(base, ids, COUNT, DIM)
    return index


def _build(name, params):
    base, ids, _ = _dense_dataset()
    index = pyvsag.Index(name, params)
    index.build(base, ids, COUNT, DIM)
    return index


def test_hgraph_get_stats(hgraph_index):
    stats = hgraph_index.get_stats()
    analysis = stats["_analysis"]
    assert analysis["analysis_type"] == "stats"
    assert analysis["index_type"] == "hgraph"
    assert analysis["schema_version"] == 1
    assert stats["total_count"] == COUNT
    assert hgraph_index.supports("get_stats") is True
    assert hgraph_index.supports("analyze_index_by_search") is True
    assert hgraph_index.supports("knn_search") is True


def test_hgraph_analyze_with_queries(hgraph_index):
    _, _, queries = _dense_dataset()
    report = hgraph_index.analyze(queries, TOPK, {"hgraph": {"ef_search": 64}})
    analysis = report["_analysis"]
    assert analysis["analysis_type"] == "search"
    assert analysis["index_type"] == "hgraph"
    assert analysis["topk"] == TOPK
    assert analysis["sample_count"] == QUERY_COUNT
    assert 0.0 <= report["recall_query"] <= 1.0
    assert report["time_cost_query"] >= 0.0


def test_upper_case_index_name_uses_default_parameters():
    """A caller's spelling of the index name must not disable the analyze defaults."""
    base, ids, queries = _dense_dataset()
    index = pyvsag.Index("HGraph", HGRAPH_PARAMS)
    index.build(base, ids, COUNT, DIM)

    report = index.analyze(queries, TOPK)
    assert report["_analysis"]["analysis_type"] == "search"
    assert report["_analysis"]["index_type"] == "hgraph"
    assert 0.0 <= report["recall_query"] <= 1.0


def test_hgraph_analyze_with_base_and_groundtruth(hgraph_index, tmp_path):
    base, _, queries = _dense_dataset()

    report = hgraph_index.analyze(queries, TOPK, base=base)
    assert report["_analysis"]["reference"] == "exact"
    assert report["recall_query"] > 0.5

    base_path = tmp_path / "base.bin"
    _write_dense_base(base_path, base)
    report = hgraph_index.analyze(queries, TOPK, base=base_path)
    assert report["_analysis"]["reference"] == "exact"

    groundtruth = _exact_ids(base, queries, TOPK)
    report = hgraph_index.analyze(queries, TOPK, groundtruth=groundtruth)
    assert report["_analysis"]["reference"] == "exact"
    assert report["recall_query"] > 0.5

    groundtruth_path = tmp_path / "groundtruth.bin"
    _write_groundtruth(groundtruth_path, groundtruth)
    report = hgraph_index.analyze(queries, TOPK, groundtruth=groundtruth_path)
    assert report["_analysis"]["reference"] == "exact"
    assert report["recall_query"] > 0.5


def test_hgraph_analyze_saves_groundtruth(hgraph_index, tmp_path):
    base, _, queries = _dense_dataset()
    saved = tmp_path / "saved.gt"
    hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=saved)
    assert saved.exists()
    assert saved.stat().st_size == 2 * 4 + QUERY_COUNT * TOPK * (4 + 4)

    report = hgraph_index.analyze(queries, TOPK, groundtruth=saved)
    assert report["_analysis"]["reference"] == "exact"
    assert report["recall_query"] > 0.5


def test_hgraph_analyze_rejects_filter(hgraph_index):
    _, _, queries = _dense_dataset()
    with pytest.raises(NotImplementedError):
        hgraph_index.analyze(queries, TOPK, filter=object())


def test_non_hgraph_diagnosis_is_rejected(tmp_path):
    index = _build("ivf", IVF_PARAMS)
    _, _, queries = _dense_dataset()

    with pytest.raises(ValueError, match="supports HGraph indexes only"):
        index.get_stats()
    with pytest.raises(ValueError, match="supports HGraph indexes only"):
        index.analyze(queries[:1], TOPK)
    assert index.supports("get_stats") is False
    assert index.supports("analyze_index_by_search") is False
    assert index.supports("knn_search") is True

    path = tmp_path / "ivf.bin"
    index.save(str(path))
    with pytest.raises(RuntimeError) as excinfo:
        pyvsag.Index.from_file(path)
    assert "only hgraph index files can be loaded" in str(excinfo.value)
    assert "ivf" in str(excinfo.value)


def test_save_groundtruth_replaces_an_existing_file(hgraph_index, tmp_path):
    base, _, queries = _dense_dataset()
    saved = tmp_path / "saved.gt"
    saved.write_bytes(b"stale")
    saved.chmod(0o640)
    hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=saved)
    assert saved.stat().st_size == 2 * 4 + QUERY_COUNT * TOPK * (4 + 4)
    assert saved.stat().st_mode & 0o777 == 0o640
    assert sorted(path.name for path in tmp_path.iterdir()) == ["saved.gt"]


def test_save_groundtruth_replaces_a_link_without_writing_its_target(hgraph_index, tmp_path):
    # The destination passed validation, then became a link to an input file.
    base, _, queries = _dense_dataset()
    precious = tmp_path / "index.bin"
    precious.write_bytes(b"precious index")
    saved = tmp_path / "saved.gt"
    saved.symlink_to(precious)
    hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=saved)
    assert precious.read_bytes() == b"precious index"
    assert not saved.is_symlink()
    assert saved.stat().st_size == 2 * 4 + QUERY_COUNT * TOPK * (4 + 4)
    umask = os.umask(0)
    os.umask(umask)
    assert saved.stat().st_mode & 0o777 == 0o666 & ~umask


def test_save_groundtruth_follows_a_link_before_its_parent_component(hgraph_index, tmp_path):
    # work/link/../index.bin names data/index.bin, not the input work/index.bin.
    base, _, queries = _dense_dataset()
    work = tmp_path / "work"
    (tmp_path / "data" / "sub").mkdir(parents=True)
    work.mkdir()
    (work / "link").symlink_to(tmp_path / "data" / "sub")
    precious = work / "index.bin"
    precious.write_bytes(b"precious index")
    hgraph_index.analyze(
        queries, TOPK, base=base, save_groundtruth=str(work / "link" / ".." / "index.bin")
    )
    assert precious.read_bytes() == b"precious index"
    assert (tmp_path / "data" / "index.bin").stat().st_size == 2 * 4 + QUERY_COUNT * TOPK * 8


def test_save_groundtruth_path_through_a_missing_directory_is_rejected(tmp_path):
    from pyvsag._index import _SaveDestination

    run = tmp_path / "run"
    run.mkdir()
    (run / "saved.gt").write_bytes(b"precious")
    with pytest.raises(FileNotFoundError):
        _SaveDestination(str(run / "missing" / ".." / "saved.gt"))
    assert (run / "saved.gt").read_bytes() == b"precious"


def test_save_groundtruth_never_leaves_the_validated_directory(hgraph_index, tmp_path):
    # After validation, the destination directory is renamed and replaced by a link to the
    # directory of the index, which must not be overwritten.
    base, _, queries = _dense_dataset()
    inputs = tmp_path / "inputs"
    run = tmp_path / "run"
    inputs.mkdir()
    run.mkdir()
    precious = inputs / "index.bin"
    precious.write_bytes(b"precious index")
    destination = pyvsag._index._SaveDestination(str(run / "index.bin"))
    try:
        run.rename(tmp_path / "moved")
        run.symlink_to(inputs)
        report = hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=destination)
    finally:
        destination.close()
    # The native writer misses the pinned staging file, so nothing is published anywhere.
    assert "left unchanged" in report["_analysis"]["skipped"]["save_groundtruth_path"]
    assert precious.read_bytes() == b"precious index"
    assert sorted(path.name for path in inputs.iterdir()) == ["index.bin"]
    assert list((tmp_path / "moved").iterdir()) == []


@pytest.mark.parametrize("name", ["", ".", ".."])
def test_save_groundtruth_must_name_a_file(hgraph_index, tmp_path, name):
    base, _, queries = _dense_dataset()
    with pytest.raises(ValueError, match="must name a file"):
        hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=str(tmp_path) + "/" + name)


def test_failed_groundtruth_save_keeps_the_existing_file(tmp_path):
    # Labels above INT32_MAX do not fit the ground truth file, so the native save fails after
    # it has opened its output.
    base, ids, queries = _dense_dataset()
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    index.build(base, ids + (1 << 31), COUNT, DIM)
    saved = tmp_path / "saved.gt"
    saved.write_bytes(b"previous ground truth")

    report = index.analyze(queries, TOPK, base=base, save_groundtruth=saved)
    assert saved.read_bytes() == b"previous ground truth"
    assert "left unchanged" in report["_analysis"]["skipped"]["save_groundtruth_path"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["saved.gt"]


def test_new_groundtruth_file_follows_the_umask_without_changing_it(
    hgraph_index, tmp_path, monkeypatch
):
    base, _, queries = _dense_dataset()
    saved = tmp_path / "saved.gt"
    previous = os.umask(0o027)
    try:

        def forbidden(_mask):
            raise AssertionError("the process umask must not change")

        monkeypatch.setattr(os, "umask", forbidden)
        hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=saved)
        monkeypatch.undo()
    finally:
        os.umask(previous)
    assert saved.stat().st_mode & 0o777 == 0o640


def test_replacement_groundtruth_stays_private_while_written(
    hgraph_index, tmp_path, monkeypatch
):
    base, _, queries = _dense_dataset()
    saved = tmp_path / "saved.gt"
    saved.write_bytes(b"stale")
    saved.chmod(0o600)
    staged_modes = []
    original = pyvsag._index._is_saved_groundtruth

    def record(directory_fd, name, rows):
        staged_modes.append(os.stat(name, dir_fd=directory_fd).st_mode & 0o777)
        # The staging directory is private, so no other user can replace the staged file.
        directory = os.fstat(directory_fd)
        staged = [path for path in tmp_path.iterdir() if path.name.startswith(".saved.gt.")]
        assert [os.stat(path).st_ino for path in staged] == [directory.st_ino]
        staged_modes.append(directory.st_mode & 0o777)
        return original(directory_fd, name, rows)

    monkeypatch.setattr(pyvsag._index, "_is_saved_groundtruth", record)
    previous = os.umask(0o022)
    try:
        hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=saved)
    finally:
        os.umask(previous)
    assert staged_modes == [0o600, 0o700]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["saved.gt"]
    assert saved.stat().st_mode & 0o777 == 0o600
    assert saved.stat().st_size > len(b"stale")


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs os.mkfifo")
def test_save_groundtruth_rejects_special_files(hgraph_index, tmp_path):
    base, _, queries = _dense_dataset()
    fifo = tmp_path / "pipe"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="regular file"):
        hgraph_index.analyze(queries, TOPK, base=base, save_groundtruth=fifo)
    assert stat.S_ISFIFO(os.lstat(fifo).st_mode)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["pipe"]


def test_from_file_round_trip(tmp_path):
    base, ids, queries = _dense_dataset()
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    index.build(base, ids, COUNT, DIM)
    path = tmp_path / "index.bin"
    index.save(str(path))

    loaded = pyvsag.Index.from_file(path)
    assert loaded.get_num_elements() == index.get_num_elements()
    parameters = SEARCH_PARAMS["hgraph"]
    for query in queries:
        expected_ids, expected_dists = index.knn_search(query, TOPK, parameters)
        found_ids, found_dists = loaded.knn_search(query, TOPK, parameters)
        np.testing.assert_array_equal(found_ids, expected_ids)
        np.testing.assert_allclose(found_dists, expected_dists)

    with_parameters = pyvsag.Index.from_file(path, build_parameter=HGRAPH_PARAMS)
    assert with_parameters.get_num_elements() == COUNT
    np.testing.assert_array_equal(
        with_parameters.knn_search(queries[0], TOPK, parameters)[0],
        loaded.knn_search(queries[0], TOPK, parameters)[0],
    )


def test_from_file_falls_back_to_recorded_build_params(hgraph_index, tmp_path, monkeypatch):
    """Footer fields that are missing come from the build parameters recorded in the file."""
    _, _, queries = _dense_dataset()
    path = tmp_path / "hgraph.bin"
    hgraph_index.save(path)
    info = pyvsag.analyze._inspect.inspect_file(path)
    assert info["build_params"]
    legacy = {key: value for key, value in info.items() if key not in ("data_type", "dim")}
    monkeypatch.setattr(pyvsag.analyze._inspect, "inspect_file", lambda _path: legacy)

    loaded = pyvsag.Index.from_file(path)
    assert loaded.get_num_elements() == COUNT
    parameters = SEARCH_PARAMS["hgraph"]
    np.testing.assert_array_equal(
        loaded.knn_search(queries[0], TOPK, parameters)[0],
        hgraph_index.knn_search(queries[0], TOPK, parameters)[0],
    )
    # The index name, dtype and dimension derived from the recorded parameters drive diagnosis
    # and input validation.
    report = loaded.analyze(queries, TOPK)
    assert report["_analysis"]["analysis_type"] == "search"
    with pytest.raises(ValueError):
        loaded.analyze(queries[:, : DIM - 1], TOPK)


def test_from_file_without_metadata_uses_parameters(hgraph_index, tmp_path, monkeypatch):
    """A file that inspect_file cannot describe falls back to the build parameter."""
    _, _, queries = _dense_dataset()
    path = tmp_path / "index.bin"
    hgraph_index.save(path)
    parameters = SEARCH_PARAMS["hgraph"]

    def unavailable(_path):
        raise RuntimeError("inspect failed: no usable footer")

    # Files without a usable footer (for example legacy files) cannot be inspected; likewise a
    # legacy footer may miss the common fields. Both make from_file derive them from the
    # build_parameter instead.
    monkeypatch.setattr(pyvsag.analyze._inspect, "inspect_file", unavailable)

    loaded = pyvsag.Index.from_file(path, build_parameter=dict(HGRAPH_PARAMS, type="hgraph"))
    assert loaded.get_num_elements() == COUNT
    np.testing.assert_array_equal(
        loaded.knn_search(queries[0], TOPK, parameters)[0],
        hgraph_index.knn_search(queries[0], TOPK, parameters)[0],
    )
    # The name and dimension derived from the parameter drive input validation and the default
    # analysis parameters.
    report = loaded.analyze(queries, TOPK)
    assert report["_analysis"]["analysis_type"] == "search"
    with pytest.raises(ValueError):
        loaded.analyze(queries[:, : DIM - 1], TOPK)

    # Without a `type` entry the name stays empty, which is not HGraph, so diagnosis rejects it.
    loaded = pyvsag.Index.from_file(path, build_parameter=HGRAPH_PARAMS)
    assert loaded.get_num_elements() == COUNT
    with pytest.raises(ValueError, match="supports HGraph indexes only"):
        loaded.analyze(queries, TOPK)
    with pytest.raises(ValueError, match="supports HGraph indexes only"):
        loaded.get_stats()


def test_from_file_rejects_bad_inputs(tmp_path):
    missing = tmp_path / "missing.bin"
    with pytest.raises(RuntimeError):
        pyvsag.Index.from_file(missing)

    garbage = tmp_path / "garbage.bin"
    garbage.write_bytes(b"not an index" * 8)
    with pytest.raises((RuntimeError, ValueError)):
        pyvsag.Index.from_file(garbage)


def test_inspect_file(hgraph_index, tmp_path):
    path = tmp_path / "index.bin"
    hgraph_index.save(str(path))
    info = pyvsag.analyze.inspect_file(path)
    assert info["index_name"] == "hgraph"
    assert info["dim"] == DIM
    assert info["metric_type"] == "l2"
    assert info["data_type"] == "float32"


def test_empty_index(tmp_path):
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    _, _, queries = _dense_dataset()

    stats = index.get_stats()
    assert stats["_analysis"]["analysis_type"] == "stats"
    assert stats["total_count"] == 0

    report = index.analyze(queries, TOPK)
    assert report["_analysis"]["analysis_type"] == "search"
    assert report["_analysis"]["status"] == "not_applicable"

    path = tmp_path / "empty.bin"
    index.save(str(path))
    loaded = pyvsag.Index.from_file(path)
    assert loaded.get_num_elements() == 0


def test_invalid_arguments(hgraph_index, tmp_path):
    base, _, queries = _dense_dataset()

    with pytest.raises(ValueError):
        hgraph_index.analyze(queries, 0)
    with pytest.raises(ValueError):
        hgraph_index.analyze(queries[:, : DIM - 1], TOPK)
    with pytest.raises(ValueError):
        hgraph_index.analyze(queries.astype(np.float64), TOPK)
    with pytest.raises(ValueError):
        hgraph_index.analyze(queries[0], TOPK)
    with pytest.raises(ValueError):
        hgraph_index.supports("no_such_feature")
    with pytest.raises(ValueError):
        hgraph_index.analyze(queries, TOPK, {"analyze": {"base_path": "already.bin"}}, base=base)
    with pytest.raises(ValueError):
        hgraph_index.analyze(queries, TOPK, groundtruth=_exact_ids(base, queries, TOPK)[:2])
    with pytest.raises(ValueError):
        hgraph_index.analyze(
            queries, TOPK, groundtruth=_exact_ids(base, queries, TOPK)[:, : TOPK - 1]
        )


# --- missed-recall attribution --------------------------------------------------------------

RECALL_DIM = 32
RECALL_COUNT = 2000
RECALL_QUERY_COUNT = 40
RECALL_TOPK = 10
RECALL_CAUSES = {
    "never_reached",
    "evicted_from_candidates",
    "lost_in_reorder",
    "topk_cut",
    "unknown",
}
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
RECALL_SEARCH_PARAMS = {"hgraph": {"ef_search": 10}}


@pytest.fixture(scope="module")
def recall_hgraph():
    """A small HGraph whose coarse codes and low ef_search make searches miss neighbors."""
    rng = np.random.default_rng(SEED + 7)
    base = rng.standard_normal((RECALL_COUNT, RECALL_DIM), dtype=np.float32)
    queries = rng.standard_normal((RECALL_QUERY_COUNT, RECALL_DIM), dtype=np.float32)
    index = pyvsag.Index("hgraph", RECALL_HGRAPH_PARAMS)
    index.build(base, np.arange(RECALL_COUNT, dtype=np.int64), RECALL_COUNT, RECALL_DIM)
    return index, base, queries


def _summary_total(block):
    """Return the summed cause counts of a missed-recall block."""
    summary = block["summary"]
    assert set(summary) == RECALL_CAUSES
    total = 0
    for cause, entry in summary.items():
        assert set(entry) == {"count", "ratio"}
        assert entry["count"] >= 0
        assert 0.0 <= entry["ratio"] <= 1.0
        total += entry["count"]
    return total


def test_missed_recall_attribution(recall_hgraph):
    index, base, queries = recall_hgraph

    report = index.analyze(
        queries, RECALL_TOPK, RECALL_SEARCH_PARAMS, base=base, missed_recall=True
    )
    assert report["_analysis"]["analysis_type"] == "search"
    block = report["missed_recall"]
    assert block["reference"] == {"type": "exact", "source": "base"}
    assert 0 < block["queries_analyzed"] <= RECALL_QUERY_COUNT
    assert block["queries_analyzed"] <= 100  # the library default of max_queries
    assert block["expected_total"] == block["queries_analyzed"] * RECALL_TOPK
    assert 0 < block["missed_total"] <= block["expected_total"]
    assert _summary_total(block) == block["missed_total"]
    assert set(block["excluded"]) == {"removed", "filtered_out"}
    assert block["excluded"] == {"removed": 0, "filtered_out": 0}
    assert set(block["quantization"]) == {"evaluated", "contributor_count", "reason"}
    assert isinstance(block["quantization"]["evaluated"], bool)

    assert 0 < len(block["samples"]) <= 20  # the library default of max_details
    for sample in block["samples"]:
        assert sample["cause"] in RECALL_CAUSES
        assert 0 <= sample["query_index"] < block["queries_analyzed"]
        assert isinstance(sample["label"], int)
        assert isinstance(sample["true_distance"], float)
        assert isinstance(sample["quantized_distance"], float)
        assert isinstance(sample["visited"], bool)
        assert isinstance(sample["visited_at_hop"], int)

    # None and False leave the analysis untouched.
    for disabled in (None, False):
        plain = index.analyze(
            queries, RECALL_TOPK, RECALL_SEARCH_PARAMS, base=base, missed_recall=disabled
        )
        assert "missed_recall" not in plain


def test_missed_recall_caps(recall_hgraph):
    index, base, queries = recall_hgraph

    report = index.analyze(
        queries,
        RECALL_TOPK,
        RECALL_SEARCH_PARAMS,
        base=base,
        missed_recall={"max_queries": 5, "max_details": 2},
    )
    block = report["missed_recall"]
    assert block["queries_analyzed"] == 5
    assert block["expected_total"] == 5 * RECALL_TOPK
    assert _summary_total(block) == block["missed_total"]
    assert len(block["samples"]) <= 2
    for sample in block["samples"]:
        assert sample["query_index"] < 5

    # ``enable`` is accepted explicitly and a zero sample cap is valid.
    report = index.analyze(
        queries,
        RECALL_TOPK,
        RECALL_SEARCH_PARAMS,
        base=base,
        missed_recall={"enable": True, "max_queries": 2, "max_details": 0},
    )
    block = report["missed_recall"]
    assert block["queries_analyzed"] == 2
    assert block["samples"] == []

    # Counts beyond the native uint32 range are capped instead of overflowing its parser.
    report = index.analyze(
        queries[:3],
        RECALL_TOPK,
        RECALL_SEARCH_PARAMS,
        base=base,
        missed_recall={"max_queries": 10**30, "max_details": 2**40},
    )
    assert report["missed_recall"]["queries_analyzed"] == 3


def test_missed_recall_rejects_bad_arguments(recall_hgraph):
    index, base, queries = recall_hgraph

    def analyze(value, parameters=RECALL_SEARCH_PARAMS):
        return index.analyze(queries, RECALL_TOPK, parameters, base=base, missed_recall=value)

    with pytest.raises(ValueError, match="missed_recall.*future"):
        analyze({"future": 1})
    with pytest.raises(ValueError, match="max_queries"):
        analyze({"max_queries": 0})
    with pytest.raises(ValueError, match="max_details"):
        analyze({"max_details": -1})
    with pytest.raises(TypeError, match="max_queries"):
        analyze({"max_queries": 2.0})
    with pytest.raises(TypeError, match="max_queries"):
        analyze({"max_queries": "2"})
    with pytest.raises(TypeError, match="max_details"):
        analyze({"max_details": True})
    with pytest.raises(TypeError, match="enable"):
        analyze({"enable": 1})
    with pytest.raises(TypeError, match="missed_recall"):
        analyze("yes")
    with pytest.raises(TypeError, match="missed_recall"):
        analyze(1)

    # The search parameters and the argument cannot both set the option.
    with pytest.raises(ValueError, match="analyze.missed_recall"):
        analyze(True, parameters={"hgraph": {"ef_search": 10}, "analyze": {"missed_recall": {}}})
    # Nothing was analysed by the rejected calls.
    assert "missed_recall" in analyze(True)
