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

PYRAMID_PARAMS = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": DIM,
    "index_param": {
        "base_quantization_type": "fp32",
        "max_degree": 8,
        "ef_construction": 16,
        "no_build_levels": [],
        "index_min_size": 4,
    },
}

IVF_PARAMS = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": DIM,
    "index_param": {"buckets_count": 8, "base_quantization_type": "fp32"},
}

BRUTE_FORCE_PARAMS = {
    "dtype": "float32",
    "metric_type": "l2",
    "dim": DIM,
    "index_param": {"base_quantization_type": "fp32"},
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

SEARCH_PARAMS = {
    "hgraph": json.dumps({"hgraph": {"ef_search": 64}}),
    "ivf": json.dumps({"ivf": {"scan_buckets_count": 8}}),
}

SIMQ_PARAMS = {
    "dtype": "float32",
    "metric_type": "ip",
    "dim": DIM,
    "index_param": {
        "base_io_type": "memory_io",
        "init_cluster_ratio": 0.5,
        "max_cluster_size": 8,
        "split_start_idx": 4,
        "coarse_k": 2,
        "rerank_k": 4,
        "build_thread_count": 1,
    },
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


def _exact_sparse_ids(base, queries, k):
    """Exact inner-product neighbors of dense copies of sparse vectors."""
    scores = queries @ base.T
    return np.argsort(-scores, axis=1)[:, :k].astype(np.int64)


def _csr(rows, nnz, seed):
    rng = np.random.default_rng(seed)
    indices = np.sort(np.argsort(rng.random((rows, DIM)), axis=1)[:, :nnz], axis=1)
    ptrs = np.arange(0, rows * nnz + 1, nnz, dtype=np.uint32)
    values = rng.random(rows * nnz, dtype=np.float32) + 0.5
    return ptrs, indices.reshape(-1).astype(np.uint32), values


def _sparse_dataset(seed=SEED):
    return _csr(COUNT, 4, seed)


def _sparse_queries(seed=SEED + 1):
    return _csr(QUERY_COUNT, 3, seed)


def _csr_to_dense(ptrs, indices, values, rows):
    dense = np.zeros((rows, DIM), dtype=np.float32)
    for row in range(rows):
        start, end = int(ptrs[row]), int(ptrs[row + 1])
        dense[row, indices[start:end]] = values[start:end]
    return dense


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


def _write_sparse_base(path, ptrs, indices, values):
    """Write the ``analyze.base_path`` sparse CSR layout."""
    rows = int(ptrs.shape[0]) - 1
    nnz = int(indices.shape[0])
    cols = int(indices.max()) + 1 if nnz else 1
    with open(path, "wb") as stream:
        np.array([rows, cols, nnz], dtype=np.int64).tofile(stream)
        np.ascontiguousarray(ptrs, dtype=np.int64).tofile(stream)
        np.ascontiguousarray(indices, dtype=np.int32).tofile(stream)
        np.asarray(values, dtype=np.float32).tofile(stream)


@pytest.fixture(scope="module")
def hgraph_index():
    base, ids, _ = _dense_dataset()
    index = pyvsag.Index("hgraph", HGRAPH_PARAMS)
    index.build(base, ids, COUNT, DIM)
    return index


@pytest.fixture(scope="module")
def pyramid_index():
    base, ids, _ = _dense_dataset()
    index = pyvsag.Index("pyramid", PYRAMID_PARAMS)
    index.build(base, ids, COUNT, DIM)
    return index


@pytest.fixture(scope="module")
def sindi_index():
    ptrs, indices, values = _sparse_dataset()
    ids = np.arange(COUNT, dtype=np.int64)
    index = pyvsag.Index("sindi", SINDI_PARAMS)
    index.build(ptrs, indices, values, ids)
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


def test_pyramid_stats(pyramid_index):
    _, _, queries = _dense_dataset()

    stats = pyramid_index.get_stats()
    analysis = stats["_analysis"]
    assert analysis["analysis_type"] == "stats"
    assert analysis["index_type"] == "pyramid"
    assert stats["total_count"] == COUNT
    assert pyramid_index.supports("get_stats") is True
    assert "index_node_structure" in stats

    # Query analysis is path-scoped: an index built without hierarchy paths keeps its root
    # unbuilt, and pyvsag cannot attach paths to a query dataset yet.
    try:
        report = pyramid_index.analyze(queries[:1], TOPK)
    except ValueError as error:
        assert "query_path" in str(error)
    else:
        assert report["_analysis"]["analysis_type"] == "search"


def test_sindi_analyze_sparse_queries(sindi_index):
    ptrs, indices, values = _sparse_dataset()
    q_ptrs, q_indices, q_values = _sparse_queries()

    stats = sindi_index.get_stats()
    assert stats["_analysis"]["analysis_type"] == "stats"

    report = sindi_index.analyze(
        (q_ptrs, q_indices, q_values), TOPK, {"sindi": {"n_candidate": 100}}
    )
    assert report["_analysis"]["analysis_type"] == "search"
    assert report["_analysis"]["reference"] == "none"
    assert "postings_scanned" in report

    base = _csr_to_dense(ptrs, indices, values, COUNT)
    queries = _csr_to_dense(q_ptrs, q_indices, q_values, QUERY_COUNT)
    groundtruth = _exact_sparse_ids(base, queries, TOPK)
    report = sindi_index.analyze((q_ptrs, q_indices, q_values), TOPK, groundtruth=groundtruth)
    assert report["_analysis"]["reference"] == "exact"
    assert report["recall_query"] >= 0.0

    report = sindi_index.analyze((q_ptrs, q_indices, q_values), TOPK, base=(ptrs, indices, values))
    assert report["_analysis"]["reference"] == "exact"


def test_sindi_get_stats_with_base(sindi_index, tmp_path):
    ptrs, indices, values = _sparse_dataset()
    # Without the original vectors the base-dependent metrics are reported as skipped.
    plain = sindi_index.get_stats()
    assert "skipped_reason" in plain["recall_base"]

    stats = sindi_index.get_stats(base=(ptrs, indices, values))
    assert stats["_analysis"]["analysis_type"] == "stats"
    assert stats["_analysis"]["index_type"] == "sindi"
    assert stats["total_count"] == COUNT
    # These metrics need the original vectors, which only the base provides.
    assert 0.0 <= stats["recall_base"] <= 1.0
    assert 0.0 <= stats["mean_doc_retained"]["mean"] <= 1.0

    base_path = tmp_path / "base.csr"
    _write_sparse_base(base_path, ptrs, indices, values)
    from_path = sindi_index.get_stats(base=base_path)
    # The analyzer samples base queries randomly, so only the metric's presence is stable.
    assert 0.0 <= from_path["recall_base"] <= 1.0

    # Search parameters reach the statistics the same way they reach analyze.
    tuned = sindi_index.get_stats(base=base_path, parameters={"sindi": {"n_candidate": 100}})
    assert tuned["recall_base"] >= 0.0
    # The supplied settings are applied, not replaced by defaults: an invalid one is rejected.
    with pytest.raises(ValueError, match="term_prune_ratio"):
        sindi_index.get_stats(base=base_path, parameters={"sindi": {"term_prune_ratio": 1.5}})


def test_sindi_with_float_values_takes_csr(tmp_path):
    """SINDI may declare the dtype of its sparse values; analysis still uses the CSR layout."""
    ptrs, indices, values = _sparse_dataset()
    q_ptrs, q_indices, q_values = _sparse_queries()
    index = pyvsag.Index("sindi", dict(SINDI_PARAMS, dtype="float32"))
    index.build(ptrs, indices, values, np.arange(COUNT, dtype=np.int64))

    report = index.analyze((q_ptrs, q_indices, q_values), TOPK, base=(ptrs, indices, values))
    assert report["_analysis"]["reference"] == "exact"
    stats = index.get_stats(base=(ptrs, indices, values))
    assert 0.0 <= stats["recall_base"] <= 1.0

    path = tmp_path / "sindi.bin"
    index.save(path)
    loaded = pyvsag.Index.from_file(path)
    report = loaded.analyze((q_ptrs, q_indices, q_values), TOPK)
    assert report["_analysis"]["analysis_type"] == "search"


def test_lazy_hgraph_analyze_defaults_reach_the_graph_phase():
    base, ids, queries = _dense_dataset()
    params = {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": DIM,
        "lazy_hgraph": {
            "transition_threshold": 4,
            "hgraph": {"base_quantization_type": "fp32", "max_degree": 16, "ef_construction": 64},
        },
    }
    index = pyvsag.Index("lazy_hgraph", params)
    index.build(base, ids, COUNT, DIM)
    # Past its threshold the index searches through HGraph, which needs hgraph.ef_search.
    report = index.analyze(queries, TOPK)
    assert report["_analysis"]["phase"] == "graph"


def test_get_stats_rejects_base_for_other_indexes(hgraph_index):
    base, _, _ = _dense_dataset()
    with pytest.raises(ValueError, match="only supported by SINDI"):
        hgraph_index.get_stats(base=base)
    # Parameters alone would also leave the supported static path, so they are rejected too.
    with pytest.raises(ValueError, match="only supported by SINDI"):
        hgraph_index.get_stats(parameters={})
    assert hgraph_index.get_stats()["_analysis"]["analysis_type"] == "stats"


def test_sindi_from_file(sindi_index, tmp_path):
    ptrs, indices, values = _sparse_dataset()
    q_ptrs, q_indices, q_values = _sparse_queries()
    path = tmp_path / "sindi.bin"
    sindi_index.save(path)

    loaded = pyvsag.Index.from_file(path)
    assert loaded.get_num_elements() == COUNT
    parameters = json.dumps({"sindi": {"n_candidate": 100}})
    np.testing.assert_array_equal(
        loaded.knn_search(q_ptrs, q_indices, q_values, TOPK, parameters)[0],
        sindi_index.knn_search(q_ptrs, q_indices, q_values, TOPK, parameters)[0],
    )
    # A sparse index loaded from a file still takes CSR queries and analyzes as sparse vectors.
    report = loaded.analyze((q_ptrs, q_indices, q_values), TOPK)
    assert report["_analysis"]["analysis_type"] == "search"


def test_from_file_falls_back_to_recorded_build_params(sindi_index, tmp_path, monkeypatch):
    """Footer fields that are missing come from the build parameters recorded in the file."""
    q_ptrs, q_indices, q_values = _sparse_queries()
    path = tmp_path / "sindi.bin"
    sindi_index.save(path)
    info = pyvsag.analyze._inspect.inspect_file(path)
    assert info["build_params"]
    legacy = {key: value for key, value in info.items() if key not in ("data_type", "dim")}
    monkeypatch.setattr(pyvsag.analyze._inspect, "inspect_file", lambda _path: legacy)

    loaded = pyvsag.Index.from_file(path)
    report = loaded.analyze((q_ptrs, q_indices, q_values), TOPK)
    assert report["_analysis"]["analysis_type"] == "search"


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


def test_unsupported_groundtruth_save_keeps_the_existing_file(tmp_path):
    index = _build("ivf", IVF_PARAMS)
    _, _, queries = _dense_dataset()
    saved = tmp_path / "gt.bin"
    saved.write_bytes(b"previous ground truth")
    report = index.analyze(queries[:1], TOPK, save_groundtruth=saved)
    assert saved.read_bytes() == b"previous ground truth"
    assert "does not use" in report["_analysis"]["skipped"]["save_groundtruth_path"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["gt.bin"]


def test_sindi_saves_generated_groundtruth(sindi_index, tmp_path):
    ptrs, indices, values = _sparse_dataset()
    q_ptrs, q_indices, q_values = _sparse_queries()
    saved = tmp_path / "sindi.gt"
    sindi_index.analyze(
        (q_ptrs, q_indices, q_values),
        TOPK,
        base=(ptrs, indices, values),
        save_groundtruth=saved,
    )
    assert saved.exists()
    assert saved.stat().st_size > 8

    report = sindi_index.analyze((q_ptrs, q_indices, q_values), TOPK, groundtruth=saved)
    assert report["_analysis"]["reference"] == "exact"


def test_simq_analysis():
    base, ids, queries = _dense_dataset()
    try:
        index = pyvsag.Index("simq", SIMQ_PARAMS)
        index.build(base, ids, COUNT, DIM)
    except RuntimeError as error:  # pragma: no cover - depends on the library build
        pytest.skip("SIMQ cannot be built through pyvsag: %s" % error)

    stats = index.get_stats()
    assert stats["_analysis"]["analysis_type"] == "stats"
    assert index.supports("get_stats") is True

    report = index.analyze(queries, TOPK)
    assert report["_analysis"]["analysis_type"] == "search"
    assert report["_analysis"]["reference"] == "none"


@pytest.mark.parametrize(
    "name,params", [("ivf", IVF_PARAMS), ("brute_force", BRUTE_FORCE_PARAMS)]
)
def test_generic_indexes_report_skipped_options(name, params, tmp_path):
    index = _build(name, params)
    _, _, queries = _dense_dataset()

    assert index.supports("get_stats") is True
    assert index.supports("analyze_index_by_search") is True
    stats = index.get_stats()
    assert stats["_analysis"]["analysis_type"] == "stats"

    # The generic analyzer searches through the index search path, which only accepts a single
    # query vector for some index types.
    report = index.analyze(queries[:1], TOPK, save_groundtruth=str(tmp_path / "gt.bin"))
    analysis = report["_analysis"]
    assert analysis["analysis_type"] == "search"
    assert "save_groundtruth_path" in analysis["skipped"]
    assert "does not use" in analysis["skipped"]["save_groundtruth_path"]
    assert analysis["status"] in ("partial", "not_applicable")


@pytest.mark.parametrize(
    "name,params", [("hgraph", HGRAPH_PARAMS), ("ivf", IVF_PARAMS)]
)
def test_from_file_round_trip(name, params, tmp_path):
    base, ids, queries = _dense_dataset()
    index = pyvsag.Index(name, params)
    index.build(base, ids, COUNT, DIM)
    path = tmp_path / "index.bin"
    index.save(str(path))

    loaded = pyvsag.Index.from_file(path)
    assert loaded.get_num_elements() == index.get_num_elements()
    parameters = SEARCH_PARAMS[name]
    for query in queries:
        expected_ids, expected_dists = index.knn_search(query, TOPK, parameters)
        found_ids, found_dists = loaded.knn_search(query, TOPK, parameters)
        np.testing.assert_array_equal(found_ids, expected_ids)
        np.testing.assert_allclose(found_dists, expected_dists)

    with_parameters = pyvsag.Index.from_file(path, build_parameter=params)
    assert with_parameters.get_num_elements() == COUNT
    np.testing.assert_array_equal(
        with_parameters.knn_search(queries[0], TOPK, parameters)[0],
        loaded.knn_search(queries[0], TOPK, parameters)[0],
    )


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

    # Without a `type` entry the name stays empty, so analysis has no index-specific default and
    # the caller has to pass the search parameters.
    loaded = pyvsag.Index.from_file(path, build_parameter=HGRAPH_PARAMS)
    with pytest.raises(ValueError):
        loaded.analyze(queries, TOPK)
    report = loaded.analyze(queries, TOPK, parameters)
    assert report["_analysis"]["analysis_type"] == "search"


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
