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

"""End-to-end, contract, and lifetime tests for pyvsag SIMQ multi-vector support."""

import gc
import json
import weakref

import numpy as np
import pytest
import pyvsag


def _simq_params(dim=16, dtype="float32", quantization_type="fp32"):
    return {
        "dtype": dtype,
        "dim": dim,
        "metric_type": "ip",
        "index_param": {
            "base_io_type": "memory_io",
            "init_cluster_ratio": 0.25,
            "max_cluster_size": 32,
            "split_start_idx": 16,
            "random_seed": 42,
            "coarse_k": 32,
            "rerank_k": 128,
            "build_thread_count": 1,
            "split_delay_seconds": 0.0,
            "quantization_type": quantization_type,
        },
    }


def _exact_maxsim_topk(docs, ids, query, k):
    """Exact MaxSim oracle matching VSAG SIMQ IP distance: sum_q min_d (1 - dot(q, d))."""
    q = query.astype(np.float32)
    scored = []
    for doc_id, doc in zip(ids, docs):
        d = doc.astype(np.float32)
        sim_matrix = q @ d.T
        ip_dist = float((1.0 - sim_matrix.max(axis=1)).sum())
        scored.append((ip_dist, int(doc_id)))
    scored.sort(key=lambda item: (item[0], item[1]))
    top = scored[:k]
    return (
        np.array([doc_id for _, doc_id in top], dtype=np.int64),
        np.array([dist for dist, _ in top], dtype=np.float32),
    )


def _make_variable_docs(rng, lengths, dim, dtype=np.float32):
    docs = [rng.uniform(-1.0, 1.0, size=(length, dim)).astype(dtype) for length in lengths]
    return docs


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
def test_simq_full_lifecycle_build_add_search_save_load(dtype, tmp_path):
    """Variable-length multi-vector build, add, search, statistics, save, and load."""
    dim = 16
    dtype_name = "float32" if dtype is np.float32 else "float16"
    rng = np.random.default_rng(1234)

    base_lengths = [1, 3, 7, 2, 5, 4, 1, 6, 3, 2, 8, 4, 2, 5, 3, 1]
    base_docs = _make_variable_docs(rng, base_lengths, dim, dtype=dtype)
    base_ids = np.arange(1000, 1000 + len(base_docs), dtype=np.int64)
    base_mv = pyvsag.MultiVectors.from_list(base_docs)

    assert len(base_mv) == len(base_docs)
    assert base_mv.num_documents == len(base_docs)
    assert base_mv.num_tokens == sum(base_lengths)
    assert base_mv.dim == dim
    assert base_mv.dtype == np.dtype(dtype)
    np.testing.assert_array_equal(base_mv.lengths, np.array(base_lengths, dtype=np.uint64))
    np.testing.assert_array_equal(base_mv[2], base_docs[2])
    np.testing.assert_array_equal(base_mv[-1], base_docs[-1])

    index = pyvsag.Index("simq", _simq_params(dim=dim, dtype=dtype_name))
    failed = index.build(base_mv, base_ids)
    assert failed == []
    assert index.get_num_elements() == len(base_docs)

    # Add variable-length documents via raw (vectors, offsets, ids) interface.
    add_lengths = [4, 1, 6, 2]
    add_docs = _make_variable_docs(rng, add_lengths, dim, dtype=dtype)
    add_mv = pyvsag.MultiVectors.from_list(add_docs)
    add_ids = np.array([2000, 2005, 2010, 2015], dtype=np.int64)
    failed_add = index.add(add_mv.vectors, add_mv.offsets, add_ids)
    assert failed_add == []
    assert index.get_num_elements() == len(base_docs) + len(add_docs)

    all_docs = base_docs + add_docs
    all_ids = np.concatenate([base_ids, add_ids])

    query = rng.uniform(-1.0, 1.0, size=(5, dim)).astype(dtype)
    search_params = {"simq": {"coarse_k": 64, "rerank_k": len(all_docs)}}
    k = 6

    ids_2d, dists_2d = index.knn_search(query, k, search_params)
    query_mv = pyvsag.MultiVectors(query, np.array([0, query.shape[0]], dtype=np.uint64))
    ids_mv, dists_mv = index.knn_search(query_mv, k, search_params)
    ids_kw, dists_kw = index.knn_search(
        vectors=query, offsets=[0, query.shape[0]], k=k, parameters=search_params
    )
    ids_stats, dists_stats, stats_json = index.knn_search_with_statistics(
        query, k, search_params
    )

    assert ids_2d.dtype == np.int64
    assert dists_2d.dtype == np.float32
    assert ids_2d.shape == (k,)
    assert dists_2d.shape == (k,)
    np.testing.assert_array_equal(ids_2d, ids_mv)
    np.testing.assert_array_equal(dists_2d, dists_mv)
    np.testing.assert_array_equal(ids_2d, ids_kw)
    np.testing.assert_array_equal(dists_2d, dists_kw)
    np.testing.assert_array_equal(ids_2d, ids_stats)
    np.testing.assert_array_equal(dists_2d, dists_stats)

    stats = json.loads(stats_json)
    assert stats["complete"] is True
    assert stats["simq_result_count"] == k

    # With coarse_k and rerank_k covering all documents and fp32 storage, MaxSim matches exact oracle.
    expected_ids, expected_dists = _exact_maxsim_topk(all_docs, all_ids, query, k)
    np.testing.assert_array_equal(ids_2d, expected_ids)
    np.testing.assert_allclose(dists_2d, expected_dists, rtol=1e-4, atol=1e-4)

    # Save and load must return bit-identical IDs and distances.
    save_path = tmp_path / f"simq_{dtype_name}.index"
    index.save(str(save_path))
    reloaded = pyvsag.Index("simq", _simq_params(dim=dim, dtype=dtype_name))
    reloaded.load(str(save_path))
    assert reloaded.get_num_elements() == len(all_docs)

    loaded_ids, loaded_dists = reloaded.knn_search(query, k, search_params)
    np.testing.assert_array_equal(loaded_ids, ids_2d)
    np.testing.assert_array_equal(loaded_dists, dists_2d)


def test_simq_validation_offsets_shape_dtype_contiguity_and_empty():
    """Reject malformed offsets, shapes, dtypes, non-contiguous buffers, and empty inputs."""
    dim = 8
    vecs = np.ones((4, dim), dtype=np.float32)
    index = pyvsag.Index("simq", _simq_params(dim=dim, dtype="float32"))

    # Invalid offsets at MultiVectors construction layer.
    with pytest.raises(ValueError, match="offsets"):
        pyvsag.MultiVectors(vecs, [])
    with pytest.raises(ValueError, match="offsets"):
        pyvsag.MultiVectors(vecs, np.array([[0, 4]], dtype=np.uint64))
    with pytest.raises(ValueError, match="offsets\\[0\\]"):
        pyvsag.MultiVectors(vecs, [1, 4])
    with pytest.raises(ValueError, match="offsets"):
        pyvsag.MultiVectors(vecs, [0, 3, 2, 4])
    with pytest.raises(ValueError, match="offsets\\[-1\\]"):
        pyvsag.MultiVectors(vecs, [0, 2, 3])
    with pytest.raises(ValueError, match="offsets"):
        pyvsag.MultiVectors(vecs, [-1, 4])
    with pytest.raises(ValueError, match="offsets"):
        pyvsag.MultiVectors(vecs, [0.0, 4.0])
    with pytest.raises(ValueError, match="offsets"):
        pyvsag.MultiVectors(vecs, [False, True])

    # Invalid vector shape, dtype, byte order, and contiguity.
    with pytest.raises(ValueError, match="2-dimensional"):
        pyvsag.MultiVectors(np.ones((4,), dtype=np.float32), [0, 4])
    with pytest.raises(ValueError, match="2-dimensional"):
        pyvsag.MultiVectors(np.ones((2, 2, dim), dtype=np.float32), [0, 2])
    with pytest.raises(ValueError, match="positive"):
        pyvsag.MultiVectors(np.empty((2, 0), dtype=np.float32), [0, 2])
    with pytest.raises(ValueError, match="float32 or numpy.float16"):
        pyvsag.MultiVectors(np.ones((4, dim), dtype=np.float64), [0, 4])
    with pytest.raises(ValueError, match="float32 or numpy.float16"):
        pyvsag.MultiVectors(np.ones((4, dim), dtype=np.dtype(">f4")), [0, 4])
    with pytest.raises(ValueError, match="contiguous"):
        pyvsag.MultiVectors(np.ones((8, dim), dtype=np.float32)[::2], [0, 4])
    with pytest.raises(ValueError, match="contiguous"):
        pyvsag.MultiVectors(np.asfortranarray(vecs), [0, 4])

    # Index-layer dim and dtype checks.
    with pytest.raises(ValueError, match="dim"):
        index.build(np.ones((2, dim + 1), dtype=np.float32), [0, 2], [0])
    with pytest.raises(ValueError, match="float32"):
        index.build(np.ones((2, dim), dtype=np.float16), [0, 2], [0])
    with pytest.raises(ValueError, match="ids length"):
        index.build(vecs, [0, 2, 4], [0])

    # Empty build (0 docs) follows native empty-batch early return; searching an empty index
    # returns empty arrays, whereas a 0-token document is rejected by SIMQ core.
    assert index.build(np.empty((0, dim), dtype=np.float32), [0], np.empty(0, dtype=np.int64)) == []
    assert index.get_num_elements() == 0
    empty_ids, empty_dists = index.knn_search(
        np.ones((2, dim), dtype=np.float32), 2, {"simq": {"coarse_k": 8, "rerank_k": 8}}
    )
    assert empty_ids.shape == (0,) and empty_dists.shape == (0,)
    with pytest.raises(pyvsag.VsagError):
        index.build(vecs, [0, 2, 2, 4], [1, 2, 3])

    # Build a valid index so we can test query-side errors.
    index.build(vecs, [0, 2, 4], [10, 20])
    search_params = {"simq": {"coarse_k": 8, "rerank_k": 8}}

    # 1-D vector must NOT fall into dense _flat_knn fast path.
    with pytest.raises(ValueError, match="2-dimensional"):
        index.knn_search(np.ones(dim, dtype=np.float32), 1, json.dumps(search_params))

    # Multi-document query must be rejected cleanly.
    two_doc_query = pyvsag.MultiVectors(vecs, [0, 2, 4])
    with pytest.raises(ValueError, match="exactly one document"):
        index.knn_search(two_doc_query, 1, search_params)

    # Empty query document (0 tokens) rejected cleanly by SIMQ core.
    with pytest.raises(pyvsag.VsagError):
        index.knn_search(np.empty((0, dim), dtype=np.float32), 1, search_params)

    # Wrong query dimension and wrong query dtype.
    with pytest.raises(ValueError, match="dim"):
        index.knn_search(np.ones((2, dim + 2), dtype=np.float32), 1, search_params)
    with pytest.raises(ValueError, match="float32"):
        index.knn_search(np.ones((2, dim), dtype=np.float16), 1, search_params)

    # Zero/negative k rejected on populated SIMQ index.
    with pytest.raises(pyvsag.VsagError):
        index.knn_search(np.ones((2, dim), dtype=np.float32), 0, search_params)
    with pytest.raises(pyvsag.VsagError):
        index.knn_search(np.ones((2, dim), dtype=np.float32), -1, search_params)


def test_simq_lifetime_temporary_objects_ownership_and_exception_cleanup(tmp_path):
    """Verify temporary buffers, GC cleanup, result ownership, and post-error index health."""
    dim = 12
    rng = np.random.default_rng(99)
    index = pyvsag.Index("simq", _simq_params(dim=dim))

    # Pass inline temporary arrays and force GC afterward.
    def _unit(mat):
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return (mat / np.maximum(norms, 1e-6)).astype(np.float32)

    def _build_from_temporaries():
        docs = [_unit(rng.normal(size=(3, dim))) for _ in range(6)]
        mv = pyvsag.MultiVectors.from_list(docs)
        ref_mv = weakref.ref(mv)
        assert index.build(mv, np.arange(6, dtype=np.int64)) == []
        return ref_mv, docs[0].copy()

    ref_mv, saved_doc0 = _build_from_temporaries()
    gc.collect()
    assert ref_mv() is None  # Temporary MultiVectors wrapper is not leaked by index.

    # Mutating caller's input buffer after add must not corrupt index contents.
    extra = _unit(rng.normal(size=(2, dim)))
    extra_snapshot = extra.copy()
    assert index.add(extra, [0, 2], [99]) == []
    extra.fill(-999.0)

    search_params = {"simq": {"coarse_k": 16, "rerank_k": 16}}
    ids, dists = index.knn_search(extra_snapshot, 2, search_params)
    assert ids[0] == 99

    # Result arrays must be owned by Python and survive index destruction.
    ids_copy = ids.copy()
    dists_copy = dists.copy()
    assert ids.flags.owndata
    assert dists.flags.owndata

    # Trigger native & Python errors and verify the index remains completely usable.
    with pytest.raises(pyvsag.VsagError):
        index.knn_search(np.empty((0, dim), dtype=np.float32), 1, search_params)
    with pytest.raises(OSError):
        index.save(str(tmp_path / "nonexistent_dir" / "simq.index"))
    with pytest.raises(ValueError):
        index.add(np.ones((2, dim + 1), dtype=np.float32), [0, 2], [100])

    ids_after, dists_after = index.knn_search(saved_doc0, 3, search_params)
    assert ids_after[0] == 0
    assert dists_after.shape == ids_after.shape

    del index
    gc.collect()
    np.testing.assert_array_equal(ids, ids_copy)
    np.testing.assert_array_equal(dists, dists_copy)


def test_multi_vectors_from_list_edge_cases():
    """Cover MultiVectors.from_list empty list, mixed errors, and indexing."""
    empty = pyvsag.MultiVectors.from_list([], dim=8)
    assert empty.num_documents == 0
    assert empty.num_tokens == 0
    assert empty.dim == 8
    assert empty.dtype == np.float32

    with pytest.raises(ValueError, match="dim"):
        pyvsag.MultiVectors.from_list([])
    with pytest.raises(ValueError, match="dim"):
        pyvsag.MultiVectors.from_list(
            [np.ones((2, 4), dtype=np.float32), np.ones((1, 5), dtype=np.float32)]
        )
    with pytest.raises(ValueError, match="dtype"):
        pyvsag.MultiVectors.from_list(
            [np.ones((2, 4), dtype=np.float32), np.ones((1, 4), dtype=np.float16)]
        )
    with pytest.raises(IndexError):
        _ = empty[0]


def test_multi_vectors_offsets_immutable_and_revalidated():
    """Offsets exposed by MultiVectors are read-only and revalidated before C dispatch."""
    dim = 16
    index = pyvsag.Index("simq", _simq_params(dim=dim))
    tokens = np.ones((2, dim), dtype=np.float32)
    mv = pyvsag.MultiVectors(tokens, [0, 2])
    assert not mv.offsets.flags.writeable
    with pytest.raises(ValueError):
        mv.offsets[-1] = 3

    # Even if an internal attribute is overwritten with an out-of-bounds offset array,
    # dispatch revalidates against vectors.shape[0] before calling into C.
    mv._offsets = np.array([0, 3], dtype=np.uint64)
    with pytest.raises(ValueError, match="offsets"):
        index.build(mv, [0])
    with pytest.raises(ValueError, match="offsets"):
        index.add(mv, [0])
    with pytest.raises(ValueError, match="offsets"):
        index.knn_search(mv, 1, json.dumps({"simq": {"coarse_k": 8, "rerank_k": 16}}))


def test_multi_vectors_rejected_on_incompatible_indexes():
    """Passing MultiVectors or offsets= to non-multi-vector indexes raises ValueError."""
    dim = 16
    mv = pyvsag.MultiVectors(np.ones((2, dim), dtype=np.float32), [0, 2])

    hgraph = pyvsag.Index(
        "hgraph",
        json.dumps(
            {
                "dtype": "float32",
                "metric_type": "l2",
                "dim": dim,
                "index_param": {"max_degree": 16, "ef_construction": 32},
            }
        ),
    )
    with pytest.raises(ValueError, match="multi-vector"):
        hgraph.build(mv, [0])
    with pytest.raises(ValueError, match="multi-vector"):
        hgraph.build(vectors=mv.vectors, offsets=[0, 2], ids=[0])
    with pytest.raises(ValueError, match="multi-vector"):
        hgraph.knn_search(mv, 1, json.dumps({"hgraph": {"ef_search": 16}}))

    sindi = pyvsag.Index(
        "sindi",
        json.dumps(
            {
                "dtype": "sparse",
                "metric_type": "ip",
                "index_param": {"use_reorder": False},
            }
        ),
    )
    with pytest.raises(ValueError, match="multi-vector"):
        sindi.build(mv, [0])
    with pytest.raises(ValueError, match="multi-vector"):
        sindi.knn_search(mv, 1, json.dumps({"sindi": {"query_prune_ratio": 0}}))


def test_simq_repeated_build_rejected():
    """Calling build() a second time on a populated SIMQ index raises VsagError."""
    dim = 16
    index = pyvsag.Index("simq", _simq_params(dim=dim))
    tokens = np.vstack(
        [
            np.full((2, dim), 1.0, dtype=np.float32),
            np.full((3, dim), 0.25, dtype=np.float32),
        ]
    )
    mv = pyvsag.MultiVectors(tokens, [0, 2, 5])
    index.build(mv, [10, 20])
    assert index.get_num_elements() == 2

    second = pyvsag.MultiVectors(np.ones((2, dim), dtype=np.float32), [0, 2])
    with pytest.raises(pyvsag.VsagError, match="already populated SIMQ index"):
        index.build(second, [30])

    # Original index state remains intact and searchable after the rejected rebuild.
    assert index.get_num_elements() == 2
    q = pyvsag.MultiVectors(np.ones((2, dim), dtype=np.float32), [0, 2])
    ids, _ = index.knn_search(q, 2, json.dumps({"simq": {"coarse_k": 8, "rerank_k": 16}}))
    assert ids[0] == 10
