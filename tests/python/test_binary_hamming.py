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

"""Pytest tests for bit-packed binary vectors with the Hamming metric."""

import json
import types

import numpy as np
import pytest

import pyvsag
import pyvsag.analyze

SEARCH_PARAMS = json.dumps({"hgraph": {"ef_search": 200}})


def _params(dim, index_param=None):
    return json.dumps(
        {
            "dtype": "binary",
            "metric_type": "hamming",
            "dim": dim,
            "index_param": index_param or {},
        }
    )


def _hgraph_params(dim):
    return _params(dim, {"max_degree": 24, "ef_construction": 150})


def _random_bits(rng, rows, dim):
    return rng.integers(0, 2, size=(rows, dim), dtype=np.uint8).astype(bool)


def _pack(bits):
    # numpy.packbits packs MSB-first by default: logical bit i -> byte i // 8, mask 0x80 >> i % 8.
    return np.packbits(bits, axis=-1)


def _hamming(bits_a, bits_b):
    return np.count_nonzero(bits_a != bits_b, axis=-1)


@pytest.mark.parametrize("index_name", ["brute_force", "hgraph"])
@pytest.mark.parametrize("dim", [1, 7, 8, 9, 63, 64, 65, 127, 128, 300])
def test_binary_knn_distances_are_exact(index_name, dim):
    rng = np.random.default_rng(dim)
    num = 400
    bits = _random_bits(rng, num, dim)
    ids = np.arange(num, dtype=np.int64) * 7 + 3
    params = _params(dim) if index_name == "brute_force" else _hgraph_params(dim)
    index = pyvsag.Index(index_name, params)
    index.build(_pack(bits), ids, num, dim)
    assert index.get_num_elements() == num

    k = 10
    for _ in range(5):
        query_bits = _random_bits(rng, 1, dim)[0]
        expected = _hamming(bits, query_bits)
        result_ids, result_dists = index.knn_search(_pack(query_bits), k, SEARCH_PARAMS)
        positions = (result_ids - 3) // 7
        # Every returned distance is the exact number of differing bits of its id.
        np.testing.assert_array_equal(result_dists, expected[positions].astype(np.float32))
        kth = np.sort(expected)[k - 1]
        if index_name == "brute_force":
            np.testing.assert_array_equal(np.sort(result_dists), np.sort(expected)[:k])
        else:
            assert np.mean(result_dists <= kth) >= 0.8


@pytest.mark.parametrize("dim", [9, 65, 256])
def test_binary_bruteforce_range_and_distance_by_id(dim):
    rng = np.random.default_rng(100 + dim)
    num = 300
    bits = _random_bits(rng, num, dim)
    ids = np.arange(num, dtype=np.int64)
    index = pyvsag.Index("brute_force", _params(dim))
    index.build(_pack(bits), ids, num, dim)

    query_bits = bits[17] ^ (rng.random(dim) < 0.05)
    expected = _hamming(bits, query_bits)
    radius = float(np.sort(expected)[20])
    range_ids, range_dists = index.range_search(_pack(query_bits), radius, "{}")
    assert set(range_ids.tolist()) == set(np.nonzero(expected <= radius)[0].tolist())
    np.testing.assert_array_equal(range_dists, expected[range_ids].astype(np.float32))

    probe = np.array([0, 17, num - 1, 10**9], dtype=np.int64)
    distances = index.calc_distances_by_id(_pack(query_bits), probe)
    np.testing.assert_array_equal(distances[:3], expected[probe[:3]].astype(np.float32))
    assert np.isnan(distances[3])  # an unknown id is reported as NaN


def test_binary_inputs_accept_flat_buffers_and_ignore_padding():
    dim = 13  # two bytes per vector, three padding bits
    rng = np.random.default_rng(5)
    bits = _random_bits(rng, 50, dim)
    packed = _pack(bits)
    ids = np.arange(50, dtype=np.int64)

    index = pyvsag.Index("brute_force", _params(dim))
    index.build(packed[:30].reshape(-1), ids[:30], 30, dim)  # flat buffer
    index.add(packed[30:], ids[30:], 20, dim)  # (rows, ceil(dim / 8)) matrix
    assert index.get_num_elements() == 50

    query = _pack(bits[7])
    dirty = query.copy()
    dirty[-1] |= 0b00000111  # garbage in the padding bits
    clean_result = index.knn_search(query, 5, "{}")
    dirty_result = index.knn_search(dirty, 5, "{}")
    np.testing.assert_array_equal(clean_result[1], dirty_result[1])
    assert clean_result[1][0] == 0
    np.testing.assert_array_equal(
        index.calc_distances_by_id(dirty, ids), _hamming(bits, bits[7]).astype(np.float32)
    )


def test_binary_index_save_and_load(tmp_path):
    dim = 200
    rng = np.random.default_rng(9)
    bits = _random_bits(rng, 300, dim)
    ids = np.arange(300, dtype=np.int64)
    index = pyvsag.Index("hgraph", _hgraph_params(dim))
    index.build(_pack(bits), ids, 300, dim)
    path = str(tmp_path / "binary_hgraph.index")
    index.save(path)

    loaded = pyvsag.Index("hgraph", _hgraph_params(dim))
    loaded.load(path)
    query = _pack(bits[3])
    before = index.knn_search(query, 10, SEARCH_PARAMS)
    after = loaded.knn_search(query, 10, SEARCH_PARAMS)
    np.testing.assert_array_equal(before[0], after[0])
    np.testing.assert_array_equal(before[1], after[1])


@pytest.mark.parametrize("index_name", ["brute_force", "hgraph"])
def test_binary_load_takes_the_saved_dim(tmp_path, index_name):
    # Loading restores the saved dimension, so queries are sized by it, not by the dim the
    # loading instance was created with.
    dim = 256
    rng = np.random.default_rng(11)
    bits = _random_bits(rng, 100, dim)
    ids = np.arange(100, dtype=np.int64)
    params = _params if index_name == "brute_force" else _hgraph_params
    index = pyvsag.Index(index_name, params(dim))
    index.build(_pack(bits), ids, 100, dim)
    path = str(tmp_path / ("binary_%s.index" % index_name))
    index.save(path)

    loaded = pyvsag.Index(index_name, params(8))
    loaded.load(path)
    result_ids, result_dists = loaded.knn_search(_pack(bits[5]), 1, SEARCH_PARAMS)
    assert result_ids[0] == 5 and result_dists[0] == 0.0
    distances = loaded.calc_distances_by_id(_pack(bits[5]), np.array([5, 6], dtype=np.int64))
    np.testing.assert_array_equal(distances, _hamming(bits[[5, 6]], bits[5]).astype(np.float32))
    with pytest.raises(ValueError, match=r"ceil\(dim / 8\) = 32 bytes"):
        loaded.knn_search(np.zeros(1, dtype=np.uint8), 1, SEARCH_PARAMS)


@pytest.mark.parametrize(
    "bad_vectors",
    [
        np.zeros((10, 2), dtype=np.float32),
        np.zeros((10, 2), dtype=np.int8),
        np.zeros((10, 2), dtype=np.uint16),
        np.zeros((10, 2), dtype=bool),
    ],
)
def test_binary_rejects_wrong_dtype(bad_vectors):
    index = pyvsag.Index("brute_force", _params(13))
    with pytest.raises(ValueError, match="numpy.uint8"):
        index.build(bad_vectors, np.arange(10, dtype=np.int64), 10, 13)


@pytest.mark.parametrize(
    "bad_vectors",
    [
        np.zeros((10, 1), dtype=np.uint8),  # one byte per row, 13 bits need two
        np.zeros((10, 3), dtype=np.uint8),
        np.zeros((9, 2), dtype=np.uint8),
        np.zeros(19, dtype=np.uint8),
        np.zeros((10, 2, 1), dtype=np.uint8),
    ],
)
def test_binary_rejects_wrong_shape(bad_vectors):
    index = pyvsag.Index("hgraph", _hgraph_params(13))
    with pytest.raises(ValueError):
        index.build(bad_vectors, np.arange(10, dtype=np.int64), 10, 13)


def test_binary_rejects_non_contiguous_arrays():
    dim = 16
    index = pyvsag.Index("brute_force", _params(dim))
    wide = np.zeros((10, 4), dtype=np.uint8)
    with pytest.raises(ValueError, match="contiguous"):
        index.build(wide[:, ::2], np.arange(10, dtype=np.int64), 10, dim)
    with pytest.raises(ValueError, match="contiguous"):
        index.build(np.zeros((2, 10), dtype=np.uint8).T, np.arange(10, dtype=np.int64), 10, dim)
    # The documented safe conversion works.
    index.build(np.ascontiguousarray(wide[:, ::2]), np.arange(10, dtype=np.int64), 10, dim)
    assert index.get_num_elements() == 10


def test_binary_rejects_wrong_query_length_and_dtype():
    dim = 65  # nine bytes
    rng = np.random.default_rng(1)
    index = pyvsag.Index("hgraph", _hgraph_params(dim))
    index.build(_pack(_random_bits(rng, 20, dim)), np.arange(20, dtype=np.int64), 20, dim)
    for query in (np.zeros(8, dtype=np.uint8), np.zeros(10, dtype=np.uint8)):
        with pytest.raises(ValueError, match="bytes"):
            index.knn_search(query, 3, SEARCH_PARAMS)
        with pytest.raises(ValueError):
            index.range_search(query, 3.0, SEARCH_PARAMS)
        with pytest.raises(ValueError):
            index.calc_distances_by_id(query, np.arange(3, dtype=np.int64))
    with pytest.raises(ValueError, match="numpy.uint8"):
        index.knn_search(np.zeros(9, dtype=np.float32), 3, SEARCH_PARAMS)
    with pytest.raises(ValueError):
        index.calc_distances_by_id([0] * 9, np.arange(3, dtype=np.int64))


def test_binary_requires_hamming_and_supported_index():
    with pytest.raises(RuntimeError):
        pyvsag.Index(
            "brute_force", json.dumps({"dtype": "binary", "metric_type": "l2", "dim": 8})
        )
    with pytest.raises(RuntimeError):
        pyvsag.Index(
            "hgraph", json.dumps({"dtype": "float32", "metric_type": "hamming", "dim": 8})
        )
    with pytest.raises(RuntimeError):
        pyvsag.Index("ivf", _params(64))


@pytest.mark.parametrize("index_name", ["brute_force", "hgraph"])
def test_binary_index_takes_dict_and_mapping_parameters(index_name):
    # Parameters may also be a dict or another Mapping. A binary index reads its dim from them as
    # from a JSON string, because every query must hold exactly ceil(dim / 8) bytes.
    dim = 65
    rng = np.random.default_rng(13)
    bits = _random_bits(rng, 200, dim)
    ids = np.arange(200, dtype=np.int64)
    params = json.loads(_params(dim) if index_name == "brute_force" else _hgraph_params(dim))
    search = {"hgraph": {"ef_search": 200}}
    query = _pack(bits[9])
    expected = _hamming(bits, bits[9])
    for index_params in (params, types.MappingProxyType(params)):
        index = pyvsag.Index(index_name, index_params)
        index.build(_pack(bits), ids, 200, dim)
        result_ids, result_dists = index.knn_search(query, 10, search)
        assert result_ids[0] == 9 and result_dists[0] == 0.0
        np.testing.assert_array_equal(result_dists, expected[result_ids].astype(np.float32))
        stats_ids, stats_dists, _ = index.knn_search_with_statistics(query, 10, search)
        np.testing.assert_array_equal(stats_ids, result_ids)
        np.testing.assert_array_equal(stats_dists, result_dists)
        distances = index.calc_distances_by_id(query, ids[:5])
        np.testing.assert_array_equal(distances, expected[:5].astype(np.float32))
        with pytest.raises(ValueError, match=r"ceil\(dim / 8\) = 9 bytes, got 8"):
            index.knn_search(query[:8], 10, search)


def _build_binary(index_name, dim, count, seed):
    rng = np.random.default_rng(seed)
    bits = _random_bits(rng, count, dim)
    params = _params if index_name == "brute_force" else _hgraph_params
    index = pyvsag.Index(index_name, params(dim))
    index.build(_pack(bits), np.arange(count, dtype=np.int64), count, dim)
    return index, bits


def test_binary_hgraph_diagnosis_takes_packed_queries(tmp_path):
    # Index.analyze sizes binary queries by ceil(dim / 8) packed bytes per row. The codes keep the
    # input bits, so the analyses use an exact Hamming reference, and a base file is skipped.
    dim = 100
    index, bits = _build_binary("hgraph", dim, 500, 13)
    assert index.supports("metric_type_hamming") is True
    stats = index.get_stats()
    assert stats["_analysis"]["analysis_type"] == "stats"
    assert stats["_analysis"]["reference"] == "exact"
    assert stats["total_count"] == 500

    queries = _pack(bits[:8])
    assert queries.shape == (8, 13)
    report = index.analyze(queries, 10, {"hgraph": {"ef_search": 200}})
    analysis = report["_analysis"]
    assert analysis["analysis_type"] == "search"
    assert analysis["sample_count"] == 8
    assert analysis["reference"] == "exact"
    assert 0.0 <= report["recall_query"] <= 1.0

    # Missed-recall attribution replays the same packed queries. The codes keep the input bits,
    # so its reference is exact and quantization is never evaluated as a cause.
    attributed = index.analyze(queries, 10, {"hgraph": {"ef_search": 10}}, missed_recall=True)
    missed = attributed["missed_recall"]
    assert missed["reference"] == {"type": "exact", "source": "index"}
    assert missed["queries_analyzed"] == 8
    assert missed["expected_total"] == 80
    assert sum(cause["count"] for cause in missed["summary"].values()) == missed["missed_total"]
    assert missed["quantization"]["evaluated"] is False
    assert "missed_recall" not in attributed["_analysis"].get("skipped", {})

    skipped = index.analyze(queries, 10, base=str(tmp_path / "base.fbin"))
    assert "base_path" in skipped["_analysis"]["skipped"]
    assert skipped["_analysis"]["reference"] == "exact"

    with pytest.raises(ValueError, match=r"ceil\(dim / 8\) \(13\)"):
        index.analyze(np.zeros((2, dim), dtype=np.uint8), 10)


@pytest.mark.parametrize("index_name", ["brute_force", "hgraph"])
def test_binary_index_files_record_dtype_and_metric(tmp_path, index_name):
    # The footer records the binary dtype and the Hamming metric, so inspect_file describes a binary
    # index file completely.
    dim = 100
    index, _ = _build_binary(index_name, dim, 300, 17)
    assert index.supports("metric_type_hamming") is True
    path = tmp_path / ("binary_%s.index" % index_name)
    index.save(str(path))

    info = pyvsag.analyze.inspect_file(path)
    assert info["index_name"] == index_name
    assert info["data_type"] == "binary"
    assert info["metric_type"] == "hamming"
    assert info["dim"] == dim
    assert info["metadata_complete"] is True


def test_binary_hgraph_from_file(tmp_path):
    # Index.from_file reopens a binary HGraph file without build parameters and sizes queries by
    # the restored dimension.
    dim = 100
    index, bits = _build_binary("hgraph", dim, 300, 17)
    path = tmp_path / "binary_hgraph.index"
    index.save(str(path))

    loaded = pyvsag.Index.from_file(path)
    assert loaded.get_num_elements() == 300
    assert loaded.supports("metric_type_hamming") is True
    for row in (0, 7, 123):
        query = _pack(bits[row])
        expected_ids, expected_dists = index.knn_search(query, 5, SEARCH_PARAMS)
        found_ids, found_dists = loaded.knn_search(query, 5, SEARCH_PARAMS)
        np.testing.assert_array_equal(found_ids, expected_ids)
        np.testing.assert_array_equal(found_dists, expected_dists)
        assert found_ids[0] == row and found_dists[0] == 0.0
    with pytest.raises(ValueError, match=r"ceil\(dim / 8\) = 13 bytes"):
        loaded.knn_search(np.zeros(12, dtype=np.uint8), 1, SEARCH_PARAMS)
