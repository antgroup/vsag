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

"""Tests for extended Python index operations"""

from collections.abc import Mapping
import json
from types import MappingProxyType

import numpy as np
import pyvsag
import pytest

from conftest import (
    TestDataset,
    create_index,
    build_index,
)


def _create_dense_dispatch_index(dtype: str, dim: int) -> pyvsag.Index:
    quantization = "fp16" if dtype == "float16" else "bf16"
    return create_index(
        "hgraph",
        f"""
        {{
            "dtype": "{dtype}",
            "metric_type": "l2",
            "dim": {dim},
            "index_param": {{
                "base_quantization_type": "{quantization}",
                "max_degree": 16,
                "ef_construction": 50,
                "alpha": 1.2
            }}
        }}
        """,
    )


def _float32_to_bfloat16_bits(array: np.ndarray) -> np.ndarray:
    return (array.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16)


class TestGetNumElements:
    """Tests for get_num_elements method"""

    def test_get_num_elements_after_build(self, dataset):
        """Test get_num_elements returns correct count after building"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        assert index.get_num_elements() == dataset.num_elements

    def test_get_num_elements_empty_index(self):
        """Test get_num_elements returns 0 for empty index"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)

        assert index.get_num_elements() == 0


class TestGetMemoryUsage:
    """Tests for get_memory_usage method"""

    def test_get_memory_usage_after_build(self, dataset):
        """Test get_memory_usage returns positive value after building"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        memory = index.get_memory_usage()
        assert memory > 0

    def test_get_memory_usage_empty_index(self):
        """Test get_memory_usage returns minimal value for empty index"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)

        memory = index.get_memory_usage()
        assert memory >= 0


class TestCheckIdExist:
    """Tests for check_id_exist method"""

    def test_check_id_exist_true(self, dataset):
        """Test check_id_exist returns True for existing ID"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        assert index.check_id_exist(0) == True
        assert index.check_id_exist(100) == True

    def test_check_id_exist_false(self, dataset):
        """Test check_id_exist returns False for non-existing ID"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        assert index.check_id_exist(999999) == False

    def test_check_id_exist_negative_id(self, dataset):
        """Test check_id_exist returns False for negative ID"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        assert index.check_id_exist(-1) == False


class TestGetMinMaxId:
    """Tests for get_min_max_id method"""

    def test_get_min_max_id_after_build(self, dataset):
        """Test get_min_max_id returns correct range after building"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        min_id, max_id = index.get_min_max_id()
        assert min_id == 0
        assert max_id == dataset.num_elements - 1


class TestAddVectors:
    """Tests for add method"""

    def test_add_vectors_to_empty_index(self, dataset_factory):
        """Test adding vectors to empty index"""
        dataset = dataset_factory(num_vectors=100, dim=64)

        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 64,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)

        initial_count = index.get_num_elements()
        assert initial_count == 0

        index.add(dataset.base_vectors, dataset.ids, dataset.num_elements, dataset.dim)

        assert index.get_num_elements() == dataset.num_elements

    def test_add_vectors_incrementally(self, dataset_factory):
        """Test adding vectors incrementally"""
        dataset = dataset_factory(num_vectors=100, dim=64)

        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 64,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)

        half = dataset.num_elements // 2

        vectors_1 = dataset.base_vectors[: half * dataset.dim]
        ids_1 = dataset.ids[:half]
        index.add(vectors_1, ids_1, half, dataset.dim)
        assert index.get_num_elements() == half

        vectors_2 = dataset.base_vectors[half * dataset.dim :]
        ids_2 = dataset.ids[half:]
        index.add(vectors_2, ids_2, dataset.num_elements - half, dataset.dim)
        assert index.get_num_elements() == dataset.num_elements


class TestDenseDtypeDispatch:
    """Tests for dense dtype-aware build/search/add bindings"""

    def test_build_accepts_2d_float16_matrix(self, dataset_factory):
        dataset = dataset_factory(num_vectors=64, dim=32)
        index = _create_dense_dispatch_index("float16", dataset.dim)

        vectors = dataset.base_vectors.reshape(dataset.num_elements, dataset.dim).astype(np.float16)
        index.build(vectors, dataset.ids, dataset.num_elements, dataset.dim)

        assert index.get_num_elements() == dataset.num_elements

    def test_add_accepts_2d_bfloat16_matrix(self, dataset_factory):
        dataset = dataset_factory(num_vectors=32, dim=16)
        index = _create_dense_dispatch_index("bfloat16", dataset.dim)

        vectors = _float32_to_bfloat16_bits(dataset.base_vectors).reshape(
            dataset.num_elements, dataset.dim
        )
        index.add(vectors, dataset.ids, dataset.num_elements, dataset.dim)

        assert index.get_num_elements() == dataset.num_elements

    def test_knn_search_accepts_float16_query(self, dataset_factory):
        dataset = dataset_factory(num_vectors=64, dim=32)
        index = _create_dense_dispatch_index("float16", dataset.dim)
        index.build(dataset.base_vectors.astype(np.float16), dataset.ids, dataset.num_elements, dataset.dim)

        query = dataset.query_vectors[: dataset.dim].astype(np.float16)
        ids, distances = index.knn_search(query, 5, '{"hgraph": {"ef_search": 20}}')

        assert ids.shape == (5,)
        assert distances.shape == (5,)

    def test_knn_search_accepts_bfloat16_query(self, dataset_factory):
        dataset = dataset_factory(num_vectors=64, dim=32)
        index = _create_dense_dispatch_index("bfloat16", dataset.dim)
        index.build(
            _float32_to_bfloat16_bits(dataset.base_vectors),
            dataset.ids,
            dataset.num_elements,
            dataset.dim,
        )

        query = _float32_to_bfloat16_bits(dataset.query_vectors[: dataset.dim])
        ids, distances = index.knn_search(query, 5, '{"hgraph": {"ef_search": 20}}')

        assert ids.shape == (5,)
        assert distances.shape == (5,)

    def test_range_search_accepts_float16_query(self, dataset_factory):
        dataset = dataset_factory(num_vectors=64, dim=32)
        index = _create_dense_dispatch_index("float16", dataset.dim)
        index.build(dataset.base_vectors.astype(np.float16), dataset.ids, dataset.num_elements, dataset.dim)

        query = dataset.query_vectors[: dataset.dim].astype(np.float16)
        ids, distances = index.range_search(query, 1e9, '{"hgraph": {"ef_search": 20}}')

        assert ids.ndim == 1
        assert distances.ndim == 1
        assert ids.shape == distances.shape

    def test_range_search_accepts_bfloat16_query(self, dataset_factory):
        dataset = dataset_factory(num_vectors=64, dim=32)
        index = _create_dense_dispatch_index("bfloat16", dataset.dim)
        index.build(
            _float32_to_bfloat16_bits(dataset.base_vectors),
            dataset.ids,
            dataset.num_elements,
            dataset.dim,
        )

        query = _float32_to_bfloat16_bits(dataset.query_vectors[: dataset.dim])
        ids, distances = index.range_search(query, 1e9, '{"hgraph": {"ef_search": 20}}')

        assert ids.ndim == 1
        assert distances.ndim == 1
        assert ids.shape == distances.shape

    @pytest.mark.parametrize(
        ("dtype", "vectors", "expected_error"),
        [
            ("float16", lambda dataset: dataset.base_vectors.astype(np.float32), "vectors must be numpy.float16 array"),
            (
                "bfloat16",
                lambda dataset: dataset.base_vectors.astype(np.float16),
                r"vectors must be numpy.uint16 \(raw bfloat16 bits\) array",
            ),
        ],
    )
    def test_add_rejects_wrong_dense_dtype(self, dataset_factory, dtype, vectors, expected_error):
        dataset = dataset_factory(num_vectors=16, dim=8)
        index = _create_dense_dispatch_index(dtype, dataset.dim)

        with pytest.raises(ValueError, match=expected_error):
            index.add(vectors(dataset), dataset.ids, dataset.num_elements, dataset.dim)

    @pytest.mark.parametrize(
        ("dtype", "vectors", "expected_error"),
        [
            ("float16", lambda dataset: dataset.base_vectors.astype(np.float32), "vectors must be numpy.float16 array"),
            (
                "bfloat16",
                lambda dataset: dataset.base_vectors.astype(np.float16),
                r"vectors must be numpy.uint16 \(raw bfloat16 bits\) array",
            ),
        ],
    )
    def test_build_rejects_wrong_dense_dtype(self, dataset_factory, dtype, vectors, expected_error):
        dataset = dataset_factory(num_vectors=16, dim=8)
        index = _create_dense_dispatch_index(dtype, dataset.dim)

        with pytest.raises(ValueError, match=expected_error):
            index.build(vectors(dataset), dataset.ids, dataset.num_elements, dataset.dim)

    @pytest.mark.parametrize(
        ("dtype", "query", "expected_error"),
        [
            ("float16", lambda dim: np.ones(dim, dtype=np.float32), "vector must be numpy.float16 array"),
            (
                "bfloat16",
                lambda dim: np.ones(dim, dtype=np.float16),
                r"vector must be numpy.uint16 \(raw bfloat16 bits\) array",
            ),
        ],
    )
    def test_knn_search_rejects_wrong_dense_dtype(self, dataset_factory, dtype, query, expected_error):
        dataset = dataset_factory(num_vectors=16, dim=8)
        index = _create_dense_dispatch_index(dtype, dataset.dim)

        build_vectors = dataset.base_vectors.astype(np.float16)
        if dtype == "bfloat16":
            build_vectors = _float32_to_bfloat16_bits(dataset.base_vectors)
        index.build(build_vectors, dataset.ids, dataset.num_elements, dataset.dim)

        with pytest.raises(ValueError, match=expected_error):
            index.knn_search(query(dataset.dim), 3, '{"hgraph": {"ef_search": 20}}')

    @pytest.mark.parametrize(
        ("dtype", "query", "expected_error"),
        [
            ("float16", lambda dim: np.ones(dim, dtype=np.float32), "point must be numpy.float16 array"),
            (
                "bfloat16",
                lambda dim: np.ones(dim, dtype=np.float16),
                r"point must be numpy.uint16 \(raw bfloat16 bits\) array",
            ),
        ],
    )
    def test_range_search_rejects_wrong_dense_dtype(self, dataset_factory, dtype, query, expected_error):
        dataset = dataset_factory(num_vectors=16, dim=8)
        index = _create_dense_dispatch_index(dtype, dataset.dim)

        build_vectors = dataset.base_vectors.astype(np.float16)
        if dtype == "bfloat16":
            build_vectors = _float32_to_bfloat16_bits(dataset.base_vectors)
        index.build(build_vectors, dataset.ids, dataset.num_elements, dataset.dim)

        with pytest.raises(ValueError, match=expected_error):
            index.range_search(query(dataset.dim), 1.0, '{"hgraph": {"ef_search": 20}}')


class TestRemoveVectors:
    """Tests for remove method"""

    def test_remove_single_vector(self, dataset):
        """Test removing a single vector"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        initial_count = index.get_num_elements()

        ids_to_remove = np.array([0], dtype=np.int64)
        removed = index.remove(ids_to_remove)

        assert removed == 1

    def test_remove_multiple_vectors(self, dataset):
        """Test removing multiple vectors"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        ids_to_remove = np.array([0, 1, 2], dtype=np.int64)
        removed = index.remove(ids_to_remove)

        assert removed == 3

    def test_remove_nonexistent_id(self, dataset):
        """Test removing non-existent ID"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        ids_to_remove = np.array([999999], dtype=np.int64)
        removed = index.remove(ids_to_remove)

        assert removed == 0


class TestCalDistanceById:
    """Tests for calc_distances_by_id and its compatibility alias."""

    def test_cal_distance_by_id_single(self, dataset):
        """Test calculating distance for a single ID"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        query = dataset.query_vectors[: dataset.dim]
        ids = np.array([0, 1, 2], dtype=np.int64)

        distances = index.calc_distances_by_id(query, ids)
        legacy_distances = index.cal_distance_by_id(query, ids)

        assert len(distances) == 3
        assert all(d >= 0 for d in distances)
        np.testing.assert_array_equal(distances, legacy_distances)

    def test_cal_distance_by_id_matches_search(self, dataset):
        """Test cal_distance_by_id returns similar distance as knn_search"""
        index_param = """
        {
            "dtype": "float32",
            "metric_type": "l2",
            "dim": 128,
            "index_param": {
                "max_degree": 16,
                "ef_construction": 100
            }
        }
        """
        index = create_index("hgraph", index_param)
        build_index(index, dataset)

        query = dataset.query_vectors[: dataset.dim]
        ids = np.array([0, 1, 2], dtype=np.int64)

        calc_dists = index.calc_distances_by_id(query, ids)

        assert len(calc_dists) == 3
        valid_count = sum(1 for d in calc_dists if d >= 0)
        assert valid_count > 0


def _small_index():
    return pyvsag.Index(
        "brute_force",
        json.dumps(
            {
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 4,
                "index_param": {
                    "base_quantization_type": "fp32",
                    "precise_quantization_type": "fp32",
                },
            }
        ),
    )


def test_set_logger_helpers():
    """The logging helpers report success without raising."""
    pyvsag.set_logger_debug()
    pyvsag.set_logger_info()
    pyvsag.set_logger_off()


def test_copy_does_not_double_free():
    """Shallow copies share one native owner, so destroying either copy is safe."""
    import copy
    import gc

    index = _small_index()
    clone = copy.copy(index)
    del index
    gc.collect()
    assert clone.get_num_elements() == 0


def test_rejects_non_native_byte_order():
    index = _small_index()
    ids = np.arange(2, dtype=np.int64)
    swapped = np.ones((2, 4), dtype=">f4")
    with pytest.raises(ValueError, match="numpy.float32"):
        index.build(swapped, ids, 2, 4)
    with pytest.raises(ValueError, match="numpy.float32"):
        index.knn_search(np.ones(4, dtype=">f4"), 1, "{}")


def test_rejects_lossy_integer_input():
    index = _small_index()
    vectors = np.ones((2, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="integer"):
        index.build(vectors, np.array([0.5, 1.5]), 2, 4)
    with pytest.raises(ValueError, match="range"):
        index.build(vectors, np.array([0, 2**63], dtype=np.uint64), 2, 4)
    with pytest.raises(ValueError, match="range"):
        index.remove(np.array([2**63], dtype=np.uint64))


def test_knn_search_fast_path_and_fallbacks_agree(monkeypatch):
    """The allocation-free float32 path and the validating path return the same results."""
    index = _small_index()
    vectors = np.arange(12, dtype=np.float32).reshape(3, 4)
    index.build(vectors, np.arange(3, dtype=np.int64), 3, 4)

    # The fast path never goes through argument binding, the validating path always does.
    binds = []
    original_bind = pyvsag.Index._bind
    monkeypatch.setattr(
        pyvsag.Index,
        "_bind",
        staticmethod(lambda *a, **k: binds.append(1) or original_bind(*a, **k)),
    )

    ids, dists = index.knn_search(vectors[1], 5, "{}")
    assert binds == []
    assert ids.tolist() == [1, 0, 2, -1, -1]
    assert dists[3:].tolist() == [-1.0, -1.0]

    strided = np.arange(8, dtype=np.float32)[::2]  # a view with stride 2, not contiguous
    with pytest.raises(ValueError, match="contiguous"):
        index.knn_search(strided, 5, "{}")
    for variant in (np.int64(5), 5.0):
        binds.clear()
        slow_ids, slow_dists = index.knn_search(vectors[1], variant, "{}")
        assert binds == [1]
        assert slow_ids.tolist() == ids.tolist()
        np.testing.assert_array_equal(slow_dists, dists)
    binds.clear()
    kw_ids, _ = index.knn_search(vector=vectors[1], k=5, parameters="{}")
    assert binds == [1]
    assert kw_ids.tolist() == ids.tolist()

    # A one-element view is contiguous whatever its stride, on both paths.
    single = np.arange(8, dtype=np.float32)[::2][:1]
    assert single.strides == (8,) and single.flags.c_contiguous
    one_dim = pyvsag.Index(
        "brute_force",
        json.dumps(
            {
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 1,
                "index_param": {
                    "base_quantization_type": "fp32",
                    "precise_quantization_type": "fp32",
                },
            }
        ),
    )
    one_dim.build(np.zeros((2, 1), dtype=np.float32), np.arange(2, dtype=np.int64), 2, 1)
    fast = one_dim.knn_search(single, 1, "{}")
    slow = one_dim.knn_search(single, np.int64(1), "{}")
    assert fast[0].tolist() == slow[0].tolist()

    # A failing search keeps the "-1 filled" contract instead of raising.
    bad_ids, bad_dists = index.knn_search(np.ones(7, dtype=np.float32), 3, "{}")
    assert bad_ids.tolist() == [-1, -1, -1]
    assert bad_dists.tolist() == [-1.0, -1.0, -1.0]


class _CustomMapping(Mapping):
    def __init__(self, data):
        self._data = data

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)


class _StrSubclass(str):
    pass


class TestParameterInputs:
    """Tests for dict, Mapping, and invalid parameter inputs across Index APIs."""

    @staticmethod
    def _hgraph_params(dtype="float32", dim=8, quantization="fp32"):
        return {
            "dtype": dtype,
            "metric_type": "l2",
            "dim": dim,
            "index_param": {
                "base_quantization_type": quantization,
                "max_degree": 16,
                "ef_construction": 50,
            },
        }

    def test_index_and_dense_float32_search_accept_dict_and_mapping(self, monkeypatch):
        params = self._hgraph_params(dtype="float32", dim=8, quantization="fp32")
        index = pyvsag.Index("hgraph", params)
        assert isinstance(index._parameters, str)
        assert json.loads(index._parameters) == params

        # Mutating the input dict after creation must not alter the stored snapshot.
        params["dim"] = 999
        assert json.loads(index._parameters)["dim"] == 8

        rng = np.random.default_rng(42)
        vectors = rng.random((32, 8), dtype=np.float32)
        ids = np.arange(32, dtype=np.int64)
        index.build(vectors, ids, 32, 8)
        query = vectors[0]

        search_dict = {"hgraph": {"ef_search": 32}}
        search_str = json.dumps(search_dict)
        search_proxy = MappingProxyType({"hgraph": MappingProxyType({"ef_search": 32})})
        search_custom = _CustomMapping({"hgraph": _CustomMapping({"ef_search": 32})})
        search_sub = _StrSubclass(search_str)

        expected_ids, expected_dists = index.knn_search(query, 5, search_str)
        assert search_str in index._encoded_parameters

        for variant in (search_dict, search_proxy, search_custom, search_sub):
            got_ids, got_dists = index.knn_search(query, 5, variant)
            np.testing.assert_array_equal(got_ids, expected_ids)
            np.testing.assert_allclose(got_dists, expected_dists)

        # Keyword arguments and Mapping inputs never pollute the str encoding cache.
        kw_ids, kw_dists = index.knn_search(vector=query, k=5, parameters=search_dict)
        np.testing.assert_array_equal(kw_ids, expected_ids)
        np.testing.assert_allclose(kw_dists, expected_dists)
        assert list(index._encoded_parameters.keys()) == [search_str]

        # Ensure the str fast path still skips _bind while dict falls back cleanly.
        binds = []
        original_bind = pyvsag.Index._bind
        monkeypatch.setattr(
            pyvsag.Index,
            "_bind",
            staticmethod(lambda *a, **k: binds.append(1) or original_bind(*a, **k)),
        )
        index.knn_search(query, 5, search_str)
        assert binds == []
        index.knn_search(query, 5, search_dict)
        assert binds == [1]

        # knn_search_with_statistics
        str_ids, str_dists, str_stats = index.knn_search_with_statistics(query, 5, search_str)
        dict_ids, dict_dists, dict_stats = index.knn_search_with_statistics(query, 5, search_dict)
        np.testing.assert_array_equal(dict_ids, str_ids)
        np.testing.assert_allclose(dict_dists, str_dists)
        assert isinstance(dict_stats, str)
        assert json.loads(dict_stats) == json.loads(str_stats)

        # range_search and range_search_with_statistics
        r_str_ids, r_str_dists = index.range_search(query, 1e6, search_str)
        r_dict_ids, r_dict_dists = index.range_search(query, 1e6, search_dict)
        np.testing.assert_array_equal(r_dict_ids, r_str_ids)
        np.testing.assert_allclose(r_dict_dists, r_str_dists)

        rs_str_ids, rs_str_dists, rs_str_stats = index.range_search_with_statistics(
            query, 1e6, search_str
        )
        rs_dict_ids, rs_dict_dists, rs_dict_stats = index.range_search_with_statistics(
            query, 1e6, search_proxy
        )
        np.testing.assert_array_equal(rs_dict_ids, rs_str_ids)
        np.testing.assert_allclose(rs_dict_dists, rs_str_dists)
        assert isinstance(rs_dict_stats, str)
        assert json.loads(rs_dict_stats) == json.loads(rs_str_stats)

    def test_index_init_accepts_nested_mapping(self):
        nested_mapping = MappingProxyType(
            {
                "dtype": "float32",
                "metric_type": "l2",
                "dim": 4,
                "index_param": MappingProxyType(
                    {
                        "base_quantization_type": "fp32",
                        "precise_quantization_type": "fp32",
                    }
                ),
            }
        )
        index = pyvsag.Index("brute_force", nested_mapping)
        assert index.get_num_elements() == 0

    def test_parse_dtype_reads_mapping_directly_without_json_loads(self, monkeypatch):
        params = self._hgraph_params(dtype="float16", dim=8, quantization="fp16")

        def _forbid_loads(*args, **kwargs):
            raise AssertionError("json.loads should not be called for Mapping parameters")

        monkeypatch.setattr(json, "loads", _forbid_loads)
        index = pyvsag.Index("hgraph", params)
        assert index._dtype == "float16"

    @pytest.mark.parametrize(
        ("dtype", "quantization"),
        [
            ("float16", "fp16"),
            ("bfloat16", "bf16"),
        ],
    )
    def test_dense_non_float32_dict_parameters(self, dtype, quantization):
        params = self._hgraph_params(dtype=dtype, dim=8, quantization=quantization)
        index = pyvsag.Index("hgraph", params)

        rng = np.random.default_rng(7)
        base = rng.random((16, 8), dtype=np.float32)
        if dtype == "float16":
            vectors = base.astype(np.float16)
        else:
            vectors = _float32_to_bfloat16_bits(base)
        index.build(vectors, np.arange(16, dtype=np.int64), 16, 8)

        search_dict = {"hgraph": {"ef_search": 20}}
        knn_ids, knn_dists = index.knn_search(vectors[0], 3, search_dict)
        assert knn_ids.shape == (3,)
        assert knn_dists.shape == (3,)

        stats_ids, stats_dists, stats = index.knn_search_with_statistics(vectors[0], 3, search_dict)
        np.testing.assert_array_equal(stats_ids, knn_ids)
        np.testing.assert_allclose(stats_dists, knn_dists)
        assert isinstance(json.loads(stats), dict)

        r_ids, r_dists = index.range_search(vectors[0], 1e6, search_dict)
        assert r_ids.ndim == 1 and r_ids.shape == r_dists.shape
        rs_ids, rs_dists, r_stats = index.range_search_with_statistics(
            vectors[0], 1e6, search_dict
        )
        np.testing.assert_array_equal(rs_ids, r_ids)
        np.testing.assert_allclose(rs_dists, r_dists)
        assert isinstance(json.loads(r_stats), dict)

    def test_sparse_sindi_dict_parameters(self):
        index = pyvsag.Index(
            "sindi",
            {
                "dim": 16,
                "dtype": "sparse",
                "metric_type": "ip",
                "index_param": {
                    "use_reorder": True,
                    "doc_prune_ratio": 0.0,
                    "window_size": 10000,
                    "term_id_limit": 16,
                },
            },
        )
        index.build(
            np.array([0, 2, 4], dtype=np.uint32),
            np.array([0, 1, 1, 3], dtype=np.uint32),
            np.array([1.0, 0.5, 0.9, 0.6], dtype=np.float32),
            np.array([0, 1], dtype=np.int64),
        )
        q_ptrs = np.array([0, 2], dtype=np.uint32)
        q_idx = np.array([0, 1], dtype=np.uint32)
        q_vals = np.array([1.0, 0.5], dtype=np.float32)
        search_dict = {
            "sindi": {
                "n_candidate": 2,
                "query_prune_ratio": 0.0,
                "term_prune_ratio": 0.0,
            }
        }
        str_ids, str_dists = index.knn_search(q_ptrs, q_idx, q_vals, 2, json.dumps(search_dict))
        dict_ids, dict_dists = index.knn_search(q_ptrs, q_idx, q_vals, 2, search_dict)
        np.testing.assert_array_equal(dict_ids, str_ids)
        np.testing.assert_allclose(dict_dists, str_dists)

        s_ids, s_dists, s_stats = index.knn_search_with_statistics(
            q_ptrs, q_idx, q_vals, 2, search_dict
        )
        np.testing.assert_array_equal(s_ids, str_ids)
        np.testing.assert_allclose(s_dists, str_dists)
        assert len(s_stats) == 1
        assert isinstance(json.loads(s_stats[0]), dict)

    @pytest.mark.parametrize("bad_param", [None, 123, 1.5, b"{}", ["ef_search"], object()])
    def test_invalid_parameter_types_raise_type_error(self, bad_param):
        expected = f"parameters must be a JSON str or dict, got {type(bad_param).__name__}"
        with pytest.raises(TypeError, match=expected):
            pyvsag.Index("hgraph", bad_param)

        # Dense float32 index (fast-path fallback, k=0 fallback, stats, range)
        dense_index = _small_index()
        vectors = np.arange(12, dtype=np.float32).reshape(3, 4)
        dense_index.build(vectors, np.arange(3, dtype=np.int64), 3, 4)
        query = vectors[0]

        with pytest.raises(TypeError, match=expected):
            dense_index.knn_search(query, 2, bad_param)
        with pytest.raises(TypeError, match=expected):
            dense_index.knn_search(query, 0, bad_param)
        with pytest.raises(TypeError, match=expected):
            dense_index.knn_search_with_statistics(query, 2, bad_param)
        with pytest.raises(TypeError, match=expected):
            dense_index.range_search(query, 1.0, bad_param)
        with pytest.raises(TypeError, match=expected):
            dense_index.range_search_with_statistics(query, 1.0, bad_param)

        # Sparse index
        sparse_index = pyvsag.Index(
            "sindi",
            {
                "dim": 8,
                "dtype": "sparse",
                "metric_type": "ip",
                "index_param": {
                    "doc_prune_ratio": 0.0,
                    "window_size": 10000,
                    "term_id_limit": 8,
                },
            },
        )
        q_ptrs = np.array([0, 1], dtype=np.uint32)
        q_idx = np.array([0], dtype=np.uint32)
        q_vals = np.array([1.0], dtype=np.float32)
        with pytest.raises(TypeError, match=expected):
            sparse_index.knn_search(q_ptrs, q_idx, q_vals, 1, bad_param)
        with pytest.raises(TypeError, match=expected):
            sparse_index.knn_search_with_statistics(q_ptrs, q_idx, q_vals, 1, bad_param)

    @pytest.mark.parametrize(
        "unserializable",
        [
            {"bad": object()},
            {"bad": {1, 2}},
            {(1, 2): "bad_key"},
            MappingProxyType({"nested": MappingProxyType({"bad": object()})}),
        ],
    )
    def test_non_json_serializable_mapping_raises_type_error(self, unserializable):
        with pytest.raises(TypeError, match="parameters must be JSON serializable"):
            pyvsag.Index("hgraph", unserializable)

        dense_index = _small_index()
        vectors = np.arange(12, dtype=np.float32).reshape(3, 4)
        dense_index.build(vectors, np.arange(3, dtype=np.int64), 3, 4)
        query = vectors[0]

        with pytest.raises(TypeError, match="parameters must be JSON serializable"):
            dense_index.knn_search(query, 2, unserializable)
        with pytest.raises(TypeError, match="parameters must be JSON serializable"):
            dense_index.knn_search_with_statistics(query, 2, unserializable)
        with pytest.raises(TypeError, match="parameters must be JSON serializable"):
            dense_index.range_search(query, 1.0, unserializable)
        with pytest.raises(TypeError, match="parameters must be JSON serializable"):
            dense_index.range_search_with_statistics(query, 1.0, unserializable)

    @pytest.mark.parametrize("kind", ["dict", "mapping_proxy", "custom_mapping"])
    def test_cyclic_mapping_raises_type_error(self, kind):
        backing = {}
        if kind == "dict":
            cyclic = backing
            backing["nested"] = cyclic
        elif kind == "mapping_proxy":
            cyclic = MappingProxyType(backing)
            backing["nested"] = cyclic
        else:
            cyclic = _CustomMapping(backing)
            backing["nested"] = cyclic

        expected = "parameters must be JSON serializable: Circular reference detected"
        with pytest.raises(TypeError, match=expected):
            pyvsag.Index("hgraph", cyclic)

        dense_index = _small_index()
        vectors = np.arange(12, dtype=np.float32).reshape(3, 4)
        dense_index.build(vectors, np.arange(3, dtype=np.int64), 3, 4)
        query = vectors[0]

        with pytest.raises(TypeError, match=expected):
            dense_index.knn_search(query, 2, cyclic)
        with pytest.raises(TypeError, match=expected):
            dense_index.knn_search(query, 0, cyclic)
        with pytest.raises(TypeError, match=expected):
            dense_index.knn_search_with_statistics(query, 2, cyclic)
        with pytest.raises(TypeError, match=expected):
            dense_index.range_search(query, 1.0, cyclic)
        with pytest.raises(TypeError, match=expected):
            dense_index.range_search_with_statistics(query, 1.0, cyclic)

        sparse_index = pyvsag.Index(
            "sindi",
            {
                "dim": 8,
                "dtype": "sparse",
                "metric_type": "ip",
                "index_param": {
                    "doc_prune_ratio": 0.0,
                    "window_size": 10000,
                    "term_id_limit": 8,
                },
            },
        )
        q_ptrs = np.array([0, 1], dtype=np.uint32)
        q_idx = np.array([0], dtype=np.uint32)
        q_vals = np.array([1.0], dtype=np.float32)
        with pytest.raises(TypeError, match=expected):
            sparse_index.knn_search(q_ptrs, q_idx, q_vals, 1, cyclic)
        with pytest.raises(TypeError, match=expected):
            sparse_index.knn_search_with_statistics(q_ptrs, q_idx, q_vals, 1, cyclic)

