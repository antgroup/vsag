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

"""Tests for the term-weight helpers in ``pyvsag.sparse``."""

import json

import numpy as np
import pytest

import pyvsag
from pyvsag.sparse import build_term_vocabulary, term_weights_to_csr

DOCUMENTS = [
    {"vector": 1.0, "search": 0.8},
    {"database": 1.2, "index": 0.6},
    {"vector": 0.7, "database": 0.9},
]


# --------------------------------------------------------------- vocabulary


def test_vocabulary_is_lexicographic_from_zero():
    vocabulary = build_term_vocabulary(DOCUMENTS)
    assert vocabulary == {"database": 0, "index": 1, "search": 2, "vector": 3}


def test_vocabulary_ignores_insertion_order():
    forward = build_term_vocabulary([{"b": 1.0, "a": 2.0}, {"d": 1.0, "c": 3.0}])
    backward = build_term_vocabulary([{"c": 3.0, "d": 1.0}, {"a": 2.0, "b": 1.0}])
    assert forward == backward == {"a": 0, "b": 1, "c": 2, "d": 3}


def test_vocabulary_is_stable_across_calls():
    assert build_term_vocabulary(DOCUMENTS) == build_term_vocabulary(DOCUMENTS)


def test_vocabulary_rejects_empty_term():
    with pytest.raises(ValueError, match="empty term"):
        build_term_vocabulary([{"ok": 1.0, "": 2.0}])


def test_vocabulary_rejects_non_string_term():
    with pytest.raises(TypeError, match="non-string term key"):
        build_term_vocabulary([{7: 1.0}])


def test_vocabulary_rejects_non_mapping_document():
    with pytest.raises(TypeError, match="must be a mapping"):
        build_term_vocabulary([["vector", 1.0]])


# --------------------------------------------------------------------- csr


def test_csr_matches_the_documented_example():
    documents = [{"vector": 1.0, "search": 0.8}, {}, {"database": 0.9}]
    vocabulary = build_term_vocabulary(documents)
    index_pointers, indices, values = term_weights_to_csr(documents, vocabulary)

    assert index_pointers.tolist() == [0, 2, 2, 3]
    assert index_pointers.dtype == np.uint32
    assert indices.dtype == np.uint32
    assert values.dtype == np.float32


def test_csr_arrays_are_contiguous():
    vocabulary = build_term_vocabulary(DOCUMENTS)
    for array in term_weights_to_csr(DOCUMENTS, vocabulary):
        assert array.flags["C_CONTIGUOUS"]


def test_csr_emits_ascending_term_ids_per_row():
    vocabulary = {"a": 5, "b": 1, "c": 3}
    index_pointers, indices, values = term_weights_to_csr(
        [{"c": 1.0, "a": 2.0, "b": 3.0}], vocabulary
    )
    assert index_pointers.tolist() == [0, 3]
    assert indices.tolist() == [1, 3, 5]
    assert np.allclose(values, [3.0, 1.0, 2.0])


def test_csr_supports_empty_mapping_rows():
    vocabulary = build_term_vocabulary([{"a": 1.0}])
    index_pointers, indices, values = term_weights_to_csr([{}, {}, {}], vocabulary)
    assert index_pointers.tolist() == [0, 0, 0, 0]
    assert indices.size == 0
    assert values.size == 0


def test_csr_supports_empty_document_sequence():
    index_pointers, indices, values = term_weights_to_csr([], {"a": 0})
    assert index_pointers.tolist() == [0]
    assert indices.size == 0
    assert values.size == 0


# ----------------------------------------------------------- unknown terms


def test_unknown_terms_error_names_the_term():
    vocabulary = build_term_vocabulary(DOCUMENTS)
    with pytest.raises(ValueError, match="unknownterm"):
        term_weights_to_csr([{"unknownterm": 1.0}], vocabulary)


def test_unknown_terms_error_is_the_default():
    vocabulary = build_term_vocabulary(DOCUMENTS)
    with pytest.raises(ValueError, match="missing from the vocabulary"):
        term_weights_to_csr([{"nope": 1.0}], vocabulary)


def test_unknown_terms_ignore_drops_without_changing_known_ids():
    vocabulary = build_term_vocabulary(DOCUMENTS)
    index_pointers, indices, values = term_weights_to_csr(
        [{"vector": 1.0, "nope": 9.0}], vocabulary, unknown_terms="ignore"
    )
    assert index_pointers.tolist() == [0, 1]
    assert indices.tolist() == [vocabulary["vector"]]
    assert np.allclose(values, [1.0])


def test_unknown_terms_rejects_unsupported_policy():
    vocabulary = build_term_vocabulary(DOCUMENTS)
    with pytest.raises(ValueError, match="unknown_terms"):
        term_weights_to_csr(DOCUMENTS, vocabulary, unknown_terms="skip")


# ---------------------------------------------------------------- invalid


def test_rejects_non_numeric_weight():
    with pytest.raises(TypeError, match="real number"):
        term_weights_to_csr([{"vector": "1.0"}], {"vector": 0})


def test_rejects_boolean_weight():
    with pytest.raises(TypeError, match="real number"):
        term_weights_to_csr([{"vector": True}], {"vector": 0})


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan")])
def test_rejects_non_finite_weight(bad):
    with pytest.raises(ValueError, match="finite"):
        term_weights_to_csr([{"vector": bad}], {"vector": 0})


@pytest.mark.parametrize("bad", [1e39, -1e39, 10**400, -(10**400)])
def test_rejects_weight_outside_float32_range(bad):
    # Finite in float64 but would overflow to inf when emitted as float32.
    with pytest.raises(ValueError, match="float32"):
        term_weights_to_csr([{"vector": bad}], {"vector": 0})


def test_accepts_one_shot_iterators():
    vocabulary = build_term_vocabulary(iter(DOCUMENTS))
    index_pointers, indices, values = term_weights_to_csr(
        (document for document in DOCUMENTS), vocabulary
    )
    assert vocabulary == {"database": 0, "index": 1, "search": 2, "vector": 3}
    assert index_pointers.tolist() == [0, 2, 4, 6]
    assert list(indices) == [2, 3, 0, 1, 0, 3]
    assert np.allclose(values, [0.8, 1.0, 1.2, 0.6, 0.9, 0.7])


def test_rejects_vocabulary_id_outside_uint32():
    with pytest.raises(ValueError, match="uint32"):
        term_weights_to_csr([{"vector": 1.0}], {"vector": 1 << 32})


def test_rejects_negative_vocabulary_id():
    with pytest.raises(ValueError, match="uint32"):
        term_weights_to_csr([{"vector": 1.0}], {"vector": -1})


def test_rejects_non_integer_vocabulary_id():
    with pytest.raises(TypeError, match="must be an integer"):
        term_weights_to_csr([{"vector": 1.0}], {"vector": 1.5})


def test_rejects_empty_term_in_document():
    with pytest.raises(ValueError, match="empty term"):
        term_weights_to_csr([{"": 1.0}], {"a": 0})


def test_rejects_empty_term_in_vocabulary():
    with pytest.raises(ValueError, match="empty term"):
        term_weights_to_csr([{"a": 1.0}], {"": 0})


# ------------------------------------------------------------- integration


def test_sindi_build_and_search_from_term_weights():
    """The helpers must be enough to build and query a real SINDI index."""
    vocabulary = build_term_vocabulary(DOCUMENTS)
    index_pointers, indices, values = term_weights_to_csr(DOCUMENTS, vocabulary)

    parameters = json.dumps(
        {
            "dtype": "sparse",
            "metric_type": "ip",
            "index_param": {
                "term_id_limit": len(vocabulary),
                "window_size": 50000,
                "use_reorder": True,
                "rerank_type": "fp32",
            },
        }
    )
    index = pyvsag.Index("sindi", parameters)
    index.build(
        index_pointers=index_pointers,
        indices=indices,
        values=values,
        ids=np.array([1001, 1002, 1003], dtype=np.int64),
    )

    query_pointers, query_indices, query_values = term_weights_to_csr(
        [{"vector": 1.0, "database": 0.5}], vocabulary
    )
    hit_ids, hit_dists = index.knn_search(
        index_pointers=query_pointers,
        indices=query_indices,
        values=query_values,
        k=1,
        parameters=json.dumps({"sindi": {"query_prune_ratio": 0, "n_candidate": 3}}),
    )

    assert int(hit_ids[0][0]) == 1003
    # distance = 1 - inner_product, inner_product = 0.7 * 1.0 + 0.9 * 0.5
    assert abs(float(hit_dists[0][0]) - (1.0 - 1.15)) < 1e-5
