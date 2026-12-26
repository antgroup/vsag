#  Copyright 2024-present the vsag project
#
#  Licensed under the Apache License, Version 2.0 (the "License");
#  you may not use this file except in compliance with the License.
#  You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
#  Unless required by applicable law or agreed to in writing, software
#  distributed under the License is distributed on an "AS IS" BASIS,
#  WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#  See the License for the specific language governing permissions and
#  limitations under the License.

"""Build and query a SINDI index from readable ``{term: weight}`` documents.

Term weights are written with string keys, converted to the CSR arrays pyvsag
needs by the helpers in ``pyvsag.sparse``, and searched with the same
vocabulary so query and document term IDs stay aligned.
"""

import json
import os
import tempfile

import numpy as np

import pyvsag
from pyvsag.sparse import build_term_vocabulary, term_weights_to_csr

# Documents as Mapping[str, float]: readable terms instead of preassigned IDs.
DOCUMENTS = [
    {"vector": 1.0, "search": 0.8},
    {"database": 1.2, "index": 0.6},
    {"vector": 0.7, "database": 0.9},
]
DOC_IDS = np.array([1001, 1002, 1003], dtype=np.int64)

# Reuse this vocabulary for queries so both sides share the same term IDs.
vocabulary = build_term_vocabulary(DOCUMENTS)
index_pointers, indices, values = term_weights_to_csr(DOCUMENTS, vocabulary)

# Vocabulary is assigned in lexicographic order: database=0, index=1,
# search=2, vector=3.
assert vocabulary == {"database": 0, "index": 1, "search": 2, "vector": 3}

# CSR sanity check: row i covers indices[index_pointers[i]:index_pointers[i + 1]],
# and terms inside a row are emitted in ascending term-ID order.
assert index_pointers.tolist() == [0, 2, 4, 6]
assert list(indices) == [2, 3, 0, 1, 0, 3]
assert np.allclose(values, [0.8, 1.0, 1.2, 0.6, 0.9, 0.7])

# For sparse input ``dim`` is optional and is not enforced by SINDI (it does
# not cap the number of non-zero terms per vector), so it is omitted here;
# the index then keeps an internal sparse dimension of 4096 in its metadata.
# ``term_id_limit`` is the vocabulary bound that matters and must be at least
# max_term_id + 1. IDs are dense here, so the vocabulary size is enough.
term_id_limit = len(vocabulary)

index_params = json.dumps(
    {
        "dtype": "sparse",
        "metric_type": "ip",
        "index_param": {
            "term_id_limit": term_id_limit,
            "window_size": 50000,
            "use_reorder": True,
            "rerank_type": "fp32",
        },
    }
)

index = pyvsag.Index("sindi", index_params)
index.build(
    index_pointers=index_pointers,
    indices=indices,
    values=values,
    ids=DOC_IDS,
)

# Query in the same readable form; only {"vector": 1.0, "database": 0.5} is
# passed, and the closest document is expected to be DOC_IDS[2]:
#   1001 {vector, search}   -> 1.0 * 1.0            = 1.00
#   1002 {database, index}  -> 1.2 * 0.5            = 0.60
#   1003 {vector, database} -> 0.7 * 1.0 + 0.9 * 0.5 = 1.15
QUERY = {"vector": 1.0, "database": 0.5}
query_pointers, query_indices, query_values = term_weights_to_csr(
    [QUERY], vocabulary
)

search_params = json.dumps({"sindi": {"query_prune_ratio": 0, "n_candidate": 3}})
hit_ids, hit_dists = index.knn_search(
    index_pointers=query_pointers,
    indices=query_indices,
    values=query_values,
    k=1,
    parameters=search_params,
)

top_id = int(hit_ids[0][0])
top_distance = float(hit_dists[0][0])
print(f"top-1 document: {top_id}, distance: {top_distance:.4f}")
assert top_id == int(DOC_IDS[2]), f"expected {int(DOC_IDS[2])}, got {top_id}"
# SINDI reports ``distance = 1 - inner_product``.
assert abs(top_distance - (1.0 - 1.15)) < 1e-5

# Optionally persist the vocabulary next to the serialized index; it is not
# stored inside the index, and queries need the identical mapping.
with tempfile.TemporaryDirectory() as directory:
    index_path = os.path.join(directory, "sindi.index")
    vocabulary_path = os.path.join(directory, "sindi.vocabulary.json")

    index.save(index_path)
    with open(vocabulary_path, "w", encoding="utf-8") as handle:
        json.dump(vocabulary, handle, ensure_ascii=False, indent=2)

    reloaded = pyvsag.Index("sindi", index_params)
    reloaded.load(index_path)
    with open(vocabulary_path, encoding="utf-8") as handle:
        reloaded_vocabulary = {str(k): int(v) for k, v in json.load(handle).items()}

    assert reloaded_vocabulary == vocabulary
    pointers, idx, vals = term_weights_to_csr([QUERY], reloaded_vocabulary)
    ids_again, _ = reloaded.knn_search(
        index_pointers=pointers,
        indices=idx,
        values=vals,
        k=1,
        parameters=search_params,
    )
    assert int(ids_again[0][0]) == top_id
    print("reloaded index returns the same top-1 document")

print("SINDI term-weight example finished successfully")
