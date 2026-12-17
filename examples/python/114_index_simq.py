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

"""Offline SIMQ multi-vector example using synthetic NumPy token matrices."""

import os
import tempfile

import numpy as np
import pyvsag


def main():
    dim = 32
    num_base_docs = 80
    num_add_docs = 20
    rng = np.random.default_rng(47)

    # Generate variable-length multi-vector documents (e.g., ColBERT-style token matrices)
    # completely offline without any model download.
    base_docs = [
        rng.uniform(0.0, 1.0, size=(int(rng.integers(2, 16)), dim)).astype(np.float32)
        for _ in range(num_base_docs)
    ]
    base_ids = np.arange(num_base_docs, dtype=np.int64)
    base_mv = pyvsag.MultiVectors.from_list(base_docs)

    build_params = {
        "dtype": "float32",
        "dim": dim,
        "metric_type": "ip",
        "index_param": {
            "base_io_type": "memory_io",
            "init_cluster_ratio": 0.2,
            "max_cluster_size": 64,
            "split_start_idx": 32,
            "random_seed": 42,
            "coarse_k": 16,
            "rerank_k": 100,
            "build_thread_count": 1,
            "split_delay_seconds": 0.0,
            "quantization_type": "fp32",
        },
    }

    index = pyvsag.Index("simq", build_params)
    failed = index.build(base_mv, base_ids)
    assert failed == []

    # Incrementally add variable-length documents using contiguous (vectors, offsets, ids).
    add_docs = [
        rng.uniform(0.0, 1.0, size=(int(rng.integers(2, 12)), dim)).astype(np.float32)
        for _ in range(num_add_docs)
    ]
    add_mv = pyvsag.MultiVectors.from_list(add_docs)
    add_ids = np.arange(num_base_docs, num_base_docs + num_add_docs, dtype=np.int64)
    assert index.add(add_mv.vectors, add_mv.offsets, add_ids) == []
    print(f"Indexed {index.get_num_elements()} multi-vector documents.")

    # Query with a single multi-vector document (shape: [num_query_tokens, dim]).
    query_tokens = base_docs[0]
    search_params = {"simq": {"coarse_k": 32, "rerank_k": 100}}
    ids, distances = index.knn_search(query_tokens, 5, search_params)
    print("Top-5 before save/load:", list(zip(ids.tolist(), np.round(distances, 4).tolist())))

    # Save and reload the index, verifying identical results.
    with tempfile.TemporaryDirectory(prefix="vsag-simq-example-") as tmpdir:
        index_path = os.path.join(tmpdir, "simq.index")
        index.save(index_path)

        reloaded = pyvsag.Index("simq", build_params)
        reloaded.load(index_path)
        reloaded_ids, reloaded_distances = reloaded.knn_search(query_tokens, 5, search_params)
        np.testing.assert_array_equal(ids, reloaded_ids)
        np.testing.assert_array_equal(distances, reloaded_distances)
        print("Top-5 after save/load matches identically.")


if __name__ == "__main__":
    main()
