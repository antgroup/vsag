# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Opt-in OSS IVF test using ossutil v2 and a fresh, isolated prefix."""

import json
import re
import struct
import tempfile
import uuid
from dataclasses import replace
from pathlib import Path

import numpy as np
import pyvsag
from live_oss import Objects
from pyvsag.oss_ivf import load_centroids, train_centroids


def run(objects, oss):
    # Unequal shard sizes. Each has points near both centers, in opposite orders.
    shards = [
        np.array([[-6, -6], [7, 7]], dtype="<f4"),
        np.array([[5, 5], [-5, -5], [-7, -7], [6, 6]], dtype="<f4"),
    ]
    keys = ["a.fbin", "b.fbin"]
    with tempfile.TemporaryDirectory() as directory:
        for key, rows in zip(keys, shards):
            path = Path(directory) / key
            path.write_bytes(struct.pack("<II", *rows.shape) + rows.tobytes())
            objects.run("cp", str(path), f"oss://{oss.bucket}/{objects.prefix}{key}")

    output = "global.fbin"
    result = train_centroids(oss, keys, output, dim=2, buckets_count=2, block_bytes=16)
    assert (result.total_rows, result.sampled_rows) == (6, 6)
    expected = np.array([[-6, -6], [6, 6]], dtype=np.float32)
    np.testing.assert_allclose(result.centroids[np.argsort(result.centroids[:, 0])], expected)
    assert objects.get(output) == struct.pack("<II", 2, 2) + result.centroids.tobytes()
    assert set(objects.keys()) == {*keys, output}

    params = json.dumps({"dtype": "float32", "metric_type": "l2", "dim": 2,
                         "index_param": {"ivf_train_type": "precomputed", "buckets_count": 2,
                                         "base_quantization_type": "fp32", "use_route_graph": False}})
    search = json.dumps({"ivf": {"scan_buckets_count": 1}})
    route = json.dumps({"ivf": {"scan_buckets_count": 1, "disable_bucket_scan": True}})
    for shard, rows in enumerate(shards):
        centers = load_centroids(oss, output, dim=2, buckets_count=2)
        np.testing.assert_array_equal(centers, result.centroids)
        index = pyvsag.Index("ivf", params)
        index.train(centers)
        ids = 100 * shard + np.arange(len(rows), dtype=np.int64)
        index.add(rows, ids, len(rows), 2)
        for bucket, query in enumerate(centers):
            buckets, _ = index.knn_search(vector=query, k=1, parameters=route)
            assert buckets[0] == bucket
            hits, _ = index.knn_search(vector=query, k=1, parameters=search)
            assert hits[0] == ids[np.argmin(((rows - query) ** 2).sum(axis=1))]
    print("Verified global centers, fbin bytes, shared routing and local search on two shards.")


def main():
    objects = Objects(object_pattern=re.compile(r"(a|b|global)\.fbin"))
    objects.prefix = f"{objects.oss.prefix}/ivf-{uuid.uuid4().hex}/"
    if objects.keys():
        raise RuntimeError("Expected a fresh OSS prefix")
    try:
        run(objects, replace(objects.oss, prefix=objects.prefix))
    finally:
        objects.cleanup()


if __name__ == "__main__":
    main()
