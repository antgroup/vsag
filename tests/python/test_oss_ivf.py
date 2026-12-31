# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Shared IVF centroids over signed loopback OSS requests."""

import json
import struct

import numpy as np
import pytest

import pyvsag
from pyvsag.oss_ivf import load_centroids, train_centroids
from test_agent_oss import bucket, credentials, stub  # noqa: F401


def put(bucket, name, data):
    bucket.objects[f"{bucket.config.prefix}/{name}"] = data


def encode(rows, fmt="fbin"):
    rows = np.asarray(rows, dtype="<f4")
    if fmt == "raw":
        return rows.tobytes()
    if fmt == "fvecs":
        return b"".join(struct.pack("<I", len(row)) + row.tobytes() for row in rows)
    return struct.pack("<II", *rows.shape) + rows.tobytes()


@pytest.mark.parametrize("fmt", ["raw", "fbin", "fvecs"])
def test_sampling_independent_of_shard_and_block_boundaries(bucket, fmt):
    rows = np.random.default_rng(12).normal(size=(29, 2))
    put(bucket, "all", encode(rows, fmt))
    put(bucket, "a", encode(rows[:7], fmt))
    put(bucket, "b", encode(rows[7:], fmt))
    options = dict(dim=2, buckets_count=1, format=fmt, sample_rows=5, seed=17)
    split = train_centroids(bucket.config, ["a", "b"], "split", block_bytes=31, **options)
    whole = train_centroids(bucket.config, ["all"], "whole", **options)
    assert (split.total_rows, split.sampled_rows) == (29, 5)
    np.testing.assert_array_equal(split.centroids, whole.centroids)
    options["seed"] += 1
    other = train_centroids(bucket.config, ["all"], "other", **options)
    assert not np.array_equal(split.centroids, other.centroids)


def test_shards_route_to_the_same_buckets_and_search_local_ids(bucket):
    shards = np.array([[[-10, 0], [10, 0]], [[11, 0], [-9, 0]]], dtype=np.float32)
    for key, rows in zip(["a", "b"], shards):
        put(bucket, key, encode(rows))
    result = train_centroids(bucket.config, ["a", "b"], "model", dim=2, buckets_count=2)
    assert result.centroids.dtype == np.float32
    np.testing.assert_allclose(np.sort(result.centroids[:, 0]), [-9.5, 10.5])
    params = json.dumps({
        "dtype": "float32", "metric_type": "l2", "dim": 2,
        "index_param": {"buckets_count": 2, "ivf_train_type": "precomputed",
                        "base_quantization_type": "fp32", "use_route_graph": False},
    })
    route = json.dumps({"ivf": {"scan_buckets_count": 1, "disable_bucket_scan": True}})
    search = json.dumps({"ivf": {"scan_buckets_count": 1}})
    for shard, rows in enumerate(shards):
        centers = load_centroids(bucket.config, "model", dim=2, buckets_count=2)
        np.testing.assert_array_equal(centers, result.centroids)
        index = pyvsag.Index("ivf", params)
        index.train(centers)
        assert index.get_num_elements() == 0
        ids = np.arange(2, dtype=np.int64) + 100 * shard
        assert index.add(rows, ids, 2, 2) == []
        for pos, query in enumerate(result.centroids):
            routed, _ = index.knn_search(query, 1, route)
            assert routed.tolist() == [pos]
            hits, distances = index.knn_search(query, 1, search)
            assert hits.tolist() == [ids[np.argmin(np.linalg.norm(rows - query, axis=1))]]
            np.testing.assert_allclose(distances, [0.25])


@pytest.mark.parametrize("invalid", [
    {"dim": 0}, {"dim": True}, {"dim": 2**31}, {"buckets_count": 0}, {"sample_rows": 1}, {"iterations": 0},
    {"sample_rows": 2**31}, {"seed": 2**32}, {"block_bytes": 7}, {"format": "csv"},
    {"shards": []}, {"shards": [None]}, {"shards": "a"}, {"shards": ["a", "a"]}, {"output_key": "a"},
])
def test_invalid_options_fail_before_io(bucket, invalid):
    args = dict(shards=["a"], output_key="out", dim=2, buckets_count=2)
    with pytest.raises((TypeError, ValueError)):
        train_centroids(bucket.config, **{**args, **invalid})
    assert not bucket.requests


@pytest.mark.parametrize("fmt,data", [
    ("raw", b"partial"), ("fbin", b"short"), ("fbin", encode([[1, 2]])),
    ("fbin", encode([[1], [2], [3], [4]])),
    ("fvecs", encode([[1, 2]], "fvecs") + struct.pack("<Iff", 3, 1, 2)),
    ("raw", encode([[0, 0], [1, 1], [np.nan, 3]], "raw")),
])
def test_invalid_data_or_too_few_rows_never_publishes(bucket, fmt, data):
    put(bucket, "input", data)
    with pytest.raises(ValueError):
        train_centroids(bucket.config, ["input"], "out", format=fmt,
                        dim=2, buckets_count=2, sample_rows=2)
    assert all(method != "PUT" for method, _, _ in bucket.requests)


@pytest.mark.parametrize("data", [b"short", encode([[1], [2]]), encode([[1, np.inf]])])
def test_load_rejects_invalid_size_shape_or_values(bucket, data):
    put(bucket, "model", data)
    with pytest.raises(ValueError):
        load_centroids(bucket.config, "model", dim=2, buckets_count=1)


def test_missing_input_and_existing_output(bucket):
    with pytest.raises(RuntimeError):
        train_centroids(bucket.config, ["missing"], "out", dim=2, buckets_count=1)
    put(bucket, "a", encode([[1, 2]]))
    put(bucket, "out", encode([[3, 4]]))
    with pytest.raises(RuntimeError):
        train_centroids(bucket.config, ["a"], "out", dim=2, buckets_count=1)
    np.testing.assert_array_equal(load_centroids(bucket.config, "out", dim=2, buckets_count=1),
                                  [[3, 4]])


def test_ordered_reduction_across_training_blocks(bucket):
    rows = np.random.default_rng(49).normal(size=(25001, 4)).astype(np.float32)
    put(bucket, "all", encode(rows))
    put(bucket, "a", encode(rows[:7013]))
    put(bucket, "b", encode(rows[7013:]))
    opts = dict(dim=4, buckets_count=3, sample_rows=16401, iterations=3)
    whole = train_centroids(bucket.config, ["all"], "one", **opts)
    split = train_centroids(bucket.config, ["a", "b"], "two", block_bytes=65535, **opts)
    assert split.sampled_rows == 16401
    np.testing.assert_array_equal(split.centroids, whole.centroids)


def test_read_model_across_range_boundary(bucket):
    rows = np.arange(2049 * 1024, dtype=np.float32).reshape(2049, 1024)
    put(bucket, "large", encode(rows))
    model = load_centroids(bucket.config, "large", dim=1024, buckets_count=2049)
    np.testing.assert_array_equal(model, rows)
    assert [span for method, _, span in bucket.requests if method == "GET"] == [
        "bytes=0-8388607", f"bytes=8388608-{rows.nbytes + 7}",
    ]


def test_invalid_train_matrix():
    index = pyvsag.Index("ivf", {
        "dtype": "float32", "metric_type": "l2", "dim": 2,
        "index_param": {"buckets_count": 2, "ivf_train_type": "precomputed",
                        "base_quantization_type": "fp32", "use_route_graph": False},
    })
    for rows in [np.zeros(4), np.zeros((2, 2)), np.empty((0, 2), np.float32),
                 np.zeros((2, 3), np.float32), np.zeros((2, 4), np.float32)[:, ::2]]:
        with pytest.raises(ValueError):
            index.train(rows)
    with pytest.raises(pyvsag.VsagError):
        index.train(np.zeros((1, 2), np.float32))
    assert index.get_num_elements() == 0


def test_oss_ivf_c_api_validates_buffers_before_io(bucket):
    from dataclasses import asdict
    from pyvsag._lib import ffi, lib

    request = json.dumps(dict(oss=asdict(bucket.config), dim=2, buckets_count=1,
                              shards=["a"], key="model")).encode()
    values = ffi.new("float[]", 2)
    total = ffi.new("uint64_t*")
    sampled = ffi.new("uint32_t*")
    for err in [
        lib.vsag_oss_ivf_load_centroids(ffi.NULL, values, 2),
        lib.vsag_oss_ivf_load_centroids(b"{}", values, 2),
        lib.vsag_oss_ivf_load_centroids(request, ffi.NULL, 2),
        lib.vsag_oss_ivf_train_centroids(request, values, 1, total, sampled),
        lib.vsag_oss_ivf_train_centroids(request, values, 2, ffi.NULL, sampled),
        lib.vsag_oss_ivf_train_centroids(request, values, 2, total, ffi.NULL),
    ]:
        try:
            assert lib.vsag_error_code(err) == lib.VSAG_INVALID_ARGUMENT
        finally:
            lib.vsag_error_destroy(err)
    assert not bucket.requests
