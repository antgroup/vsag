# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Train and load shared IVF centroids using the native VSAG OSS client."""

from dataclasses import asdict, dataclass

import numpy as np

from ._index import _check_argument, _integer, _parameters_to_json, _ptr
from ._lib import ffi, lib
from .agent import OSSConfig


@dataclass(frozen=True)
class OSSIVFCentroids:
    """Row i of the FP32 matrix is the center of bucket i on every shard."""

    total_rows: int
    sampled_rows: int
    centroids: np.ndarray


def _request(oss, key, dim, buckets_count, **options):
    if not isinstance(oss, OSSConfig):
        raise TypeError("oss must be an OSSConfig")
    if not isinstance(key, str) or not key:
        raise ValueError("expected a nonempty OSS object key")
    if isinstance(dim, (bool, np.bool_)) or isinstance(buckets_count, (bool, np.bool_)):
        raise TypeError("dim and buckets_count must be integers")
    dim = _integer(dim, "dim", 1)
    buckets_count = _integer(buckets_count, "buckets_count", 1)
    # Check the single-object limit before allocating the native output buffer.
    if dim * buckets_count > (2**32 - 1 - 8) // 4:
        raise ValueError("Invalid IVF centroid matrix shape")
    config = dict(oss=asdict(oss), key=key, dim=dim, buckets_count=buckets_count, **options)
    return _parameters_to_json(config).encode(), np.empty((buckets_count, dim), dtype=np.float32)


def train_centroids(oss, shards, output_key, *, dim, buckets_count, format="fbin",
                    sample_rows=65536, iterations=25, seed=42, block_bytes=8 * 1024 * 1024):
    """Scan ordered OSS shards once and publish shared L2 IVF centers to a new fbin key.

    Supply distinct keys relative to oss.prefix and one little-endian FP32 format
    (raw, fbin or fvecs). The native trainer uniformly samples at most sample_rows
    rows across the full stream. The sample and input must each fit buckets_count.
    """
    if isinstance(shards, (str, bytes, set, frozenset, dict)):
        raise TypeError("shards must be an ordered iterable of relative object keys")
    keys = list(shards)
    if any(not isinstance(key, str) or not key for key in keys):
        raise ValueError("expected nonempty OSS shard keys")
    request, values = _request(
        oss, output_key, dim, buckets_count, shards=keys, format=format,
        sample_rows=sample_rows, iterations=iterations, seed=seed, block_bytes=block_bytes,
    )
    total = ffi.new("uint64_t*")
    sampled = ffi.new("uint32_t*")
    error = lib.vsag_oss_ivf_train_centroids(
        request, _ptr(values, "float*"), values.size, total, sampled
    )
    _check_argument(error, "train_centroids")
    return OSSIVFCentroids(total[0], sampled[0], values)


def load_centroids(oss, key, *, dim, buckets_count):
    """Read an OSS fbin model as a [buckets_count, dim] float32 matrix for Index.train."""
    request, values = _request(oss, key, dim, buckets_count)
    error = lib.vsag_oss_ivf_load_centroids(request, _ptr(values, "float*"), values.size)
    _check_argument(error, "load_centroids")
    return values
