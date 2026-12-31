# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Publish a shared IVF model, or load one on an independent shard worker."""

import argparse
import json
import os

import pyvsag
from pyvsag.agent import OSSConfig
from pyvsag.oss_ivf import load_centroids, train_centroids


def make_shard(oss, key, dim, buckets):
    centers = load_centroids(oss, key, dim=dim, buckets_count=buckets)
    params = {
        "dtype": "float32",
        "metric_type": "l2",
        "dim": dim,
        "index_param": {
            "ivf_train_type": "precomputed",
            "buckets_count": buckets,
            "base_quantization_type": "fp32",
            "use_route_graph": False,
        },
    }
    index = pyvsag.Index("ivf", json.dumps(params))
    index.train(centers)
    # Now call index.add(vectors, ids, len(ids), dim) with this worker's data.
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__, fromfile_prefix_chars="@")
    parser.add_argument("--dim", type=int, required=True)
    parser.add_argument("--buckets", type=int, required=True)
    parser.add_argument("--format", choices=("raw", "fbin", "fvecs"), default="fbin")
    parser.add_argument("--sample-rows", type=int, default=65536)
    parser.add_argument("--iterations", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--block-bytes", type=int, default=8 * 1024 * 1024)
    parser.add_argument("--output", required=True, help="Model key relative to OSS_PREFIX")
    parser.add_argument("--load-only", action="store_true", help="Load an existing model")
    parser.add_argument("shards", nargs="*", help="Relative keys or @file with one key per line")
    args = parser.parse_args()
    if args.load_only and args.shards:
        parser.error("--load-only takes no shards")
    if not args.load_only and not args.shards:
        parser.error("supply at least one shard key or use --load-only")

    oss = OSSConfig(
        bucket=os.environ["OSS_BUCKET"],
        region=os.environ["OSS_REGION"],
        prefix=os.environ["OSS_PREFIX"],
        endpoint=os.getenv("OSS_ENDPOINT"),
    )
    if not args.load_only:
        result = train_centroids(
            oss,
            args.shards,
            args.output,
            dim=args.dim,
            buckets_count=args.buckets,
            format=args.format,
            sample_rows=args.sample_rows,
            iterations=args.iterations,
            seed=args.seed,
            block_bytes=args.block_bytes,
        )
        print(f"Trained on {result.sampled_rows} of {result.total_rows} rows. "
              f"Published {args.buckets} centers to {args.output}")

    index = make_shard(oss, args.output, args.dim, args.buckets)
    print(f"Shard ready for add, document count = {index.get_num_elements()}")


if __name__ == "__main__":
    main()
