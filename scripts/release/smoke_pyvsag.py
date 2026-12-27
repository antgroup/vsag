#!/usr/bin/env python3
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

"""Smoke test an installed pyvsag wheel by building a tiny index and querying it."""
import argparse
import json
import sys

DIM = 16
NUM_ELEMENTS = 200
TOP_K = 5
QUERY_COUNT = 10


def check_version(pyvsag, expected):
    """Return an error message unless pyvsag reports the pinned release version."""
    actual = getattr(pyvsag, '__version__', None)
    if expected is not None and actual is not None and actual != expected:
        return f'pyvsag version mismatch: installed {actual}, expected {expected}'
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version')
    args = parser.parse_args(argv)
    try:
        import numpy as np
        import pyvsag

        mismatch = check_version(pyvsag, args.version)
        if mismatch is not None:
            print(f'::error::{mismatch}', file=sys.stderr)
            return 1

        rng = np.random.default_rng(0)
        data = rng.random((NUM_ELEMENTS, DIM), dtype=np.float32)
        ids = np.arange(NUM_ELEMENTS, dtype=np.int64)
        index = pyvsag.Index('hgraph', json.dumps({
            'dtype': 'float32',
            'metric_type': 'l2',
            'dim': DIM,
            'index_param': {
                'base_quantization_type': 'fp32',
                'max_degree': 16,
                'ef_construction': 100,
            },
        }))
        index.build(vectors=data, ids=ids, num_elements=NUM_ELEMENTS, dim=DIM)
        parameters = json.dumps({'hgraph': {'ef_search': 100}})
        for i in range(QUERY_COUNT):
            found, _ = index.knn_search(vector=data[i], k=TOP_K, parameters=parameters)
            if int(found[0]) != i:
                raise AssertionError(f'query {i} returned {int(found[0])} as its nearest id')
    except Exception as error:  # surfaced as an annotation without a traceback
        print(f'::error::{error}', file=sys.stderr)
        return 1
    print('pyvsag smoke test passed')
    return 0


if __name__ == '__main__':
    sys.exit(main())
