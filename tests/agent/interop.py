# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Run with pyvsag[agent] installed and the agent_interop executable as argument."""

import os
import subprocess
import sys

import numpy as np
from pyvsag.agent import OSSConfig, PersonAgent

from oss_stub import bucket


def check_replay(requests):
    # Neither reader should fetch the retired first segment or scan the manifest.
    reads = [(key.split("/")[-2:], span) for method, key, span in requests if method == "GET"]
    assert reads[0][0][-1] == "manifest" and reads[0][1] == "bytes=-65"
    assert reads[1][0][0] == "snapshots" and reads[2][0][0] == "segments"
    assert all(parts[-1] != "events" for parts, _ in reads)


def main(executable):
    os.environ.update(OSS_ACCESS_KEY_ID="test-id", OSS_ACCESS_KEY_SECRET="test-secret",
                      OSS_SESSION_TOKEN="test-token", NO_PROXY="127.0.0.1")
    vectors = np.zeros((66, 67), dtype=np.float32)
    vectors[np.arange(66), np.arange(66)] = np.arange(66) + 0.25
    vectors[:, -1] = -0.5
    ids = [f"row-{i}" for i in range(64)] + ["python", "native"]
    texts = [f"绿茶 {i}" for i in range(64)] + ["增量", "收尾"]
    metadata = [{"state": {"labels": ["茶", True], "n": i}} for i in range(64)]
    metadata.extend([{"source": "python"}, {"source": "cpp"}])

    with bucket("test-token") as (endpoint, _, requests):
        location = OSSConfig("test-bucket", "cn-hangzhou", "interop", endpoint)
        subprocess.run([executable, endpoint, "write"], check=True, timeout=30)
        posts = [key for method, key, _ in requests if method == "POST"]
        assert len(posts) == 1 and posts[0].endswith("/events")
        reader = PersonAgent(oss=location)
        recovered = reader.list()
        assert [row["id"] for row in recovered] == ids[:64][::-1]
        requests.clear()
        # A changed vector, text, ID or nested field would produce another append.
        retry = reader.add_batch(vectors[:64], ids[:64], texts[:64], metadata[:64])
        assert retry == recovered[::-1]
        assert all(method != "POST" for method, _, _ in requests)

        assert reader.compact()
        python_row = reader.add(vectors[64], id=ids[64], text=texts[64], metadata=metadata[64])
        reader.wait_for_background(timeout=10)
        requests.clear()
        subprocess.run([executable, endpoint, "extend"], check=True, timeout=30)
        check_replay(requests)

        requests.clear()
        reopened = PersonAgent(oss=location)
        rows = reopened.list()
        check_replay(requests)
        assert rows[1:] == [python_row, *recovered]
        assert reopened.add_batch(vectors, ids, texts, metadata) == rows[::-1]
        assert all(method != "POST" for method, _, _ in requests)
        for i in (0, 23, 63, 64, 65):
            hit = reopened.search_vector(vectors[i], k=1)[0]
            assert hit["id"] == ids[i] and hit["score"] > 0.9999
        reopened.wait_for_background(timeout=10)


if __name__ == "__main__":
    main(sys.argv[1])
