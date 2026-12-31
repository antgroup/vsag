# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Run 'python 410_person_agent_recovery.py demo' with a fresh private OSS_PREFIX.

Set OSS_BUCKET, OSS_REGION, OSS_PREFIX, OSS_ACCESS_KEY_ID and OSS_ACCESS_KEY_SECRET.
OSS_ENDPOINT and OSS_SESSION_TOKEN are optional. The C++ 410 example uses the same data.
"""

import argparse
import os
import subprocess
import sys

from pyvsag.agent import OSSConfig, PersonAgent


def open_agent():
    for name in ("OSS_BUCKET", "OSS_REGION", "OSS_PREFIX"):
        if not os.getenv(name, "").strip():
            raise ValueError(f"Set {name} before running the demo")

    oss = OSSConfig(
        bucket=os.environ["OSS_BUCKET"],
        region=os.environ["OSS_REGION"],
        prefix=os.environ["OSS_PREFIX"].rstrip("/") + "/person-agent-demo",
        endpoint=os.getenv("OSS_ENDPOINT") or None,
    )
    # Seal every two changes. Two sealed segments trigger a background snapshot.
    return PersonAgent(oss=oss, model="demo-3d", segment_events=2, compact_after_segments=2)


def write_memories(agent):
    # Align each vector with its ID, original text and metadata. No embedding service is needed.
    drinks = agent.add_batch(
        vectors=[[0.9, 0.1, 0], [0, 1, 0]],
        ids=["tea", "coffee"],
        texts=["喜欢喝绿茶", "咖啡不加糖"],
        metadatas=[{"kind": "drink"}, {"kind": "drink"}],
    )
    foods = agent.add_batch(
        vectors=[[0, 0, 1], [0, 0.1, 0.9]],
        ids=["rice", "noodles"],
        texts=["午餐吃米饭", "晚餐吃面条"],
        metadatas=[{"kind": "food"}, {"kind": "food"}],
    )
    print(f"Confirmed {len(drinks) + len(foods)} rows in two batches", flush=True)

    # The batches are already durable. Wait only to place the last row after the snapshot.
    agent.wait_for_background(timeout=120)
    print("Background work finished. Adding one more row to the log.", flush=True)
    tail = agent.add([1, 0, 0], id="oolong", text="最近喜欢乌龙茶", metadata={"kind": "drink"})
    print(f"Confirmed log entry {tail['id']}", flush=True)


def recover_memories(agent):
    # First access loads the latest snapshot and replays the log after it.
    rows = agent.list()
    if [row["id"] for row in rows] != ["oolong", "noodles", "rice", "coffee", "tea"]:
        raise RuntimeError("Expected the five demo rows. Check OSS_PREFIX and run write first.")
    print(f"Recovered {len(rows)} rows")
    for row in rows:
        print(f"{row['id']} | {row['text']} | {row['metadata']}")

    # The first match comes from the log and the second from the snapshot.
    hits = agent.search_vector([1, 0, 0], k=2, where={"kind": "drink"})
    if [hit["id"] for hit in hits] != ["oolong", "tea"]:
        raise RuntimeError("Unexpected filtered search results")
    for hit in hits:
        print(f"Match {hit['id']} score={hit['score']:.6f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["demo", "write", "crash", "recover"],
        help="demo runs crash and recover in separate processes. write exits normally.",
    )
    if len(sys.argv) == 1:
        parser.print_help()
        return
    mode = parser.parse_args().mode
    if mode == "demo":
        for step in ("crash", "recover"):
            result = subprocess.run([sys.executable, __file__, step])
            if result.returncode:
                raise SystemExit(f"{step} failed with exit code {result.returncode}")
        return

    agent = open_agent()
    if mode == "recover":
        recover_memories(agent)
    else:
        write_memories(agent)
        if mode == "crash":
            # Demo only. Skip Python finalizers and any pending index upload.
            os._exit(0)
    agent.wait_for_background(timeout=120)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, OSError) as error:
        raise SystemExit(str(error)) from error
