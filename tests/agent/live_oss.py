# Copyright 2026 the vsag project
# SPDX-License-Identifier: Apache-2.0

"""Opt-in real OSS test. Run with the live_oss_writer executable and ossutil v2."""

import argparse
import base64
import hashlib
import json
import os
import re
import select
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

import numpy as np
from pyvsag.agent import OSSConfig, PersonAgent


SCOPE = hashlib.sha256(b'["default","default"]').hexdigest()
OBJECT = re.compile(r"(events|manifest|index\.vsag|snapshots/[0-9a-f]{64}|segments/[0-9a-f]{32})")


def location():
    env = os.environ
    return OSSConfig(env["OSS_BUCKET"], env["OSS_REGION"], env["OSS_PREFIX"], env.get("OSS_ENDPOINT"))


class Objects:
    """Use ossutil as an independent observer. Limit cleanup to this run's generated keys."""

    def __init__(self, *, object_pattern=OBJECT):
        self.object_pattern = object_pattern
        self.oss = location()
        if self.oss.endpoint and self.oss.endpoint.startswith("http://"):
            raise ValueError("Use an HTTPS endpoint for live OSS")
        self.prefix = f"{self.oss.prefix}/{SCOPE}/"
        self.options = ["-q", "--config-file", os.devnull, "--region", self.oss.region,
                        "--sign-version", os.getenv("OSS_SIGNATURE_VERSION") or "v4"]
        if self.oss.endpoint:
            self.options += ["--endpoint", self.oss.endpoint]

    def run(self, *args):
        proc = subprocess.run(["ossutil", *args, *self.options], capture_output=True, timeout=60)
        if proc.returncode:
            # Do not print authentication diagnostics or signed request headers.
            raise RuntimeError(f"ossutil {args[0]} failed with exit status {proc.returncode}")
        return proc.stdout

    def keys(self):
        page = json.loads(self.run("api", "list-objects-v2", "--bucket", self.oss.bucket,
                                   "--prefix", self.prefix, "--output-format", "json"))
        if page["Prefix"] != self.prefix or str(page["IsTruncated"]).lower() != "false":
            raise RuntimeError("Unexpected OSS listing")
        # ossutil's XML-to-JSON conversion unwraps a single Contents entry.
        entries = page.get("Contents") or []
        if isinstance(entries, dict):
            entries = [entries]
        objects = {}
        for item in entries:
            key = item["Key"]
            name = key.removeprefix(self.prefix)
            if not key.startswith(self.prefix) or not self.object_pattern.fullmatch(name):
                raise RuntimeError("Unexpected key in isolated test collection")
            objects[name] = (int(item["Size"]), item["ETag"])
        if len(objects) != int(page["KeyCount"]):
            raise RuntimeError("Incomplete OSS listing")
        return objects

    def get(self, name):
        return self.run("cat", f"oss://{self.oss.bucket}/{self.prefix}{name}")

    def cleanup(self):
        keys = self.keys()
        for name in keys:
            self.run("api", "delete-object", "--bucket", self.oss.bucket, "--key", self.prefix + name)
        if self.keys():
            raise RuntimeError("Live OSS test left objects behind")
        print(f"Cleanup verified, {len(keys)} objects removed", flush=True)


def batch(begin, end):
    ids = np.arange(begin, end)[:, None]
    dims = np.arange(64)
    vectors = ((17 * ids + 13 * dims + 7 * ids * dims) % 1031 + 1).astype(np.float32)
    return vectors, [f"r{i}" for i in range(begin, end)], [f"记忆-{i}" for i in range(begin, end)], [
        {"seq": i} for i in range(begin, end)
    ]


def expected(begin, end, timestamp):
    return [dict(id=f"r{i}", text=f"记忆-{i}", metadata={"seq": i}, created_at=timestamp,
                 updated_at=timestamp) for i in range(begin, end)]


def write(agent, begin, end):
    rows = agent.add_batch(*batch(begin, end))
    stamp = rows[0]["created_at"]
    assert stamp and rows == expected(begin, end, stamp)
    print("ACK", begin, end, stamp, flush=True)
    return rows


def open_agent():
    return PersonAgent(oss=location(), segment_events=64, compact_after_segments=2)


def python_writer(first):
    if not re.fullmatch(r"[0-9a-f]{32}", location().prefix.split("/")[-1]):
        raise RuntimeError("Missing isolated test prefix")
    agent = open_agent()
    if len(agent.list(limit=520)) != (0 if first else 519):
        raise RuntimeError("Unexpected starting collection")
    if first:
        write(agent, 0, 32)
    else:
        write(agent, 519, 576)
        write(agent, 576, 583)
    # Do not flush, close or wait for background indexing.
    os.kill(os.getpid(), signal.SIGKILL)


def crash(command, stage, receipts, count):
    # Keep receipts in the parent, outside the failure domain of both writers.
    with subprocess.Popen(command, stdout=subprocess.PIPE) as proc:
        output = b""
        try:
            deadline = time.monotonic() + 150
            while True:
                left = deadline - time.monotonic()
                if left <= 0 or not select.select([proc.stdout], [], [], left)[0]:
                    raise TimeoutError(f"Writer stalled at {stage}")
                data = os.read(proc.stdout.fileno(), 65536)
                if not data:
                    break
                output += data
                if f"READY {stage} {count}\n".encode() in output:
                    proc.kill()
                    break
            assert proc.wait(timeout=10) == -signal.SIGKILL, stage
        finally:
            if proc.poll() is None:
                proc.kill()
        if stage in ("before", "after"):
            assert f"READY {stage} {count}\n".encode() in output
        for begin, end, stamp in re.findall(rb"^ACK (\d+) (\d+) (\S+)$", output, re.MULTILINE):
            assert int(begin) == len(receipts) and int(end) > int(begin)
            receipts.extend(expected(int(begin), int(end), stamp.decode()))
        assert len(receipts) == count
        print(f"SIGKILL {stage}, {count} acknowledged rows", flush=True)


def verify(writer, objects, receipts, generation, checkpoint, segments):
    count = len(receipts)
    # A new process must fetch just the last 65 manifest bytes, one snapshot and its log chain.
    out = subprocess.check_output([writer, "verify"], timeout=120, text=True)
    assert f"VERIFY {count} 1 1 {segments} 0" in out.splitlines(), out
    keys = objects.keys()
    manifest = objects.get("manifest")
    assert len(manifest) == 65 * generation and manifest.endswith(b"\n")
    name = manifest[-65:-1].decode("ascii")
    assert re.fullmatch("[0-9a-f]{64}", name)
    data = objects.get("snapshots/" + name)
    assert hashlib.sha256(data).hexdigest() == name
    header, *rows = data.splitlines()
    meta = json.loads(header)
    assert meta["end"] == len(manifest) and meta["count"] == checkpoint == len(rows)
    assert meta["scope"] == SCOPE and meta["dim"] == 64
    vectors, ids, texts, metadata = batch(0, count)
    for i, row in enumerate(rows):
        item = json.loads(row)
        assert item["info"] == receipts[i]
        assert base64.b64decode(item["vector"], validate=True) == vectors[i].astype("<f4").tobytes()
    if checkpoint == count:
        assert objects.get("events") == b"compacted\n"
        assert keys["index.vsag"][0] > 0
        assert sum(k.startswith("segments/") for k in keys) == 1
        assert sum(k.startswith("snapshots/") for k in keys) == 1

    restored = open_agent()
    assert restored.list(limit=count + 1) == receipts[::-1]
    # Exact vector comparison is part of add_batch's idempotence check. Even a
    # vector-only change would get a new timestamp and change the active segment.
    assert restored.add_batch(vectors, ids, texts, metadata) == receipts
    current = objects.keys()
    for mapping in (keys, current):
        mapping.pop("index.vsag", None)
    assert keys == current, "Retry changed persisted data"
    for i in {0, checkpoint - 1, min(checkpoint, count - 1), count - 1}:
        hit = restored.search_vector(vectors[i], k=1)[0]
        assert hit["id"] == ids[i] and hit["score"] > 0.9999
    restored.wait_for_background(timeout=120)
    print(f"Recovered {count}/{count}, snapshot {checkpoint}, delta {count - checkpoint}, "
          f"GETs {2 + segments}, unchanged retry", flush=True)


def exercise(writer, objects):
    receipts = []
    crash([sys.executable, __file__, "--first"], "first", receipts, 32)
    # Before the first rotation the only recovery data is the events object.
    keys = objects.keys()
    assert set(keys) - {"index.vsag"} == {"events"}
    out = subprocess.check_output([writer, "verify"], timeout=120, text=True)
    assert "VERIFY 32 1 0 0 1" in out.splitlines(), out
    agent = open_agent()
    assert agent.list() == receipts[::-1]
    assert agent.add_batch(*batch(0, 32)) == receipts
    assert objects.keys()["events"] == keys["events"]
    print("Recovered 32/32 from events before the first snapshot, unchanged retry", flush=True)
    receipts.extend(write(agent, 32, 64))
    for start in range(64, 256, 64):
        receipts.extend(write(agent, start, start + 64))
        if len(receipts) % 128 == 0:
            agent.wait_for_background(timeout=120)
            verify(writer, objects, receipts, len(receipts) // 128, len(receipts), 1)
    del agent
    crash([writer, "before"], "before", receipts, 391)
    verify(writer, objects, receipts, 2, 256, 3)
    crash([writer, "after"], "after", receipts, 519)
    verify(writer, objects, receipts, 3, 512, 1)
    crash([sys.executable, __file__, "--tail"], "tail", receipts, 583)
    verify(writer, objects, receipts, 3, 512, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("writer", type=Path)
    args = parser.parse_args()
    if not __debug__:
        parser.error("Do not disable assertions")
    if not args.writer.is_file():
        parser.error("Build the live_oss_writer target first")
    for key in ("OSS_BUCKET", "OSS_REGION", "OSS_PREFIX", "OSS_ACCESS_KEY_ID", "OSS_ACCESS_KEY_SECRET"):
        if not os.getenv(key):
            parser.error(f"Set {key} before running the live test")
    run = uuid.uuid4().hex
    os.environ["OSS_PREFIX"] = location().prefix + "/" + run
    objects = Objects()
    if objects.keys():
        raise RuntimeError("Refusing to reuse a nonempty test prefix")
    print(f"Live OSS test run {run}", flush=True)
    try:
        exercise(args.writer.resolve(), objects)
    finally:
        objects.cleanup()


if __name__ == "__main__":
    if sys.argv[1:] in (["--first"], ["--tail"]):
        python_writer(sys.argv[1] == "--first")
    else:
        main()
