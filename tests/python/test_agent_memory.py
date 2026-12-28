# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Inject a faultable in-memory store via the custom-store C ABI for journal tests."""

import json
import multiprocessing
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from pyvsag._lib import ffi, lib
from pyvsag.agent import AgentInputError, OSSConfig, PersonAgent, WriteConflict
from pyvsag.agent import _native


class AppendConflict(Exception):
    pass


@contextmanager
def host_store(store):
    """Use the C ABI for host-provided storage only in these fault-injection tests."""
    forward = _native._callback

    @ffi.callback("vsag_agent_callback_fn", error=-1)
    def callback(context, operation, key, offset, data, length, reply, target):
        op = ffi.string(operation)
        if op in (b"embed", b"warning"):
            return forward(context, operation, key, offset, data, length, reply, target)
        key = ffi.string(key).decode()
        host = ffi.from_handle(context)
        host.local.in_callback = True
        try:
            if op == b"size":
                size = store.size(key)
                if size is None:
                    return 1
                reply(target, ffi.NULL, 0, size)
            elif op in (b"get", b"tail"):
                result = store.get(key, offset) if op == b"get" else store.tail(key, offset)
                if result is None:
                    return 1
                value, total = (result, 0) if op == b"get" else result
                reply(target, ffi.from_buffer(value), len(value), total)
            elif op == b"append":
                store.append(key, offset, ffi.buffer(data, length)[:])
            elif op == b"put":
                store.put(key, ffi.buffer(data, length)[:])
            elif op == b"delete":
                store.delete(key)
            else:
                raise AssertionError(op)
            return 0
        except AppendConflict:
            return 3
        except BaseException as exc:
            reply(target, ffi.NULL, 0, host.record_failure(exc))
            return -1
        finally:
            del host.local.in_callback

    with (
        patch.object(_native, "_callback", callback),
        patch.object(lib, "vsag_agent_create_oss", lib.vsag_agent_create),
    ):
        yield


class Store:
    def __init__(self):
        self.objects = {}
        self.reads = []

    def get(self, key, offset=0):
        self.reads.append((key, offset))
        return self.objects[key][offset:] if key in self.objects else None

    def tail(self, key, length):
        self.reads.append((key, -length))
        data = self.objects.get(key)
        if data is None:
            return None
        if length <= 0 or len(data) < length:
            raise OSError("Invalid tail range")
        return data[-length:], len(data)

    def size(self, key):
        return len(self.objects[key]) if key in self.objects else None

    def append(self, key, position, data):
        current = self.objects.get(key, b"")
        if len(current) != position:
            raise AppendConflict()
        self.objects[key] = current + data

    def put(self, key, data):
        self.objects[key] = data

    def delete(self, key):
        self.objects.pop(key, None)


@pytest.fixture
def store(monkeypatch):
    store = Store()
    factory = create
    # Drain even short-lived clients before pytest restores patched methods.
    with host_store(store), ExitStack() as pending:
        def tracked_create(*args, **kwargs):
            agent = factory(*args, **kwargs)
            pending.callback(agent.wait_for_background, timeout=10)
            return agent

        monkeypatch.setitem(globals(), "create", tracked_create)
        yield store


def create(embed=None, *, vector_only=False, **kwargs):
    oss = OSSConfig("agent-demo", "cn-hangzhou")
    if vector_only:
        return PersonAgent(oss=oss, **kwargs)
    vectors = {"绿茶": [1, 0], "tea": [0.9, 0.1], "coffee": [0, 1], "milk": [-1, 0]}
    return PersonAgent(embed if embed is not None else vectors.__getitem__, oss, **kwargs)


@contextmanager
def restored_index(store, **options):
    """A cold reader must load a matching native cache without replacing it."""
    reader = create(**options)
    store.reads.clear()
    with patch.object(store, "put", wraps=store.put) as put:
        yield reader
        reader.wait_for_background(timeout=10)
        assert sum(key.endswith("/index.vsag") for key, _ in store.reads) == 1
        put.assert_not_called()


@contextmanager
def pause_first_call(monkeypatch, target, method, matches):
    """Hold a maintenance operation while the test submits foreground work."""
    started, resume = Event(), Event()
    calls = []
    original = getattr(target, method)

    def intercept(*args, **kwargs):
        if matches(args[0]):
            calls.append(args[0])
            if len(calls) == 1:
                started.set()
                assert resume.wait(timeout=30), "test did not release maintenance operation"
        return original(*args, **kwargs)

    monkeypatch.setattr(target, method, intercept)
    with ThreadPoolExecutor(max_workers=2) as foreground:
        try:
            yield foreground, started, calls
        finally:
            resume.set()


def _write_until_killed(objects, published, ready):
    # The parent owns the bucket. Only the agent and its worker die in the crash.
    store = Store()
    store.objects = objects
    append = store.append
    blocked = Event()

    def stall_manifest(key, position, data):
        if not key.endswith("/manifest"):
            return append(key, position, data)
        if published:
            append(key, position, data)
        blocked.set()
        Event().wait()

    store.append = stall_manifest
    with host_store(store):
        writer = create(segment_events=4, compact_after_segments=1)
        writer.upsert("milk", id="one")
        writer.add([0, 1], id="obsolete")
        writer.add_batch([[0, 1], [1, 1]], ids=["two", "three"])
        assert blocked.wait(timeout=10)
        writer.add_batch([[-1, 0], [1, 0]], ids=["three", "one"],
                         metadatas=[None, {"version": 2}])
        assert writer.delete("obsolete")
        ready.send(writer.list())
        Event().wait()


def _blocked_shutdown():
    import atexit

    store = Store()
    blocked, release = Event(), Event()

    def upload(key, data):
        assert key.endswith("/index.vsag")
        blocked.set()
        assert release.wait(timeout=10)
        store.objects[key] = data
        print("index uploaded", flush=True)

    store.put = upload
    with host_store(store):
        writer = create(vector_only=True)
        writer.add([1, 0], id="one")
        assert blocked.wait(timeout=10)
        # Release the worker only once interpreter shutdown has begun.
        atexit.register(release.set)
        return writer


def test_interpreter_shutdown_drains_native_callbacks():
    # Keep the writer alive until interpreter exit. Its finalizer must join the
    # native thread while the Python callback and its context are still valid.
    script = (
        "import sys; sys.path.insert(0, sys.argv[1]); "
        "from test_agent_memory import _blocked_shutdown; writer = _blocked_shutdown()"
    )
    child = subprocess.run([sys.executable, "-c", script, str(Path(__file__).parent)],
                           timeout=30, capture_output=True, text=True)
    assert child.returncode == 0, child.stderr
    assert "index uploaded" in child.stdout, child.stderr


@pytest.mark.parametrize("published", [False, True])
def test_process_kill_during_publication_preserves_acknowledged_changes(store, published):
    ctx = multiprocessing.get_context("spawn")
    with ctx.Manager() as manager:
        objects = manager.dict()
        reader, writer = ctx.Pipe(duplex=False)
        process = ctx.Process(target=_write_until_killed, args=(objects, published, writer))
        process.start()
        writer.close()
        try:
            with reader:
                assert reader.poll(20)
                expected = reader.recv()
        finally:
            process.kill()
            process.join(timeout=10)
        assert not process.is_alive()
        store.objects = dict(objects)
    assert any(key.endswith("/manifest") for key in store.objects) is published
    assert [row["id"] for row in expected] == ["one", "three", "two"]
    assert expected[0]["metadata"] == {"version": 2}
    # The two acknowledged batches straddle the stalled checkpoint.
    restored = create(vector_only=True)
    assert restored.list() == expected
    assert restored.search_vector([1, 0]) == [
        dict(expected[0], score=1.0), dict(expected[2], score=0.0), dict(expected[1], score=-1.0),
    ]


def test_pending_snapshots_coalesce_without_blocking_reads_or_writes(store, monkeypatch):
    writer = create(segment_events=2, compact_after_segments=1)
    first = writer.upsert("milk", id="one")

    def write_more():
        # Three more sealed boundaries, then one event that must stay in the tail.
        assert writer.delete("two")
        changed = writer.upsert("coffee", id="one")
        writer.upsert("milk", id="temporary")
        writer.upsert("tea", id="temporary")
        assert writer.delete("temporary")
        other = writer.upsert("绿茶", id="other")
        tail = writer.upsert("milk", id="tail")
        return [tail, other, changed]

    with pause_first_call(monkeypatch, store, "put", lambda key: "/snapshots/" in key) as gate:
        pool, started, uploads = gate
        trigger = pool.submit(writer.upsert, "tea", id="two")
        assert started.wait(timeout=10)
        second = trigger.result(timeout=5)
        assert pool.submit(writer.list).result(timeout=5) == [second, first]
        assert pool.submit(writer.search, "milk", 1).result(timeout=5) == [dict(first, score=1.0)]
        with pytest.raises(TimeoutError):
            writer.wait_for_background(timeout=0)
        expected = pool.submit(write_more).result(timeout=5)
        assert pool.submit(writer.list).result(timeout=5) == expected
        # A cold client sees every acknowledged write before the first snapshot is published.
        assert create().list() == expected
        assert len(uploads) == 1

    writer.wait_for_background(timeout=10)
    assert len(uploads) == 2
    (manifest,) = (key for key in store.objects if key.endswith("/manifest"))
    assert store.size(manifest) == 2 * 65
    assert uploads[0] not in store.objects
    store.reads.clear()
    assert create().list() == expected
    assert store.reads[:2] == [(manifest, -65), (uploads[-1], 0)]
    assert len(store.reads) == 3  # Exactly one segment after the newest sealed boundary.
    # Another rotation must build on the published manifest and include the prior tail.
    last = writer.upsert("tea", id="last")
    writer.wait_for_background(timeout=10)
    assert store.size(manifest) == 3 * 65
    assert create().list() == [last, *expected]


def test_snapshot_view_is_immutable_during_verification(store, monkeypatch):
    writer = create(segment_events=2, compact_after_segments=1)
    old = writer.upsert("milk", id="one")
    # Pause after serialization, before publication. The delete belongs only in the tail.
    with pause_first_call(monkeypatch, store, "get", lambda key: "/snapshots/" in key) as gate:
        pool, started, reads = gate
        trigger = pool.submit(writer.upsert, "tea", id="two")
        assert started.wait(timeout=10)
        second = trigger.result(timeout=5)
        assert pool.submit(writer.delete, "one").result(timeout=5)
        assert pool.submit(writer.list).result(timeout=5) == [second]
    writer.wait_for_background(timeout=10)
    snapshot, = reads
    records = store.objects[snapshot].splitlines()[1:]
    assert [json.loads(row)["info"] for row in records] == [old, second]
    assert create().list() == [second]


@pytest.mark.parametrize("stage", ["put", "append", "delete"])
def test_manual_compaction_waits_without_locking_out_other_calls(store, monkeypatch, stage):
    writer = create(segment_events=2, compact_after_segments=10)
    writer.upsert("tea", id="one")
    second = writer.upsert("milk", id="two")
    assert writer.delete("one")
    paths = {"put": "/snapshots/", "append": "/manifest", "delete": "/segments/"}
    with pause_first_call(monkeypatch, store, stage, lambda key: paths[stage] in key) as gate:
        pool, started, _ = gate
        compacted = pool.submit(writer.compact)
        assert started.wait(timeout=10)
        assert not compacted.done()
        next_row = pool.submit(writer.upsert, "coffee", id="next").result(timeout=5)
        assert pool.submit(writer.list).result(timeout=5) == [next_row, second]
    assert compacted.result(timeout=5)
    assert create().list() == [next_row, second]


@pytest.mark.parametrize("stage", ["get", "put"])
def test_native_snapshot_does_not_block_search_or_updates(store, monkeypatch, stage):
    agent = create()
    old = agent.upsert("绿茶", id="one")
    with pause_first_call(monkeypatch, store, stage, lambda key: key.endswith("/index.vsag")) as gate:
        pool, started, _ = gate
        hits = pool.submit(agent.search, "绿茶")
        assert started.wait(timeout=10)
        if stage == "put":
            assert hits.result(timeout=5) == [dict(old, score=1.0)]
            assert pool.submit(agent.search, "绿茶").result(timeout=5) == hits.result()
        updated = pool.submit(agent.upsert, "coffee", id="one").result(timeout=5)
        assert pool.submit(agent.get, "one").result(timeout=5) == updated
    assert hits.result(timeout=5) == [dict(old, score=1.0)]
    agent.wait_for_background(timeout=10)
    # The late upload belongs to the old digest, so it cannot serve the new row.
    assert create().search("绿茶") == [dict(updated, score=0.0)]


def test_add_owns_vector_and_persists_native_index_before_first_search(store):
    agent = create(vector_only=True, model="external")
    vector = np.array([1, 0], dtype=np.float32)
    metadata = {"tags": ["green"]}
    info = agent.add(vector, metadata=metadata)
    assert info["id"] and info["text"] is None and "vector" not in info
    vector[:] = [0, 1]
    metadata["tags"].clear()
    info["metadata"].clear()
    stored = agent.get(info["id"])
    assert stored["metadata"] == {"tags": ["green"]}
    agent.wait_for_background(timeout=10)
    assert any(key.endswith("/index.vsag") for key in store.objects)
    original = store.objects.copy()
    assert agent.add([1, 0], id=stored["id"], metadata=stored["metadata"]) == stored
    agent.wait_for_background(timeout=10)
    assert store.objects == original

    # Sealing a partial segment changes the journal digest but not the vectors.
    assert agent.compact()
    agent.wait_for_background(timeout=10)
    with restored_index(store, vector_only=True, model="external") as restored:
        assert restored.list() == [stored]
        assert restored.search_vector([1, 0]) == [dict(stored, score=1.0)]
    with pytest.raises(RuntimeError, match="model"):
        create(vector_only=True, model="other").list()


def test_direct_and_embedded_vectors_share_search_updates_and_filters(store):
    embed = Mock(return_value=[1, 0])
    agent = create(embed)
    opts = {"id": "direct", "text": "coffee", "metadata": {"tag": "dark"}}
    old = agent.add([0, 1], **opts)
    assert agent.search_vector([0, 1]) == [dict(old, score=1.0)]
    changed = agent.add([-1, 0], **opts)
    assert changed["created_at"] == old["created_at"] and changed["text"] == "coffee"
    embed.assert_not_called()
    tea = agent.upsert("tea")
    expected = [dict(tea, score=1.0), dict(changed, score=-1.0)]
    assert agent.search("绿茶") == expected
    assert embed.call_count == 2
    restored = create(vector_only=True)
    assert restored.search_vector([1, 0]) == expected
    assert restored.search_vector([1, 0], k=1, where={"tag": "dark"}) == expected[1:]
    with pytest.raises(AgentInputError):
        restored.upsert("milk")
    with pytest.raises(AgentInputError):
        restored.search("tea")


def test_batch_uses_one_append_and_one_index_job_even_on_retry(store):
    agent = create(Mock(side_effect=AssertionError("unexpected embedding")))
    vectors = np.array([[1, 0], [0, 1], [-1, 0]], dtype=np.float32)
    cols = {"ids": ["a", "b", "c"], "texts": [None, "绿茶", None],
            "metadatas": [{"notes": ["a\nb"]}, None, {}]}
    with (
        patch.object(store, "append", wraps=store.append) as append,
        patch.object(store, "size", wraps=store.size) as head,
        patch.object(store, "put", wraps=store.put) as put,
    ):
        rows = agent.add(vectors, **cols)
        vectors[:] = 0
        agent.wait_for_background(timeout=10)  # A duplicate job cannot coalesce into the first.
        assert agent.add_batch([[1, 0], [0, 1], [-1, 0]], **cols) == rows
        agent.wait_for_background(timeout=10)
        append.assert_called_once()
        head.assert_called_once()  # One warm refresh on retry, never one per row.
        put.assert_called_once()
        assert put.call_args.args[0].endswith("/index.vsag")
    assert [row["id"] for row in rows] == cols["ids"]
    assert [row["text"] for row in rows] == cols["texts"]
    assert [row["metadata"] for row in rows] == [cols["metadatas"][0], {}, {}]
    key, offset, data = append.call_args.args
    assert key.endswith("/events") and offset == 0
    events = [json.loads(line.split(b" ", 1)[1]) for line in data.splitlines()]
    assert [(e["v"], e["op"], e["id"]) for e in events] == [
        (1, "upsert", item) for item in cols["ids"]
    ]
    assert create(vector_only=True).list() == rows[::-1]


def test_batch_generates_ids_and_rejects_mixed_fields(store):
    agent = create(vector_only=True)
    matrix = [[1, 0], [0, 1]]
    with pytest.raises(AgentInputError):
        agent.add(matrix, ids=["a", "b"], text="ambiguous")
    assert not store.objects
    rows = agent.add(matrix) + agent.add(np.array(matrix)) + agent.add_batch(matrix)
    assert len({row["id"] for row in rows}) == 6
    assert all(row["text"] is None and row["metadata"] == {} for row in rows)
    assert create(vector_only=True).list() == rows[::-1]


def test_batch_rollover_counts_changed_rows_and_never_splits_a_batch(store):
    agent = create(vector_only=True, segment_events=5)
    with patch.object(store, "append", wraps=store.append) as append:
        first, old = agent.add_batch([[1, 0], [0, 1]], ids=["a", "b"])
        same, updated, new = agent.add_batch([[1, 0], [-1, 0], [0, -1]], ids=["a", "b", "c"])
        assert same == first and updated["created_at"] == old["created_at"]
        assert append.call_count == 2  # Only four changes, no seal yet.
        tail = agent.add_batch([[1, 1], [1, -1]], ids=["d", "e"])
    agent.wait_for_background(timeout=10)
    data = [call.args[2] for call in append.call_args_list if call.args[0].endswith("/events")]
    assert [part.count(b"\n") for part in data] == [2, 2, 2, 1]
    assert json.loads(data[-1].split(b" ", 1)[1])["op"] == "seal"
    assert create(vector_only=True).list() == [*tail[::-1], new, updated, first]


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("vectors, columns", [
    ([], {}), ([1, 0], {}), ([[1, 0], [0]], {}), ([[1, 0], [0, 0]], {}),
    ([[1, 0], [np.nan, 1]], {}), ([[1, 0, 0], [0, 0, 1]], {}),
    (np.array([[1., 0.], [0., 1e100]]), {}),
    ([[1, 0], [0, 1]], {"ids": ["a", "a"]}),
    ([[1, 0], [0, 1]], {"ids": ["a"]}),
    ([[1, 0], [0, 1]], {"ids": "ab"}),
    ([[1, 0], [0, 1]], {"ids": ["a", "../b"]}),
    ([[1, 0], [0, 1]], {"texts": ["tea", " "]}),
    ([[1, 0], [0, 1]], {"texts": ["tea"]}),
    ([[1, 0], [0, 1]], {"metadatas": [None, {"bad": np.inf}]}),
    ([[1, 0], [0, 1]], {"metadatas": [None]}),
])
def test_invalid_batch_never_commits_a_prefix(store, vectors, columns):
    first = create().upsert("milk", id="a")
    original = store.objects.copy()
    agent = create(vector_only=True)
    with pytest.raises(AgentInputError):
        agent.add_batch(vectors, **columns)
    assert agent.list() == [first] and store.objects == original


@pytest.mark.parametrize("search_during_upload", [False, True])
def test_add_during_background_upload(store, monkeypatch, search_during_upload):
    agent = create(vector_only=True)
    with pause_first_call(monkeypatch, store, "put", lambda key: key.endswith("/index.vsag")) as gate:
        pool, started, uploads = gate
        first = pool.submit(agent.add, [1, 0], id="first")
        assert started.wait(timeout=10)
        old = first.result(timeout=5)
        new, other = pool.submit(agent.add_batch, [[0, 1], [-1, 0]]).result(timeout=5)
        assert new["id"] and other["id"] and new["id"] != other["id"]
        assert create(vector_only=True).list() == [other, new, old]
        hits = [dict(new, score=1.0)]
        if search_during_upload:
            assert pool.submit(agent.search_vector, [0, 1], 1).result(timeout=5) == hits
    agent.wait_for_background(timeout=10)
    assert len(uploads) == 2
    # The old upload must not replace the cache for the newer journal digest.
    with restored_index(store, vector_only=True) as restored:
        assert restored.search_vector([0, 1], 1) == hits
        assert restored.search_vector([-1, 0], 1) == [dict(other, score=1.0)]


def test_incremental_index_reuses_only_an_unchanged_prefix(store, monkeypatch):
    agent = create(vector_only=True)
    first = agent.add([1, 0], id="first")
    agent.wait_for_background(timeout=10)
    # Append again while the worker is persisting the first index extension.
    with pause_first_call(monkeypatch, store, "put", lambda key: key.endswith("/index.vsag")) as gate:
        pool, started, uploads = gate
        second = pool.submit(agent.add, [0, 1], id="second").result(timeout=5)
        assert started.wait(timeout=10)
        third = pool.submit(agent.add, [-1, 0], id="third").result(timeout=5)
    agent.wait_for_background(timeout=10)
    assert len(uploads) == 2
    with restored_index(store, vector_only=True) as restored:
        assert restored.search_vector([1, 0], 1) == [dict(first, score=1.0)]
        assert restored.search_vector([0, 1], 1) == [dict(second, score=1.0)]
        assert restored.search_vector([-1, 0], 1) == [dict(third, score=1.0)]

    changed = agent.add([0, -1], id="first")
    agent.wait_for_background(timeout=10)
    assert agent.search_vector([0, -1], 1) == [dict(changed, score=1.0)]
    external = create().upsert("绿茶", id="second")
    fourth = agent.add([0, 1], id="fourth")
    agent.wait_for_background(timeout=10)
    with restored_index(store, vector_only=True) as restored:
        for vector, expected in [([1, 0], external), ([0, 1], fourth), ([-1, 0], third), ([0, -1], changed)]:
            assert restored.search_vector(vector, 1) == [dict(expected, score=1.0)]


def test_cold_start_and_native_snapshot_recovery(store):
    agent = create()
    assert agent.search("empty") == []
    assert agent.get("missing") is None
    assert agent.list() == [] and not agent.delete("missing")
    assert store.objects == {}
    first = agent.upsert("绿茶", metadata={"topic": "饮料", "notes": ["\n", None]})
    second = agent.upsert("coffee", id="coffee")
    assert first["id"] and second["id"] == "coffee"
    # No search, flush or close is required to make a write durable.
    embed = Mock(return_value=[1, 0])
    restarted = create(embed)
    assert restarted.get(first["id"]) == first
    assert restarted.list() == [second, first]
    assert restarted.list(offset=1, limit=1) == [first]
    assert restarted.list(offset=2) == []
    embed.assert_not_called()
    assert restarted.search("tea") == [dict(first, score=1.0), dict(second, score=0.0)]
    embed.assert_called_once_with("tea")
    restarted.wait_for_background(timeout=10)
    with restored_index(store) as restored:
        assert restored.search("coffee", 1) == [dict(second, score=1.0)]


def test_restart_reads_only_latest_snapshot_and_subsequent_segments(store):
    writer = create(segment_events=2, compact_after_segments=2)
    first = writer.upsert("绿茶", id="keep", metadata={"tags": ["偏好", "饮料"]})
    writer.upsert("coffee", id="obsolete")
    writer.upsert("milk", id="change")
    writer.upsert("tea", id="remove")
    writer.wait_for_background(timeout=10)
    (previous,) = (key for key in store.objects if "/snapshots/" in key)
    (retired,) = (key for key in store.objects if "/segments/" in key)

    assert writer.delete("obsolete")
    writer.upsert("milk", id="temporary")
    second = writer.upsert("tea", id="second")
    assert writer.delete("temporary")
    writer.wait_for_background(timeout=10)
    assert previous not in store.objects and retired not in store.objects
    (latest,) = (key for key in store.objects if "/snapshots/" in key)
    (manifest,) = (key for key in store.objects if key.endswith("/manifest"))
    assert store.size(manifest) == 2 * 65

    # Leave one sealed segment and a partial active segment after the second snapshot.
    changed = writer.upsert("coffee", id="change")
    assert writer.delete("remove")
    third = writer.upsert("milk", id="third")
    deltas = {key for key in store.objects if "/segments/" in key}
    assert len(deltas) == 2

    store.reads.clear()
    embed = Mock(return_value=[1, 0])
    restored = create(embed)
    assert restored.list() == [third, changed, second, first]
    assert store.reads[:2] == [(manifest, -65), (latest, 0)]
    assert len(store.reads) == 4
    assert {key for key, _ in store.reads[2:]} == deltas
    assert restored.get("keep") == first
    assert restored.get("obsolete") is None and restored.get("remove") is None
    embed.assert_not_called()
    assert restored.search("tea", k=1) == [dict(first, score=1.0)]
    embed.assert_called_once_with("tea")


def test_rollover_and_compaction_counters_survive_short_lived_writers(store):
    options = {"segment_events": 2, "compact_after_segments": 2}
    expected = []
    for i in range(4):
        writer = create(**options)
        assert writer.list() == expected
        assert not any("/snapshots/" in key for key in store.objects)
        expected.insert(0, writer.upsert("milk", id=str(i)))
        writer.wait_for_background(timeout=10)
    assert any("/snapshots/" in key for key in store.objects)
    assert create().list() == expected


def test_byte_rollover_preserves_empty_collection_model_and_dimension(store):
    writer = create(segment_bytes=1, compact_after_segments=2)
    writer.upsert("coffee", id="one")
    assert writer.delete("one")
    writer.wait_for_background(timeout=10)
    assert any("/snapshots/" in key for key in store.objects)
    assert create().list() == []
    with pytest.raises(RuntimeError, match="model"):
        create(model="other").list()
    with pytest.raises(ValueError, match="dimension"):
        create(lambda text: [1, 2, 3]).upsert("milk")
    added = create().upsert("绿茶", id="one")
    assert create().list() == [added]


def test_warm_reader_catches_up_across_multiple_compactions(store):
    writer = create(segment_events=2, compact_after_segments=2)
    reader = create()
    writer.upsert("milk", id="stale")
    assert reader.search("milk", 1)[0]["id"] == "stale"
    assert writer.delete("stale")
    for i in range(7):
        latest = writer.upsert("coffee", id="item", metadata={"revision": i})
        writer.wait_for_background(timeout=10)
    assert reader.list() == [latest]
    assert reader.search("coffee", 1) == [dict(latest, score=1.0)]
    added = reader.upsert("绿茶", id="new")
    assert writer.list() == [added, latest]


@pytest.mark.parametrize("options", [
    {"segment_bytes": -1}, {"segment_events": 0}, {"compact_after_segments": True},
])
def test_log_limits_are_positive_integers(store, options):
    with pytest.raises(AgentInputError):
        create(**options)


def test_compact_existing_v1_journal_without_reembedding(store):
    import hashlib

    # Original on-disk format, independent of the current writer.
    scope = hashlib.sha256(b'["default","default"]').hexdigest()
    info = {"id": "one", "text": "tea", "metadata": {}, "created_at": "t1", "updated_at": "t1"}
    event = {"v": 1, "model": "default", "id": "one", "op": "upsert",
             "info": info, "vector": "AACAPwAAAAA="}
    payload = json.dumps(event).encode()
    checksum = hashlib.sha256(bytes.fromhex(scope) + payload).hexdigest().encode()
    store.objects[scope + "/events"] = checksum + b" " + payload + b"\n"
    embed = Mock(side_effect=AssertionError("unexpected embedding"))
    agent = create(embed)
    assert agent.compact()
    assert not agent.compact()
    assert create(embed).get("one") == info
    assert create().search("绿茶")[0]["score"] == 1.0
    embed.assert_not_called()


def test_python_calls_native_agent_for_writes_recovery_and_search(store):
    # Spy on the ABI itself. Each method must enter C++ even when the process
    # has already seen the same collection through a different client.
    with (
        patch.object(lib, "vsag_agent_create_oss", wraps=lib.vsag_agent_create_oss) as opened,
        patch.object(lib, "vsag_agent_call", wraps=lib.vsag_agent_call) as dispatched,
    ):
        def native(method, *args, **kwargs):
            before = dispatched.call_count
            result = method(*args, **kwargs)
            assert dispatched.call_count == before + 1
            return result

        writer = create()
        tea = native(writer.upsert, "绿茶", id="tea")
        a, b = native(writer.add_batch, [[0, 1], [-1, 0]], ids=["a", "b"],
                      texts=[None, "a\0b"], metadatas=[{"nested": ["a\0b", True]}, None])
        assert native(writer.compact)
        c = native(writer.add, [0, -1], id="c")
        assert native(writer.delete, "tea")
        writer.wait_for_background(timeout=10)
        reader = create()
        assert native(reader.list) == [c, b, a]
        assert opened.call_count == 2
        assert native(reader.get, tea["id"]) is None
        assert native(reader.search, "coffee", 1) == [dict(a, score=1.0)]
        assert native(reader.search_vector, [-1, 0], 1) == [dict(b, score=1.0)]
        assert a["metadata"]["nested"] == ["a\0b", True] and b["text"] == "a\0b"


def test_restore_python_written_snapshot_and_delta(store):
    # Frozen OSS objects from pyvsag 1.2.0.dev342, before recovery moved into C++.
    scope = "4b64bd60be4d7b5f6d344f98c749f7405e1712bc5021b8fb781f854d1914ff6c"
    name = "5642572c2866e458abcc5f415c4321238aa3195f269e6a3d217d904f51ac5054"
    digest = "d8ebd5e8b8115600ffd28921d09a2de5d3ae3c238168bd074a6d88f180b9077b"
    segment = "59702fc265bc4a74bdfe45e53b41b289"
    store.objects[scope + "/events"] = b"compacted\n"
    store.objects[scope + "/manifest"] = (name + "\n").encode()
    store.objects[scope + "/snapshots/" + name] = (
        f'{{"v":1,"scope":"{scope}","model":"default","dim":2,"digest":"{digest}",'
        f'"count":1,"end":65,"next":"{segment}"}}\n'
        '{"info":{"id":"old","text":"绿茶","metadata":{"v":1},'
        '"created_at":"2026-12-28T02:32:43.516799+00:00","updated_at":"2026-12-28T02:32:43.516799+00:00"},'
        '"vector":"AACAPwAAAAA="}\n'
    ).encode()
    store.objects[scope + "/segments/" + segment] = (
        f'VSAGLOG2 {digest}\n'
        'f0131f16df19c204fd7d7abbbe39938f55413ea5df44609b5f37ac4fd2f91474 '
        '{"v":1,"model":"default","id":"tail","op":"upsert","info":{"id":"tail","text":null,'
        '"metadata":{"a":[true,null]},"created_at":"2026-12-28T02:32:43.548727+00:00",'
        '"updated_at":"2026-12-28T02:32:43.548727+00:00"},"vector":"AAAAAAAAgD8="}\n'
    ).encode()
    reader = create(vector_only=True)
    tail, old = reader.list()
    assert store.reads == [(scope + "/manifest", -65), (scope + "/snapshots/" + name, 0),
                           (scope + "/segments/" + segment, 0)]
    with patch.object(store, "append", wraps=store.append) as append:
        assert reader.add_batch([[1, 0], [0, 1]], ids=["old", "tail"], texts=["绿茶", None],
                                metadatas=[{"v": 1}, {"a": [True, None]}]) == [old, tail]
        append.assert_not_called()
    assert reader.compact()
    new = reader.add([0, -1], id="native")
    reader.wait_for_background(timeout=10)
    restarted = create(vector_only=True)
    assert restarted.list() == [new, tail, old]
    assert restarted.search_vector([1, 0], 1) == [dict(old, score=1.0)]


@pytest.mark.parametrize("failure", ["upload", "verify", "publish"])
def test_failed_compaction_preserves_last_valid_recovery_path(store, monkeypatch, failure):
    agent = create(segment_events=1, compact_after_segments=1)
    first = agent.upsert("tea", id="one")
    agent.wait_for_background(timeout=10)
    before = store.objects.copy()
    put, append = store.put, store.append

    def fail_upload(key, data):
        if failure == "upload":
            raise OSError("offline")
        put(key, data[:-1] if failure == "verify" else data)

    def fail_manifest(key, position, data):
        if key.endswith("/manifest") and failure == "publish":
            raise OSError("offline")
        append(key, position, data)

    with monkeypatch.context() as patch:
        patch.setattr(store, "put", fail_upload)
        patch.setattr(store, "append", fail_manifest)
        with pytest.warns(RuntimeWarning, match="OSS memory snapshot"):
            second = agent.upsert("coffee", id="two")
            with pytest.raises(RuntimeError, match="OSS memory snapshot"):
                agent.wait_for_background(timeout=10)
    for key, data in before.items():
        assert store.objects[key].startswith(data)
    restored = create()
    assert restored.list() == [second, first]
    assert agent.compact()
    assert create().list() == [second, first]


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_failed_rotation_does_not_fail_committed_write_under_werror(store, monkeypatch, caplog):
    writer = create(segment_events=1)
    append = store.append

    def unavailable(key, position, data):
        if "/segments/" in key:
            raise OSError("offline")
        append(key, position, data)

    monkeypatch.setattr(store, "append", unavailable)
    row = writer.upsert("milk", id="one")
    assert "maintenance deferred" in caplog.text
    assert create().get("one") == row


def test_lost_seal_ack_cannot_delete_a_published_successor(store, monkeypatch):
    a, b = create(segment_events=1, compact_after_segments=1), create()
    append = store.append

    def lose_ack(key, position, data):
        append(key, position, data)
        if b'"op":"seal"' in data:
            monkeypatch.setattr(store, "append", append)
            assert b.compact()
            b.upsert("coffee", id="two")
            # The SDK retries after the previous segment has already been reclaimed.
            append(key, position, data)

    monkeypatch.setattr(store, "append", lose_ack)
    with pytest.warns(RuntimeWarning, match="maintenance deferred"):
        a.upsert("tea", id="one")
    assert [row["id"] for row in create().list()] == ["two", "one"]
    assert a.list() == b.list()


def test_competing_publishers_cannot_regress_manifest(store, monkeypatch):
    a, b = create(), create()
    a.upsert("tea", id="one")
    append = store.append

    def race(key, position, data):
        if key.endswith("/manifest"):
            monkeypatch.setattr(store, "append", append)
            b.upsert("milk", id="two")
            assert b.compact()
        append(key, position, data)

    monkeypatch.setattr(store, "append", race)
    with pytest.raises(WriteConflict):
        a.compact()
    assert [row["id"] for row in create().list()] == ["two", "one"]
    assert a.list() == b.list()
    assert sum("/snapshots/" in key for key in store.objects) == 1


def test_late_automatic_publisher_follows_newer_manifest_and_keeps_tail(store, monkeypatch):
    writer = create(segment_events=2, compact_after_segments=1)
    other = create()
    old = writer.upsert("milk", id="one")
    with pause_first_call(monkeypatch, store, "put", lambda key: "/snapshots/" in key) as gate:
        _, started, _ = gate
        second = writer.upsert("tea", id="two")
        assert started.wait(timeout=10)
        assert other.delete("one")
        assert other.compact()
        third = writer.upsert("coffee", id="three")
    writer.wait_for_background(timeout=10)
    assert writer.list() == [third, second] == create().list()
    assert writer.get(old["id"]) is None
    assert writer.compact()
    assert create().list() == [third, second]


@pytest.mark.parametrize("line", [b"?" * 65, b"0" * 64 + b"\n"])
def test_inconsistent_ack_check_never_deletes_live_snapshot(store, monkeypatch, line):
    writer = create()
    saved = writer.upsert("tea", id="one")
    append = store.append

    def lose_ack(key, position, data):
        append(key, position, data)
        if key.endswith("/manifest"):
            patch.setattr(store, "tail", lambda *args: (line, 65))
            raise TimeoutError()

    with monkeypatch.context() as patch:
        patch.setattr(store, "append", lose_ack)
        with pytest.raises(RuntimeError, match="manifest"):
            writer.compact()
    assert create().list() == [saved]


def test_lost_ack_after_second_publisher_retires_only_original_prefix(store, monkeypatch):
    writer, other = create(segment_events=1), create()
    first = writer.upsert("tea", id="one")
    second = writer.upsert("milk", id="two")
    append = store.append
    tail = []

    def advance_manifest(key, position, data):
        append(key, position, data)
        if key.endswith("/manifest"):
            monkeypatch.setattr(store, "append", append)
            assert other.delete("one")
            assert other.compact()
            tail.append(other.upsert("coffee", id="three"))
            raise TimeoutError()

    monkeypatch.setattr(store, "append", advance_manifest)
    assert writer.compact()
    assert create().list() == [tail[0], second] == writer.list()
    assert writer.get(first["id"]) is None
    assert sum("/segments/" in key for key in store.objects) == 1
    assert sum("/snapshots/" in key for key in store.objects) == 1
    assert next(data for key, data in store.objects.items() if key.endswith("/events")) == b"compacted\n"


def test_cleanup_failure_and_lost_manifest_ack_are_recoverable(store, monkeypatch):
    agent = create(segment_events=1, compact_after_segments=2)
    first = agent.upsert("tea", id="one")
    append = store.append

    def lose_ack(key, position, data):
        append(key, position, data)
        if key.endswith("/manifest"):
            raise TimeoutError()

    monkeypatch.setattr(store, "append", lose_ack)
    monkeypatch.setattr(store, "delete", Mock(side_effect=PermissionError()))
    with pytest.warns(RuntimeWarning, match="retire"):
        second = agent.upsert("milk", id="two")
        agent.wait_for_background(timeout=10)
    store.reads.clear()
    assert create().list() == [second, first]
    assert len(store.reads) == 3


@pytest.mark.parametrize("part", ["manifest", "snapshot", "segment"])
def test_broken_recovery_chain_never_reinitializes(store, part):
    agent = create(segment_events=1, compact_after_segments=1)
    agent.upsert("tea", id="one")
    agent.wait_for_background(timeout=10)
    key, = (key for key in store.objects if f"/{part}" in key)
    if part == "snapshot":
        store.objects[key] = store.objects[key][:-1]
    else:
        del store.objects[key]
    before = store.objects.copy()
    with pytest.raises(RuntimeError, match="journal|snapshot"):
        create().upsert("milk")
    assert store.objects == before


def test_compaction_between_manifest_and_snapshot_read(store, monkeypatch):
    writer = create(segment_events=1, compact_after_segments=1)
    writer.upsert("milk", id="one")
    writer.wait_for_background(timeout=10)
    get = store.get

    def retire_during_read(key, offset=0):
        if "/snapshots/" in key:
            monkeypatch.setattr(store, "get", get)
            writer.upsert("tea", id="one")
            writer.wait_for_background(timeout=10)
        return get(key, offset)

    monkeypatch.setattr(store, "get", retire_during_read)
    assert create().get("one")["text"] == "tea"


def test_upsert_is_detached_idempotent_and_ordered(store):
    vector = np.array([1, 0], dtype=np.float32)
    embed = Mock(return_value=vector)
    agent = create(embed)
    metadata = {"a": [1]}
    record = agent.upsert("绿茶", id="A", metadata=metadata)
    metadata["a"].append(2)
    record["metadata"].clear()
    vector[:] = [0, 1]
    stored = agent.get("A")
    assert stored["metadata"] == {"a": [1]}
    original = store.objects.copy()
    assert agent.upsert("绿茶", id="A", metadata=stored["metadata"]) == stored
    assert store.objects == original
    agent.upsert("绿茶", id="A", metadata={"a": 2})
    embed.assert_called_once()
    agent.upsert("coffee", id="B")
    assert agent.search("coffee", 1)[0]["id"] == "B"
    changed = agent.upsert("coffee", id="A")
    assert changed["created_at"] == stored["created_at"]
    assert changed["metadata"] == {}
    assert create().list()[0] == changed
    hits = agent.search("coffee")
    hits[0]["metadata"]["modified"] = True
    assert all(row["metadata"] == {} for row in agent.list())


def test_filter_applies_before_top_k_and_deletion_survives_restart(store):
    agent = create()
    agent.upsert("绿茶", id="one", metadata={"tag": None})
    agent.upsert("coffee", id="two")
    milk = agent.upsert("milk", id="three", metadata={"tag": "cold"})
    assert agent.search("绿茶", 1, where={"tag": "cold"}) == [dict(milk, score=-1.0)]
    assert len(agent.search("coffee", where={"tag": None})) == 1
    assert agent.search("tea", where={"tag": "none"}) == []
    assert agent.delete("one") and not agent.delete("one")
    assert create().get("one") is None
    assert agent.search("绿茶", 1)[0]["id"] == "two"
    assert agent.delete("two") and agent.delete("three")
    assert create().search("empty") == []
    assert create().upsert("绿茶", id="one")["id"] == "one"


def test_json_types_survive_updates_and_filtering(store):
    agent = create()
    agent.upsert("tea", id="one", metadata={"tag": True})
    agent.upsert("tea", id="one", metadata={"tag": 1})
    assert type(create().get("one")["metadata"]["tag"]) is int
    assert not agent.search("tea", where={"tag": True})


def test_large_integer_metadata_survives_replay_compaction_and_filters(store):
    value = 2**100 + 1
    metadata = {"key": value, "nested": [-value, str(value), {"number": 1.25e100}]}
    writer = create()
    first = writer.upsert("tea", id="large", metadata=metadata)
    assert first["metadata"] == metadata
    reader = create()
    assert reader.get("large") == first
    assert reader.compact()
    restarted = create()
    assert restarted.get("large") == first
    assert restarted.search("tea", where={"key": value + 1}) == []
    assert restarted.search("tea", where={"key": str(value)}) == []
    assert restarted.search("tea", where=metadata)[0]["metadata"] == metadata


def test_compact_preserves_worker_exception_for_caller(store):
    agent = create()
    row = agent.upsert("tea")
    failure = OSError("test upload failure")
    with patch.object(store, "put", side_effect=failure):
        with pytest.raises(OSError) as caught:
            agent.compact()
    assert caught.value is failure
    assert agent.compact()
    assert create().list() == [row]


def test_background_callback_cannot_wait_on_itself(store):
    writer = create(vector_only=True)
    original = store.put
    observed = []

    def save(key, data):
        with pytest.raises(RuntimeError, match="reenter"):
            writer.wait_for_background(timeout=0)
        observed.append(key)
        original(key, data)

    with patch.object(store, "put", save):
        writer.add([1, 0])
        writer.wait_for_background(timeout=10)
    assert len(observed) == 1


def test_provider_exception_survives_native_callback(store):
    class ProviderError(RuntimeError):
        pass

    failure = ProviderError("embedding unavailable")
    provider = Mock(side_effect=[failure, [1, 0], failure, [1, 0]])
    agent = create(provider)
    with pytest.raises(ProviderError) as caught:
        agent.upsert("tea", id="one")
    assert caught.value is failure
    assert not store.objects
    row = agent.upsert("tea", id="one")
    with pytest.raises(ProviderError) as caught:
        agent.search("tea")
    assert caught.value is failure
    assert agent.search("tea") == [dict(row, score=1.0)]


def test_scope_isolation_and_model_guard(store):
    a = create(user_id="a/b", agent_id="c")
    b = create(user_id="a", agent_id="b/c")
    c = create(user_id="a/b", agent_id="d")
    a.upsert("绿茶", id="x")
    b.upsert("milk", id="x")
    assert c.get("x") is None
    assert b.search("绿茶")[0]["text"] == "milk"
    assert a.search("绿茶")[0]["text"] == "绿茶"
    a.wait_for_background(timeout=10)
    b.wait_for_background(timeout=10)
    assert all("a/b" not in key for key in store.objects)
    with pytest.raises(RuntimeError, match="model"):
        create(user_id="a/b", agent_id="c", model="other").upsert("tea")


def test_increments_and_concurrent_writes(store, monkeypatch):
    a, b = create(), create()
    a.upsert("绿茶", id="one")
    assert b.search("绿茶")[0]["id"] == "one"
    b.wait_for_background(timeout=10)
    key = next(key for key in store.objects if key.endswith("/events"))
    size = store.size(key)
    a.upsert("coffee", id="one")
    assert b.search("绿茶")[0]["score"] == 0.0
    assert (key, size) in store.reads
    append = store.append

    def race(key, position, data):
        monkeypatch.setattr(store, "append", append)
        a.upsert("milk", id="two")
        append(key, position, data)

    monkeypatch.setattr(store, "append", race)
    with pytest.raises(WriteConflict):
        b.delete("one")
    assert [row["id"] for row in b.list()] == ["two", "one"]
    assert b.delete("one")
    assert a.get("one") is None


def test_lost_append_ack_and_failed_write(store, monkeypatch):
    agent = create()
    agent.upsert("coffee", id="one")
    append = store.append

    def duplicate(*args):
        append(*args)
        append(*args)

    monkeypatch.setattr(store, "append", duplicate)
    agent.upsert("绿茶", id="two")
    assert len(create().list()) == 2
    monkeypatch.setattr(store, "append", Mock(side_effect=OSError("offline")))
    with pytest.raises(OSError, match="offline"):
        agent.upsert("milk", id="one")
    with pytest.raises(OSError, match="offline"):
        agent.delete("one")
    assert agent.get("one") == create().get("one")
    assert agent.get("one")["text"] == "coffee"


def test_batch_append_failure_conflict_and_lost_ack(store, monkeypatch):
    writer = create(vector_only=True)
    original = create().upsert("milk", id="a")
    vectors, ids = [[1, 0], [0, 1]], ["a", "b"]
    with patch.object(store, "append", side_effect=OSError("offline")):
        with pytest.raises(OSError, match="offline"):
            writer.add_batch(vectors, ids=ids)
    assert writer.list() == [original]
    append = store.append

    def race(*args):
        monkeypatch.setattr(store, "append", append)
        create().upsert("coffee", id="other")
        append(*args)

    monkeypatch.setattr(store, "append", race)
    with pytest.raises(WriteConflict):
        writer.add_batch(vectors, ids=ids)
    other = create().get("other")
    assert writer.list() == [other, original]

    def retry(*args):
        append(*args)
        append(*args)  # SDK retries at the original offset after losing the response.

    monkeypatch.setattr(store, "append", retry)
    rows = writer.add_batch(vectors, ids=ids)
    assert writer.list() == create().list() == [*rows[::-1], other]
    writer.wait_for_background(timeout=10)
    events = next(data for key, data in store.objects.items() if key.endswith("/events"))
    assert events.count(b"\n") == 4


@pytest.mark.parametrize("complete", [True, False])
def test_batch_timeout_requires_confirmation_of_every_row(store, complete):
    agent = create(vector_only=True)
    initial = create().upsert("milk", id="old")
    assert agent.list() == [initial]
    append, get = store.append, store.get

    def lose_ack(*args):
        append(*args)
        raise TimeoutError("lost acknowledgement")

    def read_back(key, offset):
        data = get(key, offset)
        return data if complete else data.splitlines(keepends=True)[0]

    vectors, ids = [[1, 0], [0, 1]], ["a", "b"]
    with patch.object(store, "append", lose_ack), patch.object(store, "get", read_back):
        if complete:
            assert [row["id"] for row in agent.add_batch(vectors, ids)] == ids
        else:
            with pytest.raises(TimeoutError):
                agent.add_batch(vectors, ids)
    store.reads.clear()
    recovered = agent.list()
    assert bool(store.reads) is not complete  # Re-read only when the write wasn't confirmed.
    assert [row["id"] for row in recovered] == ["b", "a", "old"]
    assert create(vector_only=True).list() == recovered


@pytest.mark.parametrize("torn", [False, True])
def test_partial_batch_append_never_acknowledges_or_truncates(store, torn):
    writer = create(vector_only=True)
    previous = writer.add([1, 0], id="old")
    writer.wait_for_background(timeout=10)
    vectors, ids = [[1, 0], [0, 1]], ["a", "b"]
    append = store.append

    def partial_append(key, offset, data):
        first, second = data.splitlines(keepends=True)
        append(key, offset, first + (second[:10] if torn else b""))
        raise TimeoutError("append interrupted")

    message = "Stop writers" if torn else "Check the stored IDs"
    with patch.object(store, "append", partial_append), pytest.raises(RuntimeError, match=message):
        writer.add_batch(vectors, ids)

    saved = store.objects.copy()
    restarted = create(vector_only=True)
    if torn:
        for agent in (writer, restarted):
            with pytest.raises(RuntimeError, match="restore.*verified backup"):
                agent.add_batch(vectors, ids)
        assert store.objects == saved
        return

    # The first record is complete. Replay verifies it and a retry adds only the missing row.
    assert [row["id"] for row in restarted.list()] == ["a", "old"]
    rows = writer.add_batch(vectors, ids)
    assert restarted.list() == [*rows[::-1], previous]
    events = next(value for key, value in store.objects.items() if key.endswith("/events"))
    assert events.count(b"\n") == 3


def test_journal_damage_fails_closed(store):
    agent = create()
    agent.upsert("绿茶")
    key, data = next(iter(store.objects.items()))
    for invalid in (b"", data[:-1], data.replace(b"upsert", b"delete"), data + data):
        store.objects[key] = invalid
        with pytest.raises(RuntimeError, match="journal"):
            create().upsert("tea")
        assert store.objects[key] == invalid
    del store.objects[key]
    with pytest.raises(RuntimeError, match="disappeared"):
        agent.list()


def test_stale_or_corrupt_snapshot_rebuilt_without_reembedding(store, monkeypatch):
    agent = create()
    agent.upsert("coffee", id="one")
    agent.search("tea")
    agent.wait_for_background(timeout=10)
    key = next(key for key in store.objects if key.endswith("/index.vsag"))
    agent.upsert("绿茶", id="one")
    query = Mock(return_value=[1, 0])
    restored = create(query)
    assert restored.search("tea")[0]["score"] == 1.0
    query.assert_called_once_with("tea")
    restored.wait_for_background(timeout=10)
    store.objects[key] = store.objects[key][:-1]
    monkeypatch.setattr(store, "put", Mock(side_effect=OSError("offline")))
    restarted = create()
    with pytest.warns(RuntimeWarning, match="VSAG snapshot"):
        assert restarted.search("绿茶")[0]["score"] == 1.0
        with pytest.raises(RuntimeError, match="VSAG snapshot"):
            restarted.wait_for_background(timeout=10)


def test_failed_native_load_rebuilds_in_fresh_index(store):
    agent = create()
    agent.upsert("tea")
    agent.search("绿茶")
    agent.wait_for_background(timeout=10)
    key, = (k for k in store.objects if k.endswith("/index.vsag"))
    one_row = store.objects[key]
    agent.upsert("coffee")
    expected = agent.search("绿茶")
    agent.wait_for_background(timeout=10)
    # The tag matches the current journal. The intact native payload and its
    # checksum belong to an earlier view, detectable only after deserialization.
    store.objects[key] = store.objects[key][:32] + one_row[32:]
    reader = create()
    with pytest.warns(RuntimeWarning, match="snapshot read failed"):
        assert reader.search("绿茶") == expected
    reader.wait_for_background(timeout=10)
    with restored_index(store) as restored:
        assert restored.search("绿茶") == expected


@pytest.mark.parametrize("vector", [
    None, [], [[1]], [[1], [2, 3]], [0, 0], ["1", "2"], [True],
    [np.nan], [np.inf], [1e100], [1, 2, 3],
])
def test_invalid_embeddings_cannot_change_state(store, vector):
    create().upsert("tea", id="one")
    original = store.objects.copy()
    agent = create(lambda text: vector)
    with pytest.raises(ValueError):
        agent.upsert("milk", id="one")
    with pytest.raises(ValueError):
        agent.search("coffee")
    direct = create(vector_only=True)
    with pytest.raises(AgentInputError):
        direct.add(vector, id="one")
    with pytest.raises(AgentInputError):
        direct.search_vector(vector)
    assert store.objects == original


@pytest.mark.parametrize("operation", [
    lambda a: a.upsert(" "),
    lambda a: a.upsert("\ud800"),
    lambda a: a.upsert("milk", id="../foo"),
    lambda a: a.upsert("milk", metadata={"bad": np.nan}),
    lambda a: a.upsert("milk", metadata={1: "key"}),
    lambda a: a.delete(""),
    lambda a: a.list(offset=-1),
    lambda a: a.search("tea", k=True),
    lambda a: a.search("tea", k=0),
    lambda a: a.search("tea", where=[]),
    lambda a: a.add([1, 0], text=" "),
    lambda a: a.add([1, 0], id="../foo"),
    lambda a: a.add([1, 0], metadata={"bad": np.nan}),
    lambda a: a.add([[1, 0], [0, 1]], id="single"),
    lambda a: a.add([[1, 0], [0, 1]], id="a", ids=["a", "b"]),
    lambda a: a.search_vector([1, 0], k=False),
    lambda a: a.search_vector([1, 0], where=[]),
])
def test_invalid_input_has_no_side_effects(store, operation):
    embed = Mock()
    with pytest.raises(AgentInputError):
        operation(create(embed))
    embed.assert_not_called()
    assert not store.reads and not store.objects
