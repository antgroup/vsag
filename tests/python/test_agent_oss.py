# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Exercise native OSS signing, recovery and errors over real loopback HTTP."""

import importlib.util
import locale
import sys
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import parse_qs, urlsplit

import pytest

from pyvsag._lib import ffi, lib
from pyvsag.agent import OSSConfig, PersonAgent, WriteConflict


@pytest.fixture(scope="module")
def stub():
    path = Path(__file__).resolve().parents[1] / "agent" / "oss_stub.py"
    spec = importlib.util.spec_from_file_location("oss_stub", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def credentials(monkeypatch):
    monkeypatch.delenv("OSS_SIGNATURE_VERSION", raising=False)
    monkeypatch.setenv("OSS_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("OSS_ACCESS_KEY_SECRET", "test-secret")
    monkeypatch.setenv("OSS_SESSION_TOKEN", "test-token")
    monkeypatch.setitem(sys.modules, "alibabacloud_oss_v2", None)


@pytest.fixture
def bucket(stub, credentials):
    state = SimpleNamespace(intercept=None)

    def intercept(request, key, data):
        if state.intercept:
            return state.intercept(request, key, data)

    with stub.bucket("test-token", intercept=intercept) as (endpoint, objects, requests):
        state.config = OSSConfig("test-bucket", "cn-hangzhou", "agents/茶 +%/", endpoint)
        state.objects, state.requests = objects, requests
        yield state


@pytest.fixture
def app_client(bucket):
    pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from pyvsag.agent import create_app

    def start(embed, **kwargs):
        return TestClient(create_app(PersonAgent(embed, bucket.config, **kwargs)))

    return start


@pytest.mark.parametrize("invalid", [
    {"bucket": ""}, {"region": " "}, {"endpoint": "https://"},
    {"prefix": ""}, {"prefix": "/absolute"}, {"prefix": "../other"},
])
def test_invalid_location(invalid):
    args = {"bucket": "test-bucket", "region": "cn-hangzhou"}
    with pytest.raises(ValueError):
        OSSConfig(**{**args, **invalid})


def test_rejects_cleartext_outside_loopback(credentials):
    with pytest.raises(ValueError):
        PersonAgent(oss=OSSConfig("test-bucket", "cn-hangzhou", endpoint="http://oss.example"))


def test_v1_signer_matches_reference_signature(stub):
    # Known answer from Alibaba Cloud OSS SDK V2 SignerV1 for b"a\0b" at position 3.
    request = SimpleNamespace(
        command="POST", path="/test-bucket/agents/%E8%8C%B6%20%2B%25/events?position=3&trace=ignored&append",
        headers={
            "content-type": "application/octet-stream", "content-md5": "cDUPYCe843E/a3ZHMIQwmw==",
            "Date": "Mon, 03 Feb 2025 04:05:06 GMT", "x-oss-security-token": "test-token",
            "Authorization": "OSS test-id:hpa9VhnE8FmfDjwCrx03ch6JFqY=",
        },
    )
    key = "agents/茶 +%/events"
    assert stub.signed(request, key)
    request.path = request.path.replace("position=3", "position=4")
    assert not stub.signed(request, key)


def test_v4_signer_matches_reference_signature(stub):
    # Known answer from Alibaba Cloud OSS SDK V2 for b"a\0b" and the test credentials.
    request = SimpleNamespace(
        command="POST", path="/test-bucket/agents/%E8%8C%B6%20%2B%25/events?append&position=3",
        headers={
            "content-type": "application/octet-stream", "content-md5": "cDUPYCe843E/a3ZHMIQwmw==",
            "x-oss-content-sha256": "UNSIGNED-PAYLOAD", "x-oss-date": "20250203T040506Z",
            "x-oss-security-token": "test-token",
            "Authorization": "OSS4-HMAC-SHA256 Credential=test-id/20250203/cn-hangzhou/oss/"
                             "aliyun_v4_request,Signature="
                             "6c5c0ca6568a5d41dba606aa96aec076382e8d9533bf90544bdc0219a5abf172",
        },
    )
    key = "agents/茶 +%/events"
    assert stub.signed(request, key)
    assert not stub.signed(request, key + "x")
    request.path = request.path.replace("position=3", "position=4")
    assert not stub.signed(request, key)


def test_oss_uses_native_transport_without_python_sdk(bucket):
    callbacks, operations = [], []
    create = lib.vsag_agent_create_oss

    def observe(options, callback, context, out):
        @ffi.callback("vsag_agent_callback_fn")
        def trace(user_data, op, *args):
            operations.append(ffi.string(op))
            return callback(user_data, op, *args)

        callbacks.append(trace)  # The native worker may invoke it after construction.
        return create(options, trace, context, out)

    def reject_cache(request, key, data):
        if request.command == "PUT" and key.endswith("/index.vsag"):
            return request.error(403, "AccessDenied")

    with patch.object(lib, "vsag_agent_create_oss", side_effect=observe) as opened:
        agent = PersonAgent(lambda text: [1, 0], bucket.config)
        saved = agent.upsert("绿茶", id="tea")
        assert agent.compact()
        bucket.intercept = reject_cache
        with pytest.warns(RuntimeWarning, match="VSAG snapshot"):
            assert agent.search("tea") == [dict(saved, score=1.0)]
            with pytest.raises(RuntimeError, match="VSAG snapshot"):
                agent.wait_for_background(timeout=10)
        assert PersonAgent(oss=bucket.config).list() == [saved]
        assert opened.call_count == 2
        assert operations == [b"embed", b"embed", b"warning"]


def assert_index_loaded_once(bucket):
    methods = [method for method, key, _ in bucket.requests if key.endswith("/index.vsag")]
    assert methods == ["GET"]  # A rebuild would schedule a PUT before shutdown.


def test_http_recovery_with_native_index(app_client, bucket):
    """Start a second app with only the objects uploaded by the first client."""
    embed = Mock(return_value=[1, 2])
    with app_client(embed) as client:
        saved = client.post("/memories", json={"text": "绿茶"}).json()
        assert client.post("/search", json={"query": "tea"}).json()[0]["id"] == saved["id"]

    embed.reset_mock()
    bucket.requests.clear()
    with app_client(embed) as client:
        assert client.get("/memories").json() == [saved]
        assert client.post("/search", json={"query": "drink"}).json()[0]["text"] == "绿茶"
    embed.assert_called_once_with("drink")
    assert_index_loaded_once(bucket)


def test_vector_only_http_builds_index_before_first_search(app_client, bucket):
    objects = bucket.objects
    with app_client(None, segment_events=2, compact_after_segments=1) as client:
        first = client.post("/memories", json={"vector": [1, 0]}).raise_for_status().json()
        second = client.post("/memories", json={
            "id": "tea", "text": "绿茶", "metadata": {"kind": "tea"}, "vector": [0, 2.5],
        }).raise_for_status().json()
        assert first["text"] is None and second["text"] == "绿茶"
        assert client.post("/memories", json={"text": "no embedder"}).status_code == 422
        assert client.post("/search", json={"query": "no embedder"}).status_code == 422

    # Neither a text embedding service nor a warmup search is needed for persistence.
    assert any(key.endswith("/index.vsag") for key in objects)
    bucket.requests.clear()
    with app_client(None) as client:
        assert client.get("/memories").json() == [second, first]
        query = {"vector": [1, 0], "k": 1}
        assert client.post("/search", json=query).json() == [dict(first, score=1.0)]
        query["where"] = {"kind": "tea"}
        assert client.post("/search", json=query).json() == [dict(second, score=0.0)]
    assert_index_loaded_once(bucket)


def test_http_batch_saves_requests_and_survives_retry(app_client, bucket):
    """Count signed OSS requests after shutdown drains background index writes."""
    embed = Mock(side_effect=AssertionError("unexpected embedding"))
    path = "/memories/batch"
    body = {
        "vectors": [[1, 0], [0, 1], [-1, 0], [0, -1]],
        "ids": ["tea", "milk", "coffee", "rice"],
        "texts": ["绿茶", None, "coffee", None],
        "metadatas": [None, {"kind": "drink"}, {"kind": "drink"}, None],
    }
    with app_client(embed) as client:
        saved = client.post(path, json=body).raise_for_status().json()
        assert [row["id"] for row in saved] == body["ids"]
        assert [row["text"] for row in saved] == body["texts"]
        assert [row["metadata"] for row in saved] == [item or {} for item in body["metadatas"]]

    batch = bucket.requests.copy()
    append, = (key for method, key, _ in batch if method == "POST")
    assert append.endswith("/events")
    assert not any(method == "HEAD" for method, _, _ in batch)
    assert sum(method == "PUT" for method, _, _ in batch) == 1

    bucket.requests.clear()
    with app_client(None) as restarted:
        assert restarted.get("/memories").json() == saved[::-1]
        assert restarted.post(path, json=body).json() == saved
        query = {"vector": [0, 1], "k": 1, "where": {"kind": "drink"}}
        assert restarted.post("/search", json=query).json() == [dict(saved[1], score=1.0)]
    assert all(method in ("HEAD", "GET") for method, _, _ in bucket.requests)

    bucket.requests.clear()
    with app_client(embed, agent_id="individual") as client:
        for i, vector in enumerate(body["vectors"]):
            client.post("/memories", json={
                "vector": vector, "id": body["ids"][i],
                "text": body["texts"][i], "metadata": body["metadatas"][i],
            }).raise_for_status()
    singles = [method for method, _, _ in bucket.requests]
    assert singles.count("POST") == len(saved)
    assert singles.count("HEAD") == len(saved) - 1
    assert len(batch) < len(singles)
    embed.assert_not_called()


def test_http_rejects_entire_invalid_batch_before_append(app_client, bucket):
    with app_client(None) as client:
        for invalid in (
            {"vectors": []}, {"vectors": [[1, 0], []]}, {"vectors": [[1, 0], [0, 1, 2]]},
            {"vectors": [[1, 0], [0, 0]]}, {"ids": ["only"]}, {"ids": ["dup", "dup"]},
            {"texts": ["private"]}, {"metadatas": [{}, None, {}]},
        ):
            body = {"vectors": [[1, 0], [0, 1]], **invalid}
            result = client.post("/memories/batch", json=body)
            assert result.status_code == 422 and "private" not in result.text
        assert client.get("/memories").json() == []
    assert all(method in ("HEAD", "GET") for method, _, _ in bucket.requests)


def test_http_recovery_after_two_compactions(app_client, bucket):
    objects = bucket.objects
    vectors = {"绿茶": [1, 0], "coffee": [0, 1], "milk": [-1, 0], "tea": [1, 0]}
    with app_client(vectors.__getitem__, segment_events=1, compact_after_segments=2) as client:
        def save(memory_id, text):
            result = client.post("/memories", json={"id": memory_id, "text": text})
            result.raise_for_status()
            return result.json()

        first = save("keep", "绿茶")
        save("obsolete", "coffee")
        client.app.state.agent.wait_for_background(timeout=10)
        previous, = (key for key in objects if "/snapshots/" in key)
        second = save("second", "milk")
        assert client.delete("/memories/obsolete").status_code == 204
        client.app.state.agent.wait_for_background(timeout=10)
        assert previous not in objects
        third = save("third", "coffee")

    manifest, = (key for key in objects if key.endswith("/manifest"))
    latest, = (key for key in objects if "/snapshots/" in key)
    segments = {key for key in objects if "/segments/" in key}
    assert len(objects[manifest]) == 2 * 65
    assert len(segments) == 2  # One sealed segment and its empty successor.
    bucket.requests.clear()
    embed = Mock(side_effect=vectors.__getitem__)
    with app_client(embed) as client:
        assert client.get("/memories").json() == [third, second, first]
        reads = [(key, span) for method, key, span in bucket.requests if method == "GET"]
        assert reads[:2] == [(manifest, "bytes=-65"), (latest, None)]
        assert len(reads) == 4 and {key for key, _ in reads[2:]} == segments
        assert client.post("/search", json={"query": "tea", "k": 1}).json()[0]["id"] == "keep"
    embed.assert_called_once_with("tea")


def test_http_writes_continue_during_manifest_publish(app_client, bucket):
    started, release, expired = Event(), Event(), Event()

    def stall_manifest(request, key, data):
        if request.command == "POST" and key.endswith("/manifest"):
            started.set()
            if not release.wait(10):
                expired.set()

    bucket.intercept = stall_manifest
    embed = Mock(return_value=[1, 0])
    with app_client(embed, segment_events=1, compact_after_segments=1) as client:
        try:
            client.post("/memories", json={"text": "first"}).raise_for_status()
            assert started.wait(10)
            client.post("/memories", json={"text": "next"}).raise_for_status()
            # Another process can recover committed writes before the manifest append.
            with app_client(embed) as reader:
                assert [row["text"] for row in reader.get("/memories").json()] == ["next", "first"]
            assert not expired.is_set()
        finally:
            release.set()
        client.app.state.agent.wait_for_background(timeout=10)

    with app_client(embed) as reader:
        assert [row["text"] for row in reader.get("/memories").json()] == ["next", "first"]
    assert embed.call_count == 2


def test_first_segment_retired_between_head_and_range(bucket):
    a, b = (PersonAgent(lambda text: [1, 0], bucket.config) for _ in range(2))
    a.upsert("one", id="one")
    assert b.get("one")
    a.upsert("two", id="two")

    def race(request, key, data):
        if request.command == "GET" and key.endswith("/events") and "Range" in request.headers:
            bucket.intercept = None
            assert a.compact()

    bucket.intercept = race
    assert [row["id"] for row in b.list()] == ["two", "one"]
    assert bucket.intercept is None


def test_writer_to_retired_first_segment_gets_conflict(app_client):
    with app_client(lambda text: [1, 0], segment_events=1, compact_after_segments=1) as winner:
        def embed(text):
            winner.post("/memories", json={"text": "winner"}).raise_for_status()
            winner.app.state.agent.wait_for_background(timeout=10)
            return [0, 1]

        with app_client(embed) as delayed:
            assert delayed.post("/memories", json={"text": "late"}).status_code == 409
            assert [row["text"] for row in delayed.get("/memories").json()] == ["winner"]


@pytest.mark.parametrize("version", ["v1", "v4"])
def test_default_location_and_credentials(stub, credentials, monkeypatch, version):
    monkeypatch.setenv("OSS_SIGNATURE_VERSION", version)
    monkeypatch.delenv("OSS_SESSION_TOKEN")
    with stub.bucket() as (endpoint, _, requests):
        config = OSSConfig("test-bucket", "cn-hangzhou", endpoint=endpoint)
        assert PersonAgent(oss=config).list() == []
        assert all(key.startswith("vsag-person-agent/") for _, key, _ in requests)
        assert [key.split("/")[-1] for _, key, _ in requests] == ["manifest", "events"]
    monkeypatch.delenv("OSS_ACCESS_KEY_SECRET")
    with pytest.raises(ValueError, match="OSS_ACCESS_KEY_SECRET"):
        PersonAgent(oss=OSSConfig("test-bucket", "cn-hangzhou"))


@pytest.mark.parametrize("version", ["V1", "v2"])
def test_unknown_signature_version_rejected(bucket, monkeypatch, version):
    monkeypatch.setenv("OSS_SIGNATURE_VERSION", version)
    with pytest.raises(ValueError, match="OSS_SIGNATURE_VERSION"):
        PersonAgent(oss=bucket.config)
    assert not bucket.requests


def test_no_signature_downgrade_on_rejection(bucket):
    def reject(request, key, data):
        return request.error(400, "InvalidArgument")

    bucket.intercept = reject
    with pytest.raises(RuntimeError, match="400"):
        PersonAgent(oss=bucket.config).list()
    assert len(bucket.requests) == 1


@pytest.mark.parametrize("version", [None, "v4", "v1"])
def test_signature_version_is_per_store(bucket, monkeypatch, version):
    schemes = set()

    def inspect(request, key, data):
        schemes.add(request.headers["Authorization"].split(" ")[0])
        if request.command in ("PUT", "POST"):
            assert request.headers["Content-MD5"]
            assert request.headers["Content-Type"] == "application/octet-stream"

    bucket.intercept = inspect
    if version:
        monkeypatch.setenv("OSS_SIGNATURE_VERSION", version)
    writer = PersonAgent(oss=bucket.config, segment_events=2, compact_after_segments=1)
    with monkeypatch.context() as changed:
        changed.setenv("OSS_SIGNATURE_VERSION", "v4" if version == "v1" else "v1")
        saved = writer.add_batch([[1, 0], [0, 1]], ids=["one", "two"], texts=["茶", None])
        writer.wait_for_background(timeout=10)
        tail = writer.add([1, 1], id="three")
        writer.wait_for_background(timeout=10)
    manifest, = (key for key in bucket.objects if key.endswith("/manifest"))
    bucket.requests.clear()
    assert PersonAgent(oss=bucket.config).list() == [tail, *saved[::-1]]
    assert bucket.requests[0] == ("GET", manifest, "bytes=-65")
    assert len(bucket.requests) == 3  # Manifest suffix, latest snapshot and tail.
    assert schemes == {"OSS" if version == "v1" else "OSS4-HMAC-SHA256"}


def test_v1_date_is_english_under_non_english_locale(bucket, monkeypatch):
    monkeypatch.setenv("OSS_SIGNATURE_VERSION", "v1")
    original = locale.setlocale(locale.LC_TIME)
    try:
        for name in ("zh_CN.UTF-8", "fr_FR.UTF-8", "de_DE.UTF-8"):
            try:
                locale.setlocale(locale.LC_TIME, name)
                break
            except locale.Error:
                continue
        else:
            pytest.skip("No supported non-English locale installed")
        # The stub checks each Date against the English HTTP-date format.
        assert PersonAgent(oss=bucket.config).list() == []
    finally:
        locale.setlocale(locale.LC_TIME, original)


@pytest.mark.parametrize("version", ["v1", "v4"])
def test_reads_and_writes(bucket, monkeypatch, version):
    monkeypatch.setenv("OSS_SIGNATURE_VERSION", version)
    uploads = []

    def inspect(request, key, data):
        assert request.path.startswith("/test-bucket/agents/%E8%8C%B6%20%2B%25/")
        if request.command in ("POST", "PUT"):
            assert request.headers["Content-MD5"]
            assert request.headers["Content-Type"] == "application/octet-stream"
            uploads.append((key, parse_qs(urlsplit(request.path).query, keep_blank_values=True), data))

    bucket.intercept = inspect
    writer = PersonAgent(lambda text: [1, 0], bucket.config)
    first = writer.upsert("tea", id="one")
    reader = PersonAgent(oss=bucket.config)
    assert reader.list() == [first]
    events, query, body = uploads[0]
    assert events.endswith("/events") and query == {"append": [""], "position": ["0"]}
    second = writer.upsert("coffee", id="two")
    assert uploads[1][1] == {"append": [""], "position": [str(len(body))]}
    bucket.requests.clear()
    assert reader.list() == [second, first]
    assert bucket.requests == [("HEAD", events, None), ("GET", events, f"bytes={len(body)}-")]
    assert reader.search_vector([1, 0])
    reader.wait_for_background(timeout=10)
    assert uploads[-1][0].endswith("/index.vsag")


@pytest.mark.parametrize("status, code", [(404, "NoSuchBucket"), (404, None), (403, "AccessDenied")])
def test_only_missing_keys_are_empty(bucket, status, code):
    assert PersonAgent(oss=bucket.config).list() == []
    writer = PersonAgent(lambda text: [1, 0], bucket.config)
    writer.upsert("tea", id="one")

    def error(request, key, data):
        if key.endswith("/events"):
            return request.error(status, code) if code else request.reply(status)

    bucket.intercept = error
    bucket.requests.clear()
    with pytest.raises(RuntimeError, match=str(status)):
        writer.list()
    methods = [method for method, _, _ in bucket.requests]
    assert methods == (["HEAD", "GET"] if status == 404 else ["HEAD"])
    with pytest.raises(RuntimeError, match=str(status)):
        PersonAgent(oss=bucket.config).list()


@pytest.mark.parametrize("code", ["PositionNotEqualToLength", "ObjectNotAppendable", "FileImmutable"])
def test_position_and_type_changes_are_conflicts(bucket, code):
    def conflict(request, key, data):
        if request.command == "POST":
            return request.error(409, code)

    bucket.intercept = conflict
    agent = PersonAgent(oss=bucket.config)
    with pytest.raises(RuntimeError) as exc:
        agent.add([1, 0], id="tea")
    if code == "FileImmutable":
        assert not isinstance(exc.value, WriteConflict)
        assert "409" in str(exc.value)
    else:
        assert isinstance(exc.value, WriteConflict)
    assert not bucket.objects


@pytest.mark.parametrize("ack", ["missing", "wrong", "duplicate"])
@pytest.mark.parametrize("committed", [True, False])
def test_batch_ack_failure_requires_confirmation_of_entire_append(bucket, ack, committed):
    agent = PersonAgent(lambda text: [1, 0], bucket.config)
    first = agent.upsert("first", id="one")
    events, = bucket.objects
    before = bucket.objects[events]

    def bad_ack(request, key, data):
        if request.command == "POST" and key == events:
            assert data.count(b"\n") == 2
            if committed:
                bucket.objects[key] += data
            headers = {}
            if ack != "missing":
                headers["x-oss-next-append-position"] = "0"
            if ack == "duplicate":
                headers["X-Oss-Next-Append-Position"] = str(len(before) + len(data))
            return request.reply(200, **headers)

    bucket.intercept = bad_ack
    batch = [[0, 1], [1, 0]]
    ids = ["two", "three"]
    if committed:
        second, third = agent.add_batch(batch, ids)
        agent.wait_for_background(timeout=10)
        expected = [third, second, first]
    else:
        with pytest.raises(RuntimeError, match="OSS"):
            agent.add_batch(batch, ids)
        expected = [first]
    assert ("GET", events, f"bytes={len(before)}-") in bucket.requests
    assert PersonAgent(oss=bucket.config).list() == expected


@pytest.mark.parametrize("defect", ["ignored", "wrong-start", "wrong-total", "truncated"])
def test_rejects_ignored_or_incomplete_range(bucket, defect):
    writer = PersonAgent(lambda text: [1, 0], bucket.config)
    first = writer.upsert("first", id="one")
    reader = PersonAgent(oss=bucket.config)
    assert reader.list() == [first]
    events, = bucket.objects
    offset = len(bucket.objects[events])
    second = writer.upsert("second", id="two")
    payload = bucket.objects[events][offset:]
    total = offset + len(payload)

    def broken_range(request, key, data):
        if request.command == "GET" and key == events:
            assert request.headers["Range"] == f"bytes={offset}-"
            start = offset + int(defect == "wrong-start")
            size = total + int(defect == "wrong-total")
            return request.reply(200 if defect == "ignored" else 206, payload, **{
                "Content-Range": f"bytes {start}-{total - 1}/{size}",
                "Content-Length": len(payload) + int(defect == "truncated"),
            })

    bucket.intercept = broken_range
    with pytest.raises(RuntimeError, match="OSS"):
        reader.list()
    bucket.intercept = None
    assert reader.list() == [second, first]


@pytest.mark.parametrize("count", [1, 2])
def test_tail_returns_latest_manifest_entry_in_one_get(bucket, count):
    agent = PersonAgent(lambda text: [1, 0], bucket.config)
    for i in range(count):
        agent.upsert("tea", id=str(i))
        assert agent.compact()
    manifest, = (key for key in bucket.objects if key.endswith("/manifest"))
    assert len(bucket.objects[manifest]) == 65 * count
    bucket.requests.clear()
    assert len(PersonAgent(oss=bucket.config).list()) == count
    assert bucket.requests[0] == ("GET", manifest, "bytes=-65")
    assert sum(key == manifest for _, key, _ in bucket.requests) == 1


@pytest.mark.parametrize("status, length, headers", [
    (200, 65, {}),
    (206, 65, {}),
    (206, 64, {"Content-Range": "bytes 0-63/64"}),
    (206, 65, {"Content-Range": "bytes 1-65/67"}),
    (206, 65, {"Content-Range": "bytes 1-66/67"}),
    (206, 64, {"Content-Range": "bytes 0-64/65", "Content-Length": "65"}),
    (404, 0, {}),
])
def test_rejects_invalid_suffix(bucket, status, length, headers):
    def broken_suffix(request, key, data):
        assert request.headers["Range"] == "bytes=-65"
        if status == 404:
            return request.error(status, "NoSuchBucket")
        return request.reply(status, b"a" * (length - 1) + b"\n", **headers)

    bucket.intercept = broken_suffix
    with pytest.raises(RuntimeError, match="OSS (HTTP|content|request|response)"):
        PersonAgent(oss=bucket.config).list()
    assert len(bucket.requests) == 1


@pytest.mark.parametrize("missing", [True, False])
def test_delete_is_idempotent_and_reports_permission_errors(bucket, missing):
    agent = PersonAgent(lambda text: [1, 0], bucket.config)
    first = agent.upsert("tea", id="one")
    assert agent.compact()
    old, = (key for key in bucket.objects if "/snapshots/" in key)
    second = agent.upsert("coffee", id="two")

    def race(request, key, data):
        if request.command == "DELETE" and key == old:
            if missing:
                bucket.objects.pop(key)
            else:
                return request.error(403, "AccessDenied")

    bucket.intercept = race
    if missing:
        assert agent.compact()
    else:
        with pytest.warns(RuntimeWarning, match="retire"):
            assert agent.compact()
    assert ("DELETE", old, None) in bucket.requests
    assert (old not in bucket.objects) is missing
    assert PersonAgent(oss=bucket.config).list() == [second, first]
