# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Exercise SDK signing, serialization and exception handling without cloud access."""

import io
import sys
from email.utils import formatdate
from threading import Event
from unittest.mock import Mock
from urllib.parse import parse_qs, urlsplit

import pytest

from pyvsag.agent._oss import AppendConflict, OSSConfig, OSSStore


@pytest.mark.parametrize("invalid", [
    {"bucket": ""}, {"region": " "}, {"endpoint": "https://"},
    {"prefix": ""}, {"prefix": "/absolute"}, {"prefix": "../other"},
])
def test_invalid_location(invalid):
    args = {"bucket": "test-bucket", "region": "cn-hangzhou"}
    with pytest.raises(ValueError):
        OSSConfig(**{**args, **invalid})


def test_missing_sdk(monkeypatch):
    monkeypatch.setitem(sys.modules, "alibabacloud_oss_v2", None)
    with pytest.raises(ImportError, match=r"pyvsag\[agent\]"):
        OSSStore(OSSConfig("test-bucket", "cn-hangzhou"))


@pytest.fixture
def transport(monkeypatch):
    pytest.importorskip("alibabacloud_oss_v2")
    import requests

    monkeypatch.setenv("OSS_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("OSS_ACCESS_KEY_SECRET", "test-secret")
    monkeypatch.setenv("OSS_SESSION_TOKEN", "test-token")
    send = Mock()
    monkeypatch.setattr(requests.Session, "send", send)
    return send


@pytest.fixture
def store(transport):
    return OSSStore(OSSConfig("test-bucket", "cn-hangzhou", "agents/demo/", "https://oss.example"))


def response(status, body=b"", **headers):
    import requests

    result = requests.Response()
    result.status_code = status
    result.raw = io.BytesIO(body)
    result.headers["Date"] = formatdate(usegmt=True)
    result.headers["Content-Length"] = str(len(body))
    result.headers.update(headers)
    return result


def error(status, code):
    return response(status, f"<Error><Code>{code}</Code></Error>".encode())


@pytest.fixture
def bucket(transport):
    objects = {}
    appendable = set()
    reads = []

    def send(request, **kwargs):
        url = urlsplit(request.url)
        key = url.path
        if request.method == "DELETE":
            objects.pop(key, None)
            appendable.discard(key)
            return response(204)
        if request.method == "POST":
            if key in objects and key not in appendable:
                return error(409, "ObjectNotAppendable")
            old = objects.get(key, b"")
            if int(parse_qs(url.query)["position"][0]) != len(old):
                return error(409, "PositionNotEqualToLength")
            appendable.add(key)
            objects[key] = old + request.body
            return response(200, **{"x-oss-next-append-position": str(len(objects[key]))})
        if request.method == "PUT":
            # The SDK can stream a PUT through its CRC-checking iterator.
            appendable.discard(key)
            objects[key] = request.body if isinstance(request.body, bytes) else b"".join(request.body)
            return response(200)
        if request.method == "GET":
            reads.append((key, request.headers.get("Range")))
        if key not in objects:
            return error(404, "NoSuchKey")
        data = objects[key]
        if request.method == "HEAD":
            return response(200, **{"Content-Length": str(len(data))})
        assert request.method == "GET"
        if "Range" in request.headers:
            start, suffix = request.headers["Range"].removeprefix("bytes=").split("-")
            offset = int(start) if start else max(0, len(data) - int(suffix))
            if offset >= len(data):
                return error(416, "InvalidRange")
            headers = {"Content-Range": f"bytes {offset}-{len(data) - 1}/{len(data)}"}
            return response(206, data[offset:], **headers)
        return response(200, data)

    transport.side_effect = send
    return objects, reads


@pytest.fixture
def app_client(bucket):
    pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from pyvsag.agent import PersonAgent, create_app

    location = OSSConfig("test-bucket", "cn-hangzhou")

    def start(embed, **kwargs):
        return TestClient(create_app(PersonAgent(embed, location, **kwargs)))

    return start


def assert_index_loaded_once(transport):
    methods = [call.args[0].method for call in transport.call_args_list
               if urlsplit(call.args[0].url).path.endswith("/index.vsag")]
    assert methods == ["GET"]  # A rebuild would schedule a PUT before shutdown.


def test_http_recovery_with_sdk_and_native_index(app_client, transport):
    """Start a second app with only the objects uploaded through the real SDK."""
    embed = Mock(return_value=[1, 2])
    with app_client(embed) as client:
        saved = client.post("/memories", json={"text": "绿茶"}).json()
        assert client.post("/search", json={"query": "tea"}).json()[0]["id"] == saved["id"]

    embed.reset_mock()
    transport.reset_mock()
    with app_client(embed) as client:
        assert client.get("/memories").json() == [saved]
        assert client.post("/search", json={"query": "drink"}).json()[0]["text"] == "绿茶"
    embed.assert_called_once_with("drink")
    assert_index_loaded_once(transport)


def test_vector_only_http_builds_index_before_first_search(app_client, bucket, transport):
    objects, _ = bucket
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
    transport.reset_mock()
    with app_client(None) as client:
        assert client.get("/memories").json() == [second, first]
        query = {"vector": [1, 0], "k": 1}
        assert client.post("/search", json=query).json() == [dict(first, score=1.0)]
        query["where"] = {"kind": "tea"}
        assert client.post("/search", json=query).json() == [dict(second, score=0.0)]
    assert_index_loaded_once(transport)


def test_http_batch_saves_requests_and_survives_retry(app_client, transport):
    """Count signed SDK requests after shutdown drains background index writes."""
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

    batch = [call.args[0] for call in transport.call_args_list]
    append, = (request for request in batch if request.method == "POST")
    assert urlsplit(append.url).path.endswith("/events")
    assert "append" in parse_qs(urlsplit(append.url).query, keep_blank_values=True)
    assert not any(request.method == "HEAD" for request in batch)
    assert sum(request.method == "PUT" for request in batch) == 1

    transport.reset_mock()
    with app_client(None) as restarted:
        assert restarted.get("/memories").json() == saved[::-1]
        assert restarted.post(path, json=body).json() == saved
        query = {"vector": [0, 1], "k": 1, "where": {"kind": "drink"}}
        assert restarted.post("/search", json=query).json() == [dict(saved[1], score=1.0)]
    assert all(call.args[0].method in ("HEAD", "GET") for call in transport.call_args_list)

    transport.reset_mock()
    with app_client(embed, agent_id="individual") as client:
        for i, vector in enumerate(body["vectors"]):
            client.post("/memories", json={
                "vector": vector, "id": body["ids"][i],
                "text": body["texts"][i], "metadata": body["metadatas"][i],
            }).raise_for_status()
    singles = [call.args[0] for call in transport.call_args_list]
    assert sum(request.method == "POST" for request in singles) == len(saved)
    assert sum(request.method == "HEAD" for request in singles) == len(saved) - 1
    assert len(batch) < len(singles)
    embed.assert_not_called()


def test_http_rejects_entire_invalid_batch_before_append(app_client, transport):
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
    assert all(call.args[0].method in ("HEAD", "GET") for call in transport.call_args_list)


def test_http_recovery_after_two_compactions(app_client, bucket):
    objects, reads = bucket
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
    reads.clear()
    embed = Mock(side_effect=vectors.__getitem__)
    with app_client(embed) as client:
        assert client.get("/memories").json() == [third, second, first]
        assert reads[:2] == [(manifest, "bytes=-65"), (latest, None)]
        assert len(reads) == 4 and {key for key, _ in reads[2:]} == segments
        assert client.post("/search", json={"query": "tea", "k": 1}).json()[0]["id"] == "keep"
    embed.assert_called_once_with("tea")


def test_http_writes_continue_during_manifest_publish(app_client, transport):
    started, release, expired = Event(), Event(), Event()
    send = transport.side_effect

    def stall_manifest(request, **kwargs):
        if request.method == "POST" and urlsplit(request.url).path.endswith("/manifest"):
            started.set()
            if not release.wait(10):
                expired.set()
        return send(request, **kwargs)

    transport.side_effect = stall_manifest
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


def test_first_segment_retired_between_head_and_range(bucket, transport):
    from pyvsag.agent import PersonAgent

    config = OSSConfig("test-bucket", "cn-hangzhou")
    a, b = (PersonAgent(lambda text: [1, 0], config) for _ in range(2))
    a.upsert("one", id="one")
    assert b.get("one")
    a.upsert("two", id="two")
    send = transport.side_effect

    def race(request, **kwargs):
        if request.method == "GET" and "Range" in request.headers:
            transport.side_effect = send
            assert a.compact()
        return send(request, **kwargs)

    transport.side_effect = race
    assert [row["id"] for row in b.list()] == ["two", "one"]


def test_writer_to_retired_first_segment_gets_conflict(app_client):
    with app_client(lambda text: [1, 0], segment_events=1, compact_after_segments=1) as winner:
        def embed(text):
            winner.post("/memories", json={"text": "winner"}).raise_for_status()
            winner.app.state.agent.wait_for_background(timeout=10)
            return [0, 1]

        with app_client(embed) as delayed:
            assert delayed.post("/memories", json={"text": "late"}).status_code == 409
            assert [row["text"] for row in delayed.get("/memories").json()] == ["winner"]


def test_default_location_and_credentials(transport, monkeypatch):
    import alibabacloud_oss_v2 as oss

    monkeypatch.delenv("OSS_SESSION_TOKEN")
    config = OSSConfig("test-bucket", "cn-hangzhou")
    transport.return_value = error(404, "NoSuchKey")
    assert OSSStore(config).get("events") is None
    req = transport.call_args.args[0]
    assert req.url == "https://test-bucket.oss-cn-hangzhou.aliyuncs.com/vsag-person-agent/events"
    assert "x-oss-security-token" not in req.headers
    monkeypatch.delenv("OSS_ACCESS_KEY_SECRET")
    with pytest.raises(oss.exceptions.CredentialsEmptyError):
        OSSStore(config)


def test_reads_and_writes(store, transport):
    transport.side_effect = [
        response(200),
        response(200, **{"x-oss-next-append-position": "6"}),
        response(200, **{"Content-Length": "6"}),
        response(200, b"abcdef"),
        response(206, b"def", **{"Content-Range": "bytes 3-5/6"}),
    ]
    store.put("cache", b"index")
    store.append("log", 3, b"def")
    assert store.size("log") == 6
    assert store.get("log") == b"abcdef"
    assert store.get("log", 3) == b"def"
    put, append, head, full, tail = [call.args[0] for call in transport.call_args_list]
    assert put.method == "PUT" and put.url == "https://test-bucket.oss.example/agents/demo/cache"
    assert put.headers["x-oss-security-token"] == "test-token"
    assert "Credential=test-id/" in put.headers["Authorization"]
    assert append.method == "POST" and append.body == b"def"
    assert urlsplit(append.url).path == "/agents/demo/log"
    assert parse_qs(urlsplit(append.url).query, keep_blank_values=True) == {
        "append": [""], "position": ["3"]
    }
    assert head.method == "HEAD"
    assert full.method == "GET" and "Range" not in full.headers
    assert tail.headers["Range"] == "bytes=3-"
    assert tail.headers["x-oss-range-behavior"] == "standard"


def test_only_missing_keys_are_empty(store, transport):
    import alibabacloud_oss_v2 as oss

    transport.side_effect = [
        response(404), error(404, "NoSuchKey"),
        response(404), error(404, "NoSuchBucket"),
        response(403),
    ]
    assert store.size("log") is None
    with pytest.raises(oss.exceptions.OperationError, match="NoSuchBucket"):
        store.size("log")
    with pytest.raises(oss.exceptions.OperationError):
        store.size("log")


def test_position_and_type_changes_are_conflicts(store, transport):
    import alibabacloud_oss_v2 as oss

    transport.side_effect = [
        error(409, "PositionNotEqualToLength"), error(409, "ObjectNotAppendable"),
        error(409, "FileImmutable"), response(200, **{"x-oss-next-append-position": "2"}),
    ]
    with pytest.raises(AppendConflict):
        store.append("log", 0, b"abc")
    with pytest.raises(AppendConflict):
        store.append("log", 0, b"abc")
    with pytest.raises(oss.exceptions.OperationError, match="FileImmutable"):
        store.append("log", 0, b"abc")
    with pytest.raises(OSError, match="append position"):
        store.append("log", 0, b"abc")


@pytest.mark.parametrize("status, headers", [
    (200, {}), (206, {"Content-Range": "bytes 1-3/4"}),
    (206, {"Content-Range": "bytes 3-5/7"}), (206, {"Content-Length": "4"}),
])
def test_rejects_ignored_or_incomplete_range(store, transport, status, headers):
    transport.return_value = response(status, b"def", **headers)
    with pytest.raises(OSError):
        store.get("log", 3)


def test_tail_returns_suffix_and_size_in_one_get(store, transport):
    import alibabacloud_oss_v2 as oss

    transport.side_effect = [
        response(206, b"def", **{"Content-Range": "bytes 3-5/6"}),
        response(206, b"abc", **{"Content-Range": "bytes 0-2/3"}),
        error(404, "NoSuchKey"),
        error(404, "NoSuchBucket"),
    ]
    assert store.tail("manifest", 3) == (b"def", 6)
    assert transport.call_count == 1
    req = transport.call_args.args[0]
    assert req.method == "GET" and urlsplit(req.url).path == "/agents/demo/manifest"
    assert req.headers["Range"] == "bytes=-3"
    assert req.headers["x-oss-range-behavior"] == "standard"
    assert store.tail("manifest", 3) == (b"abc", 3)
    assert store.tail("manifest", 3) is None
    with pytest.raises(oss.exceptions.OperationError, match="NoSuchBucket"):
        store.tail("manifest", 3)
    with pytest.raises(ValueError):
        store.tail("manifest", 0)


@pytest.mark.parametrize("status, body, headers", [
    (200, b"abc", {}),
    (206, b"abc", {}),
    (206, b"ab", {"Content-Range": "bytes 0-1/2"}),
    (206, b"abc", {"Content-Range": "bytes 2-4/6"}),
    (206, b"abc", {"Content-Range": "bytes 2-5/6"}),
    (206, b"ab", {"Content-Range": "bytes 3-5/6", "Content-Length": "3"}),
])
def test_rejects_invalid_suffix(store, transport, status, body, headers):
    transport.return_value = response(status, body, **headers)
    with pytest.raises(OSError):
        store.tail("manifest", 3)


def test_delete_is_idempotent_and_reports_permission_errors(store, transport):
    import alibabacloud_oss_v2 as oss

    transport.side_effect = [response(204), error(404, "NoSuchKey"), error(403, "AccessDenied")]
    store.delete("old")
    req = transport.call_args.args[0]
    assert req.method == "DELETE" and urlsplit(req.url).path == "/agents/demo/old"
    store.delete("old")
    with pytest.raises(oss.exceptions.OperationError, match="AccessDenied"):
        store.delete("old")
