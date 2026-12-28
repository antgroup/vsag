# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Exercise the local service without cloud credentials, sockets or embedding calls."""

import asyncio
import sys
from unittest.mock import Mock

import pytest

import pyvsag.agent as agent
from pyvsag.cli import main

LOG_LIMITS = {
    "VSAG_LOG_SEGMENT_BYTES": ("segment_bytes", 32768),
    "VSAG_LOG_SEGMENT_EVENTS": ("segment_events", 80),
    "VSAG_COMPACT_AFTER_SEGMENTS": ("compact_after_segments", 3),
}


def test_agent_help_without_extras(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "fastapi", None)
    assert main(["agent", "--help"]) == 0
    help_text = capsys.readouterr().out
    assert "vector-only" in help_text and "EMBEDDING_URL" in help_text
    assert all(key in help_text for key in LOG_LIMITS)
    assert "VSAG_BATCH_MAX_ROWS" in help_text
    assert main(["agent", "--port", "65536"]) == 2


@pytest.fixture
def client_type():
    pytest.importorskip("httpx")
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient


def test_memories_and_search(client_type):
    store = Mock(spec=agent.PersonAgent)
    memory = {"id": "one", "text": "绿茶", "metadata": {"kind": "tea"}}
    store.upsert.return_value = memory
    store.get.side_effect = [memory, None]
    store.delete.side_effect = [True, False]
    store.list.return_value = [memory]
    store.search.return_value = [dict(memory, score=1.0)]
    with client_type(agent.create_app(store)) as client:
        assert client.post("/memories", json=memory).json() == memory
        store.upsert.assert_called_once_with("绿茶", id="one", metadata={"kind": "tea"})
        response = client.get("/memories/one")
        assert response.json() == memory
        assert response.headers["cache-control"] == "no-store"
        assert client.get("/memories?limit=2&offset=1").json() == [memory]
        store.list.assert_called_once_with(offset=1, limit=2)
        query = {"query": "tea", "k": 2, "where": {"kind": "tea"}}
        assert client.post("/search", json=query).json() == [dict(memory, score=1.0)]
        store.search.assert_called_once_with("tea", k=2, where={"kind": "tea"})
        assert client.delete("/memories/one").status_code == 204
        assert client.get("/memories/one").status_code == 404
        assert client.delete("/memories/one").status_code == 404
    store.wait_for_background.assert_called_once_with()


def test_vector_requests_bypass_embedding(client_type):
    store = Mock(spec=agent.PersonAgent)
    memory = {"id": "one", "text": "绿茶", "metadata": {"kind": "tea"}}
    vector = [1, 0.25, -2]
    store.add.return_value = memory
    store.search_vector.return_value = [dict(memory, score=1.0)]
    with client_type(agent.create_app(store)) as client:
        assert client.post("/memories", json=dict(memory, vector=vector)).json() == memory
        store.add.assert_called_once_with(vector, id="one", text="绿茶", metadata={"kind": "tea"})
        query = {"vector": vector, "k": 1, "where": memory["metadata"]}
        assert client.post("/search", json=query).json() == [dict(memory, score=1.0)]
        store.search_vector.assert_called_once_with(vector, k=1, where={"kind": "tea"})
        store.upsert.assert_not_called()
        store.search.assert_not_called()


def test_batch_dispatches_once_with_optional_columns(client_type):
    store = Mock(spec=agent.PersonAgent)
    vectors = [[1, 0.5], [-1, 0]]
    columns = {"ids": ["z", "a"], "texts": [None, "绿茶"], "metadatas": [{"n": 1}, None]}
    records = [{"id": "z"}, {"id": "a"}]
    store.add_batch.return_value = records
    with client_type(agent.create_app(store, token="key")) as client:
        path = "/memories/batch"
        assert client.post(path, json={"vectors": vectors}).status_code == 401
        client.headers["Authorization"] = "Bearer key"
        assert client.post(path, json=dict(columns, vectors=vectors)).json() == records
        store.add_batch.assert_called_once_with(vectors, **columns)
        assert client.post(path, json={"vectors": vectors}).json() == records
        store.add_batch.assert_called_with(vectors, ids=None, texts=None, metadatas=None)
        store.add.assert_not_called()
        store.upsert.assert_not_called()


@pytest.mark.parametrize("limit", [None, 2])
def test_batch_row_limit_before_dispatch(client_type, monkeypatch, limit):
    if limit is None:
        monkeypatch.delenv("VSAG_BATCH_MAX_ROWS", raising=False)
        limit = 1024
    else:
        monkeypatch.setenv("VSAG_BATCH_MAX_ROWS", str(limit))
    store = Mock(spec=agent.PersonAgent)
    store.add_batch.return_value = []
    path = "/memories/batch"
    vectors = [[1, 0, 0]] * limit
    with client_type(agent.create_app(store)) as client:
        for key, value in (("vectors", [1]), ("ids", "private"), ("texts", "private"),
                           ("metadatas", {"private": True})):
            body = {"vectors": vectors, key: [value] * (limit + 1)}
            response = client.post(path, json=body)
            assert response.status_code == 422
            assert response.json() == {"detail": "Invalid request"}
        store.add_batch.assert_not_called()
        assert client.post(path, json={"vectors": vectors}).status_code == 200
        store.add_batch.assert_called_once_with(vectors, ids=None, texts=None, metadatas=None)


def test_batch_rejects_invalid_types_and_redacts_errors(client_type):
    store = Mock(spec=agent.PersonAgent)
    path = "/memories/batch"
    body = {"vectors": [[1, 0]], "texts": ["private"]}
    with client_type(agent.create_app(store)) as client:
        assert client.post(path, json={}).status_code == 422
        for fields in (
            {"vectors": [1, 0]}, {"vectors": [[1, True]]}, {"vectors": [["1", 0]]},
            {"ids": [1]}, {"ids": [None]}, {"texts": [False]}, {"metadatas": ["bad"]},
            {"metadata": [{}]}, {"user_id": "private"},
        ):
            result = client.post(path, json={**body, **fields})
            assert result.status_code == 422 and "private" not in result.text
        store.add_batch.assert_not_called()
        store.add_batch.side_effect = [
            agent.AgentInputError("private"), agent.WriteConflict("private"), RuntimeError("private")
        ]
        for status in (422, 409, 502):
            result = client.post(path, json=body)
            assert result.status_code == status and "private" not in result.text


def test_rejects_malformed_vectors_and_ambiguous_queries(client_type):
    store = Mock(spec=agent.PersonAgent)
    with client_type(agent.create_app(store)) as client:
        for vector in (None, [], [1, True], ["1"], [None], [[1]], 42):
            # A bad vector must never cause the optional original text to be sent for embedding.
            body = {"vector": vector, "text": "private"}
            result = client.post("/memories", json=body)
            assert result.status_code == 422 and "private" not in result.text
            assert client.post("/search", json={"vector": vector}).status_code == 422
        for path in ("/memories", "/search"):
            assert client.post(path, json={}).status_code == 422
            result = client.post(path, content='{"vector":[1e999,1]}',
                                 headers={"Content-Type": "application/json"})
            assert result.status_code == 422
        result = client.post("/search", json={"vector": [1], "query": "private"})
        assert result.status_code == 422 and "private" not in result.text
        assert not store.mock_calls


def test_shutdown_waits_off_loop_and_redacts_failures(client_type, caplog):
    store = Mock()

    def wait():
        with pytest.raises(RuntimeError):
            asyncio.get_running_loop()
        raise RuntimeError("secret provider diagnostic")

    store.wait_for_background.side_effect = wait
    with client_type(agent.create_app(store)) as client:
        assert client.app.state.agent is store
        store.wait_for_background.assert_not_called()
    store.wait_for_background.assert_called_once_with()
    store.close.assert_not_called()
    assert "background maintenance failed" in caplog.text
    assert "secret provider diagnostic" not in caplog.text


def test_rejects_foreign_origin_and_redacts_errors(client_type):
    store = Mock(spec=agent.PersonAgent)
    store.upsert.side_effect = [
        agent.AgentInputError("private"), agent.WriteConflict("private"), RuntimeError("private")
    ]
    with client_type(agent.create_app(store)) as client:
        body = {"text": "private"}
        response = client.post("/memories", headers={"Origin": "https://other.test"}, json=body)
        assert response.status_code == 403
        response = client.post("/memories", json=dict(body, user_id="private"))
        assert response.status_code == 422 and "private" not in response.text
        store.upsert.assert_not_called()
        for status in (422, 409, 502):
            response = client.post("/memories", json=body)
            assert response.status_code == status and "private" not in response.text


@pytest.mark.parametrize("vector, hint", [
    (["private-provider"], "numeric"), ([0, 0], "norm"), ([1, 2, 3], "dimension"),
])
def test_invalid_embeddings_log_only_a_redacted_hint(client_type, caplog, vector, hint):
    from test_agent_memory import Store, host_store

    with host_store(Store()):
        store = agent.PersonAgent(lambda text: vector, agent.OSSConfig("demo", "cn-hangzhou"))
        store.add([1, 0], id="one")
        with client_type(agent.create_app(store)) as client:
            for path, key in (("/memories", "text"), ("/search", "query")):
                caplog.clear()
                response = client.post(path, json={key: "private-request"})
                assert response.status_code == 502
                assert response.json() == {"detail": "Backend failure"}
                assert "Invalid embedding vector" in caplog.text and hint in caplog.text
                assert "private" not in caplog.text


def test_agent_cli(client_type, monkeypatch, capsys):
    uvicorn = pytest.importorskip("uvicorn")
    import httpx

    monkeypatch.setenv("EMBEDDING_URL", "https://model.test/v1/embeddings")
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert main(["agent"]) == 2
    assert "EMBEDDING_MODEL" in capsys.readouterr().err
    env = {
        "EMBEDDING_URL": "https://model.test/v1/embeddings", "EMBEDDING_MODEL": "emb-1",
        "EMBEDDING_API_KEY": "embed-key", "VSAG_AGENT_TOKEN": "memory-key",
        "VSAG_USER_ID": "alice", "VSAG_AGENT_ID": "bot",
        "OSS_BUCKET": "test-bucket", "OSS_REGION": "cn-hangzhou", "OSS_PREFIX": "agent",
        "OSS_ENDPOINT": "https://oss-cn-hangzhou.aliyuncs.com",
    }
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    for key in LOG_LIMITS:
        monkeypatch.delenv(key, raising=False)

    store = Mock()
    store.list.return_value = []
    constructor = Mock(return_value=store)
    monkeypatch.setattr(agent, "PersonAgent", constructor)
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    assert main(["agent", "--port", "8123"]) == 0
    assert run.call_args.kwargs == {"host": "127.0.0.1", "port": 8123, "access_log": False}
    with client_type(run.call_args.args[0], base_url="http://127.0.0.1") as client:
        assert client.get("/memories").status_code == 401
        client.headers["Authorization"] = "Bearer memory-key"
        assert client.get("/memories").json() == []
        assert client.get("/memories", headers={"Host": "other.test"}).status_code == 400

    args = constructor.call_args.kwargs
    assert all(option not in args for option, _ in LOG_LIMITS.values())
    assert args["user_id"] == "alice" and args["agent_id"] == "bot" and args["model"] == "emb-1"
    assert args["oss"] == agent.OSSConfig(
        "test-bucket", "cn-hangzhou", "agent", env["OSS_ENDPOINT"]
    )
    request = httpx.Request("POST", env["EMBEDDING_URL"])
    response = httpx.Response(200, request=request, json={"data": [{"embedding": [1, 2]}]})
    post = Mock(return_value=response)
    monkeypatch.setattr(httpx, "post", post)
    assert args["embed"]("tea") == [1, 2]
    post.assert_called_once_with(httpx.URL(env["EMBEDDING_URL"]),
                                 headers={"Authorization": "Bearer embed-key"},
                                 json={"model": "emb-1", "input": "tea"},
                                 timeout=30, follow_redirects=False)
    post.return_value = httpx.Response(302, request=request)
    with pytest.raises(httpx.HTTPStatusError):
        args["embed"]("tea")

    for key, (_, value) in LOG_LIMITS.items():
        monkeypatch.setenv(key, str(value))
    assert main(["agent"]) == 0
    for option, value in LOG_LIMITS.values():
        assert constructor.call_args.kwargs[option] == value


@pytest.mark.parametrize("model", [None, "stored-v1"])
def test_agent_cli_vector_only(client_type, monkeypatch, model):
    uvicorn = pytest.importorskip("uvicorn")
    monkeypatch.delenv("EMBEDDING_URL", raising=False)
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    if model is not None:
        monkeypatch.setenv("EMBEDDING_MODEL", model)
    monkeypatch.setenv("OSS_BUCKET", "test-bucket")
    monkeypatch.setenv("OSS_REGION", "cn-hangzhou")
    constructor = Mock()
    monkeypatch.setattr(agent, "PersonAgent", constructor)
    monkeypatch.setattr(uvicorn, "run", Mock())
    assert main(["agent"]) == 0
    assert constructor.call_args.kwargs["embed"] is None
    assert constructor.call_args.kwargs["model"] == (model or "default")


@pytest.mark.parametrize("key, value", [
    ("VSAG_LOG_SEGMENT_BYTES", "0"),
    ("VSAG_LOG_SEGMENT_EVENTS", "-1"),
    ("VSAG_COMPACT_AFTER_SEGMENTS", "1.5"),
    ("VSAG_BATCH_MAX_ROWS", "0"),
    ("VSAG_BATCH_MAX_ROWS", "-1"),
    ("VSAG_BATCH_MAX_ROWS", "1.5"),
])
def test_invalid_limit_blocks_startup(client_type, monkeypatch, key, value):
    uvicorn = pytest.importorskip("uvicorn")
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)
    monkeypatch.setenv("OSS_ACCESS_KEY_ID", "test-id")
    monkeypatch.setenv("OSS_ACCESS_KEY_SECRET", "test-secret")
    monkeypatch.setenv("EMBEDDING_URL", "https://model.test/v1/embeddings")
    monkeypatch.setenv("EMBEDDING_MODEL", "emb-1")
    monkeypatch.setenv("OSS_BUCKET", "test-bucket")
    monkeypatch.setenv("OSS_REGION", "cn-hangzhou")
    for name, (_, valid) in LOG_LIMITS.items():
        monkeypatch.setenv(name, str(valid))
    assert main(["agent"]) == 0
    run.reset_mock()
    monkeypatch.setenv(key, value)
    assert main(["agent"]) == 2
    run.assert_not_called()
