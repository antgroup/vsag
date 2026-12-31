# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Optional HTTP interface for one personal agent."""

import argparse
import logging
import os
import secrets
import sys
from contextlib import asynccontextmanager


def create_app(agent, *, token=None):
    """Wrap one PersonAgent in a FastAPI app. Keep tokenless apps on loopback."""
    from fastapi import FastAPI, HTTPException, Response
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, StrictFloat, StrictInt, StrictStr, conlist
    from starlette.concurrency import run_in_threadpool

    from . import AgentInputError, WriteConflict

    Vector = list[StrictInt | StrictFloat]
    limit = os.getenv("VSAG_BATCH_MAX_ROWS", "1024")
    if not limit.isdecimal() or int(limit) < 1:
        raise ValueError("VSAG_BATCH_MAX_ROWS must be a positive integer")
    max_rows = min(int(limit), sys.maxsize)

    def column(item):
        # Constrain only the outer list, not the individual vector dimensions.
        if hasattr(BaseModel, "model_validate"):
            return conlist(item, max_length=max_rows)
        return conlist(item, max_items=max_rows)  # Pydantic 1

    class Memory(BaseModel, extra="forbid", allow_inf_nan=False):
        id: StrictStr | None = None
        metadata: dict | None = None

    class TextMemory(Memory):
        text: StrictStr

    class VectorMemory(Memory):
        vector: Vector
        text: StrictStr | None = None

    class VectorBatch(BaseModel, extra="forbid", allow_inf_nan=False):
        vectors: column(Vector)
        ids: column(StrictStr) | None = None
        texts: column(StrictStr | None) | None = None
        metadatas: column(dict | None) | None = None

    class Search(BaseModel, extra="forbid", allow_inf_nan=False):
        k: StrictInt = 5
        where: dict | None = None

    class TextSearch(Search):
        query: StrictStr

    class VectorSearch(Search):
        vector: Vector

    @asynccontextmanager
    async def lifespan(app):
        yield
        try:
            # The caller may keep using this agent after the server stops.
            await run_in_threadpool(agent.wait_for_background)
        except (RuntimeError, TimeoutError):
            logging.getLogger(__name__).warning(
                "Agent background maintenance failed during shutdown. Committed writes are durable."
            )

    app = FastAPI(openapi_url=None, lifespan=lifespan)
    app.state.agent = agent
    expected = f"Bearer {token}".encode() if token else None

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(AgentInputError)
    async def invalid_request(request, exc):
        # The default validation response can echo the submitted memory.
        return JSONResponse({"detail": "Invalid request"}, status_code=422)

    @app.middleware("http")
    async def protect(request, call_next):
        if expected:
            provided = request.headers.get("authorization", "").encode()
            if not secrets.compare_digest(provided, expected):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401,
                                    headers={"WWW-Authenticate": "Bearer"})
        elif "origin" in request.headers or request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Forbidden"}, status_code=403)
        try:
            response = await call_next(request)
        except WriteConflict:
            return JSONResponse({"detail": "Concurrent write"}, status_code=409)
        except Exception:
            # Keep provider URLs, request bodies and credentials out of ASGI error logs.
            return JSONResponse({"detail": "Backend failure"}, status_code=502)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.post("/memories")
    def upsert(body: TextMemory | VectorMemory):
        if isinstance(body, VectorMemory):
            if not body.vector:
                raise AgentInputError("Expected a non-empty vector")
            return agent.add(body.vector, id=body.id, text=body.text, metadata=body.metadata)
        return agent.upsert(body.text, id=body.id, metadata=body.metadata)

    @app.post("/memories/batch")
    def add_batch(body: VectorBatch):
        return agent.add_batch(
            body.vectors, ids=body.ids, texts=body.texts, metadatas=body.metadatas,
        )

    @app.get("/memories")
    def memories(offset: int = 0, limit: int = 100):
        return agent.list(offset=offset, limit=limit)

    @app.get("/memories/{id}")
    def get(id: str):
        memory = agent.get(id)
        if memory is None:
            raise HTTPException(404, "Memory not found")
        return memory

    @app.delete("/memories/{id}", status_code=204)
    def delete(id: str):
        if not agent.delete(id):
            raise HTTPException(404, "Memory not found")
        return Response(status_code=204)

    @app.post("/search")
    def search(body: TextSearch | VectorSearch):
        if isinstance(body, VectorSearch):
            if not body.vector:
                raise AgentInputError("Expected a non-empty vector")
            return agent.search_vector(body.vector, k=body.k, where=body.where)
        return agent.search(body.query, k=body.k, where=body.where)

    return app


def _from_env():
    from . import OSSConfig, PersonAgent

    env = os.environ
    if env.get("EMBEDDING_URL"):
        import httpx

        model = env["EMBEDDING_MODEL"]
        url = httpx.URL(env["EMBEDDING_URL"])
        if url.scheme not in ("http", "https") or not url.host:
            raise ValueError("Invalid EMBEDDING_URL")
        key = env.get("EMBEDDING_API_KEY")
        headers = {"Authorization": f"Bearer {key}"} if key else {}

        def embed(text):
            response = httpx.post(url, headers=headers, json={"model": model, "input": text},
                                  timeout=30, follow_redirects=False)
            response.raise_for_status()
            return response.json()["data"][0]["embedding"]
    else:
        embed = None
        model = env.get("EMBEDDING_MODEL", "default")

    config = OSSConfig(bucket=env["OSS_BUCKET"], region=env["OSS_REGION"],
                       prefix=env.get("OSS_PREFIX", "vsag-person-agent"),
                       endpoint=env.get("OSS_ENDPOINT"))
    log_options = {}
    for key, option in (
        ("VSAG_LOG_SEGMENT_BYTES", "segment_bytes"),
        ("VSAG_LOG_SEGMENT_EVENTS", "segment_events"),
        ("VSAG_COMPACT_AFTER_SEGMENTS", "compact_after_segments"),
    ):
        if key in env:
            log_options[option] = int(env[key])
    return PersonAgent(embed=embed, oss=config, model=model,
                       user_id=env.get("VSAG_USER_ID", "default"),
                       agent_id=env.get("VSAG_AGENT_ID", "default"), **log_options)


def main(argv=None, *, prog="pyvsag agent"):
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Serve one personal agent on 127.0.0.1.",
        epilog="Set OSS_BUCKET, OSS_REGION, OSS_ACCESS_KEY_ID and OSS_ACCESS_KEY_SECRET. "
               "For text input, set EMBEDDING_URL and EMBEDDING_MODEL. For vector-only use, "
               "omit EMBEDDING_URL and optionally set EMBEDDING_MODEL (defaults to 'default'). "
               "Optional settings include OSS_PREFIX, "
               "OSS_ENDPOINT, OSS_SESSION_TOKEN, EMBEDDING_API_KEY, VSAG_USER_ID, "
               "VSAG_AGENT_ID and VSAG_AGENT_TOKEN. Batch and log limits are positive integers. "
               "VSAG_BATCH_MAX_ROWS defaults to 1024 per HTTP batch. "
               "VSAG_LOG_SEGMENT_BYTES defaults to 4194304, VSAG_LOG_SEGMENT_EVENTS to 1024 "
               "and VSAG_COMPACT_AFTER_SEGMENTS to 4.",
    )
    parser.add_argument("--port", type=int, default=8000, help="local HTTP port (default 8000)")
    try:
        args = parser.parse_args(argv)
        if not 1 <= args.port <= 65535:
            parser.error("--port must be between 1 and 65535")
    except SystemExit as exc:
        return exc.code

    try:
        import uvicorn
        from starlette.middleware.trustedhost import TrustedHostMiddleware

        app = create_app(_from_env(), token=os.getenv("VSAG_AGENT_TOKEN"))
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    except ImportError:
        print(f'{prog} requires pip install "pyvsag[agent]"', file=sys.stderr)
        return 1
    except KeyError as exc:
        print(f"{prog} requires {exc.args[0]}", file=sys.stderr)
        return 2
    except Exception:
        # Keep credentials and HTTP configuration out of logs.
        print(f"{prog} received an invalid OSS, batch, log or embedding configuration",
              file=sys.stderr)
        return 2
    uvicorn.run(app, host="127.0.0.1", port=args.port, access_log=False)
    return 0
