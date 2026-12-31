# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Text and vector API for a personal VSAG collection."""

from __future__ import annotations

import json
import logging
import math
import re
import sys
import uuid
from collections.abc import Callable, Sequence

import numpy as np

from ._native import AgentInputError, NativeAgent, encode
from ._oss import OSSConfig


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise AgentInputError(f"{name} must be a non-empty string")
    try:
        value.encode()
    except UnicodeEncodeError as exc:
        raise AgentInputError(f"{name} must be valid UTF-8") from exc
    return value


def _check_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", value):
        raise AgentInputError("id must contain 1-128 letters, digits, '_' or '-'")


def _metadata(value):
    if value is None:
        return "{}"
    if not isinstance(value, dict):
        raise AgentInputError("Expected a JSON object")
    try:
        # Do not keep caller-owned objects or accept keys that change on recovery.
        result = encode(value)
        if json.loads(result) != value:
            raise ValueError()
        return result.decode()
    except (TypeError, ValueError, RecursionError) as exc:
        raise AgentInputError("Expected JSON metadata with string keys and finite values") from exc


def _vector(value) -> np.ndarray:
    # NumPy silently promotes mixed lists such as [True, 1] to integer arrays.
    if isinstance(value, (list, tuple)) and any(isinstance(x, (bool, np.bool_)) for x in value):
        raise AgentInputError("Vector components must be numbers")
    try:
        values = np.asarray(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise AgentInputError("Invalid vector") from exc
    if values.ndim != 1 or not values.size or values.dtype.kind not in "fiu":
        raise AgentInputError("Expected one non-empty numeric vector")
    with np.errstate(over="ignore", invalid="ignore"):
        vector = np.array(values, dtype=np.float32, order="C", copy=True)
        norm = np.dot(vector, vector)
    if not np.isfinite(norm) or norm <= 0:
        raise AgentInputError("Vector must have a finite, nonzero float32 norm")
    vector.flags.writeable = False
    return vector


def _column(values, name, size=None):
    if (not isinstance(values, (Sequence, np.ndarray))
            or isinstance(values, (str, bytes, bytearray))
            or (isinstance(values, np.ndarray) and values.ndim == 0)):
        raise AgentInputError(f"{name} must be a sequence")
    if size is not None and len(values) != size:
        raise AgentInputError(f"{name} must have one entry per vector")
    return tuple(values)


def _matrix(vectors):
    if isinstance(vectors, np.ndarray):
        if vectors.ndim != 2 or min(vectors.shape) < 1 or vectors.dtype.kind not in "fiu":
            raise AgentInputError("Expected a non-empty numeric matrix")
        # The GIL is released during the native call. Do not borrow mutable caller data.
        with np.errstate(over="ignore", invalid="ignore"):
            return np.array(vectors, dtype=np.float32, order="C", copy=True)
    rows = _column(vectors, "vectors")
    if not rows:
        raise AgentInputError("Expected at least one vector")
    try:
        return np.stack([_vector(row) for row in rows])
    except ValueError as exc:
        raise AgentInputError("Expected valid vectors with the same dimension") from exc


def _embed_vector(embed, text):
    result = embed(text)
    try:
        return _vector(result)
    except AgentInputError as exc:
        # Bad provider responses are backend errors, not invalid HTTP input.
        logging.getLogger(__name__).warning(
            "Invalid embedding vector. Expected a numeric vector with a finite, nonzero norm."
        )
        raise ValueError(f"Invalid vector from the embedding service. {exc}") from exc


def _k(value):
    if type(value) is not int or value < 1:
        raise AgentInputError("k must be a positive integer")
    return min(value, sys.maxsize)


class PersonAgent:
    """Persist memories in OSS, isolated by user_id and agent_id.

    Pass embed(text) to enable text queries and writes, or use add, add_batch and
    search_vector with precomputed vectors. All vectors in a collection must
    share the same embedding space. Reads and writes synchronize with OSS.
    """

    def __init__(
        self,
        embed: Callable[[str], Sequence[float] | np.ndarray] | None = None,
        oss: OSSConfig | None = None,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        model: str = "default",
        segment_bytes: int = 4 * 1024 * 1024,
        segment_events: int = 1024,
        compact_after_segments: int = 4,
    ):
        if oss is None:
            raise AgentInputError("oss is required")
        if not isinstance(oss, OSSConfig):
            raise AgentInputError("oss must be an OSSConfig")
        if embed is not None and not callable(embed):
            raise AgentInputError("embed must be callable")
        for name, value in (
            ("segment_bytes", segment_bytes),
            ("segment_events", segment_events),
            ("compact_after_segments", compact_after_segments),
        ):
            if type(value) is not int or value <= 0:
                raise AgentInputError(f"{name} must be a positive integer")
        options = dict(
            oss=dict(bucket=oss.bucket, region=oss.region, prefix=oss.prefix, endpoint=oss.endpoint),
            user_id=_text(user_id, "user_id"), agent_id=_text(agent_id, "agent_id"),
            model=_text(model, "model"), segment_bytes=min(segment_bytes, sys.maxsize),
            segment_events=min(segment_events, sys.maxsize),
            compact_after_segments=min(compact_after_segments, sys.maxsize),
            embed=embed is not None,
        )
        self._has_embed = embed is not None
        callback = (lambda text: _embed_vector(embed, text)) if self._has_embed else None
        self._native = NativeAgent(callback, options)

    def upsert(self, text: str, *, id: str | None = None, metadata: dict | None = None) -> dict:
        """Insert or replace a memory. Omit id to generate one. Omitted metadata resets to {}."""
        _text(text, "text")
        if not self._has_embed:
            raise AgentInputError("Text writes require embed. Use add for vectors.")
        if id is None:
            id = uuid.uuid4().hex
        _check_id(id)
        return self._native.call("upsert", id=id, text=text, metadata=_metadata(metadata))

    def add(
        self, vector: Sequence[float] | Sequence[Sequence[float]] | np.ndarray, *,
        id: str | None = None,
        text: str | None = None, metadata: dict | None = None,
        ids: Sequence[str] | None = None, texts: Sequence[str | None] | None = None,
        metadatas: Sequence[dict | None] | None = None,
    ) -> dict | list[dict]:
        """Persist one vector or a matrix of vectors without calling embed.

        Reusing an ID replaces the record. Omitted text and metadata become None
        and {} respectively. A matrix takes plural columns and returns a list.
        """
        matrix = (vector.ndim == 2 if isinstance(vector, np.ndarray) else
                  isinstance(vector, Sequence) and len(vector) > 0
                  and isinstance(vector[0], (list, tuple, np.ndarray)))
        if matrix or ids is not None or texts is not None or metadatas is not None:
            if id is not None or text is not None or metadata is not None:
                raise AgentInputError("Cannot mix single-record and batch fields")
            return self.add_batch(vector, ids, texts, metadatas)
        return self.add_batch([vector], None if id is None else [id], [text], [metadata])[0]

    def add_batch(
        self, vectors: Sequence[Sequence[float]] | np.ndarray,
        ids: Sequence[str] | None = None,
        texts: Sequence[str | None] | None = None,
        metadatas: Sequence[dict | None] | None = None,
    ) -> list[dict]:
        """Validate a dense batch and persist its changes in one OSS append.

        Columns correspond by position. IDs must be unique within the batch.
        Omit ids to generate them. Results follow input order, including unchanged
        rows. Use stable IDs when retrying a request with an uncertain outcome.
        """
        matrix = _matrix(vectors)
        size = len(matrix)
        fields = {}
        if ids is not None:
            fields["ids"] = _column(ids, "ids", size)
            for memory_id in fields["ids"]:
                _check_id(memory_id)
        if texts is not None:
            fields["texts"] = _column(texts, "texts", size)
            for text in fields["texts"]:
                if text is not None:
                    _text(text, "text")
        if metadatas is not None:
            fields["metadatas"] = [
                _metadata(value) for value in _column(metadatas, "metadatas", size)
            ]
        return self._native.call("add_batch", matrix, **fields)

    def get(self, id: str) -> dict | None:
        """Return a memory or None if it does not exist."""
        _check_id(id)
        return self._native.call("get", id=id)

    def list(self, *, offset: int = 0, limit: int = 100) -> list[dict]:
        """List the most recently committed memories first."""
        if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
            raise AgentInputError("offset must be a non-negative integer and limit positive")
        return self._native.call("list", offset=min(offset, sys.maxsize), limit=min(limit, sys.maxsize))

    def delete(self, id: str) -> bool:
        """Append a logical deletion. Return False for an absent memory."""
        _check_id(id)
        return self._native.call("delete", id=id)

    def compact(self) -> bool:
        """Seal pending changes and wait for publication. Return False if already current."""
        return self._native.call("compact")

    def wait_for_background(self, timeout: float | None = None) -> None:
        """Wait without sealing a segment or cancelling work when the timeout expires."""
        fields = {} if timeout is None else {"timeout_ms": max(0, math.ceil(timeout * 1000))}
        self._native.call("wait", **fields)

    def search(self, query: str, k: int = 5, *, where: dict | None = None) -> list[dict]:
        """Search by cosine similarity with optional metadata equality filters."""
        _text(query, "query")
        if not self._has_embed:
            raise AgentInputError("Text queries require embed. Use search_vector for vectors.")
        return self._native.call("search", query=query, k=_k(k), where=_metadata(where))

    def search_vector(
        self, vector: Sequence[float] | np.ndarray, k: int = 5, *, where: dict | None = None,
    ) -> list[dict]:
        """Search by cosine similarity without embedding the query."""
        return self._native.call(
            "search_vector", _vector(vector).reshape(1, -1), k=_k(k), where=_metadata(where),
        )
