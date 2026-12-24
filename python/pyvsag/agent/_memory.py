# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Synchronous text and metadata API for a personal VSAG collection."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from collections.abc import Callable, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from functools import partial
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .. import Index, __version__
from ._background import Background
from ._journal import Checkpoint, Journal, Row, WriteConflict, encode, maintenance_warning
from ._oss import OSSConfig, OSSStore


class AgentInputError(ValueError):
    """Invalid memory, query, or paging parameters."""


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
        return {}
    if not isinstance(value, dict):
        raise AgentInputError("Expected a JSON object")
    try:
        # Do not keep caller-owned objects or accept keys that change on recovery.
        result = json.loads(encode(value))
        if result != value:
            raise ValueError()
        return result
    except (TypeError, ValueError, RecursionError) as exc:
        raise AgentInputError("Expected JSON metadata with string keys and finite values") from exc


def _matches(left, right):
    # Python's equality alone would silently discard an update from true to 1.
    return left == right and json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


class PersonAgent:
    """Persist memories in OSS, isolated by user_id and agent_id.

    embed(text) returns one dense vector. Keep model stable for the life of the
    collection. Methods synchronize with OSS on each call, including reads.
    """

    def __init__(
        self,
        embed: Callable[[str], Sequence[float] | np.ndarray],
        oss: OSSConfig,
        *,
        user_id: str = "default",
        agent_id: str = "default",
        model: str = "default",
        segment_bytes: int = 4 * 1024 * 1024,
        segment_events: int = 1024,
        compact_after_segments: int = 4,
    ):
        if not callable(embed):
            raise AgentInputError("embed must be callable")
        for name, value in (
            ("segment_bytes", segment_bytes),
            ("segment_events", segment_events),
            ("compact_after_segments", compact_after_segments),
        ):
            if type(value) is not int or value <= 0:
                raise AgentInputError(f"{name} must be a positive integer")
        self._embed = embed
        self._lock = threading.Lock()
        self._journal = Journal(
            OSSStore(oss), _text(user_id, "user_id"), _text(agent_id, "agent_id"),
            _text(model, "model"),
            segment_bytes=segment_bytes,
            segment_events=segment_events,
            compact_after_segments=compact_after_segments,
        )
        # Keep the SDK's mutable HTTP session private to its worker.
        self._worker_store = OSSStore(oss)
        self._background = Background()
        self._index = None
        self._indexed_digest = None

    def _vector(self, text):
        values = np.asarray(self._embed(text))
        if values.ndim != 1 or not values.size or values.dtype.kind not in "fiu":
            raise ValueError("Embedding service must return one non-empty numeric vector")
        if self._journal.dim is not None and values.size != self._journal.dim:
            raise ValueError("Embedding dimension differs from the persisted dimension")
        with np.errstate(over="ignore", invalid="ignore"):
            vector = np.array(values, dtype=np.float32, order="C", copy=True)
            norm = np.dot(vector, vector)
        if not np.isfinite(norm) or norm <= 0:
            raise ValueError("Embedding must have a finite, nonzero float32 norm")
        return vector

    def upsert(self, text: str, *, id: str | None = None, metadata: dict | None = None) -> dict:
        """Insert or replace a memory. Omit id to generate one. Omitted metadata resets to {}."""
        _text(text, "text")
        if id is None:
            id = uuid.uuid4().hex
        _check_id(id)
        metadata = _metadata(metadata)
        with self._lock:
            journal = self._journal
            journal.refresh()
            old = journal.rows.get(id)
            if old and old.info["text"] == text:
                if _matches(old.info["metadata"], metadata):
                    return deepcopy(old.info)
                vector = old.vector
            else:
                vector = self._vector(text)
            now = datetime.now(timezone.utc).isoformat()
            info = {
                "id": id, "text": text, "metadata": metadata,
                "created_at": old.info["created_at"] if old else now, "updated_at": now,
            }
            self._commit(id, Row(info, vector))
            return deepcopy(info)

    def get(self, id: str) -> dict | None:
        """Return a memory or None if it does not exist."""
        _check_id(id)
        with self._lock:
            self._journal.refresh()
            row = self._journal.rows.get(id)
            return deepcopy(row.info) if row else None

    def list(self, *, offset: int = 0, limit: int = 100) -> list[dict]:
        """List the most recently committed memories first."""
        if type(offset) is not int or offset < 0 or type(limit) is not int or limit < 1:
            raise AgentInputError("offset must be a non-negative integer and limit positive")
        with self._lock:
            self._journal.refresh()
            rows = self._journal.rows
            if offset >= len(rows):
                return []
            page = islice(reversed(rows.values()), offset, min(len(rows), offset + limit))
            return [deepcopy(row.info) for row in page]

    def delete(self, id: str) -> bool:
        """Append a logical deletion. Return False for an absent memory."""
        _check_id(id)
        with self._lock:
            self._journal.refresh()
            if id not in self._journal.rows:
                return False
            self._commit(id, None)
            return True

    def _commit(self, memory_id, row):
        # The position-checked OSS append is the durability boundary. Never enqueue
        # the change itself or depend on a worker running before process exit.
        self._journal.commit(memory_id, row)
        try:
            self._schedule_checkpoint(force=False)
        except Exception:
            maintenance_warning("OSS journal maintenance deferred. The write is durable.")

    def _schedule_checkpoint(self, *, force):
        view = self._journal.checkpoint(force=force)
        if view is None:
            return None
        future = self._background.submit(
            "OSS memory snapshot", partial(self._publish, view), manual=force,
        )
        self._journal.scheduled()
        return future

    def _publish(self, view: Checkpoint) -> bool:
        journal = self._journal
        with self._lock:
            publication = journal.prepare(view)
        if publication is None:
            return False
        try:
            key = journal.publish(publication, self._worker_store)
        except Exception as exc:
            with self._lock:
                journal.failed(publication, conflict=isinstance(exc, WriteConflict))
            raise
        with self._lock:
            journal.published(publication, key)
        journal.retire(publication, self._worker_store)
        return True

    def compact(self) -> bool:
        """Seal pending changes and wait for publication. Return False if already current."""
        with self._lock:
            self._journal.refresh()
            future = self._schedule_checkpoint(force=True)
        return False if future is None else future.result()

    def wait_for_background(self, timeout: float | None = None) -> None:
        """Wait for maintenance without sealing a partial segment.

        Raise TimeoutError without cancelling work, or RuntimeError once for a
        failed automatic snapshot. Committed writes need no flush or wait.
        """
        self._background.wait(timeout)

    def search(self, query: str, k: int = 5, *, where: dict | None = None) -> list[dict]:
        """Return up to k memories by cosine similarity with optional metadata equality filters."""
        _text(query, "query")
        if type(k) is not int or k < 1:
            raise AgentInputError("k must be a positive integer")
        where = _metadata(where)
        with self._lock:
            self._journal.refresh()
            if not self._journal.rows:
                return []
            vector = self._vector(query)
            rows = list(self._journal.rows.values())
            # Filtering the unfiltered top k can discard valid matches further down.
            count = len(rows) if where else min(k, len(rows))
            ids, distances = self._get_index(rows).knn_search(vector, count, "{}")
            hits = []
            for i, distance in zip(ids, distances):
                info = rows[i].info
                metadata = info["metadata"]
                if all(key in metadata and _matches(metadata[key], v) for key, v in where.items()):
                    score = max(-1.0, min(1.0, 1.0 - float(distance)))
                    hits.append(dict(deepcopy(info), score=score))
                    if len(hits) == k:
                        break
            return hits

    def _get_index(self, rows):
        journal = self._journal
        if self._indexed_digest == journal.digest:
            return self._index
        params = {
            "dim": journal.dim, "dtype": "float32", "metric_type": "cosine",
            # Avoid reserving 1024 rows for the first few personal memories.
            "index_param": {"resize_increase_count_bit": 4},
        }
        key = journal.scope + "/index.vsag"
        # A cache upload may race with a newer writer. Bind the snapshot to the
        # exact event sequence (including row order) and the native format.
        tag = hashlib.sha256(journal.digest + encode([__version__, params])).digest()
        index = None
        if self._index is None:
            index = self._load_snapshot(key, tag, params)
        if index is None:
            index = Index("brute_force", params)
            vectors = np.stack([row.vector for row in rows]).astype(np.float32, copy=False)
            ids = np.arange(len(rows), dtype=np.int64)
            if index.build(vectors, ids, len(rows), journal.dim):
                raise RuntimeError("VSAG rejected memory vectors")
            # Built indexes are read-only. Retain this exact instance and digest,
            # even if another query switches the foreground to a newer index.
            try:
                self._background.submit(
                    "VSAG snapshot write", partial(self._save_index, index, key, tag),
                )
            except Exception:
                maintenance_warning("VSAG snapshot write failed. The OSS journal is intact.")
        self._index = index
        self._indexed_digest = journal.digest
        return index

    def _save_index(self, index, key, tag):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "index"
            index.save(path)
            data = path.read_bytes()
        self._worker_store.put(key, tag + hashlib.sha256(data).digest() + data)

    def _load_snapshot(self, key, tag, params):
        try:
            blob = self._journal.store.get(key)
            if not blob or not blob.startswith(tag):
                return None
            # The two SHA-256 digests precede the native bytes.
            data = memoryview(blob)[64:]
            if not data or hashlib.sha256(data).digest() != blob[32:64]:
                return None
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "index"
                path.write_bytes(data)
                index = Index("brute_force", params)
                index.load(path)
            if index.get_num_elements() == len(self._journal.rows):
                return index
        except Exception:
            maintenance_warning("VSAG snapshot read failed. Rebuilding from the OSS journal.")
        return None
