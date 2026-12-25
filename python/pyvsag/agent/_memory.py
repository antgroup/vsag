# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Text and vector API for a personal VSAG collection."""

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
        if embed is not None and not callable(embed):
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
        self._prefix_digest = None
        self._auto_index = embed is None

    def _check_dimension(self, vector):
        if self._journal.dim is not None and vector.size != self._journal.dim:
            raise AgentInputError("Vector dimension differs from the persisted dimension")
        return vector

    def _embed_text(self, text):
        result = self._embed(text)
        try:
            return self._check_dimension(_vector(result))
        except AgentInputError as exc:
            # Bad provider responses are backend errors, not invalid HTTP input.
            raise ValueError(f"Invalid vector from the embedding service. {exc}") from exc

    def upsert(self, text: str, *, id: str | None = None, metadata: dict | None = None) -> dict:
        """Insert or replace a memory. Omit id to generate one. Omitted metadata resets to {}."""
        _text(text, "text")
        if self._embed is None:
            raise AgentInputError("Text writes require embed. Use add for vectors.")
        if id is None:
            id = uuid.uuid4().hex
        _check_id(id)
        return self._write({id: (text, None, _metadata(metadata))}, direct=False)[0]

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
        vectors = _column(vectors, "vectors")
        size = len(vectors)
        if not size:
            raise AgentInputError("Expected at least one vector")
        ids = _column(ids, "ids", size) if ids is not None else [uuid.uuid4().hex for _ in vectors]
        texts = _column(texts, "texts", size) if texts is not None else [None] * size
        metadatas = (_column(metadatas, "metadatas", size)
                     if metadatas is not None else [None] * size)
        entries = {}
        dim = None
        for memory_id, text, vector, metadata in zip(ids, texts, vectors, metadatas, strict=True):
            _check_id(memory_id)
            if memory_id in entries:
                raise AgentInputError("Duplicate ID in batch")
            if text is not None:
                _text(text, "text")
            vector = _vector(vector)
            if dim is not None and vector.size != dim:
                raise AgentInputError("All vectors must have the same dimension")
            dim = vector.size
            entries[memory_id] = (text, vector, _metadata(metadata))
        return self._write(entries, direct=True)

    def _write(self, entries, *, direct):
        with self._lock:
            journal = self._journal
            journal.refresh()
            changes = {}
            results = []
            for memory_id, (text, vector, metadata) in entries.items():
                old = journal.rows.get(memory_id)
                same_text = old is not None and old.info["text"] == text
                if direct:
                    self._check_dimension(vector)
                else:
                    vector = old.vector if same_text else self._embed_text(text)
                if (same_text and _matches(old.info["metadata"], metadata)
                        and (not direct or np.array_equal(vector, old.vector))):
                    results.append(deepcopy(old.info))
                    continue
                now = datetime.now(timezone.utc).isoformat()
                info = {
                    "id": memory_id, "text": text, "metadata": metadata,
                    "created_at": old.info["created_at"] if old else now, "updated_at": now,
                }
                changes[memory_id] = Row(info, vector)
                results.append(deepcopy(info))
            if changes:
                self._commit(changes, direct=direct)
            return results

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
            self._commit({id: None})
            return True

    def _commit(self, changes: dict[str, Row | None], *, direct=False):
        # The position-checked OSS append is the durability boundary. Never enqueue
        # the change itself or depend on a worker running before process exit.
        journal = self._journal
        extend = (journal.digest == self._prefix_digest
                  and all(row is not None and key not in journal.rows for key, row in changes.items()))
        journal.commit(changes)
        try:
            self._schedule_checkpoint(force=False)
        except Exception:
            maintenance_warning("OSS journal maintenance deferred. The write is durable.")
        if extend:
            self._prefix_digest = journal.digest
        self._auto_index |= direct
        if self._auto_index and journal.rows:
            self._queue_index()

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
            journal = self._journal
            journal.refresh()
            before = journal.digest
            future = self._schedule_checkpoint(force=True)
            if self._auto_index and journal.rows and journal.digest != before:
                # A manual seal changes the cache tag without changing row IDs.
                if self._indexed_digest == before:
                    self._install_index(self._index, journal.digest)
                self._queue_index()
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
        if self._embed is None:
            raise AgentInputError("Text queries require embed. Use search_vector for vectors.")
        return self._search(query, None, k, where)

    def search_vector(
        self, vector: Sequence[float] | np.ndarray, k: int = 5, *, where: dict | None = None,
    ) -> list[dict]:
        """Search by cosine similarity without embedding the query."""
        return self._search(None, _vector(vector), k, where)

    def _search(self, query, vector, k, where):
        if type(k) is not int or k < 1:
            raise AgentInputError("k must be a positive integer")
        where = _metadata(where)
        with self._lock:
            self._journal.refresh()
            if vector is not None:
                self._check_dimension(vector)
            if not self._journal.rows:
                return []
            if vector is None:
                vector = self._embed_text(query)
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

    def _index_spec(self):
        journal = self._journal
        params = {
            "dim": journal.dim, "dtype": "float32", "metric_type": "cosine",
            # Avoid reserving 1024 rows for the first few personal memories.
            "index_param": {"resize_increase_count_bit": 4},
        }
        key = journal.scope + "/index.vsag"
        # A cache upload may race with a newer writer. Bind the snapshot to the
        # exact event sequence (including row order) and the native format.
        tag = hashlib.sha256(journal.digest + encode([__version__, params])).digest()
        return key, tag, params

    @staticmethod
    def _build_index(rows, params, prefix=None):
        if prefix is None:
            index = Index("brute_force", params)
            start, write = 0, index.build
        else:
            index = prefix
            start, write = index.get_num_elements(), index.add
        vectors = np.stack([row.vector for row in rows[start:]]).astype(np.float32, copy=False)
        ids = np.arange(start, len(rows), dtype=np.int64)
        if write(vectors, ids, len(ids), params["dim"]):
            raise RuntimeError("VSAG rejected memory vectors")
        return index

    def _install_index(self, index, digest):
        self._index = index
        self._indexed_digest = self._prefix_digest = digest

    def _get_index(self, rows):
        digest = self._journal.digest
        if self._indexed_digest == digest:
            return self._index
        key, tag, params = self._index_spec()
        if self._indexed_digest is None:
            index = self._load_snapshot(key, tag, params)
            if index is not None:
                self._install_index(index, digest)
                return index
        # A query racing a background build must see the latest committed rows.
        index = self._build_index(rows, params)
        self._install_index(index, digest)
        self._queue_index()
        return index

    def _queue_index(self):
        try:
            self._background.submit("VSAG snapshot write", self._persist_index)
        except Exception:
            maintenance_warning("VSAG snapshot write failed. The OSS journal is intact.")

    def _persist_index(self):
        # Coalesced work captures the latest view at dispatch, not on every add.
        with self._lock:
            journal = self._journal
            if not journal.rows:
                return
            digest = journal.digest
            key, tag, params = self._index_spec()
            if self._indexed_digest == digest:
                index = self._index
            else:
                rows = tuple(journal.rows.values())
                # Only local, append-only changes preserve native row IDs. Detach
                # the prefix before mutation. This worker also serializes all saves.
                prefix = self._index if self._prefix_digest == digest else None
                self._index = index = None
                self._prefix_digest = digest
        if index is None:
            index = self._build_index(rows, params, prefix)
            with self._lock:
                if self._index is not None:
                    return  # A racing query already built and queued a newer index.
                if journal.digest != digest:
                    # Retain the completed prefix for the next queued add, but
                    # never publish it as the result of a later journal version.
                    if self._prefix_digest == journal.digest:
                        self._index = index
                        self._indexed_digest = digest
                    return
                self._install_index(index, digest)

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
