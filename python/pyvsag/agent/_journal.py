# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Segmented OSS journal. Only an append at the expected byte position commits a change."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import re
import uuid
import warnings
from dataclasses import dataclass
from io import BytesIO

import numpy as np

from ._oss import AppendConflict, InvalidOffset, OSSStore


class WriteConflict(RuntimeError):
    """Another writer committed at this position. Read the current value before retrying."""


class _Retired(Exception):
    """A concurrent compactor may have removed the object under a reader."""


# One fixed-width pointer per checkpoint. Recovery needs a single suffix GET.
_POINTER_SIZE = 65  # SHA-256 in hex followed by LF
_RETIRED = b"compacted\n"


def maintenance_warning(message):
    try:
        warnings.warn(message, RuntimeWarning, stacklevel=2)
    except RuntimeWarning:
        # Even under -Werror, maintenance cannot invalidate an acknowledged write.
        logging.getLogger(__name__).warning(message)


def _check_pointer(line, end):
    if end % _POINTER_SIZE or not re.fullmatch(rb"[0-9a-f]{64}\n", line):
        raise RuntimeError("Invalid OSS memory manifest")


def encode(data) -> bytes:
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


@dataclass(frozen=True)
class Row:
    info: dict
    vector: np.ndarray

    def dump(self):
        data = self.vector.astype("<f4", copy=False).tobytes()
        return {"info": self.info, "vector": base64.b64encode(data).decode("ascii")}

    @classmethod
    def load(cls, item, dim):
        vector = np.frombuffer(base64.b64decode(item["vector"], validate=True), dtype="<f4")
        if not vector.size or not np.isfinite(vector).all() or not vector.any():
            raise ValueError("invalid vector")
        if dim is not None and vector.size != dim:
            raise ValueError("inconsistent vector dimension")
        info = item["info"]
        if not isinstance(info["id"], str) or not isinstance(info["metadata"], dict):
            raise ValueError("invalid memory")
        return cls(info, vector)


@dataclass(frozen=True)
class Checkpoint:
    """An immutable view immediately before the first event in successor."""

    successor: str
    digest: bytes
    dim: int
    rows: tuple[Row, ...]


@dataclass(frozen=True)
class Publication:
    """Bind a sealed view to a manifest slot when its worker starts."""

    checkpoint: Checkpoint
    position: int
    previous: str | None
    segments: tuple[str, ...]


class Journal:
    """Keep live rows in commit order. The caller serializes access to this instance."""

    def __init__(self, store: OSSStore, user_id: str, agent_id: str, model: str, *,
                 segment_bytes: int, segment_events: int, compact_after_segments: int):
        self.store = store
        self.scope = hashlib.sha256(encode([user_id, agent_id])).hexdigest()
        self.model = model
        self.segment_bytes = segment_bytes
        self.segment_events = segment_events
        self.compact_after_segments = compact_after_segments
        self.dim = None
        self.rows: dict[str, Row] = {}
        self.digest = bytes.fromhex(self.scope)

        # Legacy single-object journals are also the first segment of the new layout.
        self._first = self.scope + "/events"
        self._manifest = self.scope + "/manifest"
        self._manifest_end = 0
        self._snapshot = None
        self._closed = []
        self._scheduled = 0
        self._reload = False
        self.key = self._first
        self.position = 0
        self._count = 0

    def _segment(self, name):
        if not re.fullmatch("[0-9a-f]{32}", name):
            raise ValueError("invalid journal segment name")
        return self.scope + "/segments/" + name

    @staticmethod
    def _header(digest):
        return b"VSAGLOG2 " + digest.hex().encode() + b"\n"

    def refresh(self):
        # A concurrent publisher may retire a snapshot or segment between two GETs.
        # Restart from a newer pointer only, never interpret missing history as empty.
        cold = self.key == self._first and not self.position
        for attempt in range(3):
            try:
                if cold or attempt or self._reload:
                    self._restore(require_new=bool(attempt) or self._reload)
                while self._read_segment():
                    pass
                return
            except (_Retired, InvalidOffset):
                continue
        raise RuntimeError("OSS memory journal disappeared during recovery")

    def _restore(self, *, require_new):
        pointer = self.store.tail(self._manifest, _POINTER_SIZE)
        if pointer is None and not require_new and not self._manifest_end:
            return
        if pointer is None or pointer[1] <= self._manifest_end:
            raise RuntimeError("OSS memory journal disappeared or shrank")
        line, end = pointer
        _check_pointer(line, end)
        key = self.scope + "/snapshots/" + line[:-1].decode()
        data = self.store.get(key)
        if data is None:
            raise _Retired()
        if hashlib.sha256(data).hexdigest().encode() != line[:-1]:
            raise RuntimeError("Invalid OSS memory snapshot checksum")

        try:
            source = BytesIO(data)
            meta = json.loads(source.readline())
            if (meta["v"] != 1 or meta["scope"] != self.scope or meta["end"] != end
                    or type(meta["dim"]) is not int or meta["dim"] <= 0):
                raise ValueError("invalid snapshot metadata")
            if meta["model"] != self.model:
                raise RuntimeError("Embedding model differs from the persisted model")
            digest = bytes.fromhex(meta["digest"])
            segment = self._segment(meta["next"])
            rows = {}
            for entry in source:
                row = Row.load(json.loads(entry), meta["dim"])
                rows[row.info["id"]] = row
            if len(rows) != meta["count"] or len(digest) != 32:
                raise ValueError("invalid snapshot contents")
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Invalid OSS memory snapshot") from exc

        self.rows, self.dim, self.digest = rows, meta["dim"], digest
        self._manifest_end, self._snapshot = end, key
        self._closed.clear()
        self._scheduled = 0
        self._reload = False
        self.key, self.position, self._count = segment, 0, 0

    def _read_segment(self):
        """Apply one verified tail. A seal names its only legal successor."""
        if self.position:
            size = self.store.size(self.key)
            if size is None or size < self.position:
                raise _Retired()
            if size == self.position:
                return False
        tail = self.store.get(self.key, self.position)
        if tail is None and self.key == self._first and not self.position:
            return False
        if tail is None or tail == _RETIRED:
            raise _Retired()
        if not tail or not tail.endswith(b"\n"):
            raise RuntimeError("Incomplete OSS memory journal")

        source = BytesIO(tail)
        if not self.position and self.key != self._first:
            header = source.readline()
            if header != self._header(self.digest):
                raise RuntimeError("Invalid OSS memory journal segment header")
            self.position = len(header)
        for line in source:
            checksum, _, payload = line[:-1].partition(b" ")
            digest = hashlib.sha256(self.digest + payload).digest()
            if checksum != digest.hex().encode():
                raise RuntimeError("Invalid OSS memory journal checksum or event order")
            try:
                event = json.loads(payload)
                if event["model"] != self.model:
                    raise RuntimeError("Embedding model differs from the persisted model")
                if event["v"] == 2 and event["op"] == "seal":
                    if source.tell() != len(tail) or not self._count:
                        raise ValueError("misplaced segment seal")
                    self._switch(self._segment(event["next"]), digest, 0)
                    return True
                if event["v"] != 1:
                    raise RuntimeError("Unsupported OSS memory journal version")
                row = None
                if event["op"] == "upsert":
                    row = Row.load(event, self.dim)
                    if row.info["id"] != event["id"]:
                        raise ValueError("inconsistent memory ID")
                elif event["op"] != "delete" or event["id"] not in self.rows:
                    raise ValueError("invalid operation")
                self._apply(event["id"], row)
                self.position += len(line)
                self.digest = digest
            except (KeyError, TypeError, ValueError) as exc:
                raise RuntimeError("Invalid OSS memory journal event") from exc
        return False

    @staticmethod
    def _line(event, previous):
        payload = encode(event)
        digest = hashlib.sha256(previous + payload).digest()
        return digest.hex().encode() + b" " + payload + b"\n", digest

    def _append(self, data, *, successor=None):
        try:
            self.store.append(self.key, self.position, data)
        except Exception as exc:
            # A lost acknowledgement may surface as a timeout or an SDK retry
            # conflict. Only the complete payload at the original offset counts.
            try:
                tail = self.store.get(self.key, self.position)
            except InvalidOffset:
                tail = None
            if tail and tail.startswith(data):
                return
            if not isinstance(exc, AppendConflict):
                raise
            # Only a different record at this exact offset proves we lost the seal.
            # If the old segment was retired meanwhile, our successor may be live.
            if successor and tail and tail != _RETIRED:
                self.store.delete(successor)
            raise WriteConflict("Memory changed concurrently. Refresh and retry.") from exc

    def commit(self, changes: dict[str, Row | None]):
        """Append all changed rows at one position, retaining the v1 replay format."""
        output = BytesIO()
        digest = self.digest
        for memory_id, row in changes.items():
            event = {"v": 1, "model": self.model, "id": memory_id, "op": "delete"}
            if row is not None:
                event.update(op="upsert", **row.dump())
            line, digest = self._line(event, digest)
            output.write(line)

        # Do not change the live view or its cursor until OSS confirms every byte.
        data = output.getvalue()
        self._append(data)
        for memory_id, row in changes.items():
            self._apply(memory_id, row)
        self.position += len(data)
        self.digest = digest

    def _apply(self, memory_id, row):
        self.rows.pop(memory_id, None)
        if row is not None:
            self.dim = row.vector.size
            self.rows[memory_id] = row
        self._count += 1

    def _switch(self, key, digest, position):
        self._closed.append(self.key)
        self.key, self.digest, self.position, self._count = key, digest, position, 0

    def _rotate(self):
        name = uuid.uuid4().hex
        key = self._segment(name)
        seal, digest = self._line(
            {"v": 2, "model": self.model, "op": "seal", "next": name}, self.digest,
        )
        # Create a nonempty successor before linking it. A delayed writer can never
        # recreate a retired segment at offset zero. Only the winning seal is followed.
        header = self._header(digest)
        try:
            self.store.append(key, 0, header)
        except AppendConflict:
            if self.store.get(key) != header:
                raise
        self._append(seal, successor=key)
        self._switch(key, digest, len(header))

    def checkpoint(self, *, force=False) -> Checkpoint | None:
        if not force and self._count < self.segment_events and self.position < self.segment_bytes:
            return None
        if self._count:
            self._rotate()
        if not self._closed:
            return None
        if not force and len(self._closed) - self._scheduled < self.compact_after_segments:
            return None
        # Rows are replaced, never mutated. Only copy references under the writer lock.
        return Checkpoint(self.key, self.digest, self.dim, tuple(self.rows.values()))

    def scheduled(self):
        self._scheduled = len(self._closed)

    def prepare(self, checkpoint: Checkpoint) -> Publication | None:
        # A previous queued publication may have advanced the manifest. Locate the
        # still-unpublished prefix by segment identity, never by a stale count.
        if self._reload:
            raise WriteConflict("A newer OSS memory snapshot was published")
        if checkpoint.successor == self.key:
            count = len(self._closed)
        elif checkpoint.successor in self._closed:
            count = self._closed.index(checkpoint.successor)
        else:
            return None  # Already covered by a snapshot loaded during refresh.
        if not count:
            return None
        return Publication(checkpoint, self._manifest_end, self._snapshot,
                           tuple(self._closed[:count]))

    def failed(self, publication: Publication, *, conflict: bool):
        if publication.position == self._manifest_end:
            self._reload = conflict
            if self._scheduled == len(publication.segments):
                self._scheduled = 0

    def published(self, publication: Publication, key: str):
        # Only advance the pointer. The live rows, digest, cursor and any newer
        # sealed segments belong to the foreground and must never be rolled back.
        if publication.position == self._manifest_end:
            count = len(publication.segments)
            assert tuple(self._closed[:count]) == publication.segments
            del self._closed[:count]
            self._scheduled = max(0, self._scheduled - count)
            self._snapshot = key
            self._manifest_end += _POINTER_SIZE

    def publish(self, publication: Publication, store: OSSStore) -> str:
        """Worker only. Use immutable scope/model/paths and the detached view."""
        view = publication.checkpoint
        end = publication.position + _POINTER_SIZE
        meta = {
            "v": 1, "scope": self.scope, "model": self.model, "dim": view.dim,
            "digest": view.digest.hex(), "count": len(view.rows), "end": end,
            "next": view.successor.rsplit("/", 1)[1],
        }
        output = BytesIO()
        output.write(encode(meta) + b"\n")
        for row in view.rows:
            output.write(encode(row.dump()) + b"\n")
        data = output.getvalue()
        name = hashlib.sha256(data).hexdigest()
        key = self.scope + "/snapshots/" + name
        store.put(key, data)
        if store.get(key) != data:
            raise RuntimeError("OSS memory snapshot verification failed")

        pointer = name.encode() + b"\n"
        try:
            store.append(self._manifest, publication.position, pointer)
        except Exception as exc:
            # A timeout can arrive after OSS committed the pointer. Check its identity
            # before acting on the failure. An indeterminate append must never trigger GC.
            latest = store.tail(self._manifest, _POINTER_SIZE)
            if latest is None or latest[1] < end:
                raise
            if latest != (pointer, end):
                _check_pointer(*latest)
                # Another writer may have already published the following slot.
                # Check our original position before declaring either outcome.
                suffix = store.get(self._manifest, publication.position) or b""
                offset = latest[1] - end
                if suffix[offset:offset + _POINTER_SIZE] != latest[0]:
                    raise RuntimeError("Inconsistent OSS memory manifest") from exc
                slot = suffix[:_POINTER_SIZE]
                _check_pointer(slot, end)
                if slot == pointer:
                    return key
                # The snapshot hash includes its intended manifest slot. Once a
                # different pointer wins, no future publication can reference it.
                if latest[0] != pointer:
                    self._retire(store, key)
                raise WriteConflict("A newer OSS memory snapshot was published") from exc
        return key

    def retire(self, publication: Publication, store: OSSStore):
        for old in publication.segments:
            self._retire(store, old)
        if publication.previous:
            self._retire(store, publication.previous)

    def _retire(self, store, old):
        try:
            if old == self._first:
                # Fence stale offset-zero writers, including legacy clients.
                store.put(old, _RETIRED)
            else:
                store.delete(old)
        except Exception:
            maintenance_warning("Could not retire an old OSS memory object.")
