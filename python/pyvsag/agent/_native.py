# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""CFFI ownership, host callbacks and error conversion for vsag::PersonAgent."""

from __future__ import annotations

import itertools
import json
import logging
import os
import threading
import warnings
import weakref

from .._lib import ffi, lib
from ._oss import AppendConflict, InvalidOffset


class AgentInputError(ValueError):
    """Invalid memory, query, or paging parameters."""


class WriteConflict(RuntimeError):
    """Another writer committed at this position. Read the current value before retrying."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


class _Host:
    def __init__(self, store, worker_store):
        # The native worker and foreground calls must not share an SDK session.
        self.store = store
        self.worker_store = worker_store
        self.local = threading.local()
        self.tags = itertools.count(1)
        self.waiters = {}
        self.lock = threading.Lock()

    def record_failure(self, exc):
        # A manual compact() can receive an exception from the native worker.
        # Only keep exceptions while the calls that can observe them are alive.
        tag = next(self.tags)
        if hasattr(self.local, "errors"):
            self.local.errors[tag] = exc
        else:
            with self.lock:
                for errors in self.waiters.values():
                    errors[tag] = exc
        return tag


@ffi.callback("vsag_agent_callback_fn", error=-1)
def _callback(context, operation, key, offset, data, length, reply, target):
    host = ffi.from_handle(context)
    local = host.local
    store = host.store if hasattr(local, "embed") else host.worker_store
    local.in_callback = True
    try:
        op = ffi.string(operation)
        key = ffi.string(key).decode()
        if op == b"warning":
            message = ffi.buffer(data, length)[:].decode()
            try:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            except RuntimeWarning:
                logging.getLogger(__name__).warning(message)
        elif op == b"embed":
            vector = local.embed(ffi.buffer(data, length)[:].decode())
            reply(target, ffi.from_buffer(vector), vector.nbytes, 0)
        elif op == b"size":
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
            raise RuntimeError("Unknown native agent callback")
        return 0
    except InvalidOffset:
        return 2
    except AppendConflict:
        return 3
    except BaseException as exc:
        # Never unwind through C. A lost append response can be recovered by a
        # subsequent read, so propagate only if the whole operation failed.
        reply(target, ffi.NULL, 0, host.record_failure(exc))
        return -1
    finally:
        del local.in_callback


def _check(error, errors=None, *, text=False):
    if error == ffi.NULL:
        return
    try:
        code = lib.vsag_error_code(error)
        if code == lib.VSAG_AGENT_CALLBACK_ERROR and errors:
            tag = lib.vsag_agent_callback_tag(error)
            if tag in errors:
                raise errors[tag]
        message = ffi.string(lib.vsag_error_message(error)).decode("utf-8", "replace")
    finally:
        lib.vsag_error_destroy(error)
    if code == lib.VSAG_AGENT_WRITE_CONFLICT:
        raise WriteConflict(message)
    if code == lib.VSAG_AGENT_TIMEOUT:
        raise TimeoutError(message)
    if code == lib.VSAG_INVALID_ARGUMENT:
        if text:
            raise ValueError(f"Invalid vector from the embedding service. {message}")
        raise AgentInputError(message)
    raise RuntimeError(message)


def _destroy(pid, agent, context, callback):
    # Keep both CFFI objects alive until the native worker has joined, including
    # interpreter shutdown. A child after fork cannot join the parent's thread.
    if pid == os.getpid():
        lib.vsag_agent_destroy(agent)


class NativeAgent:
    def __init__(self, store, worker_store, embed, options):
        host = _Host(store, worker_store)
        context = ffi.new_handle(host)
        agent = ffi.new("vsag_agent_t**")
        try:
            create = lib.vsag_agent_create
        except AttributeError as exc:
            raise ImportError("Rebuild libvsag_c with the native PersonAgent binding") from exc
        _check(create(encode(options), _callback, context, agent))
        self._agent = agent[0]
        self._host = host
        self._embed = embed
        self._pid = os.getpid()
        weakref.finalize(self, _destroy, self._pid, self._agent, context, _callback)

    def call(self, op, vectors=None, **fields):
        if self._pid != os.getpid():
            raise RuntimeError("Create a new PersonAgent after fork")
        data, rows, dim = ffi.NULL, 0, 0
        if vectors is not None:
            rows, dim = vectors.shape
            data = ffi.from_buffer("const float[]", vectors)
        out = ffi.new("char**")
        request = encode(dict(op=op, **fields))
        host = self._host
        local = host.local
        if hasattr(local, "embed") or hasattr(local, "in_callback"):
            raise RuntimeError("An agent callback cannot reenter the same PersonAgent")
        errors = {}
        local.embed, local.errors = self._embed, errors
        try:
            if op == "compact":
                with host.lock:
                    host.waiters[id(errors)] = errors
            error = lib.vsag_agent_call(self._agent, request, data, rows, dim, out)
            _check(error, errors, text=op in ("upsert", "search"))
            result = json.loads(ffi.string(out[0]))
        finally:
            if op == "compact":
                with host.lock:
                    del host.waiters[id(errors)]
            del local.embed, local.errors
            errors.clear()
            lib.vsag_string_destroy(out[0])
        if isinstance(result, list):
            for row in result:
                row["metadata"] = json.loads(row["metadata"])
        elif isinstance(result, dict):
            result["metadata"] = json.loads(result["metadata"])
        return result
