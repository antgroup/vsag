# Copyright 2026 The VSAG Authors. All Rights Reserved.
# Licensed under the Apache License, Version 2.0.

"""Serialize publications per agent, retaining only the latest pending view of each kind."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass

from ._journal import WriteConflict, maintenance_warning


@dataclass
class _Job:
    run: Callable
    future: Future
    manual: bool


class Background:
    def __init__(self):
        # Workers start on demand. The executor drains on normal interpreter exit.
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pyvsag-agent")
        self._idle = threading.Condition()
        self._pending: dict[str, _Job] = {}
        self._running = False
        self._error = None

    def submit(self, kind: str, run: Callable, *, manual=False) -> Future:
        with self._idle:
            job = self._pending.get(kind)
            if job is None:
                future = self._pool.submit(self._run, kind)
                self._pending[kind] = _Job(run, future, manual)
                return future
            # A newer sealed prefix includes all changes covered by the older one.
            # Explicit compact() callers can wait on the same publication.
            job.run = run
            job.manual |= manual
            return job.future

    def _run(self, kind):
        with self._idle:
            job = self._pending.pop(kind)
            self._running = True
        try:
            return job.run()
        except Exception as exc:
            if job.manual:
                raise
            if isinstance(exc, WriteConflict):
                # A competing publisher advanced the manifest. The next foreground
                # refresh follows it, with later changes still in the journal.
                return False
            # Avoid retaining exception tracebacks, provider details or snapshot data.
            message = f"{kind} failed. Committed OSS writes are durable."
            with self._idle:
                self._error = message
            maintenance_warning(message)
        finally:
            with self._idle:
                self._running = False
                self._idle.notify_all()

    def wait(self, timeout):
        with self._idle:
            if not self._idle.wait_for(lambda: not self._running and not self._pending, timeout):
                raise TimeoutError("Agent background maintenance is still running")
            error, self._error = self._error, None
        if error:
            raise RuntimeError(error)
