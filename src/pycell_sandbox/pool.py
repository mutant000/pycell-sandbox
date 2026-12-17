"""Bounded concurrent execution of independent cell sequences."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor

from .policy import SandboxPolicy
from .protocol import CellResult, SandboxError, Status
from .session import Sandbox


class SandboxPool:
    """Runs jobs -- each a sequence of cells -- in fresh sandboxes, at most
    max_workers at a time.

    submit() blocks once max_workers + max_pending jobs are in flight, so a
    long generator fed to run_many() is consumed at the pace jobs finish and
    never more than max_workers worker processes exist. Every job gets its own
    Sandbox, closed when the job ends: a job's timeouts, crashes or startup
    failures cannot reach another job, and a sandbox that cannot start yields
    a CRASHED result instead of an exception.
    """

    def __init__(
        self,
        max_workers: int | None = None,
        policy: SandboxPolicy | None = None,
        *,
        max_pending: int | None = None,
        replay_on_reset: bool = True,
    ) -> None:
        workers = max_workers if max_workers is not None else min(32, os.cpu_count() or 1)
        pending = workers if max_pending is None else max_pending
        if workers < 1 or pending < 0:
            raise ValueError("max_workers must be >= 1 and max_pending >= 0")
        self.policy = policy if policy is not None else SandboxPolicy()
        self.replay_on_reset = replay_on_reset
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="pycell")
        self._slots = threading.BoundedSemaphore(workers + pending)
        self._lock = threading.Lock()  # guards _live, _closed and _cancelled
        self._live: set[Sandbox] = set()
        self._closed = False
        self._cancelled = False

    def __enter__(self) -> SandboxPool:
        return self

    def __exit__(self, exc_type: object, *rest: object) -> None:
        # Unwinding from an exception (Ctrl-C included): don't sit out the queue.
        self.close(cancel=exc_type is not None)

    def submit(self, cells: str | Iterable[str]) -> Future[list[CellResult]]:
        """Queue one job; a lone string is a single cell. Blocks while the pool is full."""
        cells = [cells] if isinstance(cells, str) else list(cells)
        if not all(isinstance(code, str) for code in cells):
            raise TypeError("cells must be strings")
        if self._closed:
            raise RuntimeError("pool is closed")
        self._slots.acquire()
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("pool is closed")
                future = self._executor.submit(self._job, cells)
        except BaseException:
            self._slots.release()
            raise
        # Runs on completion and on cancellation alike, so no slot is ever lost.
        future.add_done_callback(lambda _: self._slots.release())
        return future

    def run_many(self, jobs: Iterable[str | Iterable[str]]) -> list[list[CellResult]]:
        """Run jobs concurrently and return their results in input order."""
        futures = [self.submit(job) for job in jobs]
        return [future.result() for future in futures]

    def close(self, cancel: bool = False) -> None:
        """Stop accepting jobs and wait until every worker process is reaped.

        With cancel=True, queued jobs are dropped and running ones are killed
        mid-cell (their last result is CRASHED) instead of being waited for.
        """
        with self._lock:
            self._closed = True
            self._cancelled = self._cancelled or cancel
            doomed = list(self._live) if cancel else []
        if cancel:
            # Drop the queue before killing anything, or the threads the kills free
            # would pick up queued jobs first.
            self._executor.shutdown(wait=False, cancel_futures=True)
        for sandbox in doomed:
            sandbox.close()
        self._executor.shutdown(wait=True)

    def _job(self, cells: list[str]) -> list[CellResult]:
        sandbox = Sandbox(self.policy, replay_on_reset=self.replay_on_reset)
        with self._lock:
            if self._cancelled:  # cancelled after this job left the queue
                return [CellResult(Status.CRASHED, error="The pool was closed with cancel=True.")]
            self._live.add(sandbox)
        results: list[CellResult] = []
        try:
            for code in cells:
                try:
                    results.append(sandbox.run(code))
                except SandboxError as exc:  # no worker could be started, or cancelled
                    results.append(CellResult(Status.CRASHED, error=str(exc)))
                    break
                if self._cancelled:
                    break
        finally:
            with self._lock:
                self._live.discard(sandbox)
            sandbox.close()
        return results
