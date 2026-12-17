"""Stateful sessions: one supervised worker per Sandbox, rebuilt and replayed on failure."""

from __future__ import annotations

import signal
import sys
import threading
import time
from dataclasses import asdict

from .policy import SandboxPolicy
from .process import Discard, MemoryLimitExceeded, WorkerProcess
from .protocol import CellResult, OutputBuffer, ProtocolError, SandboxError, Status

_START_TIMEOUT_S = 30.0  # interpreter start-up plus preload_modules
_DISCARD = Discard()


def _cause_of_death(returncode: int) -> tuple[Status, str]:
    if returncode == -signal.SIGXCPU:
        return Status.TIMEOUT, "Cell exceeded the CPU time limit (SIGXCPU)."
    if returncode < 0:
        try:
            name = signal.Signals(-returncode).name
        except ValueError:
            name = f"signal {-returncode}"
        return Status.CRASHED, f"Worker was killed by {name}."
    return Status.CRASHED, f"Worker exited with status {returncode}."


class Sandbox:
    """A stateful Python session whose cells run in a separate, limited process.

    Cells share one namespace, like notebook cells. A cell that exceeds the
    wall-clock or CPU limit, or kills its interpreter, takes the worker down
    with it. The session then starts a new worker and, with replay_on_reset,
    re-runs every cell that returned OK, in order, in a fresh directory: the
    state comes back as if the failed cell had never run, provided the cells
    are deterministic given policy.seed.

    Calls are serialised, so a Sandbox may be shared between threads. close()
    may come from any thread and interrupts a running cell.
    """

    def __init__(
        self,
        policy: SandboxPolicy | None = None,
        *,
        replay_on_reset: bool = True,
        python: str | None = None,
    ) -> None:
        self.policy = policy if policy is not None else SandboxPolicy()
        self.replay_on_reset = replay_on_reset
        self.python = python or sys.executable
        self.restarts = 0
        self._history: list[tuple[int, str]] = []
        self._next_id = 1
        self._worker: WorkerProcess | None = None
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self) -> Sandbox:
        return self.start()

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    @property
    def history(self) -> tuple[str, ...]:
        """Sources of the cells a rebuild would replay."""
        return tuple(code for _, code in self._history)

    @property
    def pid(self) -> int | None:
        """The current worker's pid, which is also its process group id."""
        worker = self._worker
        return None if worker is None else worker.proc.pid

    @property
    def workdir(self) -> str | None:
        """The current worker's private directory; a rebuild replaces it."""
        worker = self._worker
        return None if worker is None else worker.workdir

    def start(self) -> Sandbox:
        """Start the worker now rather than on the first run()."""
        with self._lock:
            self._live_worker()
        return self

    def run(self, code: str) -> CellResult:
        """Execute one cell and report how it went.

        Faults in the cell are reported in the result, never raised; only an
        unusable sandbox (closed, or no worker could start) raises SandboxError.
        Output that threads of earlier cells wrote between calls is reported
        with this cell.
        """
        if not isinstance(code, str):
            raise TypeError(f"code must be str, not {type(code).__name__}")
        with self._lock:
            worker = self._live_worker()
            cell_id, self._next_id = self._next_id, self._next_id + 1
            stdout = OutputBuffer(self.policy.max_output_chars)
            stderr = OutputBuffer(self.policy.max_output_chars)
            worker.drain(stdout, stderr)
            started = time.monotonic()
            failure, detail = None, ""
            try:
                reply = worker.exchange({"id": cell_id, "code": code}, self.policy.timeout_s, stdout, stderr)
                if reply["id"] != cell_id:
                    raise ProtocolError(f"reply to request {reply['id']}, expected {cell_id}")
            except TimeoutError:
                failure = Status.TIMEOUT, f"Cell exceeded the {self.policy.timeout_s:g}s wall-clock limit."
            except MemoryLimitExceeded:
                failure = Status.MEMORY, f"Worker footprint exceeded memory_mb={self.policy.memory_mb}."
            except EOFError as exc:  # the exit status says why
                detail = f" {str(exc).capitalize()}; the cell did not run." if exc.args else ""
            except ProtocolError as exc:
                failure = Status.CRASHED, f"Worker broke the protocol: {exc}."
            else:
                status = Status(reply["status"])
                if status is Status.OK:
                    self._history.append((cell_id, code))
                return CellResult(status, stdout.text(), stderr.text(), reply.get("value"),
                                  reply.get("error"), time.monotonic() - started)
            elapsed = time.monotonic() - started
            worker.kill()
            worker.drain(stdout, stderr)  # written right before the kill
            returncode = worker.close()
            self._worker = None
            if self._closed:
                return CellResult(Status.CRASHED, stdout.text(), stderr.text(), None,
                                  "The sandbox was closed while the cell was running.", elapsed)
            status, reason = failure or _cause_of_death(returncode)
            note = self._rebuild()
            return CellResult(status, stdout.text(), stderr.text(), None, reason + detail + note,
                              elapsed, restarted=self._worker is not None)

    def reset(self) -> None:
        """Forget all state: kill the worker and clear the history."""
        with self._lock:
            if self._worker is not None:
                self._worker.close()
                self._worker = None
            self._history.clear()

    def close(self) -> None:
        """Kill the worker's process group and delete its directory. Idempotent.

        Safe to call while another thread is inside run(): the kill makes that
        run() return CRASHED at once, without starting a replacement.
        """
        self._closed = True
        worker = self._worker
        if worker is not None:
            worker.kill()
        with self._lock:
            if self._worker is not None:
                self._worker.close()
                self._worker = None

    def _live_worker(self) -> WorkerProcess:
        if self._worker is None and not self._closed:
            self._worker = self._spawn()
        if self._closed:  # checked again: close() may have come in during the spawn
            raise SandboxError("sandbox is closed")
        return self._worker

    def _spawn(self) -> WorkerProcess:
        # A reply carries two strings of at most max_output_chars characters;
        # JSON escaping can turn one character into 12 bytes.
        limit = 24 * self.policy.max_output_chars + 4096
        try:
            worker = WorkerProcess(self.python, limit)
        except OSError as exc:
            raise SandboxError(f"cannot start {self.python}: {exc}") from exc
        stderr = OutputBuffer(4096)
        try:
            reply = worker.exchange({"id": 0, "policy": asdict(self.policy)}, _START_TIMEOUT_S,
                                    _DISCARD, stderr)
        except (TimeoutError, EOFError, ProtocolError) as exc:
            worker.kill()
            worker.drain(_DISCARD, stderr)
            worker.close()
            raise SandboxError(f"worker did not start ({type(exc).__name__}): {stderr.text()}") from None
        except BaseException:
            worker.close()
            raise
        if reply["status"] != "ok":
            worker.close()
            raise SandboxError(f"worker setup failed:\n{reply['error']}")
        if self.policy.memory_mb is not None and sys.platform == "darwin":
            worker.watch_footprint(self.policy.memory_mb << 20)  # Linux uses RLIMIT_AS instead
        return worker

    def _rebuild(self) -> str:
        """Start a replacement worker and replay the history into it."""
        self.restarts += 1
        if not self.replay_on_reset:
            self._history.clear()
        try:
            self._worker = self._spawn()
            for cell_id, code in self._history:
                if self._closed or not self._replay(cell_id, code):
                    break
            else:
                if self._history:
                    return f" Restarted the worker and replayed {len(self._history)} cells."
                return " Restarted the worker with an empty namespace."
            # The state can no longer be rebuilt faithfully. An empty namespace
            # is honest; a partial one would be a lie.
            dropped = len(self._history)
            self._history.clear()
            self._worker.close()
            self._worker = None
            if self._closed:
                return ""
            self._worker = self._spawn()
            return (f" Replay failed at <cell-{cell_id}>; continuing in an empty"
                    f" namespace ({dropped} cells dropped from history).")
        except SandboxError as exc:
            self._worker = None
            self._history.clear()
            return f" No replacement worker could be started: {exc}"

    def _replay(self, cell_id: int, code: str) -> bool:
        try:
            reply = self._worker.exchange({"id": cell_id, "code": code}, self.policy.timeout_s,
                                          _DISCARD, _DISCARD)
        except (TimeoutError, MemoryLimitExceeded, EOFError, ProtocolError):
            return False
        return reply["id"] == cell_id and reply["status"] == "ok"
