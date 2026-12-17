"""The parent's handle on one worker process: start it, talk to it, reap it."""

from __future__ import annotations

import ctypes
import os
import selectors
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path

from .protocol import LineReader, decode, encode

_WORKER = str(Path(__file__).with_name("worker.py"))
_CHUNK = 1 << 16
_DRAIN_LIMIT = 1 << 20  # per stream and call; see WorkerProcess.drain
_POLL_S = 0.05  # footprint sampling interval while a cell runs (macOS)
_UNSENT = "it was already gone when the cell was sent"
_LIBC = ctypes.CDLL(None) if sys.platform == "darwin" else None


class MemoryLimitExceeded(Exception):
    """The worker's physical footprint went over its budget (macOS)."""


def footprint(pid: int) -> int:
    """Physical footprint of a macOS process in bytes, or 0 once it is gone.

    This is the figure Activity Monitor shows. Unlike the virtual size, it
    tracks memory actually in use, compressed pages included.
    """
    info = (ctypes.c_uint64 * 12)()  # struct rusage_info_v0: 16-byte uuid, then 10 counters
    return info[9] if _LIBC.proc_pid_rusage(pid, 0, info) == 0 else 0  # [9]: ri_phys_footprint


class Discard:
    """Output sink for output nobody will read, such as that of replayed cells."""

    def feed(self, data: bytes) -> None:
        pass


def _kill_group(proc: subprocess.Popen) -> None:
    """SIGKILL the worker's process group: the worker and whatever it forked."""
    if proc.returncode is not None:
        return  # already reaped, so the id may name an unrelated group by now
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        # ESRCH: nothing left. macOS answers EPERM instead when the only
        # member is our own unreaped zombie leader.
        pass


def _remove_tree(path: str) -> None:
    # A cell may have locked itself out (chmod 000), and rmtree needs write and
    # search permission on every directory. chmod follows symlinks, and those
    # may point anywhere, so they are skipped.
    try:
        os.chmod(path, 0o700)
        for root, dirs, _ in os.walk(path):
            for name in dirs:
                child = os.path.join(root, name)
                if not os.path.islink(child):
                    os.chmod(child, 0o700)
    except OSError:
        pass
    shutil.rmtree(path, ignore_errors=True)


def _release(proc, lock, selector, fds, workdir) -> None:
    # A weakref.finalize callback, so it must not reference the WorkerProcess.
    # Kill before reaping: until the leader is reaped its pgid cannot be reused,
    # so the kill cannot reach an unrelated group.
    with lock:
        _kill_group(proc)
        proc.wait()
    selector.close()
    for fd in fds:
        os.close(fd)
    _remove_tree(workdir)


class WorkerProcess:
    """A worker in its own session and process group, with a private directory,
    a request pipe, a reply pipe, and one pipe each for its fd 1 and fd 2."""

    def __init__(self, python: str, reply_limit: int) -> None:
        # Canonical from the start: on macOS the temp dir lives behind /var -> /private/var.
        self.workdir = os.path.realpath(tempfile.mkdtemp(prefix="pycell-"))
        fds: list[int] = []
        try:
            self._selector = selectors.DefaultSelector()
            for _ in range(4):
                fds += os.pipe()  # non-inheritable, so no other worker can hold our ends open
            req_r, self._req, self._rep, rep_w, self._out, out_w, self._err, err_w = fds
            # A fresh environment: the parent's (API keys, tokens) never reaches cells.
            # glibc reserves 64 MiB of address space per malloc arena and grows up to 8 arenas
            # per core, which would let a few threads exhaust RLIMIT_AS. macOS ignores it.
            env = {"PATH": os.environ.get("PATH", os.defpath), "HOME": self.workdir,
                   "TMPDIR": self.workdir, "MALLOC_ARENA_MAX": "2"}
            self.proc = subprocess.Popen(
                [python, "-I", "-u", "-X", "utf8", _WORKER, str(req_r), str(rep_w)],
                stdin=subprocess.DEVNULL, stdout=out_w, stderr=err_w, pass_fds=(req_r, rep_w),
                cwd=self.workdir, env=env, start_new_session=True,
            )
        except BaseException:
            for fd in fds:
                os.close(fd)
            shutil.rmtree(self.workdir, ignore_errors=True)
            raise
        for fd in (req_r, rep_w, out_w, err_w):
            os.close(fd)  # the child's ends: EOF on ours must mean the child is gone
        ends = (self._req, self._rep, self._out, self._err)
        self._lock = threading.Lock()  # orders kill() from other threads against reaping
        self._finalizer = weakref.finalize(
            self, _release, self.proc, self._lock, self._selector, ends, self.workdir
        )
        for fd in ends:
            os.set_blocking(fd, False)
        for fd in ends[1:]:
            self._selector.register(fd, selectors.EVENT_READ)
        self._lines = LineReader(reply_limit)
        self._footprint_limit: int | None = None

    def watch_footprint(self, budget: int) -> None:
        """From now on, have exchange() sample the footprint every _POLL_S seconds and
        raise MemoryLimitExceeded once it exceeds its current value by budget bytes."""
        self._footprint_limit = footprint(self.proc.pid) + budget

    def exchange(self, message: dict, timeout: float, stdout, stderr) -> dict:
        """Send one request and return its reply, draining fd 1 and 2 meanwhile.

        Raises TimeoutError at the deadline, MemoryLimitExceeded if a footprint
        watch trips, EOFError once the worker is gone, and ProtocolError for a
        malformed reply. Output has to be drained while we wait: a cell that
        fills a pipe would block forever, and so would our write of a large
        request.
        """
        pending = memoryview(encode(message))
        sinks = {self._out: stdout, self._err: stderr}
        limit = self._footprint_limit
        deadline = time.monotonic() + timeout
        self._selector.register(self._req, selectors.EVENT_WRITE)
        try:
            while (remaining := deadline - time.monotonic()) > 0:
                events = self._selector.select(remaining if limit is None else min(remaining, _POLL_S))
                if limit is not None and footprint(self.proc.pid) > limit:
                    raise MemoryLimitExceeded
                for key, _ in events:
                    fd = key.fd
                    if fd == self._req:
                        try:
                            pending = pending[os.write(fd, pending):]
                        except BlockingIOError:
                            continue
                        except BrokenPipeError:
                            raise EOFError(_UNSENT) from None
                        if not pending:
                            self._selector.unregister(fd)
                        continue
                    try:
                        data = os.read(fd, _CHUNK)
                    except BlockingIOError:
                        continue
                    if fd != self._rep:
                        if data:
                            sinks[fd].feed(data)
                        else:
                            self._selector.unregister(fd)  # the cell closed its fd 1 or 2
                    elif not data:
                        # A request not fully written was never read: the cell did not start.
                        raise EOFError(_UNSENT) if pending else EOFError
                    elif lines := self._lines.feed(data):
                        self.drain(stdout, stderr)
                        return decode(lines[0])
            raise TimeoutError
        finally:
            if pending:
                self._selector.unregister(self._req)

    def drain(self, stdout, stderr) -> None:
        """Read what fd 1 and 2 already hold, without waiting for more.

        Whatever a cell wrote before replying is in the pipes by the time the
        reply arrives. The cap stops a background writer from holding us here.
        """
        for fd, sink in ((self._out, stdout), (self._err, stderr)):
            budget = _DRAIN_LIMIT
            while budget > 0:
                try:
                    data = os.read(fd, _CHUNK)
                except BlockingIOError:
                    break
                if not data:
                    break
                sink.feed(data)
                budget -= len(data)

    def kill(self) -> None:
        with self._lock:
            _kill_group(self.proc)

    def close(self) -> int:
        """Kill, reap and clean up; returns the worker's exit status."""
        self._finalizer()
        return self.proc.returncode
