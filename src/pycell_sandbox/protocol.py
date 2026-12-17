"""Result types and the line-delimited JSON protocol spoken with the worker.

Requests and replies are single-line JSON objects on two pipes that exist only
for this purpose. The worker's fd 1 and fd 2 are separate pipes drained by the
parent, so whatever a cell prints -- including output of child processes or C
code writing to fd 1 directly -- lands in CellResult.stdout and can never be
parsed as a reply.

    parent -> worker   {"id": 0, "policy": {...}}              once, at startup
    worker -> parent   {"id": 0, "status": "ok" | "error", "error": str | null}
    parent -> worker   {"id": n, "code": str}
    worker -> parent   {"id": n, "status": "ok" | "error" | "blocked" | "memory",
                        "value": str | null, "error": str | null}

The worker never reports TIMEOUT or CRASHED; the parent infers those.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import Enum


class Status(str, Enum):
    OK = "ok"  # the cell ran to completion
    ERROR = "error"  # it raised; partial effects survive until the next rebuild
    TIMEOUT = "timeout"  # wall-clock or CPU limit; the worker was killed and rebuilt
    BLOCKED = "blocked"  # a denied operation propagated out of the cell
    MEMORY = "memory"  # over memory_mb: MemoryError (Linux) or killed and rebuilt (macOS)
    CRASHED = "crashed"  # the worker died or broke the protocol; it was rebuilt


@dataclass(frozen=True)
class CellResult:
    status: Status
    stdout: str = ""
    stderr: str = ""
    value: str | None = None  # repr() of a trailing expression, unless it is None
    error: str | None = None  # traceback, or why the worker had to be replaced
    duration_s: float = 0.0  # request sent to reply or failure; excludes the rebuild
    restarted: bool = False  # a new worker was started while handling this cell

    @property
    def ok(self) -> bool:
        return self.status is Status.OK


class SandboxError(RuntimeError):
    """The sandbox itself failed: the worker could not start, or it is closed."""


class ProtocolError(SandboxError):
    """The worker sent something that is not a well-formed reply."""


REPLY_STATUSES = frozenset({"ok", "error", "blocked", "memory"})


def encode(message: dict) -> bytes:
    # ensure_ascii escapes every control character, so the line can't break early.
    return json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n"


def decode(line: bytes) -> dict:
    try:
        message = json.loads(line)
    except ValueError as exc:
        raise ProtocolError(f"malformed reply: {exc}") from None
    if not (
        isinstance(message, dict)
        and isinstance(message.get("id"), int)
        and message.get("status") in REPLY_STATUSES
        and all(isinstance(message.get(k), (str, type(None))) for k in ("value", "error"))
    ):
        raise ProtocolError("malformed reply")
    return message


class LineReader:
    """Reassembles lines from pipe reads and refuses any longer than limit.

    The worker runs untrusted code in-process; a corrupted reply must not be
    able to grow the parent's memory without bound.
    """

    def __init__(self, limit: int) -> None:
        self._limit = limit
        self._partial = bytearray()

    def feed(self, data: bytes) -> list[bytearray]:
        self._partial += data
        lines: list[bytearray] = []
        if b"\n" in data:
            *lines, self._partial = self._partial.split(b"\n")
        if len(self._partial) > self._limit or any(len(line) > self._limit for line in lines):
            raise ProtocolError(f"reply longer than {self._limit} bytes")
        return lines


class OutputBuffer:
    """Bounded capture of one stream: the first and last limit/2 bytes are
    kept, everything in between is counted and dropped."""

    def __init__(self, limit: int) -> None:
        self._head_room = limit - limit // 2
        self._tail_room = limit // 2
        self._head = bytearray()
        self._tail = bytearray()
        self.dropped = 0

    def feed(self, data: bytes) -> None:
        room = self._head_room - len(self._head)
        if room > 0:
            self._head += data[:room]
            data = data[room:]
        if data:
            self._tail += data
            excess = len(self._tail) - self._tail_room
            if excess > 0:
                del self._tail[:excess]
                self.dropped += excess

    def text(self) -> str:
        if not self.dropped:
            return (self._head + self._tail).decode("utf-8", "replace")
        head = self._head.decode("utf-8", "replace")
        tail = self._tail.decode("utf-8", "replace")
        return f"{head}\n[... {self.dropped} bytes truncated ...]\n{tail}"
