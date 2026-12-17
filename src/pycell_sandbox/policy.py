"""Resource and capability limits for sandbox workers."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxPolicy:
    """Limits applied to every worker process a session starts.

    timeout_s is enforced by the parent: a wall-clock deadline followed by
    SIGKILL to the worker's process group. The other numeric limits become
    rlimits inside the worker, which the kernel enforces even if the parent
    dies; the exception is memory_mb on macOS, which the parent polices.
    allow_network, allow_subprocess and the filesystem rules are enforced by
    an audit hook; they stop ordinary code, not code written against the
    hook itself (see "Threat model" in the README).
    """

    timeout_s: float = 10.0  # wall clock per cell
    memory_mb: int | None = 1024  # growth after setup: RLIMIT_AS (Linux), footprint (macOS)
    cpu_seconds: int | None = None  # CPU time per cell (RLIMIT_CPU, re-armed per cell)
    max_file_mb: int = 64  # largest file the worker may write (RLIMIT_FSIZE)
    max_open_files: int = 256  # RLIMIT_NOFILE
    max_output_chars: int = 20_000  # per captured stream; head and tail are kept
    allow_network: bool = False
    allow_subprocess: bool = False
    preload_modules: tuple[str, ...] = ()  # imported before the audit hook is installed
    seed: int | None = None  # random.seed() at every worker start, so replays repeat draws

    def __post_init__(self) -> None:
        # Accept any iterable but store a tuple: the policy must stay hashable.
        object.__setattr__(self, "preload_modules", tuple(self.preload_modules))
        timeout = self.timeout_s
        if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
            raise TypeError("timeout_s must be a number")
        if not 0 < timeout < math.inf:
            raise ValueError("timeout_s must be positive and finite")
        _check_int("memory_mb", self.memory_mb, 1, optional=True)
        _check_int("cpu_seconds", self.cpu_seconds, 1, optional=True)
        _check_int("max_file_mb", self.max_file_mb, 0)
        # The interpreter needs a handful of descriptors to import anything.
        _check_int("max_open_files", self.max_open_files, 16)
        _check_int("max_output_chars", self.max_output_chars, 1)
        _check_int("seed", self.seed, None, optional=True)
        for name in self.preload_modules:
            if not isinstance(name, str) or not all(p.isidentifier() for p in name.split(".")):
                raise ValueError(f"not a module name: {name!r}")


def _check_int(name: str, value: object, low: int | None, optional: bool = False) -> None:
    if value is None and optional:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int" + (" or None" if optional else ""))
    if low is not None and value < low:
        raise ValueError(f"{name} must be >= {low}")
