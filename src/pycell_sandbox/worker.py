"""Sandboxed cell executor, run as `python -I -u -X utf8 worker.py REQ_FD REP_FD` in a
private temporary directory. Self-contained on purpose: -I keeps the package off
sys.path. The wire format is described in protocol.py."""

import ast
import builtins
import ctypes  # noqa: F401 -- imported before the hook: its import calls dlopen(), which cells may not
import fcntl
import faulthandler
import json
import linecache
import math
import os
import random
import resource
import socket
import sys
import traceback
import types

_MB = 1 << 20
_WRITE_FLAGS = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

# Refused unless allowed. multiprocessing is refused at import: its spawn and
# forkserver launchers call _posixsubprocess.fork_exec, which raises no event.
_PROCESS_EVENTS = ("os.exec", "os.fork", "os.forkpty", "os.posix_spawn", "os.spawn",
                   "os.system", "subprocess.Popen")
_NETWORK_EVENTS = ("socket.bind", "socket.connect", "socket.getaddrinfo", "socket.gethostbyaddr",
                   "socket.gethostbyname", "socket.gethostbyname_ex", "socket.getnameinfo",
                   "socket.sendmsg", "socket.sendto")
# A foreign call or a SQLite extension is native code that skips every other check,
# so both stay off unless both switches are on.
_FFI_EVENTS = ("ctypes.call_function", "ctypes.dlopen", "ctypes.dlsym", "ctypes.dlsym/handle",
               "sqlite3.enable_load_extension")

# Filesystem mutations: event -> ((path argument, dir_fd argument or None), ...). A symlink
# pointing outside is harmless until opened, and opening resolves it, so only the link is checked.
# SQLite opens its files in C, without an "open" event, so its connect() is checked as a write.
_MUTATIONS = {
    "os.chmod": ((0, 2),), "os.chown": ((0, 3),), "os.mkdir": ((0, 2),), "os.utime": ((0, 3),),
    "os.remove": ((0, 1),), "os.rmdir": ((0, 1),), "shutil.rmtree": ((0, 1),),
    "os.chflags": ((0, None),), "os.truncate": ((0, None),), "os.setxattr": ((0, None),),
    "os.removexattr": ((0, None),), "sqlite3.connect": ((0, None),),
    "os.symlink": ((1, 2),), "os.link": ((0, 2), (1, 3)), "os.rename": ((0, 2), (1, 3)),
}
# Exception groups (3.11+) wrap failures of asyncio.TaskGroup members.
_GROUPS = getattr(builtins, "BaseExceptionGroup", ())


class SandboxViolation(PermissionError):
    """A denied operation. As a PermissionError it lets code that copes with
    EACCES (optional caches, probing libraries) degrade as on a locked-down host."""


class _Guard:
    """Audit hook enforcing the policy. It runs inside the interpreter it polices,
    so it is a seatbelt for code that means well, not a wall: a cell can find
    and disarm it. The rlimits and the process-group kill are the hard part."""

    def __init__(self, policy: dict, workdir: str) -> None:
        self.trusted = False  # set by the worker around its own setrlimit calls
        self._writable = (workdir, os.devnull)
        prefixes = (sys.prefix, sys.exec_prefix, sys.base_prefix, sys.base_exec_prefix)
        roots = {workdir, os.devnull, *map(os.path.realpath, (*prefixes, *sys.path))}
        roots.discard(os.sep)  # a root of "/" would allow everything
        self._readable = tuple(roots)
        checks = {
            "open": self._open, "os.listdir": self._listdir, "os.scandir": self._listdir,
            "os.kill": self._kill, "os.killpg": self._kill,
            "resource.setrlimit": self._setrlimit, "resource.prlimit": self._setrlimit,
        }
        checks.update(dict.fromkeys(_MUTATIONS, self._mutation))
        if not policy["allow_subprocess"]:
            checks.update(dict.fromkeys(_PROCESS_EVENTS, self._deny))
            checks["import"] = self._import
        if not policy["allow_network"]:
            checks.update(dict.fromkeys(_NETWORK_EVENTS, self._deny))
            checks["socket.__new__"] = self._socket
        if not (policy["allow_subprocess"] and policy["allow_network"]):
            checks.update(dict.fromkeys(_FFI_EVENTS, self._deny))
        self._checks = checks

    def __call__(self, event: str, args: tuple) -> None:
        check = self._checks.get(event)  # most events are not ours; keep this path cheap
        if check is not None:
            check(event, args)

    def _inside(self, path: object, roots: tuple, dir_fd: object = None) -> bool:
        if isinstance(path, int):
            return True  # a descriptor that is already open; opening it was checked
        try:
            path = "." if path is None else os.fsdecode(path)
            if dir_fd not in (None, -1) and not os.path.isabs(path):
                path = os.path.join(_fd_path(dir_fd), path)
            real = os.path.realpath(path)
        except (OSError, TypeError, ValueError):
            return False
        return any(real == root or real.startswith(root + os.sep) for root in roots)

    def _open(self, event: str, args: tuple) -> None:
        path, mode, flags = args
        writing = (flags or 0) & _WRITE_FLAGS or any(c in str(mode or "") for c in "wax+")
        kind, roots = ("write", self._writable) if writing else ("read", self._readable)
        if not self._inside(path, roots):
            raise SandboxViolation(f"{kind} access to {path!r} is outside the sandbox")

    def _listdir(self, event: str, args: tuple) -> None:
        if not self._inside(args[0], self._readable):
            raise SandboxViolation(f"listing {args[0]!r} is outside the sandbox")

    def _mutation(self, event: str, args: tuple) -> None:
        for index, fd_index in _MUTATIONS[event]:
            dir_fd = args[fd_index] if fd_index is not None and fd_index < len(args) else None
            if index < len(args) and not self._inside(args[index], self._writable, dir_fd):
                raise SandboxViolation(f"{event} on {args[index]!r} is outside the sandbox")

    def _kill(self, event: str, args: tuple) -> None:
        pid, group = (-args[0] if event == "os.killpg" else args[0]), os.getpgrp()
        try:
            # Itself, its group, or a member of the group: a child that dies with it anyway.
            if pid in (0, os.getpid()) or -pid == group or (pid > 0 and os.getpgid(pid) == group):
                return
        except ProcessLookupError:
            return  # kill() fails the same way
        raise SandboxViolation(f"signalling pid {pid} is outside the sandbox")

    def _setrlimit(self, event: str, args: tuple) -> None:
        if not self.trusted:
            raise SandboxViolation("changing resource limits is not allowed")

    def _socket(self, event: str, args: tuple) -> None:
        # AF_UNIX stays for asyncio's socketpair(); connecting or binding is a network event.
        if args[1] != socket.AF_UNIX:
            raise SandboxViolation(f"creating a socket of family {args[1]} is not allowed")

    def _import(self, event: str, args: tuple) -> None:
        if args[0] == "multiprocessing" or args[0].startswith("multiprocessing."):
            raise SandboxViolation("multiprocessing is not allowed without allow_subprocess")

    def _deny(self, event: str, args: tuple) -> None:
        raise SandboxViolation(f"{event} is not allowed: {_clip(repr(args), 200)}")


def _fd_path(fd: int) -> str:
    """Path of an open directory descriptor, for *at() calls such as rmtree's."""
    if sys.platform == "darwin":
        raw = fcntl.fcntl(fd, fcntl.F_GETPATH, bytes(1024))
        return os.fsdecode(raw.split(b"\0", 1)[0])
    return os.readlink(f"/proc/self/fd/{fd}")


def _limit(kind: int, value: int) -> None:
    # soft == hard: an unprivileged process can never raise a hard limit again.
    hard = resource.getrlimit(kind)[1]
    value = value if hard == resource.RLIM_INFINITY else min(value, hard)
    resource.setrlimit(kind, (value, value))


def _setup(policy: dict) -> tuple:
    workdir = os.path.realpath(os.getcwd())
    sys.dont_write_bytecode = True  # imports would try to write .pyc files outside the sandbox
    faulthandler.enable()  # a fatal signal dumps the Python stack to fd 2, which the parent keeps
    _limit(resource.RLIMIT_CORE, 0)
    _limit(resource.RLIMIT_FSIZE, policy["max_file_mb"] * _MB)
    _limit(resource.RLIMIT_NOFILE, policy["max_open_files"])
    for name in policy["preload_modules"]:
        __import__(name)
    if policy["seed"] is not None:
        random.seed(policy["seed"])
    if policy["memory_mb"] is not None and sys.platform != "darwin":
        # A budget on top of the size after setup. On macOS the parent polices the footprint
        # instead: libmalloc reserves so much address space that RLIMIT_AS fails healthy code.
        with open("/proc/self/statm") as statm:
            size = int(statm.read().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        _limit(resource.RLIMIT_AS, size + policy["memory_mb"] * _MB)
    main = types.ModuleType("__main__")  # cells get a real __main__, so pickle finds their functions
    sys.modules["__main__"] = main
    sys.argv[:] = [""]
    guard = _Guard(policy, workdir)
    sys.addaudithook(guard)
    return main.__dict__, guard


def _arm_cpu(seconds: int, guard: _Guard) -> None:
    # RLIMIT_CPU counts the whole process lifetime; moving the soft limit before each cell
    # makes it a per-cell budget. The hard limit stays put, so cells must not call setrlimit.
    usage = resource.getrusage(resource.RUSAGE_SELF)
    hard = resource.getrlimit(resource.RLIMIT_CPU)[1]
    soft = math.ceil(usage.ru_utime + usage.ru_stime) + seconds
    soft = soft if hard == resource.RLIM_INFINITY else min(soft, hard)
    guard.trusted = True
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    finally:
        guard.trusted = False


def _run(code: str, cell_id: int, namespace: dict) -> tuple:
    filename = f"<cell-{cell_id}>"
    # mtime None marks the entry as not file-backed, so checkcache() keeps it.
    linecache.cache[filename] = (len(code), None, code.splitlines(True), filename)
    try:
        # compile() rather than ast.parse(): a SyntaxError then has no frame from ast.py.
        tree = compile(code, filename, "exec", ast.PyCF_ONLY_AST, dont_inherit=True)
        tail = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        exec(compile(tree, filename, "exec", dont_inherit=True), namespace)
        if tail is None:
            return "ok", None, None
        result = eval(compile(ast.Expression(tail.value), filename, "eval", dont_inherit=True), namespace)
        return "ok", None if result is None else repr(result), None
    except BaseException as exc:  # SystemExit and KeyboardInterrupt are cell errors too
        return _classify(exc), None, _format(exc)


def _classify(exc: BaseException) -> str:
    # A denial may arrive wrapped: urllib raises URLError from it, a TaskGroup a group.
    pending, seen = [exc], set()
    while pending:
        cause = pending.pop()
        if isinstance(cause, SandboxViolation):
            return "blocked"
        if cause is not None and id(cause) not in seen:
            seen.add(id(cause))
            pending += [cause.__cause__, cause.__context__]
            pending += cause.exceptions if isinstance(cause, _GROUPS) else ()
    return "memory" if isinstance(exc, MemoryError) else "error"


def _format(exc: BaseException) -> str:
    # Drop the worker's own frames: the loop below the cell, the audit hook above a denial.
    report = traceback.TracebackException.from_exception(exc)
    pending = [report]
    while pending:
        te = pending.pop()
        te.stack[:] = [frame for frame in te.stack if frame.filename != __file__]
        pending += [chained for chained in (te.__cause__, te.__context__) if chained is not None]
        pending += getattr(te, "exceptions", None) or ()  # members of a group, 3.11+
    return "".join(report.format())


def _clip(text: str | None, limit: int) -> str | None:
    if text is None or len(text) <= limit:
        return text
    tail = limit // 2
    return f"{text[:limit - tail]}\n[... {len(text) - limit} chars truncated ...]\n{text[len(text) - tail:]}"


def _send(stream, message: dict) -> None:
    stream.write(json.dumps(message, separators=(",", ":")).encode("ascii") + b"\n")
    stream.flush()


def main() -> int:
    requests = os.fdopen(int(sys.argv[1]), "rb")
    replies = os.fdopen(int(sys.argv[2]), "wb")
    for stream in (requests, replies):
        os.set_inheritable(stream.fileno(), False)  # pass_fds set it; grandchildren must not hold them
    policy = json.loads(requests.readline())["policy"]
    try:
        namespace, guard = _setup(policy)
    except BaseException as exc:
        _send(replies, {"id": 0, "status": "error", "error": _format(exc)})
        return 1
    _send(replies, {"id": 0, "status": "ok", "error": None})
    limit, cpu = policy["max_output_chars"], policy["cpu_seconds"]
    for line in requests:
        request = json.loads(line)
        if cpu is not None:
            _arm_cpu(cpu, guard)
        status, value, error = _run(request["code"], request["id"], namespace)
        _send(replies, {"id": request["id"], "status": status,
                        "value": _clip(value, limit), "error": _clip(error, limit)})
    return 0


if __name__ == "__main__":
    sys.exit(main())
