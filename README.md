# pycell-sandbox

Stateful Python cell execution in a resource-limited child process, for agents
and evaluation harnesses. Standard library only; Linux and macOS; CPython 3.10+.

**English**

pycell-sandbox runs Python code cells in a persistent child interpreter, the way a notebook kernel does, so an agent or an evaluation harness can execute model-written code step by step outside its own process. Each worker runs in its own session and process group under kernel resource limits, and an audit hook refuses process creation, network access and file access outside a private directory. A timeout kills the whole process group; the session then starts a fresh worker and replays the cells that succeeded, so the namespace survives timeouts and crashes. A bounded pool runs many sessions concurrently with backpressure, and nothing outside the standard library is needed at runtime. The kernel limits hold against any code, but the audit hook only stops code that is not written to defeat it, so hostile input still belongs in a container or VM.

**日本語**

pycell-sandbox は、ノートブックのカーネルのように状態を保持する子プロセスで Python のセルを実行し、エージェントや評価ハーネスがモデルの書いたコードを自身のプロセスの外でステップごとに実行できるようにします。ワーカーは専用のセッションとプロセスグループ内でカーネルのリソース制限を受けて動作し、監査フックがプロセス生成、ネットワーク接続、専用ディレクトリ外へのファイルアクセスを拒否します。タイムアウトやクラッシュの際はプロセスグループごと終了させ、新しいワーカーで成功済みのセルを再実行して状態を復元します。実行時の依存は標準ライブラリのみで、上限付きのプールで多数のセッションを並行実行できます。カーネルの制限はどのようなコードにも有効ですが、監査フックは意図的な回避までは防げないため、悪意のあるコードはコンテナや VM の中で実行してください。

**中文**

pycell-sandbox 在一个像 notebook 内核那样保持状态的子进程中执行 Python 代码单元，让智能体和评测框架可以在自身进程之外逐步运行模型生成的代码。每个 worker 运行在独立的会话和进程组中，受内核资源限制约束，审计钩子会拒绝创建进程、访问网络以及访问私有目录之外的文件。超时或崩溃时，整个进程组会被终止，会话随即启动新的 worker 并重放此前成功的单元，恢复原有状态。运行时只依赖标准库，并提供有上限的并发池来同时运行多个会话。内核限制对任何代码都有效，但审计钩子挡不住专门针对它的代码，恶意代码仍应放在容器或虚拟机中运行。

## Problem

An agent that writes code, or a harness that grades it, has to run that code many
times, keep state between steps, and survive whatever the code does. The usual
options each miss one of these:

- `exec()` in the harness shares its memory, descriptors, signals and fate: one
  `while True: pass` or `os._exit()` ends the run.
- `python -c` per step is isolated but stateless, and pays interpreter start-up on
  every step.
- A Jupyter kernel keeps state, but brings ZeroMQ and a messaging stack, and
  restricts nothing.
- Containers and VMs isolate properly, at the price of a daemon or hypervisor and
  a start-up far slower than a process spawn.

pycell-sandbox keeps one interpreter per session alive in a child process,
confines it with rlimits and an audit hook, and leaves timeouts and recovery to
the parent. On the machine in [Benchmarks](#benchmarks), a timed-out cell costs
about 21 ms beyond its deadline, after which the session continues with its state
intact.

## Design and threat model

### Process model

```
parent                                          worker: python -I -u -X utf8 worker.py REQ REP
Sandbox -> WorkerProcess                        own session and process group, private cwd

  request pipe  -- {"id": n, "code": ...} -->   REQ   passed with pass_fds, not inherited further
  reply pipe   <-- {"id": n, "status": ...} --  REP
  stdout pipe  <-- fd 1: print(), os.write(1, ...), C code, child processes
  stderr pipe  <-- fd 2: warnings, faulthandler dumps on fatal signals
```

- `start_new_session=True` makes the worker the leader of a new session and
  process group, so one `killpg` reaches everything it spawned, and a terminal's
  Ctrl-C reaches none of it.
- Requests and replies travel on two pipes that exist only for them. fd 1 and
  fd 2 are separate pipes that the parent drains into bounded buffers while it
  waits, so nothing a cell prints, even from C or a child process, can be taken
  for a reply, and a chatty cell cannot fill a pipe and stall. Reply lines are
  length-limited.
- The environment is replaced, not filtered. It holds `PATH`, `HOME` and
  `TMPDIR`, the last two pointing at a fresh `mkdtemp` directory that is also the
  working directory, and `MALLOC_ARENA_MAX`. `-I` ignores `PYTHON*` variables,
  user site-packages and the script's directory.
- Cells run in a real `__main__` module, so `pickle` finds functions defined in
  cells. A trailing expression is evaluated and its `repr()` returned, as in a
  REPL. Tracebacks name cells `<cell-N>` and quote earlier cells' source; the
  worker's own frames are removed.

### Limits

| Policy field | Enforced by | Outcome |
|---|---|---|
| `timeout_s` | parent: deadline, then `killpg(SIGKILL)` | `TIMEOUT`, worker rebuilt |
| `cpu_seconds` | `RLIMIT_CPU`, soft limit moved before each cell | `TIMEOUT` (SIGXCPU), worker rebuilt |
| `memory_mb` | Linux: `RLIMIT_AS`; macOS: parent samples the footprint | `MEMORY` (see [Platform notes](#platform-notes)) |
| `max_file_mb` | `RLIMIT_FSIZE` | `ERROR` (`EFBIG`) |
| `max_open_files` | `RLIMIT_NOFILE` | `ERROR` (`EMFILE`) |
| `max_output_chars` | parent: first and last half kept per stream | truncation marked in the text |
| `allow_subprocess`, `allow_network`, file access | audit hook (PEP 578) | `BLOCKED` |

rlimits are set with soft = hard, so the kernel keeps enforcing them if the
parent dies, and the worker cannot raise them again. The exception is
`RLIMIT_CPU`, which counts the whole process lifetime: its hard limit is left
alone and the worker moves the soft limit before each cell, which makes it a
per-cell budget. The audit hook refuses `setrlimit` to cells.

### Recovery and replay

- **Kill, then reap.** After a timeout the parent sends SIGKILL to the process
  group and only then waits for the leader. Until the leader is reaped its pid,
  and with it the group id, cannot be reused, so the kill cannot hit an
  unrelated group. Orphaned children are reaped by init or launchd; the parent
  leaves no zombies.
- **History.** Only cells that returned `OK` are recorded. After a timeout or a
  crash, a new worker in a new directory replays them in order, under their
  original cell numbers; files the cells wrote come back with them. The result
  says what happened: `restarted=True`, and `error` ends with "Restarted the
  worker and replayed N cells."
- **Determinism.** Replay is exact only if the cells are deterministic.
  `policy.seed` seeds `random` at every worker start, so a replayed session
  continues the same stream. Wall-clock time, `os.urandom`, network responses and
  str hash order (`-I` ignores `PYTHONHASHSEED`) differ between workers. If a
  replayed cell fails, the session drops the whole history and continues in an
  empty namespace, and says so: an empty state is safer than a silently partial
  one.
- **Errors.** Cells that raised are not replayed, but their partial effects stay
  live until the next rebuild, as in any REPL.
- **Control.** `replay_on_reset=False` turns replay off. `reset()` discards state
  on purpose. `close()` is idempotent, may be called from any thread, and
  interrupts a running cell.
- **Parent death.** An idle worker exits when its request pipe closes; its
  directory stays behind, since only the parent removes it. A cell that is running
  when the parent dies has no wall clock over it any more; set `cpu_seconds` as a
  backstop if the parent may be killed.

### Pool

`SandboxPool` runs jobs, each a cell or a list of cells, on a thread pool of
`max_workers`. Every job gets a fresh `Sandbox`, closed when the job ends, so a
job's state, timeouts and crashes cannot reach another job, and a sandbox that
fails to start becomes a `CRASHED` result rather than an exception. `submit()`
blocks once `max_workers + max_pending` jobs are in flight, so `run_many()` over a
long generator holds a bounded number of jobs and never more than `max_workers`
worker processes. `close(cancel=True)`, and leaving the `with` block on an
exception, drops queued jobs and kills running ones. `close()` returns once every
worker has been reaped.

### Threat model

What holds against any code in a cell:

- The process boundary. A segfault, `os._exit()`, a deadlock or a corrupted
  interpreter cannot take the parent down.
- Kernel limits: CPU time, file size and open files everywhere, address space on
  Linux.
- The parent's wall-clock kill of the whole process group, and on macOS its
  memory check.
- The environment: the parent's variables, API keys included, never reach the
  worker.

What holds only against code that is not written to defeat it: the audit hook. It
runs inside the interpreter it polices, so a cell can find it (through `gc`, for
instance) and switch it off, and can then do whatever the worker's OS user may
do. Even when left alone, it does not see:

- operations that raise no audit event: `_posixsubprocess.fork_exec` called
  directly, `os.mkfifo`, `os.mknod`, and files that native code opens itself,
  such as SQLite's `ATTACH`, `VACUUM INTO` and URI filenames;
- `os.open()` with `dir_fd`: the `open` event does not carry the descriptor, so
  a relative path is checked against the working directory, not against the
  directory it is opened in, and a symlink inside the sandbox can redirect it;
- signals sent other than through `os.kill()` and `os.killpg()`, such as through
  a pidfd on Linux;
- metadata: `os.stat`, `os.path.exists`, `os.readlink` and similar calls can
  probe paths outside the directory;
- races: a path is resolved when it is checked, so a symlink swapped in before
  the open (TOCTOU), or an `os.PathLike` that answers differently on each call,
  can get through;
- modules in `preload_modules`, which are imported before the hook is installed;
- with `allow_subprocess=True`, children that call `setsid()` leave the process
  group and survive the timeout kill. With both `allow_subprocess` and
  `allow_network` on, ctypes is available too, and through it every other check
  can be bypassed.

Reads are confined to the working directory and the interpreter's own
installation (`sys.prefix` and the `sys.path` entries), so libraries that read
`/etc` or `/usr/share` (mimetypes; zoneinfo without the `tzdata` package) get
`PermissionError`, as they would on a locked-down host. Writes are confined to
the working directory.

A cell can also write to the reply pipe and forge replies, including replies to
later cells of the same session. When the code under test may work against its
grader, as in reward hacking, run the grading code in a separate sandbox, not in
the session that ran the candidate.

For untrusted input, run the parent and its workers inside a container, a VM or
an OS sandbox (seccomp, Landlock, `sandbox-exec`) as an unprivileged user;
pycell-sandbox then supplies state, limits and recovery inside that boundary.

## Platform notes

**Linux.** `memory_mb` becomes `RLIMIT_AS`: the worker's size after setup, read
from `/proc/self/statm`, plus `memory_mb`. An allocation over the budget raises
`MemoryError` inside the cell and the worker survives (`MEMORY`,
`restarted=False`). The limit counts reserved address space, not memory in use:
glibc reserves 64 MiB per malloc arena and creates up to eight arenas per core for
threads, so the worker runs with `MALLOC_ARENA_MAX=2`, and every thread stack
(8 MiB by default) counts as well. Directory descriptors are mapped to paths
through `/proc/self/fd`, for checking `*at()` calls such as those of
`shutil.rmtree`.

**macOS.** `RLIMIT_AS` is enforced but cannot serve as a memory limit, because
libmalloc may keep reserving address space while resident memory stays flat.
Measured on the machine in [Benchmarks](#benchmarks) with Anaconda's CPython
3.13.9: with `RLIMIT_AS` at the starting size plus 256 MB, a loop that allocates
and frees 1 MB, pausing 5 ms per round, raised `MemoryError` after 11, 14 and 19
rounds in three runs while peak RSS grew by 2 MB; at plus 1024 MB, two of three
runs failed, after 822 and 1,942 rounds. The python.org build of CPython 3.14.3
completed 2,000 rounds at both budgets. Whether the limit trips depends on
allocator internals, not on memory use.

So on macOS the parent enforces `memory_mb` itself. While a cell runs, it samples
the worker's physical footprint (`proc_pid_rusage`, `ri_phys_footprint`: the
figure Activity Monitor shows, compressed memory included) every 50 ms and when
the reply arrives, and kills the worker once the footprint exceeds its value after
setup by more than `memory_mb`. The cell gets `MEMORY`, and the session rebuilds
and replays (`restarted=True`). A spike shorter than the sampling interval can
pass; memory a cell still holds when it replies is always caught.

Two smaller differences: `killpg` on a group whose only member is an unreaped
zombie fails with `EPERM` rather than `ESRCH` (both mean nothing is left to kill),
and `fcntl(F_GETPATH)` takes the place of `/proc/self/fd`.

**Both.** Python ignores `SIGXFSZ`, so a write past `max_file_mb` fails with
`EFBIG` ("File too large") instead of killing the worker. `-I` ignores
`PYTHONHASHSEED`, so `hash()` of str and bytes is randomized per worker; `seed`
covers `random` only.

## Quickstart

```
pip install .    # or put src/ on sys.path; there are no dependencies
```

```python
from pycell_sandbox import Sandbox, SandboxPolicy, SandboxPool

policy = SandboxPolicy(timeout_s=2, memory_mb=512, seed=0)

with Sandbox(policy) as sb:
    sb.run("import math\nr = 2")
    print(sb.run("math.pi * r ** 2").value)  # 12.566370614359172

    result = sb.run("print('working...')\nwhile True: pass")
    print(result.status, result.restarted, repr(result.stdout))
    # Status.TIMEOUT True 'working...\n'
    print(result.error)
    # Cell exceeded the 2s wall-clock limit. Restarted the worker and replayed 2 cells.
    print(sb.run("r").value)  # 2

    print(sb.run("open('/etc/passwd').read()").error.splitlines()[-1])
    # SandboxViolation: read access to '/etc/passwd' is outside the sandbox

with SandboxPool(max_workers=8, policy=policy) as pool:
    jobs = pool.run_many([["x = 6", "x * 7"], "1 / 0"])
print([job[-1].status.value for job in jobs])  # ['ok', 'error']
```

`run()` reports faults in the cell instead of raising them. It returns a
`CellResult`:

| Field | Meaning |
|---|---|
| `status` | `OK`; `ERROR` (the cell raised); `TIMEOUT`; `BLOCKED` (a denied operation propagated out of the cell); `MEMORY`; `CRASHED` (the worker died or broke the protocol) |
| `stdout`, `stderr` | what reached fd 1 and fd 2, first and last part kept past `max_output_chars` |
| `value` | `repr()` of a trailing expression, unless it is `None` |
| `error` | the traceback, or why the worker was replaced and what was replayed |
| `duration_s` | from sending the cell to its reply or failure; excludes the rebuild |
| `restarted` | a new worker was started while handling this cell |

`SandboxError` is raised only when the sandbox itself is unusable: it has been
closed, or no worker could be started (a wrong interpreter path, a failing
`preload_modules` import).

## Benchmarks

`benchmarks/bench.py` uses the standard library only:
`PYTHONPATH=src python3 benchmarks/bench.py` (`--quick` for a smoke run).
Apple M5 (10 cores), macOS 27.2 arm64, CPython 3.13.9 (Anaconda build), default
policy:

| Measurement | p50 | p95 | n |
|---|---:|---:|---:|
| Cold start: spawn + setup + ready | 17.4 ms | 17.8 ms | 100 |
| Round trip, `x = 1` | 23 µs | 28 µs | 2000 |
| Round trip, a line of stdout and a value | 35 µs | 39 µs | 2000 |
| Timeout recovery: kill + respawn, empty history | 20.8 ms | 21.2 ms | 30 |
| Timeout recovery: kill + respawn + replay 20 cells | 21.5 ms | 21.9 ms | 30 |

| Throughput (`SandboxPool`, max_workers = CPUs) | Cells/s |
|---|---:|
| 200 jobs x 1 cell, fresh sandbox per job | 286 |
| 200 jobs x 20 cells, fresh sandbox per job | 5,113 |

`open(os.devnull).close()`: 7.68 µs in a plain interpreter, 10.93 µs in a
sandbox, so about 3.3 µs for the audit hook's path check.

- Cold start is mostly interpreter start-up: on this machine a bare
  `python -I -c pass` takes 7.9 ms, and importing the worker's modules (`ast`,
  `socket`, `ctypes` and the rest) another 10 ms.
- A round trip is two pipe writes, a selector wake-up and JSON on both sides.
- Timeout recovery is measured from the deadline: kill, reap, start, replay.
  Replaying 20 small cells adds under 1 ms; in general, replay costs what the
  cells cost.
- With a fresh sandbox per job, pool throughput is bound by worker start-up;
  longer jobs amortize it.
- Every other audit event costs one Python call into the hook and a dictionary
  lookup.

## Testing

```
python3 -m pip install pytest
python3 -m pytest -v
```

`pyproject.toml` puts `src/` on `sys.path` and turns warnings into errors. The
suite has 83 tests and takes about 18 s on the machine above.

- `tests/test_execution.py`: namespace, values, tracebacks, output capture and
  truncation, replies forged on stdout, environment scrubbing, cleanup, policy
  validation.
- `tests/test_isolation.py`: process creation in eight forms, network access,
  reads and writes outside the directory, `..` traversal, symlinks made by the
  cell or planted from outside, hard links and renames, signals to other process
  groups, raising rlimits, ctypes and SQLite extensions, denials wrapped in
  exception groups; each kernel limit, including allocation churn that must not
  trip the memory limit; process trees killed on timeout; and allowed work that
  must keep working.
- `tests/test_recovery.py`: timeouts and crashes (`os._exit`, SIGKILL, SIGSEGV)
  restoring variables and files, replayed seeded random streams, failed replays,
  a worker that dies between cells, `close()` from another thread.
- `tests/test_pool.py`: concurrency and ordering, backpressure, cancellation,
  isolation between jobs.

A fixture fails any test that leaves a `pycell-*` directory behind, and tests
that kill workers poll `kill(pid, 0)` until the worker and its children are gone.
CI runs the suite on ubuntu-latest and macos-latest with CPython 3.10 to 3.14.

## Layout

```
src/pycell_sandbox/
  policy.py     SandboxPolicy: frozen, validated limits
  protocol.py   Status, CellResult, the JSON line protocol, bounded buffers
  worker.py     the child: rlimits, audit hook, cell execution (runs under -I, stdlib only)
  process.py    one worker process: spawn, pipe I/O against a deadline, kill, reap, clean up
  session.py    Sandbox: supervision, rebuild and replay
  pool.py       SandboxPool: bounded concurrency, backpressure, cancellation
```

## License

MIT
