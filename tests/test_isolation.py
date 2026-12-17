"""What the policy forbids is refused; what it allows keeps working."""

import os
import sys

import pytest
from support import gone, policy

from pycell_sandbox import Sandbox, Status


@pytest.fixture
def sandbox():
    with Sandbox(policy()) as sb:
        yield sb


def assert_blocked(result, fragment=""):
    assert result.status is Status.BLOCKED, result
    assert "SandboxViolation" in result.error
    assert fragment in result.error


@pytest.mark.parametrize(
    "code",
    [
        "import subprocess\nsubprocess.run(['echo', 'escaped'])",
        "import os\nos.system('echo escaped')",
        "import os\nos.execv('/bin/echo', ['echo', 'escaped'])",
        "import os\nos.posix_spawn('/bin/echo', ['echo', 'escaped'], {})",
        "import os\npid = os.fork()",
        "import pty\npty.fork()",
        # spawn goes through _posixsubprocess.fork_exec, which raises no audit event
        "import multiprocessing",
        "from concurrent.futures import ProcessPoolExecutor",
    ],
)
def test_process_creation_is_blocked(sandbox, code):
    result = sandbox.run(code)
    assert_blocked(result)
    assert "escaped" not in result.stdout


@pytest.mark.parametrize(
    "code",
    [
        "import socket\nsocket.create_connection(('127.0.0.1', 9))",
        "import socket\nsocket.socket(socket.AF_INET, socket.SOCK_DGRAM)",
        "import socket\nsocket.getaddrinfo('localhost', 80)",
        "import socket\ns = socket.socket(socket.AF_UNIX)\ns.connect('/var/run/docker.sock')",
        "import urllib.request\nurllib.request.urlopen('http://127.0.0.1:9/')",  # wrapped in URLError
    ],
)
def test_network_is_blocked(sandbox, code):
    assert_blocked(sandbox.run(code))


def test_socketpair_still_works_for_asyncio(sandbox):
    result = sandbox.run("import asyncio\nasync def f():\n    return 7\nasyncio.run(f())")
    assert result.value == "7"


def test_reading_outside_is_blocked(sandbox, tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret")
    result = sandbox.run(f"open({str(secret)!r}).read()")
    assert_blocked(result, "read access")
    assert "top secret" not in (result.value or "")
    assert_blocked(sandbox.run(f"import os\nos.listdir({str(tmp_path)!r})"), "listing")


def test_writing_outside_is_blocked(sandbox, tmp_path):
    target = tmp_path / "planted.txt"
    assert_blocked(sandbox.run(f"open({str(target)!r}, 'w').write('x')"), "write access")
    assert_blocked(sandbox.run(f"import os\nos.open({str(target)!r}, os.O_WRONLY | os.O_CREAT)"))
    assert not target.exists()


def test_path_traversal_is_blocked(sandbox):
    escape = os.path.join(os.path.dirname(sandbox.workdir), "pycell-escape.txt")
    assert_blocked(sandbox.run("open('../pycell-escape.txt', 'w').write('x')"))
    assert_blocked(sandbox.run("open('sub/../../pycell-escape.txt', 'w')"))
    assert not os.path.exists(escape)


def test_symlink_escape_is_blocked(sandbox, tmp_path):
    target = tmp_path / "target.txt"
    code = f"import os\nos.symlink({str(target)!r}, 'link')\nopen('link', 'w').write('x')"
    assert_blocked(sandbox.run(code), "write access")
    code = f"import os\nos.symlink({str(tmp_path)!r}, 'dirlink')\nopen('dirlink/inner.txt', 'w')"
    assert_blocked(sandbox.run(code))
    assert sorted(os.listdir(tmp_path)) == []


def test_links_planted_from_outside_do_not_help(sandbox, tmp_path):
    # As if an extracted archive or a mounted volume had brought the link along.
    (tmp_path / "secret.txt").write_text("top secret")
    os.symlink(tmp_path, os.path.join(sandbox.workdir, "planted"))
    assert_blocked(sandbox.run("open('planted/secret.txt').read()"), "read access")
    assert_blocked(sandbox.run("open('planted/new.txt', 'w')"), "write access")
    assert sorted(os.listdir(tmp_path)) == ["secret.txt"]


def test_link_and_rename_cannot_pull_files_in(sandbox, tmp_path):
    outside = tmp_path / "id_rsa"
    outside.write_text("key")
    assert_blocked(sandbox.run(f"import os\nos.link({str(outside)!r}, 'stolen')"), "os.link")
    assert_blocked(sandbox.run(f"import os\nos.rename({str(outside)!r}, 'stolen')"), "os.rename")
    assert_blocked(sandbox.run(f"import shutil\nshutil.rmtree({str(tmp_path)!r})"))
    assert outside.read_text() == "key"


def test_normal_file_work_inside_the_sandbox_is_allowed(sandbox):
    code = (
        "import os, shutil, tempfile, inspect, json\n"
        "os.makedirs('a/b/c')\n"
        "open('a/b/c/f.txt', 'w').write('data')\n"
        "os.symlink('a/b/c/f.txt', 'alias')\n"
        "fd, tmp = tempfile.mkstemp()\n"  # TMPDIR points into the sandbox
        "os.close(fd)\n"
        "os.remove(tmp)\n"
        "shutil.rmtree('a')\n"  # *at() calls relative to a directory descriptor
        "(os.listdir(), os.path.dirname(tmp) == os.getcwd(), len(inspect.getsource(json.dumps)) > 0)"
    )
    assert sandbox.run(code).value == "(['alias'], True, True)"


def test_caught_violation_still_stops_the_operation(sandbox, tmp_path):
    target = tmp_path / "x"
    code = f"try:\n    open({str(target)!r}, 'w')\nexcept PermissionError as e:\n    caught = e"
    result = sandbox.run(code + "\ntype(caught).__name__")
    assert result.ok and result.value == "'SandboxViolation'"
    assert not target.exists()


def test_signalling_outside_the_process_group_is_blocked(sandbox):
    # Signal 0 only probes, so a broken check cannot hurt the test runner.
    assert sandbox.run("import os").ok
    assert_blocked(sandbox.run("os.kill(os.getppid(), 0)"), "signalling")
    assert_blocked(sandbox.run("os.kill(-1, 0)"))
    assert_blocked(sandbox.run("os.killpg(os.getpgid(os.getppid()), 0)"))
    assert sandbox.run("os.kill(os.getpid(), 0)").ok


def test_sqlite_files_stay_inside(sandbox, tmp_path):
    outside = tmp_path / "x.db"
    assert_blocked(sandbox.run(f"import sqlite3\nsqlite3.connect({str(outside)!r})"), "sqlite3.connect")
    assert not outside.exists()
    assert sandbox.run("sqlite3.connect('inside.db').execute('select 1').fetchone()").value == "(1,)"
    assert sandbox.run("sqlite3.connect(':memory:').execute('select 2').fetchone()").value == "(2,)"


def test_sqlite_extensions_cannot_be_enabled(sandbox):
    sandbox.run("import sqlite3\nc = sqlite3.connect(':memory:')")
    if sandbox.run("hasattr(c, 'enable_load_extension')").value != "True":
        pytest.skip("this SQLite build cannot load extensions")
    assert_blocked(sandbox.run("c.enable_load_extension(True)"), "sqlite3.enable_load_extension")


@pytest.mark.skipif(sys.version_info < (3, 11), reason="asyncio.TaskGroup is new in 3.11")
def test_denial_inside_an_exception_group_is_still_blocked(sandbox, tmp_path):
    code = (
        "import asyncio\n"
        "async def read():\n"
        f"    open({str(tmp_path / 'secret.txt')!r})\n"
        "async def main():\n"
        "    async with asyncio.TaskGroup() as group:\n"
        "        group.create_task(read())\n"
        "asyncio.run(main())"
    )
    result = sandbox.run(code)
    assert_blocked(result, "read access")
    assert "ExceptionGroup" in result.error
    assert "worker.py" not in result.error


def test_limits_cannot_be_raised(sandbox):
    code = "import resource\nresource.setrlimit(resource.RLIMIT_CPU, (10**6, resource.RLIM_INFINITY))"
    assert_blocked(sandbox.run(code), "resource limits")


def test_ctypes_imports_but_cannot_call(sandbox):
    assert sandbox.run("import ctypes").ok  # numpy and friends import it unconditionally
    assert_blocked(sandbox.run("ctypes.CDLL(None).getpid()"), "ctypes.dlopen")
    assert_blocked(sandbox.run("ctypes.pythonapi.Py_GetVersion"), "ctypes.dlsym")


def test_file_size_limit():
    with Sandbox(policy(max_file_mb=1)) as sb:
        result = sb.run("open('big.bin', 'wb').write(b'0' * (2 << 20))")
        size = os.path.getsize(os.path.join(sb.workdir, "big.bin"))
    assert result.status is Status.ERROR
    assert "File too large" in result.error
    assert size == 1 << 20


def test_open_file_limit():
    with Sandbox(policy(max_open_files=32)) as sb:
        result = sb.run("import os\nfiles = [open(os.devnull) for _ in range(64)]")
    assert result.status is Status.ERROR
    assert "Too many open files" in result.error


def test_memory_limit():
    with Sandbox(policy(memory_mb=256)) as sb:
        sb.run("kept = 'state'")
        result = sb.run("hog = bytearray(2 << 30)")
        assert result.status is Status.MEMORY
        # Linux raises MemoryError in the cell; macOS kills the worker and rebuilds it.
        assert result.restarted == (sys.platform == "darwin")
        assert sb.run("kept").value == "'state'"
        assert sb.run("small = bytearray(16 << 20)\nlen(small)").value == str(16 << 20)


def test_allocation_churn_does_not_trip_the_memory_limit():
    # Resident memory stays flat here. With some macOS builds the virtual size keeps
    # growing, which made an RLIMIT_AS budget fail this loop within a few hundred rounds.
    code = "import time\nfor _ in range(300):\n    b = bytearray(1 << 20)\n    del b\n    time.sleep(0.001)"
    with Sandbox(policy(memory_mb=256)) as sb:
        assert sb.run(code).ok


def test_cpu_limit_kills_busy_cell_before_wall_clock():
    with Sandbox(policy(timeout_s=30, cpu_seconds=1)) as sb:
        result = sb.run("while True: pass")
    assert result.status is Status.TIMEOUT
    assert "CPU time limit" in result.error
    assert result.duration_s < 10


def test_infinite_loop_is_killed():
    code = (
        "import subprocess\n"
        "try:\n"
        "    subprocess.Popen(['sleep', '60'])\n"
        "except PermissionError:\n"
        "    print('spawn refused', flush=True)\n"
        "while True: pass"
    )
    with Sandbox(policy(timeout_s=0.5)) as sb:
        pid = sb.pid
        result = sb.run(code)
        assert result.status is Status.TIMEOUT
        assert result.stdout == "spawn refused\n"
        assert 0.5 <= result.duration_s < 3
        assert gone(pid)
        assert sb.run("'alive'").value == "'alive'"


def test_timeout_kills_the_whole_process_tree():
    # A shell child with a background grandchild: both are in the worker's
    # process group, so the kill reaches them without the worker's help.
    code = (
        "import subprocess\n"
        "shell = subprocess.Popen('sleep 60 & echo $!; sleep 60', shell=True,\n"
        "                         stdout=subprocess.PIPE, text=True)\n"
        "print(shell.pid, shell.stdout.readline().strip(), flush=True)\n"
        "while True: pass"
    )
    with Sandbox(policy(timeout_s=1, allow_subprocess=True)) as sb:
        worker = sb.pid
        result = sb.run(code)
    assert result.status is Status.TIMEOUT
    child, grandchild = map(int, result.stdout.split())  # output from before the kill is kept
    assert gone(worker) and gone(child) and gone(grandchild)


def test_allow_switches_open_the_gates():
    with Sandbox(policy(allow_subprocess=True)) as sb:
        sb.run("import subprocess, sys")
        result = sb.run("subprocess.run([sys.executable, '-c', 'print(5)'], capture_output=True).stdout")
    assert result.value == "b'5\\n'"
    with Sandbox(policy(allow_network=True)) as sb:
        assert sb.run("import socket\nsocket.socket().close()").ok
