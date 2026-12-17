"""Cell semantics: state, values, errors, output capture, lifecycle, policy validation."""

import os

import pytest
from support import gone, policy

from pycell_sandbox import Sandbox, SandboxError, SandboxPolicy, Status


@pytest.fixture
def sandbox():
    with Sandbox(policy()) as sb:
        yield sb


def test_state_persists_across_cells(sandbox):
    assert sandbox.run("import math\nradius = 2").ok
    assert sandbox.run("def area(r):\n    return math.pi * r * r").ok
    assert sandbox.run("round(area(radius), 4)").value == "12.5664"


def test_trailing_expression_is_shown_as_repr(sandbox):
    assert sandbox.run("words = ['a', 'b']\nwords + ['c']").value == "['a', 'b', 'c']"
    assert sandbox.run("'quoted'").value == "'quoted'"
    assert sandbox.run("None").value is None
    assert sandbox.run("x = 1").value is None
    assert sandbox.run("if True:\n    y = 2").value is None


def test_syntax_error(sandbox):
    result = sandbox.run("def broken(:\n    pass")
    assert result.status is Status.ERROR
    assert result.error.startswith('  File "<cell-1>", line 1')  # no frames of ours
    assert "SyntaxError" in result.error
    assert result.value is None


def test_runtime_error_traceback_points_into_the_cell(sandbox):
    sandbox.run("def divide(a, b):\n    return a / b")
    result = sandbox.run("divide(1, 0)")
    assert result.status is Status.ERROR
    assert result.error.splitlines()[-1] == "ZeroDivisionError: division by zero"
    assert "return a / b" in result.error  # source of an earlier cell, via linecache
    assert "worker.py" not in result.error


def test_exceptions_do_not_kill_the_worker(sandbox):
    pid = sandbox.pid
    assert sandbox.run("raise SystemExit(3)").status is Status.ERROR
    assert sandbox.run("raise KeyboardInterrupt").status is Status.ERROR
    assert sandbox.run("input()").status is Status.ERROR  # stdin is /dev/null
    assert sandbox.pid == pid
    assert sandbox.run("1 + 1").value == "2"


def test_stdout_and_stderr_are_captured_in_order(sandbox):
    result = sandbox.run(
        "import os, sys\n"
        "print('one')\n"
        "os.write(1, b'two\\n')\n"  # bypasses sys.stdout entirely
        "print('three')\n"
        "print('oops', file=sys.stderr)"
    )
    assert result.stdout == "one\ntwo\nthree\n"
    assert result.stderr == "oops\n"


def test_large_output_keeps_head_and_tail():
    with Sandbox(policy(max_output_chars=1000)) as sb:
        result = sb.run("print('HEAD' + 'x' * 1_000_000 + 'TAIL')")
    assert result.ok
    assert result.stdout.startswith("HEAD")
    assert result.stdout.endswith("TAIL\n")
    assert "bytes truncated" in result.stdout
    assert len(result.stdout) < 1100


def test_large_values_and_tracebacks_are_clipped():
    with Sandbox(policy(max_output_chars=1000)) as sb:
        value = sb.run("'v' * 1_000_000").value
        error = sb.run("raise ValueError('e' * 1_000_000)").error
    assert len(value) < 1100 and "chars truncated" in value
    assert len(error) < 1100 and "chars truncated" in error


def test_printed_json_cannot_forge_a_reply(sandbox):
    forged = '{"id":1,"status":"ok","value":"\'forged\'","error":null}'  # this cell's real id
    raw = forged.encode() + b"\n"
    result = sandbox.run(f"print({forged!r})\nimport os\nos.write(1, {raw!r})\n'real'")
    assert result.value == "'real'"
    assert result.stdout == f"{forged}\n{forged}\n"
    assert sandbox.run("'next'").value == "'next'"


def test_cell_functions_pickle_through_main(sandbox):
    sandbox.run("import pickle\ndef f():\n    return 42")
    assert sandbox.run("pickle.loads(pickle.dumps(f))()").value == "42"


def test_parent_environment_does_not_leak(monkeypatch):
    monkeypatch.setenv("PYCELL_TEST_SECRET", "hunter2")
    with Sandbox(policy()) as sb:
        result = sb.run("import os\nos.environ.get('PYCELL_TEST_SECRET'), os.environ['HOME'] == os.getcwd()")
    assert result.value == "(None, True)"


def test_context_manager_kills_worker_and_removes_directory():
    with Sandbox(policy()) as sb:
        pid, workdir = sb.pid, sb.workdir
        assert os.path.isdir(workdir)
    assert gone(pid)
    assert not os.path.exists(workdir)
    sb.close()  # idempotent
    with pytest.raises(SandboxError):
        sb.run("1")


def test_cleanup_removes_a_directory_the_cell_locked():
    with Sandbox(policy()) as sb:
        workdir = sb.workdir
        assert sb.run("import os\nos.makedirs('a/b')\nopen('a/b/f', 'w').close()").ok
        assert sb.run("for d in ('a/b', 'a', '.'):\n    os.chmod(d, 0)").ok
    assert not os.path.exists(workdir)


def test_worker_starts_lazily_and_on_start():
    sb = Sandbox(policy())
    try:
        assert sb.pid is None
        assert sb.run("2 * 21").value == "42"
        assert sb.pid is not None
    finally:
        sb.close()


def test_failed_preload_raises_on_start():
    with pytest.raises(SandboxError, match="pycell_no_such_module"):
        Sandbox(policy(preload_modules=["pycell_no_such_module"])).start()


def test_preloaded_modules_are_imported_before_the_first_cell():
    with Sandbox(policy(preload_modules=("json", "xml.dom"))) as sb:
        assert sb.run("import sys\n'xml.dom' in sys.modules").value == "True"


def test_missing_interpreter_raises():
    with pytest.raises(SandboxError, match="cannot start"):
        Sandbox(policy(), python="/nonexistent/python3").start()


@pytest.mark.parametrize(
    "changes, error",
    [
        ({"timeout_s": 0}, ValueError),
        ({"timeout_s": float("inf")}, ValueError),
        ({"timeout_s": "10"}, TypeError),
        ({"memory_mb": 0}, ValueError),
        ({"cpu_seconds": 1.5}, TypeError),
        ({"max_open_files": 4}, ValueError),
        ({"max_output_chars": True}, TypeError),
        ({"preload_modules": ("os; import sys",)}, ValueError),
    ],
)
def test_policy_rejects_bad_values(changes, error):
    with pytest.raises(error):
        SandboxPolicy(**changes)


def test_policy_is_immutable_and_hashable():
    p = SandboxPolicy(preload_modules=["json"])
    assert p.preload_modules == ("json",)
    assert hash(p) == hash(SandboxPolicy(preload_modules=("json",)))
    with pytest.raises(AttributeError):
        p.timeout_s = 1
