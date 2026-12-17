"""Rebuild-and-replay after a cell takes its worker down."""

import threading
import time

import pytest
from support import gone, policy

from pycell_sandbox import Sandbox, Status


def test_timeout_restores_earlier_state_and_drops_the_failed_cell():
    with Sandbox(policy(timeout_s=1)) as sb:
        assert sb.run("data = [1, 2, 3]").ok
        assert sb.run("total = sum(data)\nopen('log.txt', 'w').write('ok')").ok
        old_pid = sb.pid
        result = sb.run(
            "data.append(99)\n"
            "total = -1\n"
            "open('log.txt', 'a').write(' partial')\n"
            "while True: pass"
        )
        assert result.status is Status.TIMEOUT
        assert result.restarted and "replayed 2 cells" in result.error
        assert gone(old_pid)
        assert sb.pid != old_pid
        # Variables and files are both back to what cells 1-2 left behind.
        assert sb.run("data, total, open('log.txt').read()").value == "([1, 2, 3], 6, 'ok')"
        assert sb.restarts == 1


@pytest.mark.parametrize(
    "crash, reason",
    [
        ("import os\nos._exit(3)", "exited with status 3"),
        ("import os, signal\nos.kill(os.getpid(), signal.SIGKILL)", "killed by SIGKILL"),
        ("import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)", "killed by SIGSEGV"),
    ],
)
def test_crash_restores_earlier_state(crash, reason):
    with Sandbox(policy()) as sb:
        sb.run("counter = 1")
        sb.run("counter += 1")
        result = sb.run("counter += 100\n" + crash)
        assert result.status is Status.CRASHED
        assert reason in result.error
        assert result.restarted
        assert sb.run("counter").value == "2"


def test_fatal_signal_leaves_a_python_traceback_on_stderr():
    with Sandbox(policy()) as sb:
        result = sb.run("import os, signal\ndef boom():\n    os.kill(os.getpid(), signal.SIGSEGV)\nboom()")
    assert "Segmentation fault" in result.stderr
    assert "boom" in result.stderr


def test_seeded_random_stream_continues_as_if_the_failed_cell_never_ran():
    with Sandbox(policy(timeout_s=1, seed=1234)) as sb:
        sb.run("import random\nfirst = random.random()")
        before = sb.run("first").value
        assert sb.run("random.random()\nwhile True: pass").status is Status.TIMEOUT
        assert sb.run("first").value == before
        after = sb.run("random.random()").value
    with Sandbox(policy(seed=1234)) as fresh:
        fresh.run("import random\nrandom.random()")
        assert fresh.run("random.random()").value == after


def test_cells_that_raised_are_not_replayed():
    with Sandbox(policy(timeout_s=1)) as sb:
        sb.run("x = 1")
        sb.run("x = 2\nraise ValueError('after the assignment')")
        assert sb.run("x").value == "2"  # as in any REPL, the partial effect is live
        sb.run("while True: pass")
        assert sb.run("x").value == "1"  # but the rebuild replays OK cells only
        assert sb.history == ("x = 1", "x", "x")


def test_replay_can_be_switched_off():
    with Sandbox(policy(timeout_s=1), replay_on_reset=False) as sb:
        sb.run("x = 1")
        result = sb.run("while True: pass")
        assert result.status is Status.TIMEOUT
        assert result.restarted and "empty namespace" in result.error
        assert sb.history == ()
        assert sb.run("x").status is Status.ERROR


def test_failed_replay_starts_over_with_an_empty_namespace():
    with Sandbox(policy(timeout_s=1)) as sb:
        assert sb.run("x = 1").ok
        # OK now, but not any more by the time it is replayed.
        assert sb.run(f"import time\nassert time.time() < {time.time() + 0.5}").ok
        result = sb.run("while True: pass")
        assert result.status is Status.TIMEOUT
        assert "Replay failed at <cell-2>" in result.error
        assert sb.history == ()
        assert sb.run("'x' in globals()").value == "False"


def test_worker_that_died_between_cells_is_replaced():
    with Sandbox(policy()) as sb:
        sb.run("x = 1")
        sb.run("import os, threading, time\n"
               "threading.Thread(target=lambda: (time.sleep(0.2), os._exit(7))).start()")
        time.sleep(1)
        result = sb.run("y = 2")
        assert result.status is Status.CRASHED
        assert "status 7" in result.error and "the cell did not run" in result.error
        assert sb.run("x").value == "1"


def test_close_interrupts_a_running_cell():
    sb = Sandbox(policy(timeout_s=60)).start()
    pid = sb.pid
    threading.Timer(0.3, sb.close).start()
    started = time.monotonic()
    result = sb.run("while True: pass")
    assert result.status is Status.CRASHED and "closed" in result.error
    assert not result.restarted
    assert time.monotonic() - started < 5
    assert gone(pid)
    assert sb.pid is None


def test_reset_forgets_everything():
    with Sandbox(policy()) as sb:
        sb.run("x = 1")
        old_pid = sb.pid
        sb.reset()
        assert gone(old_pid)
        assert sb.history == ()
        assert sb.run("'x' in globals()").value == "False"
