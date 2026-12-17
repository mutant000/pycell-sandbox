"""SandboxPool: concurrency, ordering, backpressure, isolation between jobs, shutdown."""

import time

import pytest
from support import gone, policy

from pycell_sandbox import SandboxPool, Status


def test_jobs_run_concurrently_and_results_keep_input_order():
    jobs = [[f"n = {i}", "import time\ntime.sleep(0.5)", "n * n"] for i in range(8)]
    started = time.monotonic()
    with SandboxPool(max_workers=8, policy=policy()) as pool:
        results = pool.run_many(jobs)
    assert time.monotonic() - started < 3  # one after another it takes over 4 s
    assert [job[-1].value for job in results] == [str(i * i) for i in range(8)]


def test_every_job_gets_a_fresh_sandbox():
    with SandboxPool(max_workers=1, policy=policy()) as pool:
        first, second = pool.run_many([
            ["secret = 42", "import os\nos.getpid()"],
            ["'secret' in globals()", "import os\nos.getpid()"],
        ])
    assert second[0].value == "False"
    assert first[1].value != second[1].value
    assert gone(int(first[1].value)) and gone(int(second[1].value))


def test_timeouts_do_not_hold_up_fast_jobs():
    with SandboxPool(max_workers=3, policy=policy(timeout_s=2)) as pool:
        slow = [pool.submit("while True: pass") for _ in range(2)]
        started = time.monotonic()
        fast = [pool.submit(f"{i} + 1") for i in range(6)]
        assert [f.result()[0].value for f in fast] == [str(i + 1) for i in range(6)]
        assert time.monotonic() - started < 1.5
        assert [f.result()[0].status for f in slow] == [Status.TIMEOUT] * 2


def test_submit_blocks_while_the_pool_is_full():
    with SandboxPool(max_workers=1, max_pending=1, policy=policy()) as pool:
        running = pool.submit("import time\ntime.sleep(1)")
        queued = pool.submit("1")
        started = time.monotonic()
        third = pool.submit("2")
        assert time.monotonic() - started > 0.5
        assert running.done()
        assert queued.result()[0].value == "1" and third.result()[0].value == "2"


def test_close_waits_for_queued_jobs():
    pool = SandboxPool(max_workers=1, policy=policy())
    futures = [pool.submit(str(i)) for i in range(3)]
    pool.close()
    assert [f.result()[0].value for f in futures] == ["0", "1", "2"]
    with pytest.raises(RuntimeError):
        pool.submit("1")


def test_close_with_cancel_reclaims_every_worker():
    pool = SandboxPool(max_workers=2, policy=policy(timeout_s=60))
    running = [pool.submit(["import os\nos.getpid()", "while True: pass"]) for _ in range(2)]
    queued = pool.submit("1")
    time.sleep(1)  # both jobs are inside their endless loop by now
    started = time.monotonic()
    pool.close(cancel=True)
    assert time.monotonic() - started < 5
    assert queued.cancelled()
    for future in running:
        results = future.result()
        assert results[-1].status is Status.CRASHED
        assert all(gone(int(r.value)) for r in results if r.ok)


def test_failures_stay_inside_their_job():
    with SandboxPool(max_workers=2, policy=policy(preload_modules=["pycell_no_such_module"])) as pool:
        results = pool.run_many(["1", ["2", "3"]])
    assert [[r.status for r in job] for job in results] == [[Status.CRASHED]] * 2
    assert all("pycell_no_such_module" in job[0].error for job in results)


def test_exception_in_the_with_block_cancels_the_pool():
    started = time.monotonic()
    with pytest.raises(KeyError):
        with SandboxPool(max_workers=1, policy=policy(timeout_s=60)) as pool:
            future = pool.submit("while True: pass")
            time.sleep(0.5)
            raise KeyError("caller failed")
    assert time.monotonic() - started < 5
    assert future.result()[-1].status is Status.CRASHED


def test_invalid_arguments():
    with pytest.raises(ValueError):
        SandboxPool(max_workers=0)
    with SandboxPool(max_workers=1, policy=policy()) as pool:
        with pytest.raises(TypeError):
            pool.submit([b"1"])
