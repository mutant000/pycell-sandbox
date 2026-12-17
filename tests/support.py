import os
import time

from pycell_sandbox import SandboxPolicy


def policy(**changes) -> SandboxPolicy:
    """Default policy with a short timeout, so failing tests fail fast."""
    return SandboxPolicy(**{"timeout_s": 5.0, **changes})


def gone(pid: int, timeout: float = 5.0) -> bool:
    """True once pid no longer exists. Orphans of a killed worker are reaped
    by init (or launchd), which can lag a little behind the kill."""
    deadline = time.monotonic() + timeout
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            pass  # exists, owned by someone else
        if time.monotonic() > deadline:
            return False
        time.sleep(0.02)
