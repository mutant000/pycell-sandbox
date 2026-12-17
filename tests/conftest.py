import glob
import os
import tempfile

import pytest


@pytest.fixture(autouse=True)
def no_leftover_workdirs():
    pattern = os.path.join(tempfile.gettempdir(), "pycell-*")
    before = set(glob.glob(pattern))
    yield
    assert set(glob.glob(pattern)) <= before, "a test left a worker directory behind"
