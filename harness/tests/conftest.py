"""What all tests share."""

import sys

import pytest


@pytest.fixture(autouse=True)
def own_imports():
    """Each workspace has a package called models: forget the one of the test before."""
    path = list(sys.path)
    yield
    sys.path[:] = path
    for name in [m for m in sys.modules if m.partition(".")[0] == "models"]:
        del sys.modules[name]
