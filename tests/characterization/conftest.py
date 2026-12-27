"""Shared setup for the characterization tests.

No test here touches the network, needs an API key, or writes to your home folder.
The tests describe the NumPy backend. If CuPy is installed the library would use the
GPU instead, so these tests are skipped unless GITHUB_ACTIONS=true selects NumPy.
"""

import importlib.util
import os
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent

if os.environ.get("GITHUB_ACTIONS") != "true" and importlib.util.find_spec("cupy"):
    collect_ignore_glob = ["test_*.py"]


def pytest_configure(config):
    config.addinivalue_line("markers", "quirk(id): pins behaviour that looks unintended")
    config.addinivalue_line("markers", "contract(id): what the docs promise; fails until fixed")


@pytest.fixture(autouse=True)
def sandbox(monkeypatch, tmp_path):
    """Redirect the home folder and block the network."""
    import requests

    def blocked(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "home"))
    monkeypatch.setattr(requests, "get", blocked)
    monkeypatch.setattr(requests.sessions.Session, "request", blocked)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


@pytest.fixture
def rng():
    return np.random.default_rng(20261227)


@pytest.fixture(scope="session")
def glove():
    """60 real word vectors (GloVe 6B, 300 dimensions, public domain)."""
    data = np.load(HERE / "glove_sample.npz")
    return data["words"], data["vectors"].astype(float)
