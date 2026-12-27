"""Backend selection, with fake CuPy modules, in fresh interpreters."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import nlqk

ROOT = Path(nlqk.__file__).resolve().parents[1]
FAKE = "from numpy import *\nimport numpy as _n\nlinalg=_n.linalg\nFAKE=True\n"
MODS = ["nlqk", "nlqk.embeddings", "nlqk.embeddings.vectors", "nlqk.embeddings.states"]


def run(tmp, files, ci=None, mod=None):
    for n, t in files.items():
        p = tmp / n
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(t)
    env = {k: v for k, v in os.environ.items() if k != "GITHUB_ACTIONS"}
    env["PYTHONPATH"] = os.pathsep.join([str(tmp), str(ROOT)])
    if ci:
        env["GITHUB_ACTIONS"] = ci
    code = (
        "import importlib,json\nfor m in %r:\n m=importlib.import_module(m)\n"
        % ([mod] if mod else MODS)
        + " print(json.dumps([m.__name__, m.np.__name__, getattr(m,'_USE_GPU',None)]))"
    )
    r = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, cwd=tmp
    )
    return r.returncode, [json.loads(x) for x in r.stdout.splitlines()], r.stderr


NOCUPY = {"cupy.py": "raise ModuleNotFoundError('cupy')"}
FULL = {
    "cupy.py": FAKE,
    "cupyx/__init__.py": "",
    "cupyx/scipy/__init__.py": "",
    "cupyx/scipy/linalg.py": "from scipy.linalg import expm",
}


def test_no_cupy_uses_numpy(tmp_path):
    rc, o, e = run(tmp_path, NOCUPY)
    assert rc == 0, e
    assert o == [[m, "numpy", False] for m in MODS]


def test_cupy_preferred(tmp_path):
    rc, o, e = run(tmp_path, FULL)
    assert rc == 0, e
    assert o == [[m, "cupy", True] for m in MODS]


@pytest.mark.quirk("Q16")
def test_ci_flag_forces_numpy_and_leaves_flag_undefined(tmp_path):
    rc, o, e = run(tmp_path, FULL, ci="true")
    assert rc == 0, e
    assert o == [[m, "numpy", None] for m in MODS]


@pytest.mark.quirk("Q16")
def test_cupy_without_cupyx_mixes_backends(tmp_path):
    rc, o, e = run(tmp_path, {"cupy.py": FAKE, "cupyx.py": "raise ModuleNotFoundError('cupyx')"})
    assert rc == 0, e
    assert {m: b for m, b, _ in o} == dict(zip(MODS, ["cupy", "cupy", "cupy", "numpy"]))


def test_broken_cupy_falls_back_to_numpy(tmp_path):
    rc, o, e = run(tmp_path, {"cupy.py": "raise ImportError('CUDA runtime not found')"})
    assert rc == 0, e
    assert o == [[m, "numpy", False] for m in MODS]


@pytest.mark.parametrize("mod", MODS)
def test_other_cupy_errors_are_not_hidden(tmp_path, mod):
    rc, _, e = run(tmp_path, {"cupy.py": "raise RuntimeError('driver crashed')"}, mod=mod)
    assert rc != 0 and "RuntimeError: driver crashed" in e


@pytest.mark.parametrize("value", ["false", "True", "1", "zzz"])
def test_only_lowercase_true_forces_numpy(tmp_path, value):
    rc, o, e = run(tmp_path, FULL, ci=value)
    assert rc == 0, e
    assert o == [[m, "cupy", True] for m in MODS]
