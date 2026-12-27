import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import nlqk
import nlqk.defaults as d
from nlqk.embeddings import get_embeddings
from nlqk.embeddings import get_openai_embeddings as oai

MODELS = ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"]
ROOT = Path(nlqk.__file__).resolve().parents[1]


# ---------- defaults: exact values are the public contract
@pytest.mark.parametrize(
    "name,val",
    [
        ("DATA_FOLDER_NAME", "nlqk_data"),
        ("DATA_FOLDER_WIN", Path("AppData") / "Roaming"),
        ("DATA_FOLDER_CORPORA", "corpora"),
        ("SIMLEX_999_ZIP_FILE", "SimLex-999.zip"),
        ("SIMLEX_999_FOLDER", "SimLex-999"),
        ("SIMLEX_999_FILE", "SimLex-999.txt"),
        ("SIMLEX_999_URL", "https://fh295.github.io/SimLex-999.zip"),
        ("DOWNLOAD_TIMEOUT", 30),
    ],
)
def test_defaults(name, val):
    assert getattr(d, name) == val


def test_model_table():
    assert d.OPEN_AI_EMBEDDING_MODELS == dict(zip(MODELS, (1536, 3072, 1536)))


# ---------- get_data_folder
@pytest.mark.parametrize(
    "plat,parts",
    [
        ("linux", ("nlqk_data",)),
        ("linux2", ("nlqk_data",)),
        ("darwin", ("nlqk_data",)),
        ("win32", ("AppData", "Roaming", "nlqk_data")),
    ],
)
def test_data_folder(plat, parts, monkeypatch):
    plat = "".join(list(plat))  # equal but not the same object
    monkeypatch.setattr(nlqk, "platform", plat)
    want = Path.home().joinpath(*parts)
    assert not want.exists()
    assert nlqk.get_data_folder() == want and want.is_dir()
    (want / "keep").write_text("x")
    assert nlqk.get_data_folder() == want and (want / "keep").exists()


@pytest.mark.parametrize("plat", ["cygwin", "freebsd14", "aix", "win", "zos"])
def test_data_folder_other_platforms_use_cwd(plat, monkeypatch, tmp_path):
    monkeypatch.setattr(nlqk, "platform", plat)
    monkeypatch.chdir(tmp_path)
    assert nlqk.get_data_folder() == Path(".")
    assert list(tmp_path.iterdir()) == []


# ---------- embeddings API is a stub
@pytest.mark.parametrize("m", MODELS)
@pytest.mark.parametrize("words", [[], ["cat"], ["cat", "dog"]])
@pytest.mark.quirk("Q11")
def test_openai_stub_returns_empty_without_calling_anything(m, words):
    r = oai(words, "key", m)
    assert isinstance(r, np.ndarray) and r.shape == (0,)


@pytest.mark.quirk("Q11")
@pytest.mark.parametrize("words", [[], ["cat"]])
def test_get_embeddings_stub(words):
    assert get_embeddings(words).shape == (0,)


def test_openai_default_model_is_valid():
    assert inspect.signature(oai).parameters["model_name"].default == "text-embedding-3-large"
    assert oai(["cat"], "key").size == 0  # still a stub, see Q11


def test_openai_invalid_model_message():
    with pytest.raises(ValueError) as e:
        oai(["cat"], "key", "large")
    assert str(
        e.value
    ) == "model_name not a valid OpenAI embedding model name. Use one of: " + ", ".join(MODELS)


@pytest.mark.parametrize("m", ["", "large", "text-embedding-3", "TEXT-EMBEDDING-3-LARGE", None])
def test_openai_bad_model(m):
    with pytest.raises(ValueError, match="not a valid OpenAI"):
        oai(["cat"], "key", m)


def test_openai_key_handling(monkeypatch):
    for k in ("", None):
        with pytest.raises(ValueError, match="without API-key"):
            oai(["a"], k, MODELS[0])
    monkeypatch.setenv("OPENAI_API_KEY", "")
    with pytest.raises(ValueError, match="without API-key"):
        oai(["a"], "", MODELS[0])
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    assert oai(["a"], model_name=MODELS[0]).size == 0


def test_model_is_checked_before_key():
    with pytest.raises(ValueError, match="model_name"):
        oai(["a"], "", "nope")


# ---------- public surface
def test_public_functions():

    import nlqk.corpus
    import nlqk.embeddings
    import nlqk.embeddings.states as s
    import nlqk.embeddings.vectors as v

    own = lambda m: {
        n for n, f in vars(m).items() if inspect.isfunction(f) and f.__module__ == m.__name__
    }
    assert own(nlqk) == {"get_data_folder"} and own(nlqk.corpus) == {"download_simlex999"}
    assert own(nlqk.embeddings) == {"get_openai_embeddings", "get_embeddings"}
    assert own(s) == {"hamiltonian_to_state", "check_states_equal"}
    assert own(v) == {
        "cosine_similarity",
        "is_normalized",
        "normalize",
        "pad_vector",
        "pad_vectors",
        "pair_real_to_complex",
    }


@pytest.mark.quirk("Q15")
def test_vector_helpers_not_reexported():
    import nlqk.embeddings as e

    assert not hasattr(e, "cosine_similarity") and not hasattr(e, "normalize")


@pytest.mark.quirk("Q14")
def test_versions_disagree():
    from nlqk._version import __version__ as v

    assert v == "0.0.3" and not hasattr(nlqk, "__version__")
    if not (ROOT / "pyproject.toml").exists():
        pytest.skip("packaging files not present")
    assert (
        re.search(
            r'^version = "(.*)"', (ROOT / "pyproject.toml").read_text(encoding="utf-8"), re.M
        )[1]
        == "0.0.2"
    )
    assert (
        re.search(r"version='(.*?)'", (ROOT / "setup.py").read_text(encoding="utf-8"))[1] == "0.0.3"
    )


@pytest.mark.quirk("Q14")
def test_cupy_is_a_hard_dependency():
    if not (ROOT / "setup.py").exists():
        pytest.skip("packaging files not present")
    assert "'cupy-cuda12x'" in (ROOT / "setup.py").read_text(encoding="utf-8")
