"""What the docstrings promise but the code does not do.

Each test is a strict expected failure. When the library is fixed, the matching test
reports XPASS and fails the run: then drop its marker and
update the test that pinned the old behaviour.
"""

import zipfile

import numpy as np
import pytest

import nlqk.defaults as d
from nlqk.embeddings.states import check_states_equal as eq
from nlqk.embeddings.states import hamiltonian_to_state as h2s
from nlqk.embeddings.vectors import (
    cosine_similarity as cos,
)
from nlqk.embeddings.vectors import (
    is_normalized,
    pad_vector,
)
from nlqk.embeddings.vectors import (
    pair_real_to_complex as pair,
)


def doc(q, why, raises=AssertionError):
    return lambda f: pytest.mark.contract(q)(
        pytest.mark.xfail(strict=True, raises=raises, reason=f"{q}: {why}")(f)
    )


@doc("Q1", "np.dot used instead of np.vdot")
def test_normalized_complex_vector_has_similarity_one_with_itself():
    v = np.array([0.6, 0.8j])
    assert cos(v, v) == pytest.approx(1)


@doc("Q1", "np.dot used instead of np.vdot")
def test_result_does_not_depend_on_prior_normalization():
    a, b = np.array([0.6, 0.8j]), np.array([0.8j, 0.6])
    assert cos(a, b) == pytest.approx(cos(2 * a, 2 * b))


@doc("Q2", "np.isclose adds rtol=1e-5")
def test_is_normalized_honours_tolerance():
    assert not is_normalized(np.array([1 + 5e-6, 0]), 1e-9)


@doc("Q2", "np.isclose adds rtol=1e-5")
def test_states_equal_honours_tolerance():
    assert not eq(np.array([1.0, 0]), np.array([np.cos(0.004), np.sin(0.004)]), 1e-9)


@doc("Q3", "unnormalized real input returns complex")
def test_real_input_gives_real_result():
    assert not isinstance(cos(np.array([2.0, 0]), np.array([1.0, 1])), complex)


@doc("Q4", "dtype is kept")
def test_pad_vector_returns_complex():
    assert np.iscomplexobj(pad_vector(np.ones(2), 4))


@doc("Q5", "odd length is padded", pytest.fail.Exception)
def test_pair_rejects_odd_length():
    with pytest.raises(ValueError):
        pair(np.ones(3))


@doc("Q7", "int(log2(0)) overflows", OverflowError)
@pytest.mark.filterwarnings("ignore")
def test_empty_hamiltonian_raises_value_error():
    with pytest.raises(ValueError):
        h2s(np.zeros((0, 0)))


@doc("Q10", "default 'large' is not in the model table", ValueError)
def test_openai_default_model_works():
    from nlqk.embeddings import get_openai_embeddings

    get_openai_embeddings(["cat"], "key")


@doc("Q11", "stub")
def test_openai_returns_one_row_per_word():
    from nlqk.embeddings import get_openai_embeddings

    assert len(get_openai_embeddings(["cat", "dog"], "key", "text-embedding-3-small")) == 2


@doc("Q12", "table says 1535")
def test_ada_002_dimension():
    assert d.OPEN_AI_EMBEDDING_MODELS["text-embedding-ada-002"] == 1536


@doc("Q13", "a leftover zip is reported as success")
def test_success_means_the_corpus_exists():
    import nlqk
    from nlqk.corpus import download_simlex999

    r = nlqk.get_data_folder() / "corpora"
    r.mkdir(parents=True)
    with zipfile.ZipFile(r / "SimLex-999.zip", "w") as z:
        z.writestr("SimLex-999/SimLex-999.txt", "word1\tword2\tPOS\na\tb\tN\n")
    assert download_simlex999() is True and (r / "SimLex-999" / "SimLex-999.txt").exists()
