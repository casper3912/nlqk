"""Property tests (Hypothesis). Fixed seed: same examples on every run."""

import numpy as np
import pytest

pytest.importorskip("hypothesis")
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from hypothesis.extra.numpy import arrays

from nlqk.embeddings.states import check_states_equal as eq
from nlqk.embeddings.states import hamiltonian_to_state as h2s
from nlqk.embeddings.vectors import (
    cosine_similarity as cos,
)
from nlqk.embeddings.vectors import (
    is_normalized,
    normalize,
    pad_vector,
)
from nlqk.embeddings.vectors import (
    pair_real_to_complex as pair,
)

S = settings(
    max_examples=200,
    deadline=None,
    derandomize=True,
    database=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
num = st.floats(-1e3, 1e3).map(lambda x: round(x, 6))
vec = (
    st.integers(1, 40)
    .flatmap(lambda n: arrays(float, n, elements=num))
    .filter(lambda v: np.linalg.norm(v) > 1e-3)
)
two = (
    st.integers(1, 40)
    .flatmap(lambda n: st.tuples(*[arrays(float, n, elements=num)] * 2))
    .filter(lambda p: min(map(np.linalg.norm, p)) > 1e-3)
)


@S
@given(vec)
def test_normalize_idempotent(v):
    u = normalize(v)
    assert is_normalized(u)
    assert np.allclose(normalize(u), u, atol=1e-14)


@S
@given(two)
def test_cos_bounded_and_symmetric(p):
    a, b = p
    r = complex(cos(a, b))
    assert abs(r) <= 1 + 3e-5
    assert r == pytest.approx(complex(cos(b, a)), abs=1e-12)


@S
@given(two)
def test_normalizing_first_does_not_change_real_cos(p):
    a, b = p
    assert complex(cos(a, b)).real == pytest.approx(
        float(np.real(cos(normalize(a), normalize(b)))), abs=3e-5
    )


@S
@given(two, st.integers(0, 50))
def test_padding_preserves_cos(p, k):
    a, b = p
    n = len(a) + k
    assert cos(pad_vector(a, n), pad_vector(b, n)) == pytest.approx(cos(a, b), abs=1e-12)


@S
@given(two)
def test_pairing_preserves_real_part(p):
    a, b = p
    ca, cb = pair(a), pair(b)
    assert np.vdot(ca, cb).real == pytest.approx(a @ b, rel=1e-9, abs=1e-6)


@S
@given(vec)
def test_pair_is_invertible(v):
    r = pair(v)
    back = np.empty(2 * len(r))
    back[0::2], back[1::2] = r.real, r.imag
    assert np.array_equal(back[: len(v)], v) and not back[len(v) :].any()


@S
@given(vec, st.floats(0, 6.28), st.floats(0.01, 100))
def test_states_equal_under_phase_and_scale(v, t, s):
    assert eq(v, s * np.exp(1j * t) * v)


@S
@given(st.integers(0, 3), st.integers(0, 10**6))
def test_hermitian_gives_unit_state(n, seed):
    g = np.random.default_rng(seed)
    a = g.normal(size=(2, 2**n, 2**n))
    a = a[0] + 1j * a[1]
    assert is_normalized(h2s(a + a.conj().T))
