import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from nlqk.embeddings.states import check_states_equal as eq
from nlqk.embeddings.states import hamiltonian_to_state as h2s

I, X, Y, Z = np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])
P = {"X": X, "Y": Y, "Z": Z}


def herm(d, rng):
    a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    return (a + a.conj().T) / 2


@pytest.mark.parametrize("name", "XYZ")
@pytest.mark.parametrize("t", np.linspace(-np.pi, np.pi, 9))
def test_pauli_rotation_closed_form(name, t):
    assert_allclose(h2s(t * P[name]), (np.cos(t) * I + 1j * np.sin(t) * P[name])[:, 0], atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("seed", range(4))
def test_matches_eigendecomposition(n, seed):
    H = herm(2**n, np.random.default_rng(seed))
    keep = H.copy()
    w, V = np.linalg.eigh(H)
    r = h2s(H)
    assert_allclose(r, (V * np.exp(1j * w)) @ V[0].conj(), atol=1e-10)
    assert np.linalg.norm(r) == pytest.approx(1, abs=1e-10)
    assert r.shape == (2**n,) and r.dtype == np.complex128
    assert_array_equal(H, keep)


@pytest.mark.parametrize("n", [0, 1, 2, 3, 7])
def test_zero_hamiltonian_gives_ground_state(n):
    r = h2s(np.zeros((2**n, 2**n)))
    assert r[0] == 1 and not r[1:].any()


def test_sign_convention_is_plus_i():
    assert_allclose(h2s(np.pi / 4 * X), np.array([1, 1j]) / 2**0.5, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_bell_like_and_product(n):
    H = np.pi / 2 * X
    for _ in range(n - 1):
        H = np.kron(H, X)
    r = h2s(H)
    assert abs(r[-1]) == pytest.approx(1)
    assert np.allclose(r[:-1], 0)


@pytest.mark.parametrize("c", [0.3, 1, -2])
def test_identity_shift_is_global_phase(c, rng):
    H = herm(4, rng)
    a, b = h2s(H), h2s(H + c * np.eye(4))
    assert_allclose(b, np.exp(1j * c) * a, atol=1e-10)
    assert eq(a, b)


@pytest.mark.parametrize("d", [3, 5, 6, 7, 9])
def test_non_power_of_two_raises_value_error(d):
    with pytest.raises(ValueError):
        h2s(np.eye(d))


@pytest.mark.parametrize("s", [(2, 3), (4, 2), (2,)])
def test_non_square_raises_value_error(s):
    with pytest.raises(ValueError):
        h2s(np.ones(s))


@pytest.mark.quirk("Q7")
@pytest.mark.parametrize("s", [(0, 0), (0, 2)])
def test_empty_hamiltonian_overflow(s):
    with pytest.warns(RuntimeWarning), pytest.raises(OverflowError):
        h2s(np.zeros(s))


@pytest.mark.quirk("Q8")
@pytest.mark.parametrize(
    "H,norm", [(-1j * I, np.e), (1j * I, 1 / np.e), (np.array([[0, 0], [2.0, 0]]), 5**0.5)]
)
def test_non_hermitian_accepted_and_not_normalized(H, norm):
    assert np.linalg.norm(h2s(H)) == pytest.approx(norm)


# ---------- check_states_equal
@pytest.mark.parametrize("phase", np.linspace(0, 2 * np.pi, 13))
@pytest.mark.parametrize("scale", [1, 0.01, 50])
def test_equal_up_to_phase_and_scale(phase, scale, rng):
    a = rng.normal(size=8) + 1j * rng.normal(size=8)
    ka = a.copy()
    b = scale * np.exp(1j * phase) * a
    assert eq(a, b) and eq(b, a)
    assert_array_equal(a, ka)


@pytest.mark.parametrize(
    "a,b",
    [
        ([1, 0], [0, 1]),
        ([1, 1], [1, -1]),
        ([1, 1j], [1, -1j]),
        ([1, 0], [1, 1]),
        ([1, 0, 0, 1], [1, 0, 0, -1]),
    ],
)
def test_different_states(a, b):
    assert not eq(np.array(a), np.array(b)) and not eq(np.array(b), np.array(a))


def test_phase_between_components_matters():
    a = np.array([1, 1]) / 2**0.5
    assert not eq(a, a * [1, np.exp(0.1j)])


@pytest.mark.parametrize("d", [2, 4, 64, 1024])
def test_random_states_differ(d, rng):
    a, b = rng.normal(size=(2, d))
    assert not eq(a, b) and eq(a, a)


def rot(t):
    return np.array([np.cos(t), np.sin(t)])


@pytest.mark.parametrize(
    "t,tol,ok",
    [
        # the overlap of two states at angle t is cos(t), about 1 - t**2 / 2
        (0.0014, 1e-6, True),
        (0.0015, 1e-6, False),
        (0.004, 1e-9, False),
        (0.1, 0.01, True),
        (0.2, 0.01, False),
    ],
)
def test_states_equal_uses_the_requested_tolerance(t, tol, ok):
    assert bool(eq(rot(0), rot(t), tol)) is ok


def test_default_tolerance_is_1e6():
    assert eq(rot(0), rot(0.0014)) and not eq(rot(0), rot(0.0015))


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "a,b", [([1.0, 0], [0.0, 0]), ([0.0, 0], [0.0, 0]), ([np.nan, 0], [1.0, 0])]
)
def test_zero_or_nan_is_not_equal(a, b):
    assert not eq(np.array(a), np.array(b))


def test_length_mismatch():
    with pytest.raises(ValueError):
        eq(np.array([1.0, 0]), np.array([1.0, 0, 0]))
