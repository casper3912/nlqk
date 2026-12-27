import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from nlqk.embeddings.vectors import (
    cosine_similarity as cos,
)
from nlqk.embeddings.vectors import (
    is_normalized,
    normalize,
    pad_vector,
    pad_vectors,
)
from nlqk.embeddings.vectors import (
    pair_real_to_complex as pair,
)

DIMS = [1, 2, 3, 4, 7, 8, 16, 100, 300, 768, 1024, 3072]
unit = lambda x: x / np.linalg.norm(x)


# ---------- normalize
@pytest.mark.parametrize("d", DIMS)
@pytest.mark.parametrize("cx", [False, True])
def test_normalize_gives_unit_norm_and_keeps_direction(d, cx, rng):
    v = rng.normal(size=d) + (1j * rng.normal(size=d) if cx else 0)
    keep = v.copy()
    u = normalize(v)
    assert np.linalg.norm(u) == pytest.approx(1, abs=1e-12)
    assert_allclose(u * np.linalg.norm(v), v, atol=1e-12)
    assert_array_equal(v, keep)
    assert u.shape == v.shape and np.iscomplexobj(u) == cx


@pytest.mark.parametrize("scale", [1e-100, 1e-8, 0.5, 3, 1e8, 1e100])
def test_normalize_ignores_positive_scale(scale):
    assert_allclose(normalize(np.array([3.0, 4.0]) * scale), [0.6, 0.8], rtol=1e-12)


@pytest.mark.parametrize("v", [np.array([3, 4]), [3, 4], (3, 4)])
def test_normalize_accepts_ints_and_sequences(v):
    r = normalize(np.asarray(v) if isinstance(v, tuple) else v)
    assert_allclose(r, [0.6, 0.8])
    assert r.dtype == float


def test_normalize_keeps_sign():
    assert_allclose(normalize(np.array([-3.0, 4.0])), [-0.6, 0.8])


@pytest.mark.parametrize("v", [np.zeros(1), np.zeros(5), np.zeros(3, complex), np.array([])])
def test_normalize_rejects_zero(v):
    with pytest.raises(ValueError, match="^Zero vector cannot be normalized.$"):
        normalize(v)


def test_normalize_matrix_uses_frobenius_norm():
    assert_allclose(normalize(np.array([[3.0, 0], [0, 4]])), [[0.6, 0], [0, 0.8]])


def test_normalize_nan_passes_through():
    assert np.isnan(normalize(np.array([np.nan, 1.0]))).all()


@pytest.mark.quirk("Q9")
def test_normalize_underflow_reported_as_zero_vector():
    with pytest.raises(ValueError, match="Zero vector"):
        normalize(np.array([1e-200, 1e-200]))


@pytest.mark.quirk("Q9")
@pytest.mark.filterwarnings("ignore")
def test_normalize_overflow_silently_returns_zeros():
    assert_array_equal(normalize(np.array([1e200, 1e200])), [0, 0])


# ---------- is_normalized
@pytest.mark.parametrize("d", DIMS)
def test_is_normalized_true_for_unit(d, rng):
    assert is_normalized(unit(rng.normal(size=d))) is True


@pytest.mark.parametrize(
    "v",
    [
        [2.0, 0],
        [0.5, 0],
        [0.0, 0],
        [1.0, 1],
        [np.nan, 0],
        [np.inf, 0],
        [1 + 1e-4, 0],
        [1 - 1e-4, 0],
    ],
)
def test_is_normalized_false(v):
    assert is_normalized(np.array(v)) is False


@pytest.mark.parametrize("v", [[1j, 0], [0.6, 0.8j], [-1, 0], [0.5, 0.5, 0.5, 0.5]])
def test_is_normalized_phase_and_sign_do_not_matter(v):
    assert is_normalized(np.array(v)) is True


def test_is_normalized_large_tolerance_is_used():
    v = np.array([1.05, 0])
    assert is_normalized(v, 0.1) is True and is_normalized(v, tolerance=0.01) is False


@pytest.mark.quirk("Q2")
@pytest.mark.parametrize(
    "err,tol,ok",
    [
        (9e-6, 1e-9, True),
        (9e-6, 0, True),
        (-9e-6, 0, True),
        (1.1e-5, 1e-9, False),
        (-1.1e-5, 1e-9, False),
        (1.1e-5, 2e-6, True),
    ],
)
def test_is_normalized_real_tolerance_is_1e5_plus_requested(err, tol, ok):
    assert is_normalized(np.array([1 + err, 0]), tol) is ok


# ---------- cosine_similarity, real
@pytest.mark.parametrize("d", DIMS)
def test_cos_matches_definition(d, rng):
    a, b = rng.normal(size=(2, d))
    ref = a @ b / np.sqrt((a @ a) * (b @ b))
    assert cos(a, b) == pytest.approx(ref, abs=1e-12)
    assert cos(unit(a), unit(b)) == pytest.approx(ref, abs=1e-12)


@pytest.mark.parametrize("deg", range(0, 361, 15))
@pytest.mark.parametrize("scale", [1, 2.5])
def test_cos_of_known_angles(deg, scale):
    t = np.deg2rad(deg)
    assert cos(np.array([scale, 0.0]), scale * np.array([np.cos(t), np.sin(t)])) == pytest.approx(
        np.cos(t), abs=1e-12
    )


@pytest.mark.parametrize("sa,sb", [(1, 7), (7, 1), (0.1, 10), (-2, 3)])
def test_cos_scale_only_changes_sign(sa, sb, rng):
    a, b = rng.normal(size=(2, 9))
    assert cos(sa * a, sb * b) == pytest.approx(np.sign(sa * sb) * cos(a, b), abs=1e-12)


@pytest.mark.parametrize("a,b", [([1.0, 0], [3.0, 4]), ([3.0, 4], [1.0, 0])])
def test_cos_one_side_normalized_still_divides(a, b):
    assert cos(np.array(a), np.array(b)) == pytest.approx(0.6)


@pytest.mark.parametrize(
    "a,b",
    [
        ([0.0, 0], [1.0, 0]),
        ([1.0, 0], [0.0, 0]),
        ([0.0, 0], [0.0, 0]),
        ([1e-13, 0], [1.0, 0]),
        ([1.0, 0], [1e-13, 0]),
    ],
)
def test_cos_zero_length(a, b):
    with pytest.raises(ZeroDivisionError, match="^Zero-length vector$"):
        cos(np.array(a), np.array(b))


def test_cos_tol_threshold():
    a, b = np.array([1e-3, 0]), np.array([2.0, 0])
    assert cos(a, b) == pytest.approx(1)
    assert cos(np.array([1e-11, 0]), b) == pytest.approx(1)
    for x, y in ((a, b), (b, a)):
        with pytest.raises(ZeroDivisionError):
            cos(x, y, tol=1e-2)
    assert cos(np.array([0.5, 0]), b, tol=0.5) == pytest.approx(1)  # strictly below tol
    assert cos(b, np.array([0.5, 0]), tol=0.5) == pytest.approx(1)


@pytest.mark.parametrize("a,b", [([1.0, 2], [1.0, 2, 3]), ([1.0, 0], [1.0, 0, 0])])
def test_cos_length_mismatch(a, b):
    with pytest.raises(ValueError):
        cos(np.array(a), np.array(b))


@pytest.mark.quirk("Q3")
def test_cos_return_type_depends_on_normalization():
    assert type(cos(np.array([1.0, 0]), np.array([0.6, 0.8]))) is np.float64
    assert type(cos(np.array([2.0, 0]), np.array([0.6, 0.8]))) is complex


@pytest.mark.quirk("Q2")
def test_cos_can_exceed_one():
    v = np.array([1 + 9e-6, 0])
    assert cos(v, v) == pytest.approx(1 + 1.8e-5, abs=1e-9)


@pytest.mark.quirk("Q3")
def test_cos_matrix_input():
    m = np.eye(2)
    assert cos(m, m) == pytest.approx(1)
    assert_allclose(cos(m / 2**0.5, m / 2**0.5), m / 2)  # a matrix, not a number


# ---------- cosine_similarity, complex
@pytest.mark.parametrize("d", DIMS)
def test_cos_complex_unnormalized_is_hermitian_overlap(d, rng):
    a, b = (rng.normal(size=d) + 1j * rng.normal(size=d) + 2 for _ in "ab")
    r = cos(3 * a, 5 * b)
    assert r == pytest.approx(np.vdot(unit(a), unit(b)), abs=1e-12)
    assert cos(5 * b, 3 * a) == pytest.approx(np.conj(r), abs=1e-12)
    assert cos(3 * a, 3 * a) == pytest.approx(1, abs=1e-12)


@pytest.mark.quirk("Q1")
@pytest.mark.parametrize("d", DIMS)
def test_cos_complex_normalized_is_missing_the_conjugate(d, rng):
    a, b = (unit(rng.normal(size=d) + 1j * rng.normal(size=d)) for _ in "ab")
    assert cos(a, b) == pytest.approx(np.sum(a * b), abs=1e-12)
    assert abs(cos(a, a) - 1) > 1e-3
    assert cos(a, b) == pytest.approx(cos(b, a), abs=1e-12)  # symmetric, should be conjugate


@pytest.mark.quirk("Q1")
def test_cos_i_times_unit_vector_with_itself_is_minus_one():
    v = np.array([1j, 0])
    assert cos(v, v) == -1 and cos(2 * v, 2 * v) == 1


@pytest.mark.quirk("Q1")
def test_cos_orthogonal_states_look_identical():
    a, b = np.array([1, 1j]) / 2**0.5, np.array([1, -1j]) / 2**0.5
    assert cos(a, b) == pytest.approx(1)
    assert cos(2 * a, 2 * b) == pytest.approx(0)


# ---------- padding
@pytest.mark.parametrize("n", [0, 1, 2, 5, 300])
@pytest.mark.parametrize("extra", [0, 1, 3, 212])
def test_pad_vector_appends_zeros(n, extra, rng):
    v = rng.normal(size=n)
    keep = v.copy()
    r = pad_vector(v, n + extra)
    assert r.shape == (n + extra,)
    assert_array_equal(r[:n], v)
    assert not r[n:].any()
    assert_array_equal(v, keep)
    assert r is not v and not np.shares_memory(r, v)


@pytest.mark.parametrize("n,t", [(2, 1), (2, 0), (300, 256), (1, -1)])
def test_pad_vector_too_small_target(n, t):
    with pytest.raises(ValueError):
        pad_vector(np.ones(n), t)


@pytest.mark.quirk("Q4")
@pytest.mark.parametrize("dt", [np.int64, np.float32, np.float64, np.complex64, np.complex128])
def test_pad_vector_keeps_dtype(dt):
    assert pad_vector(np.ones(2, dt), 4).dtype == dt


def test_pad_vector_accepts_list():
    assert_array_equal(pad_vector([1, 2], 3), [1, 2, 0])


@pytest.mark.quirk("Q4")
def test_pad_vector_pads_both_axes_of_a_matrix():
    r = pad_vector(np.ones((2, 2)), 3)
    assert r.shape == (3, 3) and r.sum() == 4


@pytest.mark.parametrize("rows,n,size", [(1, 3, 4), (4, 300, 512), (2, 4, 4), (0, 3, 5), (3, 0, 2)])
def test_pad_vectors(rows, n, size, rng):
    m = rng.normal(size=(rows, n))
    r = pad_vectors(m, size)
    assert r.shape == (rows, size)
    assert_array_equal(r[:, :n], m)
    assert not r[:, n:].any()
    for a, b in zip(m, r):
        assert_array_equal(pad_vector(a, size), b)


def test_pad_vectors_errors():
    with pytest.raises(ValueError):
        pad_vectors(np.ones((2, 3)), 2)
    with pytest.raises(IndexError):
        pad_vectors(np.ones(3), 4)


# ---------- pairing
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 8, 299, 300, 768])
def test_pair_layout(n, rng):
    v = rng.normal(size=n)
    keep = v.copy()
    r = pair(v)
    p = np.append(v, 0)[: n + n % 2]
    assert r.shape == ((n + 1) // 2,)
    assert_array_equal(r.real, p[0::2])
    assert_array_equal(r.imag, p[1::2])
    assert_array_equal(v, keep)
    assert np.linalg.norm(r) == pytest.approx(np.linalg.norm(v))


@pytest.mark.parametrize("v", [[1, 2, 3, 4], np.array([1, 2, 3, 4]), np.array([1.0, 2, 3, 4])])
def test_pair_golden(v):
    r = pair(v)
    assert_array_equal(r, [1 + 2j, 3 + 4j])
    assert r.dtype == np.complex128


@pytest.mark.quirk("Q5")
def test_pair_odd_length_is_padded_not_rejected():
    assert_array_equal(pair(np.array([1.0, 2, 3])), [1 + 2j, 3])


def test_pair_empty():
    with pytest.raises(
        ValueError, match="^Vector length must be even to pair into complex numbers.$"
    ):
        pair(np.array([]))


@pytest.mark.quirk("Q6")
def test_pair_complex_input_is_silently_mixed():
    assert_array_equal(pair(np.array([1j, 1j])), [-1 + 1j])


@pytest.mark.quirk("Q6")
def test_pair_matrix_pairs_rows():
    assert_array_equal(pair(np.array([[1.0, 2], [3, 4]])), [[1 + 3j, 2 + 4j]])


def test_pair_changes_similarity_only_by_imaginary_part(rng):
    a, b = rng.normal(size=(2, 300))
    r = cos(pair(a), pair(b))
    assert r.real == pytest.approx(complex(cos(a, b)).real, abs=1e-12) and abs(r.imag) > 1e-6


def test_pair_orthogonal_reals_can_become_parallel():
    assert abs(cos(2 * pair(np.array([1.0, 0])), 2 * pair(np.array([0.0, 1.0])))) == pytest.approx(
        1
    )


# ---------- the pipeline on real embeddings (60 nouns, GloVe 300-d)
@pytest.mark.parametrize("i", range(0, 60, 2))
def test_real_embedding_pipeline(i, glove):
    _, M = glove
    a, b = M[i], M[i + 1]
    ref = a @ b / np.linalg.norm(a) / np.linalg.norm(b)
    assert complex(cos(a, b)).real == pytest.approx(ref, abs=1e-12)
    qa, qb = (normalize(pad_vector(x, 512)) for x in (a, b))
    assert qa.shape == (512,) and is_normalized(qa)
    assert cos(qa, qb) == pytest.approx(ref, abs=1e-12)
    ca, cb = (normalize(pad_vector(pair(x), 256)) for x in (a, b))
    assert is_normalized(ca) and np.vdot(ca, cb).real == pytest.approx(ref, abs=1e-12)


@pytest.mark.quirk("Q1")
def test_real_embedding_self_similarity_after_pairing(glove):
    _, M = glove
    self_sim = np.array([cos(normalize(pair(v)), normalize(pair(v))) for v in M])
    assert np.abs(self_sim).max() < 0.6  # every value should be 1
