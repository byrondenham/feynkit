"""Tests for feynkit.monodromy: the field, the tuple toolkit, and the circuit matrices of F_C."""

from __future__ import annotations

from fractions import Fraction as F

import pytest

from feynkit import monodromy
from feynkit.core.exceptions import ComputationError, ValidationError
from feynkit.monodromy import (
    PURE_PYTHON_MAX_SIZE,
    MonodromyTuple,
    RootOfUnityField,
    at_primes,
)

flint_missing = not monodromy._flint_available()
BACKENDS = ["python"] + ([] if flint_missing else ["flint"])


def _inverse(field: RootOfUnityField, m: list[list[int]]) -> list[list[int]]:
    """Inverse of a 2 x 2 matrix over the field."""
    p = field.prime
    (a, b), (c, d) = m
    det = pow((a * d - b * c) % p, -1, p)
    return [[d * det % p, -b * det % p], [-c * det % p, a * det % p]]


def _mul(field: RootOfUnityField, a: list[list[int]], b: list[list[int]]) -> list[list[int]]:
    p = field.prime
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) % p for j in range(len(b[0]))]
        for i in range(len(a))
    ]


# --- the field ----------------------------------------------------------------


def test_field_maps_roots_of_unity() -> None:
    field = RootOfUnityField.for_exponents([F(1, 3), F(1, 4)])
    assert field.denominator == 12 and field.prime % 24 == 1 and field.prime < 2**29
    p = field.prime
    assert field.exp_pi_i(1) == p - 1
    assert field.exp_pi_i(2) == 1
    third = field.exp_2pi_i(F(1, 3))
    assert third != 1 and pow(third, 3, p) == 1
    assert field.exp_pi_i(F(1, 3)) * field.exp_pi_i(F(1, 4)) % p == field.exp_pi_i(F(7, 12))
    assert field.exponent(field.exp_pi_i(F(5, 4))) == F(5, 4)
    assert field.exponent(2) is None or pow(2, 24, p) == 1
    assert field.element(F(1, 2)) * 2 % p == 1


def test_field_rejects_bad_input() -> None:
    field = RootOfUnityField.for_exponents([F(1, 3)])
    with pytest.raises(ValidationError):
        field.exp_pi_i(F(1, 5))
    with pytest.raises(ValidationError):
        field.element(0.5)
    with pytest.raises(ValidationError):
        RootOfUnityField(3, field.prime, 1)
    with pytest.raises(ValidationError):
        RootOfUnityField(3, 101, 1)


def test_next_primes_differ() -> None:
    a = RootOfUnityField.for_exponents([F(1, 5)])
    b = RootOfUnityField.for_exponents([F(1, 5)], index=1)
    assert b.prime < a.prime and b.prime % 10 == 1


# --- Gauss's 2F1 --------------------------------------------------------------


def gauss(field: RootOfUnityField, a1: F, a2: F, b1: F, backend: str = "auto") -> MonodromyTuple:
    """Mat15 Thm 2.1 (p. 7): circuit matrices of 2F1 at 0 and 1, and the one at infinity,
    (M_0 M_1)^(-1) (Mat15 p. 4)."""
    p = field.prime
    A1, A2, B1 = field.exp_2pi_i(a1), field.exp_2pi_i(a2), field.exp_2pi_i(b1)
    inv = lambda x: pow(x, -1, p)  # noqa: E731
    m0 = [[1, 0], [0, inv(B1)]]
    h = -(A1 - B1) * (A2 - B1) * inv(B1 * (A1 - 1) * (A2 - 1) % p) % p
    lam = B1 * inv(A1 * A2 % p) % p
    coef = (1 - lam) * inv((1 + h) % p) % p
    hv = [1, h]
    m1 = [[(int(r == c) - coef * hv[r]) % p for c in range(2)] for r in range(2)]
    minf = _inverse(field, _mul(field, m0, m1))
    return MonodromyTuple(field, [m0, m1, minf], backend=backend)


GAUSS = (F(1, 3), F(1, 5), F(1, 7))


@pytest.mark.parametrize("backend", BACKENDS)
def test_gauss_tuple(backend: str) -> None:
    a1, a2, b1 = GAUSS
    field = RootOfUnityField.for_exponents([2 * a1, 2 * a2, 2 * b1])
    t = gauss(field, a1, a2, b1, backend)
    assert t.size == 2 and t.length == 3
    assert t.satisfies_product_relation()
    # the Riemann scheme, Mat15 (2), p. 3: exponents 0, 1 - b1; 0, b1 - a1 - a2; a1, a2
    wanted = [
        {F(0), (2 * (1 - b1)) % 2},
        {F(0), (2 * (b1 - a1 - a2)) % 2},
        {(2 * a1) % 2, (2 * a2) % 2},
    ]
    for i in range(3):
        jt = t.jordan_type(i)
        assert jt.split and jt.is_semisimple
        assert {e.exponent for e in jt.eigenvalues} == wanted[i]
        assert t.centraliser_dimension(i) == 2
    assert t.rigidity_index() == 2
    assert t.algebra_dimension() == 4
    assert t.is_irreducible()
    assert not t.commute(0, 1)


def test_gauss_agrees_at_three_primes() -> None:
    a1, a2, b1 = GAUSS

    def compute(field: RootOfUnityField) -> tuple[object, ...]:
        t = gauss(field, a1, a2, b1)
        return (t.rigidity_index(), t.algebra_dimension(), t.jordan_type(2).shape())

    result = at_primes(compute, [2 * a1, 2 * a2, 2 * b1], count=3)
    assert len({prime for prime, _ in result.values}) == 3
    assert result.agree
    assert result.value[:2] == (2, 4)


# --- hand examples ------------------------------------------------------------


@pytest.mark.parametrize("backend", BACKENDS)
def test_reducible_tuple_restriction_and_quotient(backend: str) -> None:
    field = RootOfUnityField.for_exponents([F(1, 3)])
    w = field.exp_2pi_i(F(1, 3))
    p = field.prime
    # upper triangular: e_1 spans an invariant line
    t1 = [[w, 1], [0, 1]]
    t2 = [[1, 0], [0, w]]
    t3 = _inverse(field, _mul(field, t1, t2))
    t = MonodromyTuple(field, [t1, t2, t3], backend=backend)
    assert t.satisfies_product_relation()
    assert t.algebra_dimension() == 3
    assert not t.is_irreducible()
    sub = t.restriction([[1, 0]])
    assert sub.matrices == (((w,),), ((1,),), ((pow(w, -1, p),),))
    quo = t.quotient([[1, 0]])
    assert quo.matrices == (((1,),), ((w,),), ((pow(w, -1, p),),))
    assert sub.satisfies_product_relation() and quo.satisfies_product_relation()
    with pytest.raises(ValidationError, match="not invariant"):
        t.restriction([[0, 1]])
    with pytest.raises(ValidationError, match="dependent"):
        t.restriction([[1, 0], [2, 0]])


@pytest.mark.parametrize("backend", BACKENDS)
def test_non_semisimple(backend: str) -> None:
    field = RootOfUnityField.for_exponents([])
    unipotent = [[1, 1, 0], [0, 1, 0], [0, 0, 1]]
    t = MonodromyTuple(field, [unipotent], backend=backend)
    jt = t.jordan_type(0)
    assert jt.split and not jt.is_semisimple
    assert jt.shape() == ((F(0), (2, 1)),)
    assert t.centraliser_dimension(0) == 5
    block = MonodromyTuple(field, [[[1, 1], [0, 1]]], backend=backend)
    assert block.jordan_type(0).shape() == ((F(0), (2,)),)
    assert block.centraliser_dimension(0) == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_relation_fails(backend: str) -> None:
    a1, a2, b1 = GAUSS
    field = RootOfUnityField.for_exponents([2 * a1, 2 * a2, 2 * b1])
    t = gauss(field, a1, a2, b1)
    broken = [list(map(list, m)) for m in t.matrices]
    broken[2][0][1] = (broken[2][0][1] + 1) % field.prime
    assert not MonodromyTuple(field, broken, backend=backend).satisfies_product_relation()
    # but a reordered product of the true tuple is a conjugate of the identity
    assert t.satisfies_product_relation([1, 2, 0])


@pytest.mark.parametrize("backend", BACKENDS)
def test_characteristic_polynomial_that_does_not_split(backend: str) -> None:
    field = RootOfUnityField.for_exponents([])
    p = field.prime
    r = next(x for x in range(2, p) if pow(x, (p - 1) // 2, p) == p - 1)
    t = MonodromyTuple(field, [[[0, r], [1, 0]]], backend=backend)  # x^2 - r, r a non-residue
    jt = t.jordan_type(0)
    assert not jt.split and jt.eigenvalues == ()
    assert t.centraliser_dimension(0) == 2


@pytest.mark.parametrize("backend", BACKENDS)
def test_invariant_pairings(backend: str) -> None:
    # a tuple and its inverse transpose preserve the identity pairing
    a1, a2, b1 = GAUSS
    field = RootOfUnityField.for_exponents([2 * a1, 2 * a2, 2 * b1])
    t = gauss(field, a1, a2, b1, backend)
    dual = MonodromyTuple(
        field,
        [
            [list(r) for r in zip(*_inverse(field, [list(x) for x in m]), strict=True)]
            for m in t.matrices
        ],
        backend=backend,
    )
    pairings = t.invariant_pairings(dual)
    assert pairings == [((1, 0), (0, 1))]
    with pytest.raises(ValidationError):
        t.invariant_pairings(MonodromyTuple(field, [[[1]]]))


def test_backends_agree_on_a_random_tuple() -> None:
    if flint_missing:
        pytest.skip("python-flint is not installed")
    import random

    field = RootOfUnityField.for_exponents([])
    rng = random.Random(1)
    mats = [[[rng.randrange(5) for _ in range(5)] for _ in range(5)] for _ in range(2)]
    values = []
    for backend in ("python", "flint"):
        t = MonodromyTuple(field, mats, backend=backend)
        values.append(
            (
                t.algebra_dimension(),
                t.rigidity_index(),
                [t.jordan_type(i) for i in range(2)],
                t.invariant_pairings(t),
            )
        )
    assert values[0] == values[1]


def test_large_tuple_is_undecided_without_flint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(monodromy, "_flint_available", lambda: False)
    field = RootOfUnityField.for_exponents([])
    n = PURE_PYTHON_MAX_SIZE + 1
    eye = [[int(i == j) for j in range(n)] for i in range(n)]
    t = MonodromyTuple(field, [eye])
    with pytest.raises(ComputationError, match="^undecided: "):
        t.algebra_dimension()
    with pytest.raises(ValidationError):
        MonodromyTuple(field, [eye], backend="flint")


def test_tuple_rejects_bad_shapes() -> None:
    field = RootOfUnityField.for_exponents([])
    with pytest.raises(ValidationError):
        MonodromyTuple(field, [])
    with pytest.raises(ValidationError):
        MonodromyTuple(field, [[[1, 0], [0, 1]], [[1]]])
    with pytest.raises(ValidationError):
        MonodromyTuple(field, [[[1]]], backend="numpy")
