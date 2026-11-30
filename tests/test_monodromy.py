"""Tests for feynkit.monodromy: the field, the tuple toolkit, and the circuit matrices of F_C."""

from __future__ import annotations

from fractions import Fraction as F

import pytest

from feynkit import monodromy
from feynkit.core.exceptions import ComputationError, ValidationError
from feynkit.monodromy import (
    FC_BASES,
    PURE_PYTHON_MAX_SIZE,
    LauricellaFCMonodromy,
    MonodromyTuple,
    RootOfUnityField,
    at_primes,
    lauricella_fc_monodromy,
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


# --- Lauricella's F_C -----------------------------------------------------------

A, B = F(1, 5), F(2, 9)
C = (F(1, 7), F(2, 11), F(3, 13), F(4, 17))


def fc(m: int, basis: str = "delta", **kw: object) -> LauricellaFCMonodromy:
    return lauricella_fc_monodromy(A, B, C[:m], basis=basis, **kw)  # type: ignore[arg-type]


def _transpose(m: tuple[tuple[int, ...], ...]) -> list[list[int]]:
    return [list(r) for r in zip(*m, strict=True)]


def _is_multiple(q: tuple[tuple[int, ...], ...], h: tuple[tuple[int, ...], ...], p: int) -> bool:
    """Whether h = lambda q for some non-zero lambda."""
    flat_q = [x for r in q for x in r]
    flat_h = [x for r in h for x in r]
    i = next(j for j, x in enumerate(flat_q) if x)
    lam = flat_h[i] * pow(flat_q[i], -1, p) % p
    return lam != 0 and all(y == lam * x % p for x, y in zip(flat_q, flat_h, strict=True))


@pytest.mark.parametrize("basis", FC_BASES)
def test_fc_m1_is_the_riemann_scheme_of_2f1(basis: str) -> None:
    # Mat15 (2), p. 3: exponents 0, 1 - c at 0; 0, c - a - b at 1; a, b at infinity. Got14
    # Rem. 5.10 (p. 10): the loop at infinity has eigenvalues alpha and beta.
    a, b, c = GAUSS
    r = lauricella_fc_monodromy(a, b, [c], basis=basis)
    m0, m1 = r.generators.matrices
    field = r.field
    minf = _inverse(field, _mul(field, [list(x) for x in m0], [list(x) for x in m1]))
    t = MonodromyTuple(field, [m1, m0, minf])
    assert t.satisfies_product_relation([1, 0, 2])
    wanted = [{F(0), (2 * (1 - c)) % 2}, {F(0), (2 * (c - a - b)) % 2}, {(2 * a) % 2, (2 * b) % 2}]
    for i in range(3):
        jt = t.jordan_type(i)
        assert jt.is_semisimple
        assert {e.exponent for e in jt.eigenvalues} == wanted[i]
    assert t.rigidity_index() == 2
    assert t.is_irreducible()


def test_fc_m1_delta_is_the_transpose_of_mat15_thm_2_1() -> None:
    # Mat15 writes the continuation of a column of solutions as M F, so its matrices are the
    # transposes of Got14's; its M_0 is at x = 0 (Got14's rho_1), its M_1 at x = 1 (rho_0).
    a, b, c = GAUSS
    r = lauricella_fc_monodromy(a, b, [c], basis="delta")
    mat = gauss(r.field, a, b, c)
    assert _transpose(r.generators.matrices[1]) == [list(x) for x in mat.matrices[0]]
    assert _transpose(r.generators.matrices[0]) == [list(x) for x in mat.matrices[1]]


@pytest.mark.parametrize("m", [2, 3])
def test_fc_delta_is_the_transpose_of_mat15_thm_4_1(m: int) -> None:
    # Mat15 Thm 4.1 (p. 24), with a_1 = a, a_2 = b, b_j = c_j, subsets in binary order.
    r = fc(m)
    field, p = r.field, r.field.prime
    al, be = field.exp_2pi_i(A), field.exp_2pi_i(B)
    bs = [field.exp_2pi_i(x) for x in C[:m]]
    binary = [tuple(k + 1 for k in range(m) if i >> k & 1) for i in range(2**m)]
    h = []
    for s in binary:
        prod = 1
        for k in s:
            prod = prod * bs[k - 1] % p
        num = (-1) ** len(s) * (al - prod) * (be - prod)
        h.append(num * pow(prod * (al - 1) * (be - 1), -1, p) % p)
    assert h[0] == 1
    lam = (-1) ** (m + 1) * math_prod(bs, p) * pow(al * be, -1, p) % p
    coef = (1 - lam) * pow(sum(h), -1, p) % p
    n = 2**m
    mat_m = [[(int(i == j) - coef * h[i]) % p for j in range(n)] for i in range(n)]
    order = [r.subsets.index(s) for s in binary]
    goto_m0 = r.generators.matrices[0]
    assert [[goto_m0[order[j]][order[i]] for j in range(n)] for i in range(n)] == mat_m
    for k in range(1, m + 1):
        mk = r.generators.matrices[k]
        diag = [pow(bs[k - 1], -1, p) if k in s else 1 for s in binary]
        assert [[mk[order[j]][order[i]] for j in range(n)] for i in range(n)] == [
            [diag[i] if i == j else 0 for j in range(n)] for i in range(n)
        ]


def math_prod(xs: list[int], p: int) -> int:
    out = 1
    for x in xs:
        out = out * x % p
    return out


def test_fc_delta_prime_matches_got14_example_6_4() -> None:
    # Got14 Ex. 6.4 (i), p. 13, m = 2.
    r = fc(2, "delta_prime")
    field, p = r.field, r.field.prime
    al, be = field.exp_2pi_i(A), field.exp_2pi_i(B)
    g1, g2 = (field.exp_2pi_i(x) for x in C[:2])
    inv = lambda x: pow(x % p, -1, p)  # noqa: E731
    q = g1 * g2 * inv(al * be) % p
    m0 = [
        [-q % p, 0, 0, 0],
        [(-inv(g1) + q) % p, 1, 0, 0],
        [(-inv(g2) + q) % p, 0, 1, 0],
        [-(al - g1 * g2) * (be - g1 * g2) * inv(al * be * g1 * g2) % p, 0, 0, 1],
    ]
    m1 = [[1, 1, 0, 0], [0, inv(g1), 0, 0], [0, 0, 1, 1], [0, 0, 0, inv(g1)]]
    m2 = [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, inv(g2), 0], [0, 0, 0, inv(g2)]]
    assert r.subsets == ((), (1,), (2,), (1, 2))
    assert [[list(x) for x in mm] for mm in r.generators.matrices] == [m0, m1, m2]


@pytest.mark.parametrize("m", [1, 2, 3])
def test_fc_delta_prime_is_delta_in_the_basis_p(m: int) -> None:
    # Got14 p. 11: (Delta'_I) = (Delta_I) P, so M' = P^(-1) M P with columns as images.
    d, dp = fc(m, "delta"), fc(m, "delta_prime")
    field, p = d.field, d.field.prime
    al, be = field.exp_2pi_i(A), field.exp_2pi_i(B)
    ga = [field.exp_2pi_i(x) for x in C[:m]]
    n = 2**m

    def gp(s: tuple[int, ...]) -> int:
        return math_prod([ga[i - 1] for i in s], p)

    pm = [[0] * n for _ in range(n)]
    for col, s in enumerate(d.subsets):
        lead = al * be % p
        for j in range(1, m + 1):
            if j not in s:
                lead = lead * (ga[j - 1] - 1) * pow(ga[j - 1], -1, p) % p
        for row, t in enumerate(d.subsets):
            if set(t) <= set(s):
                pm[row][col] = lead * gp(t) * pow((al - gp(t)) * (be - gp(t)), -1, p) % p
    for mm, mp in zip(d.generators.matrices, dp.generators.matrices, strict=True):
        left = _mul(field, pm, [list(x) for x in mp])
        right = _mul(field, [list(x) for x in mm], pm)
        assert left == right


@pytest.mark.parametrize("basis", FC_BASES)
@pytest.mark.parametrize("m", [2, 3])
def test_fc_eigenvalues(basis: str, m: int) -> None:
    # Got14 Prop. 5.4 (p. 8) and Thm 5.6 (p. 9).
    t = fc(m, basis).generators
    n = 2**m
    special = (2 * ((m - 1) * F(1, 2) + sum(C[:m]) - A - B)) % 2
    assert t.size == n
    assert t.jordan_type(0).shape() == tuple(
        sorted([(F(0), (1,) * (n - 1)), (special, (1,))], key=lambda e: e[0])
    )
    for k in range(1, m + 1):
        assert t.jordan_type(k).shape() == tuple(
            sorted([(F(0), (1,) * (n // 2)), ((-2 * C[k - 1]) % 2, (1,) * (n // 2))])
        )


@pytest.mark.parametrize("basis", FC_BASES)
@pytest.mark.parametrize("m", [2, 3])
def test_fc_relations(basis: str, m: int) -> None:
    # Got14 Thm 5.2 (p. 8) and Ter18 Thm 1.1 (p. 3); every relation is a commutation, so it
    # holds for the matrices in either order of composition. Ter18 does not compare its
    # generators with Got14's loops: this test reads Ter18's Gamma_0 as Got14's rho_0 and its
    # Gamma_k as rho_k, so for Ter18's extra relations it is a consistency check, not a
    # citation.
    t = fc(m, basis).generators
    _check_relations(t, m)


def _check_relations(t: MonodromyTuple, m: int) -> None:
    import itertools

    for i in range(1, m + 1):
        for j in range(1, m + 1):
            assert t.commute(i, j)
    for k in range(1, m + 1):
        assert t.product([0, k, 0, k]) == t.product([k, 0, k, 0])
    field = t.field
    mats = [[list(r) for r in x] for x in t.matrices]

    def conj(s: tuple[int, ...]) -> list[list[int]]:
        word = _identity_list(t.size)
        for i in s:
            word = _mul(field, word, mats[i])
        winv = _inverse_n(field, word)
        return _mul(field, _mul(field, winv, mats[0]), word)

    checked = 0
    for size_i in range(1, m):
        for size_j in range(1, m - size_i):
            for si in itertools.combinations(range(1, m + 1), size_i):
                for sj in itertools.combinations(range(1, m + 1), size_j):
                    if set(si) & set(sj):
                        continue
                    x, y = conj(si), conj(sj)
                    assert _mul(field, x, y) == _mul(field, y, x)
                    checked += 1
    # pairs (I, J) of disjoint non-empty subsets with |I| + |J| <= m - 1
    assert checked == {2: 0, 3: 6, 4: 36}[m]


def _identity_list(n: int) -> list[list[int]]:
    return [[int(i == j) for j in range(n)] for i in range(n)]


def _inverse_n(field: RootOfUnityField, a: list[list[int]]) -> list[list[int]]:
    n, p = len(a), field.prime
    aug = [row[:] + _identity_list(n)[i] for i, row in enumerate(a)]
    rows, _ = monodromy._rref(aug, 2 * n, p)
    return [r[n:] for r in rows]


@pytest.mark.parametrize("basis", FC_BASES)
@pytest.mark.parametrize("m", [1, 2, 3])
def test_fc_irreducible(basis: str, m: int) -> None:
    # GK18 Prop. 2.6 (p. 5): irreducible when a - sum_I c_i, b - sum_I c_i are not integers;
    # algebra dimension 4^m modulo p proves it at these parameters.
    t = fc(m, basis).generators
    assert t.algebra_dimension() == 4**m
    assert t.is_irreducible()


@pytest.mark.parametrize("basis", ["delta", "gk18"])
@pytest.mark.parametrize("m", [1, 2, 3])
def test_fc_intersection_matrix_is_invariant(basis: str, m: int) -> None:
    # Got14 Fact 4.2 and GK18 Prop. 2.5: M_i^T H M_i^vee = H, M^vee at (-a, -b, -c).
    r = fc(m, basis)
    dual = lauricella_fc_monodromy(-A, -B, [-x for x in C[:m]], basis=basis, field=r.field)
    pairings = r.generators.invariant_pairings(dual.generators)
    assert len(pairings) == 1
    assert r.intersection_matrix is not None
    assert _is_multiple(pairings[0], r.intersection_matrix, r.field.prime)
    if basis == "gk18":
        # GK18 Prop. 2.5: H^T = (-1)^m H^vee.
        p = r.field.prime
        assert dual.intersection_matrix is not None
        assert _transpose(r.intersection_matrix) == [
            [(-1) ** m * x % p for x in row] for row in dual.intersection_matrix
        ]


@pytest.mark.parametrize("m", [2, 3])
def test_fc_gk18_at_a_half(m: int) -> None:
    # GK18 Cor. 2.1 (2), p. 5: a = b = 1/2, c_k = 1.
    r = lauricella_fc_monodromy(F(1, 2), F(1, 2), [1] * m, basis="gk18")
    p, n = r.field.prime, 2**m
    full = tuple(range(1, m + 1))
    m0 = _identity_list(n)
    m0[n - 1][n - 1] = (-1) ** (m + 1) % p
    m0[n - 1][0] = (-1) ** (m + 1) * 4 % p
    for col, s in enumerate(r.subsets):
        if s and s != full and len(s) % 2 == 0:
            m0[n - 1][col] = (-1) ** (m + 1) * 2 % p
    assert [list(x) for x in r.generators.matrices[0]] == m0
    for k in range(1, m + 1):
        mk = r.generators.matrices[k]
        for row, s in enumerate(r.subsets):
            for col, t in enumerate(r.subsets):
                if row == col:
                    want = 1
                elif set(t) == set(s) | {k} and k not in s:
                    want = p - 1
                else:
                    want = 0
                assert mk[row][col] == want
    h = r.intersection_matrix
    assert h is not None
    assert _transpose(h) == [[(-1) ** m * x % p for x in row] for row in h]
    # here M^vee = M, and t M H M = H (same place)
    pairings = r.generators.invariant_pairings(r.generators)
    assert len(pairings) == 1 and _is_multiple(pairings[0], h, p)


def test_fc_rejects_parameters_outside_the_conditions() -> None:
    with pytest.raises(ValidationError, match="irreducibility"):
        lauricella_fc_monodromy(F(1, 7), F(1, 5), [F(1, 7)])
    with pytest.raises(ValidationError, match="Rem. 7.6"):
        lauricella_fc_monodromy(F(1, 2), F(1, 2), [1, 1])
    with pytest.raises(ValidationError, match="Z/2"):
        lauricella_fc_monodromy(F(1, 3) + F(1, 2), F(1, 5), [F(1, 3)])
    with pytest.raises(ValidationError):
        lauricella_fc_monodromy(A, B, [])
    with pytest.raises(ValidationError):
        lauricella_fc_monodromy(A, B, [C[0]], basis="other")
    with pytest.raises(ValidationError):
        lauricella_fc_monodromy(0.2, B, [C[0]])


@pytest.mark.slow
@pytest.mark.parametrize("basis", FC_BASES)
def test_fc_m4(basis: str) -> None:
    if flint_missing:
        pytest.skip("python-flint is not installed")
    t = fc(4, basis).generators
    assert t.size == 16
    _check_relations(t, 4)
    assert t.algebra_dimension() == 256


def test_guide_example_prints_what_the_guide_says(capsys: pytest.CaptureFixture[str]) -> None:
    from pathlib import Path

    guide = (Path(__file__).resolve().parents[1] / "docs" / "guide.md").read_text(encoding="utf-8")
    heading = "## Monodromy tuples"
    assert heading in guide
    code = guide.split(heading, 1)[1].split("```python\n", 1)[1].split("```", 1)[0]
    exec(compile(code, "docs/guide.md", "exec"), {})
    out = capsys.readouterr().out.splitlines()
    assert out == [
        "4 3",
        "((), (1,), (2,), (1, 2))",
        "((Fraction(0, 1), (1, 1, 1)), (Fraction(2789, 3465), (1,)))",
        "True True",
        "True",
        "True",
    ]
    # Each print carries a comment that starts with what it prints.
    comments = [
        line.split("#", 1)[1].strip() for line in code.splitlines() if line.startswith("print(")
    ]
    assert len(comments) == len(out)
    for comment, line in zip(comments, out, strict=True):
        assert comment == line or comment.startswith(line + ":")
