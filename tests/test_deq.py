"""Tests for feynkit.deq: singular places, regularity and local exponents of linear systems."""

from __future__ import annotations

import random
from fractions import Fraction as F
from pathlib import Path

import pytest
import sympy as sp

from feynkit.core.exceptions import ComputationError, ValidationError
from feynkit.deq import (
    EXPONENT_SYMBOL,
    Place,
    fit_affine_exponents,
    local_analysis,
    local_exponents,
    singular_places,
)

x, t = sp.symbols("x t")
LAM = EXPONENT_SYMBOL

# Generic rational parameters: no exponent difference is an integer.
A, B, C = sp.Rational(1, 3), sp.Rational(2, 7), sp.Rational(3, 5)


def gauss(a: sp.Expr, b: sp.Expr, c: sp.Expr, var: sp.Symbol = x) -> sp.Matrix:
    """Gauss's equation in the basis (y, x(1-x) y'), simple poles at 0 and 1."""
    return sp.Matrix(
        [
            [0, 1 / (var * (1 - var))],
            [a * b, ((a + b - 1) * var + 1 - c) / (var * (1 - var))],
        ]
    )


def hyp3f2(a1: sp.Expr, a2: sp.Expr, a3: sp.Expr, b1: sp.Expr, b2: sp.Expr) -> sp.Matrix:
    """The companion system of 3F2 in the basis (y, theta y, theta^2 y), theta = x d/dx.

    The equation is theta (theta + b1 - 1)(theta + b2 - 1) y = x (theta + a1)(theta + a2)
    (theta + a3) y (Matsumoto, arXiv:1502.01826, (6) p. 8, multiplied by x).
    """
    th = sp.Symbol("th")
    pb = sp.Poly(sp.expand(th * (th + b1 - 1) * (th + b2 - 1)), th).all_coeffs()[::-1]
    pa = sp.Poly(sp.expand((th + a1) * (th + a2) * (th + a3)), th).all_coeffs()[::-1]
    last = [(x * pa[k] - pb[k]) / (1 - x) for k in range(3)]
    companion = sp.Matrix([[0, 1, 0], [0, 0, 1], last])
    return companion / x


def gauge(m: sp.Matrix, var: sp.Symbol, pole: sp.Expr, seed: int) -> sp.Matrix:
    """T^(-1)(M T - T') for a random T = T0 + u w^T / pole^2 + T2 var, small integer entries.

    The rank-one term makes the pole of the new matrix at the place of order above one in
    general, so that the reduction has work to do.
    """
    rng = random.Random(seed)
    n = m.rows
    while True:
        t0, t2 = (sp.Matrix(n, n, lambda i, j: rng.randint(-3, 3)) for _ in range(2))  # noqa: B023
        u = sp.Matrix(n, 1, lambda i, j: rng.randint(-3, 3))
        w = sp.Matrix(1, n, lambda i, j: rng.randint(-3, 3))
        tm = t0 + u * w / pole**2 + t2 * var
        if sp.cancel(tm.det()) != 0 and not (u * w).is_zero_matrix:
            break
    out = tm.inv() * (m * tm - tm.diff(var))
    return out.applyfunc(sp.cancel)


def mod_one(values: list[sp.Expr]) -> list[F]:
    out = []
    for v in values:
        q = F(int(sp.Rational(v).p), int(sp.Rational(v).q))
        out.append(q - (q.numerator // q.denominator))
    return sorted(out)


def exps(result) -> list[sp.Expr]:  # type: ignore[no-untyped-def]
    return sorted(result.exponent_list(), key=sp.default_sort_key)


def same(values: list[sp.Expr], expected: list[sp.Expr]) -> bool:
    key = sp.default_sort_key
    return sorted(map(sp.sympify, values), key=key) == sorted(map(sp.sympify, expected), key=key)


# ---------------------------------------------------------------------------
# Gauss
# ---------------------------------------------------------------------------


def test_gauss_places():
    places = singular_places(gauss(A, B, C), x)
    assert [str(p) for p in places] == ["x", "x - 1", "oo"]
    assert places[-1].is_infinity and places[0].degree == 1


def test_gauss_exponents_match_riemann_scheme():
    # Riemann scheme of Matsumoto, arXiv:1502.01826, (2) p. 3.
    res = {str(r.place): r for r in local_analysis(gauss(A, B, C), x)}
    assert all(r.regular and r.split for r in res.values())
    assert same(exps(res["x"]), [0, 1 - C])
    assert same(exps(res["x - 1"]), [0, C - A - B])
    # Poincare rank one at infinity in this basis; the reduction reaches {a, b} modulo Z.
    assert res["oo"].pole_order == 2
    assert res["oo"].exponents_mod_one() == mod_one([A, B])
    assert res["x"].charpoly == sp.expand(LAM * (LAM - (1 - C)))


@pytest.mark.parametrize("place,expected", [(x, [0, 1 - C]), (x - 1, [0, C - A - B])])
def test_gauss_holomorphic_gauge_keeps_exponents_exactly(place, expected):
    # T = T0 + x T1 with T0 invertible is holomorphic and invertible at 0 and at 1 generically.
    t0 = sp.Matrix([[1, 2], [-1, 3]])
    t1 = sp.Matrix([[2, 1], [1, 1]])
    tm = t0 + x * t1
    assert tm.det().subs(x, 0) != 0 and tm.det().subs(x, 1) != 0
    m = (tm.inv() * (gauss(A, B, C) * tm - tm.diff(x))).applyfunc(sp.cancel)
    assert same(exps(local_exponents(m, x, place)), expected)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize(
    "place,expected", [(x, [0, 1 - C]), (x - 1, [0, C - A - B]), (sp.oo, [A, B])]
)
def test_gauss_after_meromorphic_gauge(seed, place, expected):
    pole = 1 / x if place == sp.oo else place
    # At infinity the term T2 x of the change of basis has its pole there.
    g = gauge(gauss(A, B, C), x, pole, seed)
    res = local_exponents(g, x, place)
    assert res.regular
    assert res.exponents_mod_one() == mod_one(expected)


def test_gauss_nonnegative_integer_exponents():
    # c = -2: exponents {0, 3} at 0, both non-negative integers (resonant residue).
    m = gauss(A, B, sp.Integer(-2))
    res = local_exponents(m, x, x)
    assert res.regular and same(exps(res), [0, 3])
    g = gauge(m, x, x, seed=5)
    res_g = local_exponents(g, x, x)
    assert res_g.regular and res_g.exponents_mod_one() == [0, 0]


def test_pole_created_by_gauge_of_trivial_system():
    # Y' = 0 after Y = T Z with T having poles at 0: every exponent is an integer.
    tm = sp.Matrix([[1, 1 / x**2, 0], [0, x, 1], [1 / x, 0, 2]])
    m = (-tm.inv() * tm.diff(x)).applyfunc(sp.cancel)
    places = singular_places(m, x)
    assert any(str(p) == "x" for p in places)
    res = local_exponents(m, x, x)
    assert res.regular and res.split
    assert all(e.is_Integer for e in res.exponent_list())


# ---------------------------------------------------------------------------
# 3F2
# ---------------------------------------------------------------------------

A1, A2, A3 = sp.Rational(1, 2), sp.Rational(1, 3), sp.Rational(1, 5)
B1, B2 = sp.Rational(3, 4), sp.Rational(5, 7)


def test_3f2_exponents_match_riemann_scheme():
    # Matsumoto, arXiv:1502.01826, (7) p. 8, with p = 3.
    m = hyp3f2(A1, A2, A3, B1, B2)
    res = {str(r.place): r for r in local_analysis(m, x)}
    assert set(res) == {"x", "x - 1", "oo"}
    assert same(exps(res["x"]), [0, 1 - B1, 1 - B2])
    assert res["x - 1"].exponents_mod_one() == mod_one([0, 1, B1 + B2 - A1 - A2 - A3])
    assert res["oo"].exponents_mod_one() == mod_one([A1, A2, A3])


@pytest.mark.parametrize(
    "place,expected",
    [
        (x, [0, 1 - B1, 1 - B2]),
        (x - 1, [0, 1, B1 + B2 - A1 - A2 - A3]),
        (sp.oo, [A1, A2, A3]),
    ],
)
def test_3f2_after_meromorphic_gauge(place, expected):
    pole = 1 / x if place == sp.oo else place
    g = gauge(hyp3f2(A1, A2, A3, B1, B2), x, pole, seed=11)
    res = local_exponents(g, x, place)
    assert res.regular
    assert res.exponents_mod_one() == mod_one(expected)


# ---------------------------------------------------------------------------
# Places of degree two
# ---------------------------------------------------------------------------


def pullback(m: sp.Matrix, xt: sp.Expr) -> sp.Matrix:
    return (m.subs(x, xt) * sp.diff(xt, t)).applyfunc(sp.cancel)


def test_quadratic_pullback_of_gauss():
    # x = t^2 + 1: x = 0 lies under the place t^2 + 1 (unramified, exponents unchanged); x = 1
    # under t = 0 and x = oo under t = oo (ramified of index two, exponents doubled).
    m = pullback(gauss(A, B, C), t**2 + 1)
    res = {str(r.place): r for r in local_analysis(m, t)}
    assert set(res) == {"t", "t**2 + 1", "oo"}
    assert res["t**2 + 1"].place.degree == 2
    assert same(exps(res["t**2 + 1"]), [0, 1 - C])
    assert same(exps(res["t"]), [0, 2 * (C - A - B)])
    assert res["oo"].exponents_mod_one() == mod_one([2 * A, 2 * B])


@pytest.mark.parametrize(
    "place,expected", [(t**2 + 1, [0, 1 - C]), (t, [0, 2 * (C - A - B)]), (sp.oo, [2 * A, 2 * B])]
)
def test_quadratic_pullback_after_meromorphic_gauge(place, expected):
    pole = 1 / t if place == sp.oo else place
    g = gauge(pullback(gauss(A, B, C), t**2 + 1), t, pole, seed=3)
    res = local_exponents(g, t, place)
    assert res.regular
    assert res.exponents_mod_one() == mod_one(expected)


def test_degree_two_place_with_exponent_in_residue_field():
    # y' = y/(t^2 - 2): the residue at a root alpha is 1/(2 alpha) = alpha/4.
    res = local_exponents(sp.Matrix([[1 / (t**2 - 2)]]), t, t**2 - 2)
    assert res.regular and res.split
    assert res.exponents == ((t / 4, 1),)
    assert res.factors == ((LAM - t / 4, 1),)


def test_non_split_indicial_polynomial():
    # Residue [[0, 1], [2, 0]]: eigenvalues +-sqrt(2), irreducible over Q.
    res = local_exponents(sp.Matrix([[0, 1 / x], [2 / x, 0]]), x, x)
    assert res.regular and not res.split
    assert res.exponents == ()
    assert res.factors == ((LAM**2 - 2, 1),)
    with pytest.raises(ValidationError):
        res.exponents_mod_one()


def test_degree_two_place_with_characteristic_polynomial_over_residue_field():
    # The residue at a root alpha of t^2 + 1 is (alpha + 3) [[0, 1], [1, 0]]: its characteristic
    # polynomial lambda^2 - 8 - 6 alpha is not over Q, and splits over Q(alpha).
    m = sp.Matrix([[0, 1], [1, 0]]) * 2 * t * (t + 3) / (t**2 + 1)
    res = local_exponents(m, t, t**2 + 1)
    assert res.regular and res.split
    assert same(exps(res), [t + 3, -t - 3])


# ---------------------------------------------------------------------------
# Irregular places
# ---------------------------------------------------------------------------


def test_bessel_irregular_at_infinity():
    nu = sp.Rational(1, 3)
    # Bessel's equation y'' + y'/x + (1 - nu^2/x^2) y = 0 in the basis (y, x y').
    m = sp.Matrix([[0, 1 / x], [nu**2 / x - x, 0]])
    res = {str(r.place): r for r in local_analysis(m, x)}
    assert res["x"].regular and same(exps(res["x"]), [nu, -nu])
    assert not res["oo"].regular
    assert res["oo"].poincare_rank == 1
    assert res["oo"].charpoly is None and res["oo"].exponents == ()


def test_bessel_irregular_after_gauge():
    nu = sp.Rational(1, 3)
    m = sp.Matrix([[0, 1 / x], [nu**2 / x - x, 0]])
    g = gauge(m, x, 1 / x, seed=7)
    res = local_exponents(g, x, sp.oo)
    assert not res.regular and res.poincare_rank == 1


def test_irregular_point_with_non_nilpotent_leading_term():
    res = local_exponents(sp.Matrix([[1 / x**2, 0], [0, 0]]), x, x)
    assert not res.regular and res.poincare_rank == 1


def test_irregular_non_nilpotent_leading_term_with_moser_reducible_form():
    # A0 = diag(1, N), N a nilpotent Jordan block, (A1)_32 = 0: Moser's theta vanishes, so the
    # Moser rank can drop, but the Poincare rank cannot (design note, "The step").
    a0 = sp.Matrix([[1, 0, 0], [0, 0, 1], [0, 0, 0]])
    a1 = sp.Matrix([[2, -1, 3], [1, 1, -2], [4, 0, 5]])
    lam = sp.Symbol("l")
    det = sp.cancel(x**2 * (lam * sp.eye(3) + a0 / x + a1).det())
    assert sp.expand(det.subs(x, 0)) == 0
    res = local_exponents(a0 / x**2 + a1 / x, x, x)
    assert not res.regular and res.poincare_rank == 1


def test_apparent_higher_order_pole_is_regular():
    # Y' = 0 gauged by diag(1, x^-3)-type shears gives a pole of order above one at 0.
    tm = sp.Matrix([[1, x**-3], [0, 1]])
    m = (-tm.inv() * tm.diff(x)).applyfunc(sp.cancel)
    res = local_exponents(m, x, x)
    assert res.pole_order >= 2 and res.regular


# ---------------------------------------------------------------------------
# Affine fit
# ---------------------------------------------------------------------------


def test_fit_affine_exponents_gauss():
    a = sp.Symbol("a")
    m = gauss(a, B, C)
    fit = fit_affine_exponents(m, x, a, x - 1, [F(1, 3), F(1, 5), F(1, 7)], F(1, 11))
    assert dict(fit) == {sp.Integer(0): 1, C - B - a: 1}
    fit_oo = fit_affine_exponents(m, x, a, sp.oo, [F(1, 3), F(1, 5), F(1, 7)], F(1, 11))
    assert dict(fit_oo) == {a: 1, B: 1}


def test_fit_affine_exponents_rejects_bad_input():
    a = sp.Symbol("a")
    m = gauss(a, B, C)
    with pytest.raises(ValidationError):
        fit_affine_exponents(m, x, a, x, [F(1, 3), F(1, 5)], F(1, 7))
    with pytest.raises(ValidationError):
        fit_affine_exponents(m, x, a, x, [F(1, 3), F(1, 5), F(1, 7)], F(1, 5))


def test_fit_affine_exponents_detects_non_affine_dependence():
    a = sp.Symbol("a")
    # Residue diag(a^2, 0): exponent a^2 is not affine in a.
    m = sp.Matrix([[a**2 / x, 0], [0, 0]])
    with pytest.raises(ComputationError):
        fit_affine_exponents(m, x, a, x, [F(1, 3), F(1, 5), F(1, 7)], F(1, 11))


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validation():
    with pytest.raises(ValidationError):
        singular_places(sp.Matrix([[1, 2]]), x)
    with pytest.raises(ValidationError):
        local_exponents(sp.Matrix([[sp.Symbol("q") / x]]), x, x)
    with pytest.raises(ValidationError):
        local_exponents(sp.Matrix([[1 / x]]), x, x**2 - 1)
    with pytest.raises(ValidationError):
        local_exponents(sp.Matrix([[0.5 / x]]), x, x)
    res = local_exponents(sp.Matrix([[1 / x]]), x, Place(None, x))
    assert res.regular and res.pole_order == 1 and same(exps(res), [-1])


def test_regular_point_has_zero_exponents():
    res = local_exponents(gauss(A, B, C), x, x - 2)
    assert res.pole_order == 0 and res.regular and same(exps(res), [0, 0])


def test_barkatou_example_place_of_degree_three():
    # Barkatou, ESI slides 2017, slides 11-13: A is regular singular at the roots of z^3 - 2 and
    # irregular at 0; B = T[A] has simple poles at those roots. The exponents of A and B there
    # must agree modulo Z.
    z = sp.Symbol("z")
    q = z**3 - 2
    num = -1 + z**17 - 8 * z**14 + 24 * z**11 - 32 * z**8 + 16 * z**5
    a = sp.Matrix(
        [
            [-1 / z, num / (z**3 * q**2), 0, 1 / (z**3 * q**2)],
            [0, 0, 1 / (z**3 * q**2), 0],
            [1 / (q**3 * z**4), 0, 4 / z, 0],
            [0, -2 / z, 1 / (z**3 * q**2), 2 / z],
        ]
    )
    b = sp.Matrix(
        [
            [-(10 * z**3 + 4) / (z * q), 0, 0, 0],
            [1 / (z**3 * q), -(8 * z**3 + 2) / (z * q), 0, z**2 / q],
            [0, 1 / (z**4 * q), (z**3 - 8) / (z * q), 0],
            [0, 0, 1 / (z**3 * q), 0],
        ]
    )
    ra = local_exponents(a, z, q)
    rb = local_exponents(b, z, q)
    assert ra.place.degree == 3 and ra.pole_order == 3 and rb.pole_order == 1
    assert ra.regular and rb.regular
    assert not local_exponents(a, z, z).regular
    assert not local_exponents(b, z, z).regular
    # The cubic factor is irreducible over Q(alpha), alpha^3 = 2, and not over Q.
    assert not ra.split and not rb.split
    cubic_b = [f for f, _ in rb.factors if sp.degree(f, LAM) == 3][0]
    cubic_a = [f for f, _ in ra.factors if sp.degree(f, LAM) == 3][0]
    # The roots of A's cubic are those of B's plus 4.
    assert sp.expand(cubic_b.subs(LAM, LAM - 4) - cubic_a) == 0
    assert dict(ra.exponents) == {sp.Integer(0): 1}
    assert dict(rb.exponents) == {sp.Integer(-4): 1}


def test_guide_example_prints_what_the_guide_says(capsys: pytest.CaptureFixture[str]) -> None:
    guide = (Path(__file__).resolve().parents[1] / "docs" / "guide.md").read_text(encoding="utf-8")
    section = guide.split("\n## Local analysis of linear systems\n", 1)[1]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    expected = section.split("prints\n\n```\n", 1)[1].split("```", 1)[0]
    exec(compile(code, "docs/guide.md", "exec"), {})
    assert capsys.readouterr().out == expected
