"""The differential equations of a family: derivatives, Kira's reductions and the assembly.

Sources, read on the page:

- Wei22: S. Weinzierl, Feynman Integrals, Springer 2022, arXiv:2201.03593v2, printed pages.
- Rem97: E. Remiddi, Differential equations for Feynman graph amplitudes,
  arXiv:hep-th/9711188, printed pages.

The stored tables under tests/data/kira/<name>/ were made with Kira 3.1 and Fermat 7.9b from
the families below: a first job ``kira_job(family, name=name)`` gave the masters, and a second,
``kira_job(family, name=name, integrals=system_integrals(family, masters))``, run in its own
directory, gave the files kept here (its inputs, ``results/<name>/kira_integrals.inc`` and
``masters``, and ``sectormappings/<name>/trivialsector``). The second run listed the same
masters as the first. The tests marked ``kira`` repeat this when the environment variables
FEYNKIT_KIRA (the Kira binary) and FERMATPATH are set.
"""

from __future__ import annotations

import os
import random
import re
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path

import pytest
import sympy as sp

from feynkit import FeynmanIntegral
from feynkit.core import Edge, Graph
from feynkit.core.exceptions import ValidationError
from feynkit.deq import local_analysis, local_exponents
from feynkit.exporters import kira_job, read_masters, read_reductions
from feynkit.family import IntegralFamily
from feynkit.family_deq import (
    Reductions,
    _momentum_derivative,
    connection_matrix,
    derivative,
    family_invariants,
    kira_reductions,
    line_system,
    system_integrals,
)

DATA = Path(__file__).parent / "data" / "kira"
BUBBLE_NAMES = ["msq1", "msq2", "s"]
SUNRISE_NAMES = ["msq", "s"]
D = sp.Symbol("D", positive=True)
T = sp.Symbol("t")
S = sp.Symbol("s")
MSQ = sp.Symbol("msq", positive=True)
MSQ1 = sp.Symbol("msq1", positive=True)
MSQ2 = sp.Symbol("msq2", positive=True)


def _family(edges: list[Edge], vertices: int, legs: int, products: dict) -> IntegralFamily:
    graph = Graph(internal_vertices=vertices, external_legs=legs, edges=edges)
    return IntegralFamily.from_integral(FeynmanIntegral(graph, momentum_products=products))


def _legs(vertices: list[int], first: int) -> list[Edge]:
    return [
        Edge(idx=first + j, v1=v, v2=len(vertices) + 1 + j, is_internal=False)
        for j, v in enumerate(vertices)
    ]


def tadpole() -> IntegralFamily:
    edge = Edge(idx=1, v1=1, v2=1, is_internal=True, mass=sp.sqrt(MSQ))
    return _family([edge], 1, 0, {})


def bubble(m1: sp.Expr = MSQ1, m2: sp.Expr = MSQ2) -> IntegralFamily:
    """Propagators -(l1 + p1)^2 + m1 and -l1^2 + m2; p1^2 = s."""
    edges = [
        Edge(idx=1, v1=1, v2=2, is_internal=True, mass=sp.sqrt(m1)),
        Edge(idx=2, v1=2, v2=1, is_internal=True, mass=sp.sqrt(m2)),
        Edge(idx=3, v1=1, v2=3, is_internal=False),
        Edge(idx=4, v1=2, v2=4, is_internal=False),
    ]
    graph = Graph(internal_vertices=2, external_legs=2, edges=edges)
    return IntegralFamily.from_integral(FeynmanIntegral(graph, momentum_products={(1, 2): -S}))


def massless_bubble() -> IntegralFamily:
    return bubble(sp.Integer(0), sp.Integer(0))


def sunrise() -> IntegralFamily:
    """Three propagators of mass squared msq and two ISPs; p1^2 = s."""
    edges = [Edge(idx=i, v1=1, v2=2, is_internal=True, mass=sp.sqrt(MSQ)) for i in (1, 2, 3)]
    edges += [
        Edge(idx=4, v1=1, v2=3, is_internal=False),
        Edge(idx=5, v1=2, v2=4, is_internal=False),
    ]
    graph = Graph(internal_vertices=2, external_legs=2, edges=edges)
    return IntegralFamily.from_integral(FeynmanIntegral(graph, momentum_products={(1, 2): -S}))


P1, P2, P3 = sp.symbols("q1sq q2sq q3sq")


def triangle(off_shell: bool = True) -> IntegralFamily:
    """Equal masses msq; legs p1^2, p2^2, p3^2 = q1sq, q2sq, q3sq, or 0, 0, s."""
    edges = [
        Edge(idx=e, v1=a, v2=b, is_internal=True, mass=sp.sqrt(MSQ))
        for e, (a, b) in enumerate([(1, 2), (2, 3), (3, 1)], 1)
    ]
    edges += [Edge(idx=4 + j, v1=v, v2=4 + j, is_internal=False) for j, v in enumerate((1, 2, 3))]
    squares = (P1, P2, P3) if off_shell else (0, 0, S)
    products = {
        (1, 2): (squares[2] - squares[0] - squares[1]) / 2,
        (1, 3): (squares[1] - squares[0] - squares[2]) / 2,
        (2, 3): (squares[0] - squares[1] - squares[2]) / 2,
    }
    graph = Graph(internal_vertices=3, external_legs=3, edges=edges)
    return IntegralFamily.from_integral(FeynmanIntegral(graph, momentum_products=products))


# ---------------------------------------------------------------------------
# Derivatives: identities of integrands
# ---------------------------------------------------------------------------


def _minkowski(x: list[sp.Expr], y: list[sp.Expr]) -> sp.Expr:
    return x[0] * y[0] - x[1] * y[1] - x[2] * y[2] - x[3] * y[3]


def _integrand_check(family: IntegralFamily, n: tuple[int, ...], seed: int) -> None:
    """O_jk acting on the integrand equals the combination, at random rational momenta."""
    loops, externals = family.routing.loops, family.routing.externals
    rng = random.Random(seed)
    lv = [[sp.Symbol(f"l{i}_{mu}") for mu in range(4)] for i in range(loops)]
    pv = [[sp.Symbol(f"p{k}_{mu}") for mu in range(4)] for k in range(externals)]

    def function(f, ls, ps):  # type: ignore[no-untyped-def]
        total = sp.sympify(f.constant)
        for i in range(loops):
            for j in range(loops):
                total += sp.Rational(f.quadratic[i][j]) * _minkowski(ls[i], ls[j])
            for k in range(externals):
                total += 2 * sp.Rational(f.linear[i][k]) * _minkowski(ls[i], ps[k])
        for k in range(externals):
            for m in range(externals):
                total += sp.Rational(f.external[k][m]) * _minkowski(ps[k], ps[m])
        return total

    def integrand(index, ls, ps):  # type: ignore[no-untyped-def]
        return sp.Mul(
            *(function(f, ls, ps) ** (-x) for f, x in zip(family.functions, index, strict=True))
        )

    values = {sym: sp.Rational(rng.randint(-9, 9), rng.randint(1, 5)) for v in lv + pv for sym in v}
    pnum = [[values[sym] for sym in v] for v in pv]
    gram_values = [
        [_minkowski(pnum[a], pnum[b]) for b in range(externals)] for a in range(externals)
    ]
    from feynkit.family_deq import _gram_matrix

    gram = _gram_matrix(family)
    kinematic = sorted(gram.free_symbols, key=lambda x: x.name)
    masses = {
        x: sp.Rational(7 + i, 3)
        for i, x in enumerate(family_invariants(family))
        if x not in kinematic
    }
    equations = [
        gram[a, b] - gram_values[a][b] for a in range(externals) for b in range(a, externals)
    ]
    solution = sp.solve(equations, kinematic, dict=True)
    assert len(solution) == 1
    point = {**solution[0], **masses}
    for j in range(externals):
        for k in range(externals):
            expr = integrand(n, lv, pv)
            acted = sum(pv[j][mu] * sp.diff(expr, pv[k][mu]) for mu in range(4))
            lhs = acted.subs(values).subs(masses)
            rhs = sum(
                c.subs(point) * integrand(index, lv, pv).subs(values).subs(masses)
                for index, c in _momentum_derivative(family, n, j, k).items()
            )
            assert lhs != 0
            assert lhs - rhs == 0


@pytest.mark.parametrize(
    ("make", "n"),
    [
        (bubble, (2, 1)),
        (sunrise, (1, 2, 1, -1, 0)),
        (sunrise, (1, 1, 1, 0, -2)),
        (triangle, (1, 2, 1)),
    ],
)
def test_momentum_derivative_is_an_integrand_identity(make, n) -> None:  # type: ignore[no-untyped-def]
    _integrand_check(make(), n, seed=sum(n) + 11)


# ---------------------------------------------------------------------------
# Derivatives: closed forms
# ---------------------------------------------------------------------------


def test_tadpole_mass_derivative() -> None:
    """T_nu = Gamma(nu - D/2)/Gamma(nu) msq^(D/2 - nu), Wei22 Eq. (2.123), p. 37."""
    family = tadpole()

    def closed(nu: int) -> sp.Expr:
        return sp.gamma(nu - D / 2) / sp.gamma(nu) * MSQ ** (D / 2 - nu)

    for nu in (1, 2, 3):
        combination = derivative(family, (nu,), MSQ)
        assert combination == {(nu + 1,): -nu}
        rhs = sum(c * closed(index[0]) for index, c in combination.items())
        assert sp.simplify(sp.gammasimp(rhs / sp.diff(closed(nu), MSQ))) == 1


def _massless_bubble(n: tuple[int, ...]) -> sp.Expr:
    """Wei22 Eq. (2.181), p. 49; zero when an index is not positive (a scaleless integral)."""
    n1, n2 = n
    if n1 <= 0 or n2 <= 0:
        return sp.Integer(0)
    nu = n1 + n2
    return (
        sp.gamma(D / 2 - n1)
        * sp.gamma(D / 2 - n2)
        * sp.gamma(nu - D / 2)
        / (sp.gamma(n1) * sp.gamma(n2) * sp.gamma(D - nu))
        * (-S) ** (D / 2 - nu)
    )


@pytest.mark.parametrize("n", [(1, 1), (2, 1), (1, 3), (2, 2)])
def test_massless_bubble_derivative(n: tuple[int, int]) -> None:
    family = massless_bubble()
    rhs = sum(c * _massless_bubble(index) for index, c in derivative(family, n, S).items())
    expected = (D / 2 - sum(n)) / S
    assert sp.simplify(sp.gammasimp(rhs / _massless_bubble(n)) - expected) == 0


def _one_loop_series(family: IntegralFamily, n: tuple[int, ...], order: int) -> sp.Expr:
    """
    R with J(n) = Gamma(-D/2) msq^(D/2) R for a one-loop family with every mass squared msq.

    From the Feynman parameter representation, Wei22 Eq. (2.170), p. 47, with U and F from
    Eqs. (2.156)-(2.157), p. 44: on the simplex U = 1 and F = msq + Q, Q = (sum a_j r_j)^2 -
    sum a_j r_j^2 for the propagators -(l + r_j)^2 + msq. (msq + Q)^(D/2 - N) is expanded in
    Q to the given order, and int prod a_j^(beta_j - 1) over the simplex is
    prod Gamma(beta_j)/Gamma(sum beta_j).
    """
    from feynkit.family_deq import _gram_matrix

    if any(x < 0 for x in n):
        raise AssertionError("the series needs non-negative indices")
    gram = _gram_matrix(family)
    externals = family.routing.externals
    active = [j for j, x in enumerate(n) if x > 0]
    a = sp.symbols(f"a0:{len(n)}")
    r = [[-family.functions[j].linear[0][k] for k in range(externals)] for j in range(len(n))]

    def dot(u: list, v: list) -> sp.Expr:
        return sum(
            sp.Rational(u[k]) * sp.Rational(v[m]) * gram[k, m]
            for k in range(externals)
            for m in range(externals)
        )

    vector = [sum(a[j] * sp.Rational(r[j][k]) for j in active) for k in range(externals)]
    square = sum(
        vector[k] * vector[m] * gram[k, m] for k in range(externals) for m in range(externals)
    )
    q = sp.expand(square - sum(a[j] * dot(r[j], r[j]) for j in active))
    big = sum(n)
    total = sp.Integer(0)
    for k in range(order + 1):
        prefactor = (-1) ** k * sp.rf(-D / 2, big + k) / sp.factorial(k) * MSQ ** (-big - k)
        poly = sp.Poly(sp.expand(q**k), *[a[j] for j in active]) if k else None
        terms = poly.terms() if poly is not None else [((0,) * len(active), sp.Integer(1))]
        for exponents, coefficient in terms:
            weight = sp.Integer(1)
            for j, e in zip(active, exponents, strict=True):
                weight *= sp.rf(n[j], e)
            total += prefactor * coefficient * weight / sp.factorial(big + sum(exponents) - 1)
    return sp.expand(total)


def _graded(expr: sp.Expr, symbols: list[sp.Symbol], order: int) -> sp.Expr:
    lam = sp.Symbol("lam")
    scaled = sp.expand(expr.subs({x: lam * x for x in symbols}, simultaneous=True))
    return sum(scaled.coeff(lam, k) for k in range(order + 1))


@pytest.mark.parametrize(
    ("make", "n", "invariants"),
    [
        (lambda: bubble(MSQ, MSQ), (1, 1), [S, MSQ]),
        (lambda: bubble(MSQ, MSQ), (2, 1), [S, MSQ]),
        (triangle, (1, 1, 1), [P1, P2, P3, MSQ]),
        (triangle, (2, 1, 1), [P3, MSQ]),
    ],
)
def test_one_loop_series(make, n, invariants) -> None:  # type: ignore[no-untyped-def]
    """d/dx J against the Taylor series of an equal-mass one-loop family, order by order."""
    from feynkit.family_deq import _gram_matrix

    family = make()
    order = 3
    kinematic = [x for x in family_invariants(family) if x != MSQ]
    det = _gram_matrix(family).det()
    series = _one_loop_series(family, n, order)
    for x in invariants:
        lhs = sp.diff(series, x) + (D / (2 * MSQ) * series if x == MSQ else 0)
        rhs = sum(
            sp.cancel(det * c) * _one_loop_series(family, index, order)
            for index, c in derivative(family, n, x).items()
        )
        difference = sp.cancel(sp.together(det * lhs - rhs))
        numerator, denominator = sp.fraction(difference)
        assert not denominator.free_symbols & set(kinematic)
        assert sp.simplify(_graded(sp.expand(numerator), kinematic, order)) == 0


def test_derivative_validation() -> None:
    family = bubble()
    with pytest.raises(ValidationError, match="not an invariant"):
        derivative(family, (1, 1), "u")
    with pytest.raises(ValidationError, match="indices"):
        derivative(family, (1, 1, 1), S)
    assert family_invariants(family) == (MSQ1, MSQ2, S)
    assert derivative(family, (1, 1), "msq2") == {(1, 2): -1}
    assert derivative(sunrise(), (1, 1, 1, 0, 0), MSQ) == {
        (1, 1, 2, 0, 0): -1,
        (1, 2, 1, 0, 0): -1,
        (2, 1, 1, 0, 0): -1,
    }


def test_system_integrals() -> None:
    family = bubble()
    masters = [(0, 1), (1, 0), (1, 1)]
    needed = system_integrals(family, masters, [S])
    assert set(masters) <= set(needed)
    assert needed == tuple(sorted(needed))
    assert set(system_integrals(family, masters)) >= set(needed)


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------


def test_read_reductions() -> None:
    table = read_reductions(DATA / "vac", "vac", ["m"])
    d, m = sp.symbols("d m")
    assert table == {(2, 1, 1): {(1, 1, 0): (d - 2) / (4 * m**4)}}
    bubble_table = read_reductions(DATA / "bubble", "bubble", BUBBLE_NAMES)
    assert (2, 0) in bubble_table and (1, 1) not in bubble_table
    assert bubble_table[(2, 0)] == {(1, 0): (d - 2) / (2 * sp.Symbol("msq1"))}


def _evaluated(text: str) -> sp.Expr:
    """A coefficient of a stored table by SymPy's own parser, for the comparison only."""
    x = sp.Dummy()
    names = set(re.findall(r"[A-Za-z_]\w*", text)) - {"num", "den"}
    local = {w: sp.Symbol(w) for w in names}
    local.update(num=sp.Lambda(x, x), den=sp.Lambda(x, 1 / x))
    return sp.sympify(text.replace("^", "**"), locals=local)


@pytest.mark.parametrize(
    ("name", "invariants"), [("vac", ["m"]), ("bubble", BUBBLE_NAMES), ("sunrise", SUNRISE_NAMES)]
)
def test_parser_on_stored_tables(name: str, invariants: list[str]) -> None:
    """Every coefficient that Kira wrote in the stored tables, read by the parser, equals the
    same text read by SymPy's parser (on files of this repository only)."""
    text = (DATA / name / "results" / name / "kira_integrals.inc").read_text()
    table = read_reductions(DATA / name, name, invariants)
    pieces = re.findall(rf"([+-]) {name}\(([-\d,]+)\)\*(\(.*?\))\s*$", text, re.MULTILINE)
    targets = re.findall(rf"^id {name}\(([-\d,]+)\)", text, re.MULTILINE)
    assert len(targets) == len(table) and pieces
    count = sum(len(row) for row in table.values())
    assert count == len(pieces)
    seen = [c for row in table.values() for c in row.values()]
    for (sign, _, coefficient), value in zip(pieces, seen, strict=True):
        expected = _evaluated(coefficient)
        assert sp.expand(value - (expected if sign == "+" else -expected)) == 0


def test_read_reductions_errors(tmp_path: Path) -> None:
    root = tmp_path / "results" / "f"
    root.mkdir(parents=True)
    with pytest.raises(ValidationError, match="cannot read"):
        read_reductions(tmp_path, "g", [])
    cases = {
        "id g(1,1) = + g(1,0)*(1);\n": "another family|of g",
        "id f(2,1) = + f(1,0)*(1);\nid f(2,1) = + f(1,0)*(2);\n": "twice",
        "junk\nid f(2,1) = + f(1,0)*(1);\n": "outside",
        "id f(2,1) = 3 + f(1,0)*(1);\n": "not an integral",
        "id f(2,1) = + f(1,0)*(num(()));\n": "line 1: cannot read",
        "id f(2,1) =\n + f(1,0)*(s.__class__);\n": "line 2: cannot read the character '\\.'",
        "id f(2,1) = + f(1,0)*(__import__);\n": "cannot read '__import__'",
        "id f(2,1) = + f(1,0)*(num(t));\n": "cannot read 't'",
        "id f(2,1) = + f(1,0)*(exp(s));\n": "cannot read 'exp'",
        "id f(2,1) = + f(1,0)*(num(s)^d);\n": "cannot read 'd'",
        "id f(2,1) = + f(1,0)*(s^-1);\n": "cannot read '-'",
        "id f(2,1) = + f(1,0)*(s^(2));\n": "cannot read '\\('",
        "id f(2,1) = + f(1,0)*(s^2.5);\n": "cannot read the character '\\.'",
        "id f(2,1) = + f(1,0)*(den(s-s));\n": "division by zero",
        "id f(2,1) = + f(1,0)*(num(s);\n": "cannot read the end",
        "id f(2,1) = + f(1,0)*(s s);\n": "cannot read 's'",
        "id f(2,1) = + f(1,0)*(lambda);\n": "cannot read 'lambda'",
    }
    for text, message in cases.items():
        (root / "kira_integrals.inc").write_text(text)
        with pytest.raises(ValidationError, match=message):
            read_reductions(tmp_path, "f", ["s"])
    (root / "kira_integrals.inc").write_text(
        "id f(2,1) =\n + f(1,0)*(num(d)*den(2))\n - f(0,1)\n;\nid f(3,-1) = ;\n"
    )
    with pytest.raises(ValidationError, match="not the name"):
        read_reductions(tmp_path, "f", ["a.b"])
    assert read_reductions(tmp_path, "f", ["s"]) == {
        (2, 1): {(1, 0): sp.Symbol("d") / 2, (0, 1): -1},
        (3, -1): {},
    }


# ---------------------------------------------------------------------------
# The bubble: Remiddi's equation and the local exponents
# ---------------------------------------------------------------------------


def _bubble_system() -> tuple[IntegralFamily, tuple[tuple[int, ...], ...], Reductions]:
    family = bubble()
    job = kira_job(
        family, name="bubble", integrals=system_integrals(family, [(0, 1), (1, 0), (1, 1)])
    )
    masters = read_masters(DATA / "bubble", "bubble")
    return family, masters, kira_reductions(family, job, DATA / "bubble")


def test_bubble_inputs_are_the_stored_run() -> None:
    family, masters, _ = _bubble_system()
    assert masters == ((0, 1), (1, 0), (1, 1))
    job = kira_job(family, name="bubble", integrals=system_integrals(family, masters))
    for path, text in job.files().items():
        assert (DATA / "bubble" / path).read_text() == text


def test_bubble_against_remiddi() -> None:
    """Rem97 Eq. (20), p. 6, for S = J(1,1), T(m_i^2) = J of the propagator of mass m_i.

    Rem97's p^2 is Euclidean, p^2 = -s here, so d/ds = -d/dp^2 at p^2 = -s; the masters share
    one normalisation per loop. J(1,0) carries msq1 and J(0,1) msq2.
    """
    family, masters, reductions = _bubble_system()
    matrix = connection_matrix(family, masters, reductions, S)
    n, p2 = D, -S
    big = (p2 + MSQ1 + MSQ2) ** 2 - 4 * MSQ1 * MSQ2  # [p^2 + (m1 + m2)^2][p^2 + (m1 - m2)^2]
    a = -(n - 2) / (2 * p2) + (n - 3) * (p2 + MSQ1 + MSQ2) / big
    b1 = -(n - 2) * (p2 + MSQ1 - MSQ2) / (2 * p2 * big)
    b2 = -(n - 2) * (p2 - MSQ1 + MSQ2) / (2 * p2 * big)
    expected = sp.Matrix([[0, 0, 0], [0, 0, 0], [-b2, -b1, -a]])
    assert (matrix - expected).applyfunc(sp.cancel) == sp.zeros(3, 3)


def test_bubble_exponents() -> None:
    """Rem97 Eq. (21), p. 7: the residues of the S-coefficient are -(n - 2)/2 at p^2 = 0 and
    (n - 3)/2 at p^2 = -(m1 -+ m2)^2; at infinity the coefficient is (n - 4)/(2 p^2), so the
    exponent in powers of 1/s is (4 - n)/2. The tadpoles add exponent 0 twice everywhere."""
    family, masters, reductions = _bubble_system()
    for dim in (sp.Rational(37, 10), sp.Rational(13, 3)):
        # msq1 = 1, msq2 = 4: threshold s = 9, pseudo-threshold s = 1.
        system = line_system(
            family, masters, reductions, {S: 0, MSQ1: 1, MSQ2: 4}, {S: 1}, dimension=dim
        )
        found = {str(r.place): r for r in local_analysis(system, T)}
        assert set(found) == {"t", "t - 1", "t - 9", "oo"}
        expected = {
            "t": 1 - dim / 2,
            "t - 1": (dim - 3) / 2,
            "t - 9": (dim - 3) / 2,
            "oo": (4 - dim) / 2,
        }
        for place, value in expected.items():
            assert found[place].regular
            assert found[place].pole_order == 1
            assert sorted(found[place].exponent_list(), key=sp.default_sort_key) == sorted(
                [sp.Integer(0), sp.Integer(0), value], key=sp.default_sort_key
            )


def test_equal_mass_bubble_against_weinzierl() -> None:
    """Wei22 Eqs. (6.61)-(6.66), pp. 169-170: x = -p^2/m^2, m^2 = 1, basis (I10, I11), and
    (d + A) I = 0, so dI/dx = -A_x I. On the line s = -t, msq1 = msq2 = 1 the two tadpoles
    are both I10, so their columns add."""
    family, masters, reductions = _bubble_system()
    system = line_system(
        family, masters, reductions, {S: 0, MSQ1: 1, MSQ2: 1}, {S: -1}, dimension=None
    )
    x = T
    a_x = sp.Matrix([[0, 0], [(D - 2) / (x * (4 + x)), (4 + (4 - D) * x) / (2 * x * (4 + x))]])
    ours = sp.Matrix([[0, 0], [system[2, 0] + system[2, 1], system[2, 2]]])
    assert (ours + a_x).applyfunc(sp.cancel) == sp.zeros(2, 2)


def test_bubble_homogeneity() -> None:
    """sum_x x M^x = diag(D/2 - |m_i|), Wei22 Eq. (6.51), p. 168."""
    family, masters, reductions = _bubble_system()
    total = sp.zeros(3, 3)
    for x in family_invariants(family):
        total += x * connection_matrix(family, masters, reductions, x)
    expected = sp.diag(*[D / 2 - sum(m) for m in masters])
    assert (total - expected).applyfunc(sp.cancel) == sp.zeros(3, 3)


def test_line_system_validation() -> None:
    family, masters, reductions = _bubble_system()
    base = {S: 0, MSQ1: 1, MSQ2: 4}
    with pytest.raises(ValidationError, match="no value for msq2"):
        line_system(family, masters, reductions, {S: 0, MSQ1: 1}, {S: 1})
    with pytest.raises(ValidationError, match="must be an integer or a Fraction"):
        line_system(family, masters, reductions, {**base, S: 0.5}, {S: 1})  # type: ignore[dict-item]
    with pytest.raises(ValidationError, match="zero"):
        line_system(family, masters, reductions, base, {S: 0})
    with pytest.raises(ValidationError, match="symbol of the family"):
        line_system(family, masters, reductions, base, {S: 1}, variable=S)
    with pytest.raises(ValidationError, match="vanishes on the line"):
        # s = 0 and msq1 = msq2 along the whole line, where the Kallen function vanishes.
        line_system(family, masters, reductions, {S: 0, MSQ1: 1, MSQ2: 1}, {MSQ1: 1, MSQ2: 1})
    with pytest.raises(ValidationError, match="not among the masters"):
        line_system(family, [(1, 1), (1, 0)], reductions, base, {S: 1})
    with pytest.raises(ValidationError, match="do not express"):
        line_system(family, masters, Reductions(table={}), base, {S: 1})
    system = line_system(family, masters, reductions, base, {"s": 1, "msq1": Fraction(1, 2)})
    assert system.shape == (3, 3)
    assert local_exponents(
        line_system(family, masters, reductions, base, {S: 1}, dimension=4), T, sp.oo
    ).regular


# ---------------------------------------------------------------------------
# Kira, when present
# ---------------------------------------------------------------------------

KIRA = os.environ.get("FEYNKIT_KIRA")
requires_kira = pytest.mark.skipif(
    not KIRA
    or shutil.which(KIRA) is None
    or not os.environ.get("FERMATPATH")
    or not Path(os.environ["FERMATPATH"]).exists(),
    reason="set FEYNKIT_KIRA to the Kira binary and FERMATPATH to Fermat to run Kira",
)


def _run_kira(directory: Path) -> None:
    assert KIRA is not None
    subprocess.run(
        [KIRA, "--silent", "jobs.yaml"], cwd=directory, check=True, capture_output=True, timeout=600
    )


@requires_kira
def test_kira_round_trip_bubble(tmp_path: Path) -> None:
    family = bubble()
    kira_job(family, name="bubble").write(tmp_path / "masters")
    _run_kira(tmp_path / "masters")
    masters = read_masters(tmp_path / "masters", "bubble")
    assert masters == read_masters(DATA / "bubble", "bubble")
    job = kira_job(family, name="bubble", integrals=system_integrals(family, masters))
    job.write(tmp_path / "system")
    _run_kira(tmp_path / "system")
    assert read_masters(tmp_path / "system", "bubble") == masters
    fresh = read_reductions(tmp_path / "system", "bubble", BUBBLE_NAMES)
    stored = read_reductions(DATA / "bubble", "bubble", BUBBLE_NAMES)
    assert fresh.keys() == stored.keys()
    for n, row in fresh.items():
        assert row.keys() == stored[n].keys()
        assert all(sp.cancel(row[m] - stored[n][m]) == 0 for m in row)


# ---------------------------------------------------------------------------
# The equal-mass sunrise
# ---------------------------------------------------------------------------


def _sunrise_system(dimension: object = None) -> tuple[sp.Matrix, tuple[tuple[int, ...], ...]]:
    """The system on the line s = -t, msq = 1, so that t = x = -p^2/m^2 of Wei22 Eq. (6.84)."""
    family = sunrise()
    masters = read_masters(DATA / "sunrise", "sunrise")
    job = kira_job(family, name="sunrise", integrals=system_integrals(family, masters))
    reductions = kira_reductions(family, job, DATA / "sunrise")
    system = line_system(
        family, masters, reductions, {S: 0, MSQ: 1}, {S: -1}, dimension=dimension  # type: ignore[arg-type]
    )
    return system, masters


def test_sunrise_inputs_are_the_stored_run() -> None:
    family = sunrise()
    masters = read_masters(DATA / "sunrise", "sunrise")
    # I_011 = I_110 at equal masses, then I_111 and I_211: the basis of Wei22 Eq. (6.85).
    assert masters == ((0, 1, 1, 0, 0), (1, 1, 1, 0, 0), (2, 1, 1, 0, 0))
    job = kira_job(family, name="sunrise", integrals=system_integrals(family, masters))
    for path, text in job.files().items():
        assert (DATA / "sunrise" / path).read_text() == text


def _weinzierl_sunrise(d: sp.Expr) -> tuple[sp.Matrix, sp.Matrix, sp.Matrix]:
    """The residues of A at x = 0, -1, -9 in Wei22 Eq. (6.87), p. 175, read from the page."""
    a0 = sp.Matrix([[0, 0, 0], [0, -(d - 3), -3], [0, (d - 3) * (3 * d - 8) / 6, (3 * d - 8) / 2]])
    a1 = sp.Matrix(
        [[0, 0, 0], [0, 0, 0], [-((d - 2) ** 2) / 16, -(d - 3) * (3 * d - 8) / 8, -(d - 3)]]
    )
    a9 = sp.Matrix(
        [[0, 0, 0], [0, 0, 0], [(d - 2) ** 2 / 16, -(d - 3) * (3 * d - 8) / 24, -(d - 3)]]
    )
    return a0, a1, a9


def test_sunrise_against_weinzierl() -> None:
    """Wei22 Eq. (6.87), p. 175, read from the page: (d + A) I = 0, so dI/dx = -A_x I."""
    system, _ = _sunrise_system()
    x = T
    a0, a1, a9 = _weinzierl_sunrise(D)
    a_x = a0 / x + a1 / (x + 1) + a9 / (x + 9)
    assert (system + a_x).applyfunc(sp.cancel) == sp.zeros(3, 3)


def _second_order(system: sp.Matrix) -> tuple[sp.Expr, sp.Expr]:
    """p, q with S'' + p S' + q S = (tadpole term) for S = Y_1, from Y' = M Y with T' = 0."""
    m = system
    # S' = m11 S + m12 S1 + m10 T, so S1 = (S' - m11 S - m10 T)/m12; differentiate S'.
    s0, s1, s2, tad = sp.symbols("S0 S1d S2d Tad")
    big = (s1 - m[1, 1] * s0 - m[1, 0] * tad) / m[1, 2]
    second = (
        sp.diff(m[1, 1], T) * s0
        + m[1, 1] * s1
        + sp.diff(m[1, 2], T) * big
        + m[1, 2] * (m[2, 0] * tad + m[2, 1] * s0 + m[2, 2] * big)
        + sp.diff(m[1, 0], T) * tad
    )
    relation = sp.expand(sp.together(second))
    p = -sp.cancel(sp.diff(relation, s1))
    q = -sp.cancel(sp.diff(relation, s0))
    return p, q


def test_sunrise_second_order_equation() -> None:
    """Laporta and Remiddi, arXiv:hep-ph/0406160, Eq. (2.9), p. 3, read from the page, with
    z = p^2 Euclidean and m = 1, so z = -s = t. Their S is S(d, z) of Eq. (2.4), our I_111:
    z(z+1)(z+9) S'' + (1/2)[(12 - 3d) z^2 + 10(6 - d) z + 9d] S'
    + (1/2)(d - 3)[(d - 4) z - d - 4] S = tadpoles."""
    system, _ = _sunrise_system()
    p, q = _second_order(system)
    z, d = T, D
    cubic = z * (z + 1) * (z + 9)
    printed_p = ((12 - 3 * d) * z**2 + 10 * (6 - d) * z + 9 * d) / (2 * cubic)
    printed_q = (d - 3) * ((d - 4) * z - d - 4) / (2 * cubic)
    assert sp.cancel(p - printed_p) == 0
    assert sp.cancel(q - printed_q) == 0


def test_sunrise_exponents() -> None:
    """The local exponents of the system from feynkit.deq at t = 0, -1, -9 and infinity, at
    D = 37/10, against the residues of Wei22 Eq. (6.87) exactly (the given matrix has simple
    poles there), and against the indicial roots of Laporta and Remiddi's Eq. (2.9) modulo
    the integers, together with the tadpole's 0."""
    dim = sp.Rational(37, 10)
    system, _ = _sunrise_system(dim)
    found = {str(r.place): r for r in local_analysis(system, T)}
    assert set(found) == {"t", "t + 1", "t + 9", "oo"}
    a0, a1, a9 = _weinzierl_sunrise(dim)
    # dY/dt = M Y with M = -A: residue -A_k at t = -k; at infinity, in x = 1/t, A0 + A1 + A9.
    residues = {"t": -a0, "t + 1": -a1, "t + 9": -a9, "oo": a0 + a1 + a9}
    exact = {place: list(m.eigenvals(multiple=True)) for place, m in residues.items()}
    z = sp.Symbol("z")
    cubic = z * (z + 1) * (z + 9)
    p = ((12 - 3 * dim) * z**2 + 10 * (6 - dim) * z + 9 * dim) / (2 * cubic)
    q = (dim - 3) * ((dim - 4) * z - dim - 4) / (2 * cubic)
    r = sp.Symbol("r")
    for place, values in exact.items():
        result = found[place]
        assert result.regular and result.split
        assert sorted(result.exponent_list()) == sorted(sp.Rational(v) for v in values)
        if place == "oo":
            p_inf, q_inf = sp.limit(z * p, z, sp.oo), sp.limit(z**2 * q, z, sp.oo)
            roots = [-x for x in sp.solve(r * (r - 1) + p_inf * r + q_inf, r)]
        else:
            z0 = -int(place.split("+")[1]) if "+" in place else 0
            p0 = sp.limit((z - z0) * p, z, z0)
            roots = sp.solve(r * (r - 1) + p0 * r, r)
        modulo = sorted(sp.Rational(x) % 1 for x in [0, *roots])
        assert result.exponents_mod_one() == [Fraction(int(x.p), int(x.q)) for x in modulo]


# ---------------------------------------------------------------------------
# A triangle with two external invariants
# ---------------------------------------------------------------------------


def triangle_two() -> IntegralFamily:
    """Equal masses msq; p1^2 = 0, p2^2 = q2sq, p3^2 = q3sq."""
    edges = [
        Edge(idx=e, v1=a, v2=b, is_internal=True, mass=sp.sqrt(MSQ))
        for e, (a, b) in enumerate([(1, 2), (2, 3), (3, 1)], 1)
    ]
    edges += [Edge(idx=4 + j, v1=v, v2=4 + j, is_internal=False) for j, v in enumerate((1, 2, 3))]
    products = {(1, 2): (P3 - P2) / 2, (1, 3): (P2 - P3) / 2, (2, 3): -(P2 + P3) / 2}
    graph = Graph(internal_vertices=3, external_legs=3, edges=edges)
    return IntegralFamily.from_integral(FeynmanIntegral(graph, momentum_products=products))


def _triangle_system() -> tuple[IntegralFamily, tuple[tuple[int, ...], ...], Reductions]:
    family = triangle_two()
    masters = read_masters(DATA / "triangle", "triangle")
    job = kira_job(family, name="triangle", integrals=system_integrals(family, masters))
    return family, masters, kira_reductions(family, job, DATA / "triangle")


def test_triangle_inputs_are_the_stored_run() -> None:
    family, masters, _ = _triangle_system()
    assert masters == ((0, 0, 1), (0, 1, 1), (1, 1, 0), (1, 1, 1))
    job = kira_job(family, name="triangle", integrals=system_integrals(family, masters))
    for path, text in job.files().items():
        assert (DATA / "triangle" / path).read_text() == text


def test_triangle_integrability() -> None:
    """d_x M^y - d_y M^x + [M^y, M^x] = 0 for every pair of invariants, exactly at one
    rational point with the dimension kept as a symbol (Wei22 Eq. (6.57), p. 169, for A = -M)."""
    family, masters, reductions = _triangle_system()
    invariants = family_invariants(family)
    assert invariants == (MSQ, P2, P3)
    matrices = {x: connection_matrix(family, masters, reductions, x) for x in invariants}
    point = {MSQ: sp.Rational(2), P2: sp.Rational(1, 3), P3: sp.Rational(7, 5)}
    for i, x in enumerate(invariants):
        for y in invariants[i + 1 :]:
            mx, my = matrices[x], matrices[y]
            curvature = my.diff(x) - mx.diff(y) + my * mx - mx * my
            assert curvature.subs(point).applyfunc(sp.cancel) == sp.zeros(4, 4)
    # A wrong sign of the commutator is not zero: the check has power.
    wrong = (
        matrices[P3].diff(P2)
        - matrices[P2].diff(P3)
        - (matrices[P3] * matrices[P2] - matrices[P2] * matrices[P3])
    )
    assert wrong.subs(point).applyfunc(sp.cancel) != sp.zeros(4, 4)


def test_triangle_homogeneity_and_line() -> None:
    """sum_x x M^x = diag(D/2 - |m_i|) (Wei22 Eq. (6.51), p. 168), and the system on a line
    that is not a coordinate axis is sum_x v_x M^x on that line."""
    family, masters, reductions = _triangle_system()
    total = sp.zeros(4, 4)
    matrices = {
        x: connection_matrix(family, masters, reductions, x) for x in family_invariants(family)
    }
    for x, m in matrices.items():
        total += x * m
    assert (total - sp.diag(*[D / 2 - sum(m) for m in masters])).applyfunc(sp.cancel) == sp.zeros(
        4, 4
    )
    base: dict[object, int | Fraction] = {MSQ: 1, P2: Fraction(1, 2), P3: -3}
    direction = {P2: 1, P3: 2}
    dim = Fraction(37, 10)
    system = line_system(family, masters, reductions, base, direction, dimension=dim)
    on_line = {MSQ: 1, P2: sp.Rational(1, 2) + T, P3: -3 + 2 * T, D: sp.Rational(37, 10)}
    expected = (matrices[P2] + 2 * matrices[P3]).subs(on_line)
    assert (system - expected).applyfunc(sp.cancel) == sp.zeros(4, 4)
    results = local_analysis(system, T)
    assert all(r.regular for r in results)


def test_guide_example_prints_what_the_guide_says(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path(__file__).resolve().parents[1]
    guide = (root / "docs" / "guide.md").read_text(encoding="utf-8")
    section = guide.split("\n## Differential equations of a family\n", 1)[1].split("\n## ", 1)[0]
    code = section.split("```python\n", 1)[1].split("```", 1)[0]
    expected = section.split("prints\n\n```\n", 1)[1].split("```", 1)[0]
    monkeypatch.chdir(root)
    exec(compile(code, "docs/guide.md", "exec"), {})
    assert capsys.readouterr().out == expected


def test_read_reductions_bounds(tmp_path: Path) -> None:
    """Inputs that would hang the reader or escape the parser's errors are rejected first."""
    from feynkit.exporters import kira

    root = tmp_path / "results" / "f"
    root.mkdir(parents=True)
    cases = {
        "id f(1,1) = + f(1,0)*(3^99999999);\n": "an exponent above 64",
        "id f(1,1) = + f(1,0)*(2^999999999);\n": "an exponent above 64",
        "id f(1,1) = + f(1,0)*((d+1)^65);\n": "an exponent above 64",
        "id f(1,1) = + f(1,0)*(2^" + "9" * 5000 + ");\n": "more than 4000 digits",
        "id f(1,1) = + f(1,0)*(" + "(" * 5000 + "d" + ")" * 5000 + ");\n": "deeper than 100",
        "id f(1,1) = + f(1,0)*(" + "-" * 5000 + "d);\n": "deeper than 100",
        "id f(1,1) = + f(1,0)*(" + "num(" * 120 + "d" + ")" * 120 + ");\n": "deeper than 100",
        "id f(1,1) = + f(1,0)*(" + "1" * 10000 + ");\n": "more than 4000 digits",
        "id f(1," + "1" * 10000 + ") = + f(1,0)*(1);\n": "line 1: an index has more",
        "id f(1,1) =\n + f(1," + "1" * 10000 + ")*(1);\n": "line 2: an index has more",
    }
    for text, message in cases.items():
        (root / "kira_integrals.inc").write_text(text)
        with pytest.raises(ValidationError, match=message):
            read_reductions(tmp_path, "f", [])
    # At the bounds the reader accepts.
    (root / "kira_integrals.inc").write_text(
        "id f(1,1) = + f(1,0)*(" + "(" * 99 + "d^64" + ")" * 99 + ");\n"
    )
    assert read_reductions(tmp_path, "f", []) == {(1, 1): {(1, 0): sp.Symbol("d") ** 64}}
    assert kira.MAX_EXPONENT == 64 and kira.MAX_DEPTH == 100 and kira.MAX_DIGITS == 4000


@pytest.mark.parametrize("name", ["../../outside", "a/b", "", "1f", "f\n", ".."])
def test_read_reductions_rejects_a_name_that_is_not_a_word(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValidationError, match="family name"):
        read_reductions(tmp_path, name, [])
