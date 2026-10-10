"""Tests for feynkit.strata.singular_strata and singular_strata_from_polynomial.

Oracles are hand examples in smooth charts, where beta is the signed sum over the subsets I of
the normal coordinates of chi~ of the Milnor fibre of g restricted to y_I = 0 (see
:class:`feynkit.milnor.TorusCutMilnorNumber`):
- a node u v times a unit, times a free line, has Milnor fibre C^* times a ball, so chi~ = -1;
- u^2 times a unit has a Milnor fibre of two sheets, so chi~ = 1;
- u^2 w, with w a coordinate, has Milnor fibre {u^2 w = eps}, which is C^*, so chi~ = -1;
- h^2 for a smooth h has chi~ = 1, and for h a quadric cone in three variables at its vertex the
  fibre is two spheres, chi~ = 3.
Where a point is the only difference, the value there is compared with
torus_cut_milnor_number called directly in the chart of the stratum.
"""

from __future__ import annotations

import dataclasses
import itertools
import random
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import pytest
import sympy as sp

from feynkit import FeynmanIntegral
from feynkit import strata as strata_module
from feynkit.core.exceptions import ComputationError, ValidationError
from feynkit.landau import _singular_binary
from feynkit.milnor import TorusCutMilnorNumber, torus_cut_milnor_number
from feynkit.polytope import polytope_data
from feynkit.strata import StrataAnalysis, Stratum, singular_strata, singular_strata_from_polynomial
from feynkit.toric import NormalCone, normal_cone, orbit_chart, smooth_subdivision

requires_singular = pytest.mark.skipif(_singular_binary() is None, reason="Singular not installed")

X1, X2, X3 = sp.symbols("x1 x2 x3")


def points_of(g: sp.Expr, variables: list[sp.Symbol]) -> tuple[tuple[int, ...], ...]:
    return polytope_data(sorted(sp.Poly(sp.expand(g), *variables).monoms())).points


def top_face(g: sp.Expr, variables: list[sp.Symbol]) -> list[int]:
    return list(range(len(points_of(g, variables))))


def analyse(
    g: sp.Expr,
    variables: list[sp.Symbol],
    face: Callable[[tuple[int, ...]], bool] | None = None,
    **kw: Any,
) -> StrataAnalysis:
    """The strata of the face of the points where ``face`` holds, the top face by default."""
    g = sp.expand(g)
    points = points_of(g, variables)
    indices = [i for i, p in enumerate(points) if face is None or face(p)]
    return singular_strata_from_polynomial(g, variables, faces=[indices], timeout=60, **kw)


def point_of(stratum: Stratum) -> list[Fraction]:
    """The coordinates of a stratum that is one rational point."""
    t = sorted(set().union(*(g.free_symbols for g in stratum.generators)), key=str)
    solution = sp.solve(list(stratum.generators), t, dict=True)[0]
    return [Fraction(int(solution[x].p), int(solution[x].q)) for x in t]


def by_dimension(analysis: StrataAnalysis) -> dict[int, list[Stratum]]:
    out: dict[int, list[Stratum]] = {}
    for s in analysis.strata:
        assert s.dimension is not None
        out.setdefault(s.dimension, []).append(s)
    return out


# --- hand examples in smooth charts --------------------------------------------------------


@requires_singular
def test_normal_crossing_curves_and_their_triple_point() -> None:
    """G = (x - 1)(y - 1)(1 + z): the singular locus of the top face is three lines through
    (1, 1, -1), reducible. Along a line the germ is a node times a unit times a line, so beta = -1
    and mu^T = (-1)^(3-1) beta = -1. At the common point G = u v w with a unit 1, whose fibre is
    (C^*)^2, chi~ = -1, so mu^T = -1 there too. The point lies on three lines, so it is a stratum
    of its own."""
    g = (X1 - 1) * (X2 - 1) * (1 + X3)
    a = analyse(g, [X1, X2, X3])
    assert a.complete and a.failures == ()
    assert a.primes
    pieces = by_dimension(a)
    lines, points = pieces[1], pieces[0]
    assert len(lines) == 3 and len(points) == 1
    assert [s.mu_t for s in lines] == [-1, -1, -1]
    assert all(len(s.removed) == 1 for s in lines)
    assert points[0].mu_t == -1 and point_of(points[0]) == [1, 1, -1]
    assert all(s.reason is None and s.chart is not None and s.euler is None for s in a.strata)
    assert a.seed == 0


@requires_singular
def test_a_surface_stratum() -> None:
    """G = (x - 1)^2 (y + z + 1): the top face is singular along the plane x = 1, where the germ is
    u^2 times a unit, chi~ = 1 and mu^T = (-1)^(3-1) 1 = 1. Along the curve u = 0, w = 0 it is
    u^2 w, chi~ = -1."""
    g = (X1 - 1) ** 2 * (X2 + X3 + 1)
    a = analyse(g, [X1, X2, X3])
    assert a.complete
    pieces = by_dimension(a)
    surface, curve = pieces[2][0], pieces[1][0]
    assert (surface.mu_t, curve.mu_t) == (1, -1)
    assert surface.degree == 1 and len(surface.removed) == 1
    assert curve.removed == ()


@requires_singular
def test_a_curve_whose_value_jumps_at_a_point() -> None:
    """G = u^2 - v^2 (v + w^2) with u = x - 1, v = y - 1, w = z - 1: the singular locus u = v = 0
    is a line, transversally a node, so mu^T = -1 along it, except at w = 0, where the value jumps.
    The value at the point is that of torus_cut_milnor_number, called directly there."""
    g = (X1 - 1) ** 2 - (X2 - 1) ** 2 * ((X2 - 1) + (X3 - 1) ** 2)
    a = analyse(g, [X1, X2, X3])
    assert a.complete
    pieces = by_dimension(a)
    curve, point = pieces[1][0], pieces[0][0]
    assert curve.mu_t == -1 and point.mu_t != -1 and point.removed == ()
    assert curve.removed == (point.generators,)
    sp_g = sp.expand(g)
    face = [tuple(m) for m in points_of(sp_g, [X1, X2, X3])]
    direct = torus_cut_milnor_number(
        sp_g, [X1, X2, X3], face, point_of(point), chart=point.chart, timeout=60
    )
    assert direct.reason is None and direct.value == point.mu_t


@requires_singular
def test_the_extended_candidates_separate_jumps_on_a_larger_critical_component() -> None:
    """G = h^2 (1 + x1) with h = (x1 - 1) x3 - (x2 - 2)^2, on the facet x3 = 0, where the chart has
    one normal coordinate y = x3 and g_F = (x2 - 2)^4 (1 + x1).

    Its singular locus is the curve A = {x2 = 2}, which lies in the critical locus of g, the
    surface h = 0 (a quadric cone with vertex (1, 2, 0) on A). Along A, h is smooth and g is
    h^2 times a unit: the term for I = {} is chi~ = 1, and the term for I = {y}, g_F, is
    (x2 - 2)^4 times a unit, four sheets, chi~ = 3, so beta = -2 and mu^T = (-1)^2 (-2) = -2. At the
    vertex of the cone the first term is two spheres, chi~ = 3, so beta = 0. At x1 = -1 the factor
    1 + x1 vanishes, g is a node times a unit in both terms, chi~ = -1, beta = 0. The pair (A, {})
    is of the kind where A lies in a larger component of the critical locus, and the jump at the
    vertex is on A meet Sing C.
    """
    g = (((X1 - 1) * X3 - (X2 - 2) ** 2) ** 2) * (1 + X1)
    pairs: list[tuple[str, list[str]]] = []
    original = strata_module._Face.pair

    def spy(self: Any, member: Any, subset: tuple[int, ...], flag: int) -> Any:
        found = original(self, member, subset, flag)
        pairs.append((found[1], found[0]))
        return found

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(strata_module._Face, "pair", spy)
        a = analyse(g, [X1, X2, X3], lambda p: p[2] == 0)
    assert a.complete and a.failures == ()
    pieces = by_dimension(a)
    curve, points = pieces[1][0], pieces[0]
    assert curve.mu_t == -2 and len(curve.removed) == 2
    assert sorted(point_of(p)[0] for p in points) == [-1, 1] and [p.mu_t for p in points] == [0, 0]
    assert "E" in {kind for kind, _ in pairs}


@requires_singular
def test_the_condition_fails_where_the_critical_component_is_singular_along_the_member() -> None:
    """G = ((x - 1)^2 - (y - 1)^3)^2 (1 + z) has the line x = y = 1 in its singular locus, and in
    the critical locus of g a component, the cuspidal cylinder h = 0, which is singular along that
    line. The condition fails there, so complete is False and the pair is listed."""
    g = (((X1 - 1) ** 2 - (X2 - 1) ** 3) ** 2) * (1 + X3)
    a = analyse(g, [X1, X2, X3])
    assert not a.complete
    reasons = [f.reason for f in a.failures]
    assert any("singular locus of a component" in r for r in reasons)
    failing = [f for f in a.failures if f.dimension == 1]
    assert failing and failing[0].coordinates == () and failing[0].face == tuple(range(34))
    assert set(map(str, failing[0].generators)) == {"t1 - 1", "t2 - 1"}


# --- points over a number field -------------------------------------------------------------


@requires_singular
@pytest.mark.parametrize(
    ("irrational", "rational", "degree"),
    [
        ((X1**2 - 2) ** 2 * (X1 + 1), (X1**2 - 1) ** 2 * (X1 + 3), 2),
        ((X1**3 - 2) ** 2 * (X1 + 1), (X1**3 - 1) ** 2 * (X1 + 3), 3),
        ((X1**2 + 1) ** 2 * (X1 + 2), (X1**2 - 1) ** 2 * (X1 + 3), 2),
    ],
    ids=["sqrt2", "cbrt2", "i"],
)
def test_conjugate_points_are_decided_over_their_number_field(
    irrational: sp.Expr, rational: sp.Expr, degree: int
) -> None:
    """G = h^2 (x + 1) with h irreducible: the double roots are conjugate points, one member of
    that degree, an A_1 point of a function of one variable. beta comes from one root over Q(a),
    twice; it is that of the same polynomial with rational roots."""
    a = analyse(irrational, [X1])
    (stratum,) = a.strata
    assert stratum.degree == degree and stratum.dimension == 0
    assert stratum.reason is None and a.complete
    want = analyse(rational, [X1])
    assert [t.mu_t for t in want.strata] == [stratum.mu_t] * len(want.strata)
    assert stratum.mu_t == 1
    assert a.primes and all(p < 2**29 for p in a.primes)


@requires_singular
def test_a_curve_without_rational_points_is_decided_at_two_points_over_number_fields() -> None:
    """G = h^2, h = x^2 + x + y^2 + y + 1, which has no real point, so no rational point: the
    singular locus of the top face is the curve V(h), and the points off the smaller members
    (the conjugate pairs where it meets the lines x^2 + x + 1 = 0, ...) are algebraic. Its value
    is that of the double line (x + y - 1)^2."""
    h = X1**2 + X1 + X2**2 + X2 + 1
    a = analyse(h**2, [X1, X2])
    curves = by_dimension(a)[1]
    assert len(curves) == 1 and curves[0].reason is None
    want = by_dimension(analyse((X1 + X2 - 1) ** 2, [X1, X2]))[1]
    assert curves[0].mu_t == want[0].mu_t == -1
    assert a.complete
    assert all(s.mu_t == 0 for s in a.strata if s.dimension == 0)


@requires_singular
def test_a_member_with_too_few_points_is_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def none_found(self: Any, comp: Any, avoid: Any, want: int) -> list:
        return []

    monkeypatch.setattr(strata_module._Face, "points", none_found)
    a = analyse((X1 - 1) ** 2 * (X2 + 2), [X1, X2])
    assert not a.complete
    assert all("points off the smaller members" in (s.reason or "") for s in a.strata)


# --- the subdivision path --------------------------------------------------------------------


@pytest.fixture
def subdivision_path(monkeypatch: pytest.MonkeyPatch) -> None:
    """Send faces with a simplicial non-smooth cone through the subdivision, not the finite
    quotient chart, so that the tests of the subdivision path still reach it."""
    monkeypatch.setattr(strata_module, "_QUOTIENT_CHART", False)


def edge_of(g: sp.Expr, variables: list[sp.Symbol], direction: int) -> tuple:
    """The data, the terms and the key of the edge of the Newton polytope of g with the most
    points along the given axis."""
    poly = sp.Poly(sp.expand(g), *variables)
    terms = {m: Fraction(int(c)) for m, c in poly.terms()}
    data = polytope_data(sorted(terms))
    key = next(
        tuple(idx)
        for dim, idx in data.faces
        if dim == 1
        and len(idx) > 2
        and all(
            not any(data.points[i][a] for a in range(len(variables)) if a != direction) for i in idx
        )
    )
    return data, terms, key


@requires_singular
def test_blow_ups_of_a_smooth_cone_reproduce_the_direct_value() -> None:
    """G = (x - 1)^2 + y^2 + z^3 + y z on the edge along the x axis, a smooth cone C^2 x C^*.
    Subdividing the cone by one and by two stellar subdivisions (blow-ups of the origin of C^2)
    moves the point q = 1 to the fibres of the blow-up, and the sum over the orbits above q
    and the integral over the exceptional curve return the value computed in the chart of the
    face: beta = 5 (the terms 1, -2, -1, 1 of the four restrictions)."""
    x, y, z = sp.symbols("x y z")
    g = (x - 1) ** 2 + y**2 + z**3 + y * z
    data, terms, key = edge_of(g, [x, y, z], 0)
    base = normal_cone(data, key)
    assert base.smooth and len(base.rays) == 2
    chart = orbit_chart(data, key)
    exps = [data.points[i] for i in key]
    direct = torus_cut_milnor_number(g, [x, y, z], exps, [1], chart=chart)
    assert direct.beta == 5

    u, v = base.rays
    w = tuple(a + b for a, b in zip(u, v, strict=True))
    w2 = tuple(a + b for a, b in zip(u, w, strict=True))

    def cone(*rays: tuple[int, ...]) -> NormalCone:
        return NormalCone(key, rays, True, True, base.lattice_dimension)

    for pieces in (
        [base],
        [cone(u, w), cone(w, v)],
        [cone(u, w2), cone(w2, w), cone(w, v)],
    ):
        cover = strata_module._Cover(data, key, base, terms, 0, 60, pieces=pieces)
        beta, primes = strata_module._pushed_forward_beta(
            cover, [Fraction(1)], seed=0, timeout=60, singular=_singular_binary()  # type: ignore[arg-type]
        )
        assert beta == direct.beta
        assert primes and all(p < 2**29 for p in primes)


@requires_singular
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_seeds_subdivide_a_non_smooth_edge_to_the_same_value(
    seed: int, subdivision_path: None
) -> None:
    """G = (x - 1)^2 + z + y^2/z + y in three variables has the edge along the x axis, whose
    normal cone is spanned by (0, 1, 0) and (0, 1, 2) in the chart, so it is not smooth: the
    lattice index of the chart is 2. The face polynomial (x - 1)^2 is singular at x = 1. Each
    seed gives other subdivisions, and the two points of the member (one point, computed twice)
    use two of them: the value is 2 for all."""
    x, y, z = sp.symbols("x y z")
    g = (x - 1) ** 2 + z + y**2 / z + y
    a = singular_strata_from_polynomial(g, [x, y, z], timeout=60, seed=seed)
    (stratum,) = a.strata
    assert stratum.reason is None
    assert (stratum.dimension, stratum.degree, stratum.mu_t) == (0, 1, 2)
    assert stratum.method == "subdivision"
    assert [str(e) for e in stratum.generators] == ["t1 - 1"]
    assert a.complete and len(a.subdivided) == 1
    assert a.primes and all(p < 2**29 for p in a.primes)


@requires_singular
@pytest.mark.parametrize("seed", [0, 1])
def test_a_curve_of_singular_points_on_a_non_smooth_two_face(
    seed: int, subdivision_path: None
) -> None:
    """G = (x + y - 1)^2 + z + w + z^2/w. The face on the exponents of x and y is a polygon with
    the cone spanned by (0, 0, 1, 0) and (0, 0, 1, 2) in the chart, which is not smooth. Its
    polynomial has a double line x + y = 1 of singular points in the orbit. Through the
    subdivision the line is decided, from the candidates of the corner charts and of the fibres
    of the orbits, with mu^T = -2, the value of the quotient chart; nothing fails."""
    x, y, z, w = sp.symbols("x y z w")
    g = sp.expand((x + y - 1) ** 2 + z + w + z**2 / w)
    # The exponents of x, y with z = 0 and w = 1 (g * w shifts the exponent of w by one).
    points = points_of(g * w, [x, y, z, w])
    indices = [i for i, p in enumerate(points) if p[2] == 0 and p[3] == 1]
    assert len(indices) == 6
    a = singular_strata_from_polynomial(g, [x, y, z, w], faces=[indices], timeout=120, seed=seed)
    (curve,) = by_dimension(a)[1]
    assert curve.reason is None and curve.mu_t == -2 and curve.method == "subdivision"
    assert a.complete and a.failures == () and a.subdivided == (tuple(indices),)


@requires_singular
def test_a_jump_inside_the_exceptional_fibre_is_found_by_the_fibre_candidates(
    subdivision_path: None,
) -> None:
    """G = (1 + x + y)^2 + z (1 + x w + w^2), face z = w = 0 with the non-smooth cone spanned by
    (0, 1) and (2, -1). Over the line 1 + x + y = 0 the interior ray contributes the number of
    distinct roots w of 1 + x w + w^2, which is 2 except at x = +-2. A corner chart does not see
    that jump; the fibre of the orbit of the interior ray does. Through the subdivision the
    line is mu^T = -2 and the points x = +-2 have mu^T = -1, and beta differs between the
    points (0, -1) and (2, -3) of the line (2 and 1)."""
    x, y, z, w = sp.symbols("x y z w")
    variables = [x, y, z, w]
    g = sp.expand((1 + x + y) ** 2 + z * (1 + x * w + w**2))
    data = polytope_data(sorted(sp.Poly(g, *variables).monoms()))
    key = next(
        tuple(idx)
        for dim, idx in data.faces
        if dim == 2 and all(data.points[i][2] == 0 and data.points[i][3] == 0 for i in idx)
    )
    a = singular_strata_from_polynomial(g, variables, faces=[list(key)], timeout=60)
    assert a.complete and a.failures == ()
    assert sorted((s.dimension, s.mu_t) for s in a.strata) == [(0, -1), (0, -1), (1, -2)]
    assert sorted(
        tuple(sorted(str(e) for e in s.generators)) for s in a.strata if not s.dimension
    ) == [("t1 + 2", "t2 - 1"), ("t1 - 2", "t2 + 3")]
    terms = {m: Fraction(int(c)) for m, c in sp.Poly(g, *variables).terms()}
    cover = strata_module._Cover(data, key, normal_cone(data, key), terms, 0, 60)
    singular = _singular_binary()
    betas = [
        strata_module._pushed_forward_beta(
            cover, [Fraction(c) for c in q], seed=0, timeout=60, singular=singular  # type: ignore[arg-type]
        )[0]
        for q in ((0, -1), (2, -3))
    ]
    assert betas == [2, 1]


@requires_singular
@pytest.mark.parametrize("seed", [0, 1])
def test_a_cone_that_is_not_simplicial_is_decided_through_the_fibre_candidates(seed: int) -> None:
    """G = (1 + x + y)^2 + z (1 + w + v + x w v): the face of x and y has a cone over a square, with
    no quotient chart. Each triangulation of it is unimodular, and the layer 1 + w + v + x w v
    of the exceptional fibre splits into two lines at x = 1, so beta jumps at (1, -2) and there
    only. The line is decided with mu^T = -2 and the point with -1, for two subdivisions, and
    the answer is complete."""
    x, y, z, w, v = sp.symbols("x y z w v")
    variables = [x, y, z, w, v]
    g = sp.expand((1 + x + y) ** 2 + z * (1 + w + v + x * w * v))
    face = orbit_face(g, variables, [z, w, v])
    data = polytope_data(sorted(sp.Poly(g, *variables).monoms()))
    assert not normal_cone(data, face).simplicial
    a = singular_strata_from_polynomial(g, variables, faces=[face], timeout=120, seed=seed)
    assert sorted(summary(a), key=repr) == sorted(
        [
            (1, ["t1 + t2 + 1"], [["t1 - 1", "t2 + 2"]], -2),
            (0, ["t1 - 1", "t2 + 2"], [], -1),
        ],
        key=repr,
    )
    assert {s.method for s in a.strata} == {"subdivision"}
    assert a.complete and a.failures == () and len(a.subdivided) == 1


@pytest.mark.slow
@requires_singular
def test_the_fibre_candidates_of_the_conic_example_are_its_two_jump_points() -> None:
    """G = (1 + x + y)^2 + z (1 + w + v + w^2 + 2 x w v + v^2), a conic in a two-dimensional
    exceptional fibre, singular at x = -1/2 and two parallel lines at x = 1. The cone is
    simplicial and has the quotient chart, so the fibre candidates are forced on: the
    intersection of two independent draws, with the singular locus of the line (none), is
    exactly the points (-1/2, -1/2) and (1, -2)."""
    x, y, z, w, v = sp.symbols("x y z w v")
    variables = [x, y, z, w, v]
    g = sp.expand((1 + x + y) ** 2 + z * (1 + w + v + w**2 + 2 * x * w * v + v**2))
    data = polytope_data(sorted(sp.Poly(g, *variables).monoms()))
    face = tuple(orbit_face(g, variables, [z, w, v]))
    terms = {m: Fraction(int(c)) for m, c in sp.Poly(g, *variables).terms()}
    singular = _singular_binary()
    assert singular is not None
    cover = strata_module._Cover(data, face, normal_cone(data, face), terms, 0, 120)
    fibres = cover.fibres(seed=0, timeout=120, singular=singular)
    assert len(fibres) == 4
    names = sp.symbols("t1 t2")
    for seed in (0, 1):
        found = strata_module._fibre_candidates(
            fibres, 2, "t1+t2+1", 1, label="conic", seed=seed, singular=singular, timeout=120
        )
        points = set()
        for ideal in found:
            (solution,) = sp.solve([sp.sympify(e) for e in ideal.split(",")], names, dict=True)
            points.add(tuple(solution[n] for n in names))
        assert points == {(sp.Rational(-1, 2), sp.Rational(-1, 2)), (1, -2)}


@requires_singular
def test_a_failure_of_the_condition_in_an_orbit_leaves_beta_undecided(
    subdivision_path: None,
) -> None:
    """G = ((x - 1)^2 - (y - 1)^3)^2 + z + w + z^2/w on the face of x and y, which has a
    non-smooth cone. In the orbits of the subdivision the cuspidal cylinder is singular along
    the line x = y = 1, so the condition fails there and the point (1, 1) has no value."""
    x, y, z, w = sp.symbols("x y z w")
    g = sp.expand((((x - 1) ** 2 - (y - 1) ** 3) ** 2) + z + w + z**2 / w)
    points = points_of(g * w, [x, y, z, w])
    indices = [i for i, p in enumerate(points) if p[2] == 0 and p[3] == 1]
    a = singular_strata_from_polynomial(g, [x, y, z, w], faces=[indices], timeout=120)
    (origin,) = [
        s
        for s in a.strata
        if s.dimension == 0 and {str(e) for e in s.generators} == {"t1 - 1", "t2 - 1"}
    ]
    assert origin.mu_t is None
    assert "failed in the orbit" in (origin.reason or "")
    assert not a.complete and a.failures
    assert all("in the orbit of the subdivision with rays [(" in f.reason for f in a.failures)


@requires_singular
@pytest.mark.parametrize("name", ["a", "x1"])
def test_a_variable_named_like_the_field_generator_is_allowed(name: str) -> None:
    """A member with a point over a number field must work whatever the variable is called."""
    v = sp.Symbol(name)
    g = sp.expand((v**2 - 2) ** 2 * (v + 1))
    a = analyse(g, [v])
    assert a.complete
    assert sorted((s.dimension, s.degree, s.mu_t) for s in a.strata) == [(0, 2, 1)]


@requires_singular
def test_a_smooth_face_uses_its_chart_and_keeps_complete() -> None:
    a = analyse((X1 - 1) * (X2 - 1) * (1 + X3), [X1, X2, X3])
    assert a.strata and all(s.method == "smooth chart" for s in a.strata)
    assert a.complete and a.subdivided == ()


@requires_singular
def test_a_non_smooth_face_with_a_smooth_polynomial_has_no_pieces_and_is_complete() -> None:
    x, y, z = sp.symbols("x y z")
    g = x + 3 * x**2 + z + y**2 / z + y
    a = singular_strata_from_polynomial(g, [x, y, z], timeout=60)
    assert a.strata == () and a.complete and a.subdivided == ()


@requires_singular
def test_a_subdivision_past_its_limit_is_a_reason(
    monkeypatch: pytest.MonkeyPatch, subdivision_path: None
) -> None:
    real = strata_module.smooth_subdivision

    def hurried(cone: NormalCone, *, seed: int = 0, timeout: float | None = None) -> Any:
        return real(cone, seed=seed, timeout=1e-9)

    monkeypatch.setattr(strata_module, "smooth_subdivision", hurried)
    x, y, z = sp.symbols("x y z")
    a = singular_strata_from_polynomial((x - 1) ** 2 + z + y**2 / z + y, [x, y, z], timeout=60)
    (stratum,) = a.strata
    assert stratum.mu_t is None and not a.complete
    assert "subdivision passed timeout" in (stratum.reason or "")


@requires_singular
def test_a_point_over_a_number_field_on_a_subdivided_face_is_a_reason(
    subdivision_path: None,
) -> None:
    x, y, z = sp.symbols("x y z")
    g = (x**2 - x - 1) ** 2 + z + y**2 / z + y
    a = singular_strata_from_polynomial(g, [x, y, z], timeout=60)
    (stratum,) = a.strata
    assert stratum.mu_t is None and stratum.degree == 2
    assert "number field" in (stratum.reason or "") and not a.complete


# --- undecided paths -----------------------------------------------------------------------


@requires_singular
def test_an_undecided_beta_becomes_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def undecided(*args: Any, **kwargs: Any) -> TorusCutMilnorNumber:
        return TorusCutMilnorNumber(
            None, None, "smooth chart", (), None, "restriction to y_i = 0 for i in []: timed out"
        )

    monkeypatch.setattr(strata_module, "torus_cut_milnor_number", undecided)
    a = analyse((X1 - 1) * (X2 - 1) * (1 + X3), [X1, X2, X3])
    assert not a.complete
    assert a.strata and all(s.mu_t is None and s.reason for s in a.strata)
    assert all("timed out" in (s.reason or "") for s in a.strata)


@requires_singular
def test_two_points_that_disagree_are_undecided(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = itertools.count()

    def moving(*args: Any, **kwargs: Any) -> TorusCutMilnorNumber:
        n = next(counter)
        return TorusCutMilnorNumber(n, n, "smooth chart", (), 536870909, None)

    monkeypatch.setattr(strata_module, "torus_cut_milnor_number", moving)
    a = analyse((X1 - 1) ** 2 * (X2 + X3 + 1), [X1, X2, X3])
    assert not a.complete
    surface = by_dimension(a)[2][0]
    assert surface.mu_t is None and "differs" in (surface.reason or "")


@requires_singular
def test_a_candidate_computation_that_times_out_is_undecided(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def slow(self: Any, member: Any, subset: tuple[int, ...], flag: int) -> Any:
        raise ComputationError("undecided: Singular ran past timeout=1 s")

    monkeypatch.setattr(strata_module._Face, "pair", slow)
    a = analyse((X1 - 1) * (X2 - 1) * (1 + X3), [X1, X2, X3])
    assert not a.complete
    lines = by_dimension(a)[1]
    assert all(s.mu_t is None and "ran past timeout" in (s.reason or "") for s in lines)


@requires_singular
def test_a_failing_singular_run_on_a_face_is_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    def failing(*args: Any, **kwargs: Any) -> Any:
        raise ComputationError("undecided: Singular ran past timeout=1 s")

    monkeypatch.setattr(strata_module._Face, "singular_locus", failing)
    a = analyse((X1 - 1) * (X2 - 1) * (1 + X3), [X1, X2, X3])
    (stratum,) = a.strata
    assert stratum.dimension is None and stratum.reason == "Singular ran past timeout=1 s"
    assert not a.complete


# --- Feynman integrals ----------------------------------------------------------------------


@requires_singular
def test_a_generic_point_of_a_massive_bubble_has_no_strata() -> None:
    """At a generic point no face polynomial is singular in its orbit (Kouchnirenko), so the
    analysis is empty and complete."""
    fi = FeynmanIntegral.from_cnickel("11e|e|:nn")
    symbols = {s.name: s for s in fi.symanzik.g.free_symbols if s.name in ("m_1", "m_2", "s")}
    a = singular_strata(fi, {symbols["m_1"] ** 2: 1, symbols["m_2"] ** 2: 4, symbols["s"]: 7})
    assert a.strata == () and a.failures == () and a.complete
    assert len(a.points) == len(fi.newton_polytope.points)


def test_kinematic_constraints_are_refused() -> None:
    s = sp.Symbol("s", real=True)
    fi = FeynmanIntegral.from_cnickel("11e|e|:zz", kinematic_constraints=[s - 1])
    with pytest.raises(ValidationError, match="kinematic_constraints"):
        singular_strata(fi, {})


# --- the finite quotient chart -----------------------------------------------------------------


def orbit_face(g: sp.Expr, variables: list[sp.Symbol], fibre: list[sp.Symbol]) -> list[int]:
    """The point indices of the face of the terms free of the fibre variables."""
    points = points_of(g, variables)
    free = [variables.index(v) for v in fibre]
    return [i for i, p in enumerate(points) if all(p[j] == 0 for j in free)]


def summary(a: StrataAnalysis) -> list[tuple[Any, ...]]:
    """(dimension, generators, removed, mu^T) of each piece."""
    return [
        (
            s.dimension,
            sorted(str(e) for e in s.generators),
            sorted(sorted(str(e) for e in r) for r in s.removed),
            s.mu_t,
        )
        for s in a.strata
    ]


_QX, _QY, _QS, _QZ, _QW, _QV = sp.symbols("x y s z w v")

# G, its variables, the variables off the orbit of the face, the pieces: a closure, the generators
# of the closed pieces removed from it, and mu^T on the piece. Each face has a normal cone
# spanned by two or three rays of multiplicity 2, so it is simplicial and not smooth.
_QUOTIENT_EXAMPLES = {
    "review": (
        (1 + _QX + _QY) ** 2 + _QZ * (1 + _QX * _QW + _QW**2),
        [_QX, _QY, _QZ, _QW],
        [_QZ, _QW],
        [
            (1, ["t1 + t2 + 1"], [["t1 + t2 + 1", "t2 - 1"], ["t1 + t2 + 1", "t2 + 3"]], -2),
            (0, ["t1 + t2 + 1", "t2 - 1"], [], -1),
            (0, ["t1 + t2 + 1", "t2 + 3"], [], -1),
        ],
    ),
    "escape": (
        (1 + _QX + _QY) ** 2 + _QZ * (_QW + _QX - 3) * (_QW + 1),
        [_QX, _QY, _QZ, _QW],
        [_QZ, _QW],
        [
            (1, ["t1 + t2 + 1"], [["t1 - 3", "t2 + 4"], ["t1 - 4", "t2 + 5"]], -2),
            (0, ["t1 - 3", "t2 + 4"], [], -1),
            (0, ["t1 - 4", "t2 + 5"], [], -1),
        ],
    ),
    "conic": (
        (1 + _QX + _QY) ** 2 + _QZ * (1 + _QW + _QV + _QW**2 + 2 * _QX * _QW * _QV + _QV**2),
        [_QX, _QY, _QZ, _QW, _QV],
        [_QZ, _QW, _QV],
        [
            (1, ["t1 + t2 + 1"], [["t1 + t2 + 1", "t2 + 2"], ["t1 + t2 + 1", "2*t2 + 1"]], -4),
            (0, ["t1 + t2 + 1", "2*t2 + 1"], [], -3),
            (0, ["t1 + t2 + 1", "t2 + 2"], [], -2),
        ],
    ),
    "surface": (
        (1 + _QX + _QY + _QS) ** 2 + _QZ * (1 + _QX * _QW + _QS * _QW**2),
        [_QX, _QY, _QS, _QZ, _QW],
        [_QZ, _QW],
        [
            (
                2,
                ["t1 + t2 + t3 + 1"],
                [["t1 + t2 + t3 + 1", "t2**2 + 2*t2*t3 + 2*t2 + t3**2 - 2*t3 + 1"]],
                2,
            ),
            (1, ["t1 + t2 + t3 + 1", "t2**2 + 2*t2*t3 + 2*t2 + t3**2 - 2*t3 + 1"], [], 1),
        ],
    ),
}


@requires_singular
@pytest.mark.parametrize("name", list(_QUOTIENT_EXAMPLES))
def test_a_simplicial_non_smooth_cone_is_decided_and_complete_through_the_quotient_chart(
    name: str,
) -> None:
    """G = h^2 + z L with h a hyperplane section: the normal cone of the face of the orbit
    variables is spanned by (0, 1) and (2, -1) (or three rays), of multiplicity 2, so the
    chart is the quotient by a group of order 2. The pieces are the ones found by hand: the
    sum over the roots of L on the hyperplane h = 0, which jumps where two roots meet or
    escape. The positive-dimensional pieces are decided, with no failure of the condition."""
    g, variables, fibre, expected = _QUOTIENT_EXAMPLES[name]
    g = sp.expand(g)
    face = orbit_face(g, variables, fibre)
    cone = normal_cone(polytope_data(sorted(sp.Poly(g, *variables).monoms())), face)
    assert cone.simplicial and not cone.smooth and cone.multiplicity == 2
    a = singular_strata_from_polynomial(g, variables, faces=[face], timeout=120)
    normalised = [
        (dim, sorted(closure), sorted(sorted(r) for r in removed), mu_t)
        for dim, closure, removed, mu_t in expected
    ]
    assert sorted(summary(a), key=repr) == sorted(normalised, key=repr)
    assert {s.method for s in a.strata} == {"quotient chart"}
    assert a.complete and a.failures == () and a.subdivided == ()
    assert all(s.reason is None for s in a.strata)
    assert a.primes and all(p < 2**29 for p in a.primes)


@requires_singular
def test_the_quotient_chart_agrees_with_the_subdivision_at_a_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The edge of (x - 1)^2 + z + y^2/z + y has multiplicity 2, and mu^T = 2 at x = 1 through
    the quotient chart and through the subdivision."""
    x, y, z = sp.symbols("x y z")
    g = (x - 1) ** 2 + z + y**2 / z + y
    (quotient,) = singular_strata_from_polynomial(g, [x, y, z], timeout=60).strata
    monkeypatch.setattr(strata_module, "_QUOTIENT_CHART", False)
    (subdivided,) = singular_strata_from_polynomial(g, [x, y, z], timeout=60).strata
    assert (quotient.mu_t, quotient.method) == (2, "quotient chart")
    assert (subdivided.mu_t, subdivided.method) == (2, "subdivision")


@requires_singular
def test_the_curve_of_singular_points_on_a_non_smooth_two_face_is_decided_by_the_quotient_chart() -> (
    None
):
    """G = (x + y - 1)^2 + z + w + z^2/w, the face of x and y has a cone of multiplicity 2 and a
    double line of singular points. The line is one piece, decided, with the value of the
    subdivision at its points, and nothing is undecided."""
    x, y, z, w = sp.symbols("x y z w")
    g = sp.expand((x + y - 1) ** 2 + z + w + z**2 / w)
    points = points_of(g * w, [x, y, z, w])
    indices = [i for i, p in enumerate(points) if p[2] == 0 and p[3] == 1]
    a = singular_strata_from_polynomial(g, [x, y, z, w], faces=[indices], timeout=120)
    assert a.complete and a.failures == ()
    (curve,) = by_dimension(a)[1]
    assert curve.reason is None and curve.mu_t is not None
    assert curve.method == "quotient chart"


def _decided_by_the_quotient_chart(
    g: sp.Expr, variables: list[sp.Symbol], fibre: list[sp.Symbol], multiplicity: int
) -> StrataAnalysis:
    """The strata of the face of the terms free of the fibre variables, whose normal cone is
    simplicial, not smooth and of the given multiplicity (G is a Laurent polynomial); each piece is decided by the chart.
    """
    g = sp.expand(g)
    exponents = sorted(
        {
            tuple(int(term.as_powers_dict().get(v, 0)) for v in variables)
            for term in sp.Add.make_args(g)
        }
    )
    data = polytope_data(exponents)
    free = [variables.index(v) for v in fibre]
    face = [i for i, pt in enumerate(data.points) if all(pt[j] == 0 for j in free)]
    cone = normal_cone(data, face)
    assert cone.simplicial and not cone.smooth and cone.multiplicity == multiplicity
    a = singular_strata_from_polynomial(g, variables, faces=[face], timeout=120)
    assert a.complete and a.failures == () and a.subdivided == ()
    assert {s.method for s in a.strata} == {"quotient chart"}
    assert all(s.reason is None for s in a.strata)
    return a


@requires_singular
def test_a_cyclic_quotient_of_order_3_gives_a_line_with_one_special_point() -> None:
    """G = (1 + x + y)^2 + w + (x - 2) z + z^3/w: the face of x and y has a cone spanned by
    (0, 0, 1, 0) and (0, 0, 1, 3), so the chart is the quotient by a cyclic group of order 3.
    The singular points are the line 1 + x + y = 0 with mu^T = -2, and the point (2, -3) on
    it, where the coefficient x - 2 of z vanishes, with mu^T = 0."""
    x, y, z, w = sp.symbols("x y z w")
    a = _decided_by_the_quotient_chart(
        (1 + x + y) ** 2 + w + (x - 2) * z + z**3 / w, [x, y, z, w], [z, w], 3
    )
    assert summary(a) == [
        (1, ["t1 + t2 + 1"], [["t1 + t2 + 1", "t2 + 3"]], -2),
        (0, ["t1 + t2 + 1", "t2 + 3"], [], 0),
    ]


@requires_singular
def test_the_quotient_of_order_4_by_two_copies_of_z_mod_2_gives_a_line_with_one_special_point() -> (
    None
):
    """G = (1 + x1 + x2)^2 + z1 z3 + z1 z2 + (x1 - 2) z2 z3 + z1 z2 z3: the face of x1 and x2
    has a cone spanned by three rays of multiplicity 4, with quotient group (Z/2)^2. The
    singular points are the line 1 + x1 + x2 = 0 with mu^T = -2, and the point where x1 = 2 on
    it with mu^T = 0."""
    x1, x2, z1, z2, z3 = sp.symbols("x1 x2 z1 z2 z3")
    a = _decided_by_the_quotient_chart(
        (1 + x1 + x2) ** 2 + z1 * z3 + z1 * z2 + (x1 - 2) * z2 * z3 + z1 * z2 * z3,
        [x1, x2, z1, z2, z3],
        [z1, z2, z3],
        4,
    )
    assert summary(a) == [
        (1, ["t1 + t2 + 1"], [["t1 - 2", "t2 + 3"]], -2),
        (0, ["t1 - 2", "t2 + 3"], [], 0),
    ]


@requires_singular
def test_a_special_point_without_a_rational_point_is_computed_over_a_number_field() -> None:
    """G = (1 + x + y)^2 + w + (x^2 - 2) z + z^3/w, as above but with the coefficient x^2 - 2
    of z, which vanishes only at the conjugate pair x = +-sqrt(2). The special points are the
    zeros of t2^2 + 2 t2 - 1 on the line, none rational, with mu^T = 0; the line has -2."""
    x, y, z, w = sp.symbols("x y z w")
    a = _decided_by_the_quotient_chart(
        (1 + x + y) ** 2 + w + (x**2 - 2) * z + z**3 / w, [x, y, z, w], [z, w], 3
    )
    assert summary(a) == [
        (1, ["t1 + t2 + 1"], [["t1 + t2 + 1", "t2**2 + 2*t2 - 1"]], -2),
        (0, ["t1 + t2 + 1", "t2**2 + 2*t2 - 1"], [], 0),
    ]


# --- subdivision limit and validation ------------------------------------------------------


def octahedron_cone() -> NormalCone:
    points = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    data = polytope_data(points)
    vertex = next(f for d, f in data.faces if d == 0)
    return normal_cone(data, vertex)


def test_the_subdivision_timeout_is_undecided() -> None:
    cone = octahedron_cone()
    assert not cone.smooth
    with pytest.raises(ComputationError, match="undecided: .*timeout"):
        smooth_subdivision(cone, timeout=1e-9)
    assert smooth_subdivision(cone, timeout=60) == smooth_subdivision(cone)


def test_the_subdivision_timeout_is_validated() -> None:
    cone = octahedron_cone()
    for bad in (0, -1, True, "1"):
        with pytest.raises(ValidationError, match="timeout"):
            smooth_subdivision(cone, timeout=bad)  # type: ignore[arg-type]


@requires_singular
def test_bad_input_raises() -> None:
    g = (X1 - 1) * (X2 - 1)
    with pytest.raises(ValidationError, match="seed"):
        singular_strata_from_polynomial(g, [X1, X2], seed="0")  # type: ignore[arg-type]
    with pytest.raises(ValidationError, match="timeout"):
        singular_strata_from_polynomial(g, [X1, X2], timeout=0)
    with pytest.raises(ValidationError, match="not the point indices of a face"):
        singular_strata_from_polynomial(g, [X1, X2], faces=[[0, 3]])
    with pytest.raises(ValidationError, match="faces"):
        singular_strata_from_polynomial(g, [X1, X2], faces="top")  # type: ignore[arg-type]
    a = sp.Symbol("a")
    with pytest.raises(ValidationError, match="no value"):
        singular_strata_from_polynomial(a * g, [X1, X2])


@requires_singular
def test_missing_singular_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(strata_module, "_singular_binary", lambda: None)
    with pytest.raises(RuntimeError, match="Singular"):
        singular_strata_from_polynomial((X1 - 1) * (X2 - 1), [X1, X2])


def test_stratum_is_frozen() -> None:
    s = Stratum((0,), 0, (), 1, (), None, None, None, "x")
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.reason = "y"  # type: ignore[misc]


@requires_singular
def test_critical_sets_ask_for_another_draw_when_the_top_part_is_not_reduced() -> None:
    """The family (t2 - 1)^2 = 0 over the line has a double point in every fibre, so its
    critical locus is not reduced and the exponent must be drawn again (None); the reduced
    family t2 = 1 gives a list."""
    singular = _singular_binary()
    assert singular is not None
    fibre = strata_module._Fibre(1, 1, "0", 1, random.Random(0), singular, 120)
    assert fibre.critical_sets("(t2 - 1)^2", "t2", 0) is None
    assert isinstance(fibre.critical_sets("t2 - 1", "t2", 0), list)


@requires_singular
def test_the_bifurcation_of_a_family_of_surfaces_finds_its_singular_fibre() -> None:
    """The surfaces a^2 + b^2 + c^2 + abc = t1 in the torus, a family of relative dimension 2
    over the line, are smooth except at t1 = 4, where a = b = c = -2 is a singular point. The
    step with the critical points of the master function (fibres of dimension at least 2) must
    return t1 - 4 among its sets, and sets that are proper closed subsets of the line."""
    singular = _singular_binary()
    assert singular is not None
    fibre = strata_module._Fibre(1, 3, "0", 1, random.Random(0), singular, 120)
    found = fibre.bifurcation("t2^2 + t3^2 + t4^2 + t2*t3*t4 - t1")
    assert "t1-4" in found
    assert all(ideal != "0" for ideal in found)
    sets = fibre.critical_sets("t2^2 + t3^2 + t4^2 + t2*t3*t4 - t1", "t1-4", 2)
    assert sets is None or all(ideal != "0" for ideal in sets)
