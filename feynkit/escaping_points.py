"""
Critical points that escape as a parameter approaches a special value, and their valuations.

For a polynomial G(u; z) in u_1, ..., u_N and generic exponents nu_e and D, the function
Phi = sum_e nu_e log u_e - (D/2) log G has finitely many critical points on the complement X of
{G = 0} in the torus, all of them regular, and their number is |chi(X)| (Fevola, Mizera and Telen,
Comput. Phys. Commun. 303 (2024) 109278, proof of Theorem 3.1, after Huh 2013). Along a line
z(tau) in parameter space through a point tau = 0 where that number drops, some critical points
leave X: each is a branch u(tau) of Puiseux series, u_e ~ c_e tau^(v_e) with rational v_e, and the
vectors of valuations are tropical critical points (Agostini, Brysiewicz, Fevola, Kühne, Sturmfels
and Telen, Likelihood degenerations, Adv. Math. 414 (2023) 108863).

escaping_critical_points finds the escaping branches and their valuations. At a few small rational
values of tau it solves the critical equations exactly, as a rational univariate representation
computed by msolve over Q; it isolates the roots with python-flint in ball arithmetic, follows each
critical point back through the values of tau, and reads off the slopes of log|u_e|, log|G| and
log|det H| against log tau, H being the Hessian of Phi. A slope is accepted as a valuation only
when it lies within a stated tolerance of a rational of small denominator.
"""

from __future__ import annotations

import ast
import importlib.util
import math
import random
import re
import subprocess
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

import sympy as sp

from .core.exceptions import ComputationError, ValidationError
from .landau import _check_timeout
from .point_count import _degrees, _given_point, _key, _msolve_binary, critical_point_count

__all__ = ["EscapingBranches", "EscapingCriticalPoints", "escaping_critical_points"]

_BACKENDS = ("msolve", "singular")
_HESSIANS = ("logarithmic", "affine")
# A slope s is accepted as the valuation q = p / r of a branch whose valuations have least common
# denominator r when |s - q| <= _TOLERANCE * |tau_a|^(1/r) / log(tau_a / tau_b), tau_a > tau_b
# being the two values of tau it was taken between (see escaping_critical_points), and that
# bound is below half the least distance between two rationals of denominator at most
# max_denominator.
_TOLERANCE = 100.0
# Slopes closer than this to a rational are accepted whatever the bound above; ball arithmetic
# keeps the logarithms far more accurate than that.
_FLOOR = 1e-12
# The logarithms must be known to this radius before a slope is taken.
_RADIUS = 1e-20
# The critical equations must hold to this relative residual at every point found.
_RESIDUAL = 1e-15
# The working precision is doubled at most this many times.
_DOUBLINGS = 4


@dataclass(frozen=True)
class EscapingBranches:
    """Escaping branches that share their valuations.

    Attributes
    ----------
    branches
        How many critical points of the smallest value of tau have these valuations.
    valuations
        v(u_e) for each variable, in the order of ``variables``: u_e ~ c_e tau^(v_e).
    polynomial_valuation
        v(G) along the branches.
    hessian_valuation
        v(det H), H the Hessian of Phi in the coordinates of
        :attr:`EscapingCriticalPoints.hessian`: log u_e for "logarithmic", u_e for "affine". At a
        critical point det H_affine = det H_logarithmic / (u_1 ... u_N)^2, so the affine value is
        the logarithmic one minus 2 sum_e v(u_e).
    ramification
        The least common denominator of the valuations above. It divides the ramification index
        of each branch, the order of the cycle its Puiseux series lie in, and can be smaller when
        only later terms of the series are fractional.
    coefficients
        For each branch, approximations of the leading coefficients u_e / tau^(v_e) for every
        variable and then G / tau^(v(G)), at the smallest tau, with tau^(p/r) taken real and
        positive. Their relative error is of the order of tau^(1/r) for a branch of
        ramification index r; they are given in double precision.
    """

    branches: int
    valuations: tuple[Fraction, ...]
    polynomial_valuation: Fraction
    hessian_valuation: Fraction
    ramification: int
    coefficients: tuple[tuple[complex, ...], ...]


@dataclass(frozen=True)
class EscapingCriticalPoints:
    """The critical points that escape along a line, as :func:`escaping_critical_points` finds them.

    Attributes
    ----------
    variables
        The variables u_1, ..., u_N of G.
    parameter
        The quantity that runs along the line: a symbol, or the square of a symbol occurring only
        to even powers; it equals ``at + tau``.
    at
        The special value, tau = 0.
    point
        The values of the other quantities as (quantity, value) pairs in the order of the symbol
        names, a symbol occurring only to even powers keyed by its square.
    seeds
        The seed of the exponents the results are taken from, and the seed of the second draw
        they were checked against.
    exponents
        D/2 and then nu_1, ..., nu_N, drawn with the first seed.
    generic_count
        The number of critical points at tau equal to the largest of ``taus``, counted by
        :func:`~feynkit.point_count.critical_point_count`.
    special_count
        The number at tau = 0, counted the same way.
    escaping
        The number of escaping branches; it equals generic_count - special_count, which the
        function checks.
    groups
        The escaping branches, grouped by their valuations and sorted by them.
    hessian
        "logarithmic" or "affine", the coordinates of the Hessian.
    taus
        The values of tau solved at, decreasing; the last three give the valuations.
    deviation
        The largest distance of a slope from the valuation it was accepted as, over every critical
        point, escaping or not, and both seeds.
    backend
        The backend of the counts, "msolve" or "singular". The representations always come from
        msolve.
    """

    variables: tuple[sp.Symbol, ...]
    parameter: sp.Expr
    at: Fraction
    point: tuple[tuple[sp.Expr, Fraction], ...]
    seeds: tuple[int, int]
    exponents: tuple[Fraction, ...]
    generic_count: int
    special_count: int
    escaping: int
    groups: tuple[EscapingBranches, ...]
    hessian: str
    taus: tuple[Fraction, ...]
    deviation: float
    backend: str


def _flint_available() -> bool:
    """Whether python-flint can be imported."""
    return importlib.util.find_spec("flint") is not None


# --- msolve's rational parametrisation ----------------------------------------------------


@dataclass(frozen=True)
class _Parametrisation:
    """A rational univariate representation as msolve writes it.

    With T = sum_i linear_form[i] x_i and w the eliminant, the solutions are the roots T of w,
    with x_i = -numerators[i](T) / (denominators[i] w'(T)) for every variable but the last, and
    the last from the linear form. Polynomials are integer coefficients, constant term first.
    """

    linear_form: tuple[int, ...]
    eliminant: tuple[int, ...]
    numerators: tuple[tuple[int, ...], ...]
    denominators: tuple[int, ...]


def _malformed(text: str) -> RuntimeError:
    return RuntimeError(f"msolve wrote {text.strip()[:300]!r} instead of a parametrisation")


def _parse_parametrisation(text: str, nvars: int) -> _Parametrisation | None:
    """The parametrisation in msolve's output over Q; None when there is no solution.

    Raises ComputationError when the solutions are not a finite set and RuntimeError when the
    output has any other form.
    """
    body = text.strip()
    if re.fullmatch(r"\[\s*-1\s*\]\s*:", body):
        return None
    if re.fullmatch(r"\[\s*1\s*,\s*\d+\s*,\s*-1\s*,\s*\[\s*\]\s*\]\s*:", body):
        raise ComputationError("the critical points do not form a finite set at these exponents")
    if not body.endswith(":"):
        raise _malformed(text)
    # The real roots at the end are isolated by intervals n / 2^k, of no use here; dropping the
    # denominators leaves a literal Python can read.
    literal = re.sub(r"/\s*2\s*\^\s*-?\d+", "", body[:-1])
    try:
        data: Any = ast.literal_eval(literal)
        assert data[0] == 0
        char, count, degree, names, linear, block = data[1][:6]
        assert char == 0 and count == nvars and len(names) == nvars and len(linear) == nvars
        assert block[0] == 1
        (_, eliminant), _derivative, parametrisation = block[1]
        numerators = tuple(tuple(int(c) for c in p[0][1]) for p in parametrisation)
        denominators = tuple(int(p[1]) for p in parametrisation)
        assert len(numerators) == nvars - 1 and len(eliminant) == degree + 1
        return _Parametrisation(
            tuple(int(c) for c in linear),
            tuple(int(c) for c in eliminant),
            numerators,
            denominators,
        )
    except (SyntaxError, ValueError, TypeError, IndexError, AssertionError, MemoryError) as exc:
        raise _malformed(text) from exc


def _msolve_polynomial(poly: sp.Poly) -> str:
    """poly, with integer coefficients in the ring variables v0, v1, ..., in msolve's syntax."""
    terms = []
    for monomial, coefficient in poly.terms():
        powers = [f"v{i}^{e}" if e > 1 else f"v{i}" for i, e in enumerate(monomial) if e]
        terms.append("*".join([str(int(coefficient)), *powers]))
    return "+".join(terms).replace("+-", "-") or "0"


def _msolve_parametrisation(
    binary: str, integral: Sequence[sp.Poly], nvars: int, *, deadline: float
) -> _Parametrisation | None:
    """msolve's rational parametrisation of the solutions of integral over Q, by one run."""
    names = ",".join(f"v{i}" for i in range(nvars))
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "escape.ms"
        target = Path(tmp) / "escape.out"
        source.write_text(f"{names}\n0\n" + ",\n".join(map(_msolve_polynomial, integral)) + "\n")
        remaining = deadline - time.monotonic()
        try:
            if remaining <= 0:
                raise subprocess.TimeoutExpired(binary, 0)
            run = subprocess.run(
                [binary, "-t", "1", "-P", "1", "-f", str(source), "-o", str(target)],
                capture_output=True,
                text=True,
                check=False,
                timeout=remaining,
            )
        except subprocess.TimeoutExpired as exc:
            raise ComputationError("msolve did not finish within the timeout") from exc
        if run.returncode != 0:
            raise RuntimeError(f"msolve failed: {run.stderr.strip()[:500]}")
        output = target.read_text() if target.exists() else ""
    if not output.strip():
        shown = (run.stdout.strip() or run.stderr.strip() or "nothing")[:500]
        raise RuntimeError(f"msolve wrote no result, and printed {shown!r}")
    return _parse_parametrisation(output, nvars)


# --- the critical points at one value of tau ------------------------------------------------

# A polynomial as (exponent vector, coefficient) pairs.
_Terms = tuple[tuple[tuple[int, ...], Fraction], ...]


def _terms_of(expr: sp.Expr, variables: Sequence[sp.Symbol]) -> _Terms:
    poly = sp.Poly(expr, *variables, domain="QQ")
    return tuple(
        (tuple(int(e) for e in m), Fraction(int(c.p), int(c.q))) for m, c in poly.terms() if c != 0
    )


def _theta(terms: _Terms, i: int) -> _Terms:
    """u_i d/du_i of a polynomial."""
    return tuple((m, c * m[i]) for m, c in terms if m[i])


@dataclass(frozen=True)
class _System:
    """The exponents D/2 and nu_1, ..., nu_N."""

    half_d: Fraction
    nu: tuple[Fraction, ...]


@dataclass(frozen=True)
class _Point:
    """One critical point: the logarithms log|u_e|, log|G|, log|det H| and the values u_e, G."""

    logs: tuple[float, ...]
    values: tuple[complex, ...]


def _generators(g: sp.Poly, half_d: Fraction, nu: Sequence[Fraction]) -> list[sp.Poly]:
    """nu_e G - (D/2) u_e dG/du_e and 1 - t u_1 ... u_N G with integer coefficients, in t first."""
    variables = g.gens
    expr = g.as_expr()
    t = sp.Dummy("t")
    hd = sp.Rational(half_d.numerator, half_d.denominator)
    generators = [
        sp.Rational(n.numerator, n.denominator) * expr - hd * u * sp.diff(expr, u)
        for n, u in zip(nu, variables, strict=True)
    ]
    generators.append(1 - t * sp.Mul(*variables) * expr)
    return [
        sp.Poly(generator, t, *variables, domain="QQ").clear_denoms(convert=True)[1]
        for generator in generators
    ]


def _evaluate(terms: _Terms, point: Sequence[Any]) -> Any:
    import flint

    total = flint.acb(0)
    for monomial, coefficient in terms:
        term = flint.acb(flint.fmpq(coefficient.numerator, coefficient.denominator))
        for value, exponent in zip(point, monomial, strict=True):
            if exponent:
                term *= value**exponent
        total += term
    return total


def _critical_points(
    g: sp.Poly,
    system: _System,
    count: int,
    hessian: str,
    binary: str,
    precision: int,
    deadline: float,
) -> list[_Point]:
    """The critical points of Phi for G = g, with the logarithms they are followed by.

    The parametrisation is exact; its roots are isolated and the quantities evaluated in ball
    arithmetic, with the precision doubled until every logarithm has radius below _RADIUS.
    """
    import flint

    n = len(g.gens)
    parametrisation = _msolve_parametrisation(
        binary, _generators(g, system.half_d, system.nu), n + 1, deadline=deadline
    )
    found = 0 if parametrisation is None else len(parametrisation.eliminant) - 1
    if found != count or parametrisation is None:
        raise ComputationError(
            f"there are {found} critical points on the line where the generic count is {count}; "
            "the line meets another special point, or the exponents are not generic"
        )
    terms = _terms_of(g.as_expr(), g.gens)
    first = [_theta(terms, i) for i in range(n)]
    second = [[_theta(first[j], i) for j in range(n)] for i in range(n)]
    for attempt in range(_DOUBLINGS + 1):
        bits = precision << attempt
        with flint.ctx.workprec(bits):
            points = _evaluate_points(parametrisation, terms, first, second, system, hessian)
        if points is not None:
            return points
    raise ComputationError(
        f"the critical points could not be evaluated to the radius {_RADIUS} at "
        f"{precision << _DOUBLINGS} bits"
    )


def _evaluate_points(
    parametrisation: _Parametrisation,
    terms: _Terms,
    first: list[_Terms],
    second: list[list[_Terms]],
    system: _System,
    hessian: str,
) -> list[_Point] | None:
    """The points at the working precision, or None when a logarithm is not accurate enough."""
    import flint

    eliminant = flint.fmpz_poly(list(parametrisation.eliminant))
    derivative = eliminant.derivative()
    roots = eliminant.complex_roots()
    if any(multiplicity != 1 for _, multiplicity in roots):
        raise ComputationError("the eliminant is not square-free; a critical point is degenerate")
    n = len(system.nu)
    half_d = flint.acb(flint.fmpq(system.half_d.numerator, system.half_d.denominator))
    nu = [flint.acb(flint.fmpq(x.numerator, x.denominator)) for x in system.nu]
    points = []
    for root, _ in roots:
        scale = derivative(root)
        coordinates = [
            -flint.fmpz_poly(list(numerator))(root) / (denominator * scale)
            for numerator, denominator in zip(
                parametrisation.numerators, parametrisation.denominators, strict=True
            )
        ]
        linear = parametrisation.linear_form
        if linear[-1] == 0:
            raise RuntimeError("msolve's linear form does not involve the last variable")
        coordinates.append(
            (
                root
                - sum((c * x for c, x in zip(linear[:-1], coordinates, strict=True)), flint.acb(0))
            )
            / linear[-1]
        )
        u = coordinates[1:]  # coordinates[0] is t, the inverse of u_1 ... u_N G
        value = _evaluate(terms, u)
        theta = [_evaluate(f, u) for f in first]
        matrix = flint.acb_mat(
            [
                [
                    -half_d * (_evaluate(second[i][j], u) / value - theta[i] * theta[j] / value**2)
                    for j in range(n)
                ]
                for i in range(n)
            ]
        )
        determinant = matrix.det()
        if hessian == "affine":
            determinant /= math.prod(u, start=flint.acb(1)) ** 2
        quantities = [*u, value, determinant]
        # The critical equations themselves, as a check that the representation is read right.
        residuals = [
            abs(nu_e * value - half_d * th) / (abs(value) * (1 + abs(nu_e)))
            for nu_e, th in zip(nu, theta, strict=True)
        ]
        if max(float(r.mid()) - float(r.rad()) for r in residuals) > _RESIDUAL:
            raise RuntimeError("msolve's parametrisation does not satisfy the critical equations")
        if not max(float(r.mid()) + float(r.rad()) for r in residuals) <= _RESIDUAL:
            return None
        logs = []
        for q in quantities:
            modulus = abs(q)
            if not modulus.lower() > 0:
                return None
            log = modulus.log()
            if log.rad() > _RADIUS:
                return None
            logs.append(float(log.mid()))
        points.append(_Point(tuple(logs), tuple(complex(q.mid()) for q in [*u, value])))
    return points


# --- following the points and reading off the valuations ------------------------------------


@dataclass(frozen=True)
class _Branch:
    """A critical point of the smallest tau with the slopes of its logarithms and their values."""

    slopes: tuple[float, ...]
    valuations: tuple[Fraction, ...]
    deviation: float
    values: tuple[complex, ...]


def _nearest(points: Sequence[_Point], target: Sequence[float], size: int) -> float:
    """The least sup-distance from target to the first size logarithms of a point."""
    return min(
        max(abs(x - y) for x, y in zip(point.logs[:size], target, strict=True)) for point in points
    )


def _follow(
    steps: Sequence[list[_Point]], ells: Sequence[float]
) -> list[tuple[_Point, _Point, _Point]]:
    """For each point of the last step, its predecessors at the two steps before.

    A point c of the last step is joined to the point b of the step before whose slope from b to
    c, continued back one more step, lands nearest a point a of the first; the logarithms of u
    and G are compared, those of det H only follow. Conjugate branches of a ramified cycle have
    the same moduli to leading order, so which of them is chosen does not change the slopes.
    """
    first, middle, last = steps
    size = len(first[0].logs) - 1
    span = ells[2] - ells[1]
    back = ells[1] - ells[0]
    chains = []
    for c in last:
        best: tuple[float, _Point] | None = None
        for b in middle:
            slope = [(x - y) / span for x, y in zip(c.logs[:size], b.logs[:size], strict=True)]
            predicted = [y - s * back for y, s in zip(b.logs[:size], slope, strict=True)]
            distance = _nearest(first, predicted, size)
            if best is None or distance < best[0]:
                best = (distance, b)
        assert best is not None
        b = best[1]
        predicted = [
            y - (x - y) / span * back for x, y in zip(c.logs[:size], b.logs[:size], strict=True)
        ]
        a = min(
            first,
            key=lambda p: max(abs(x - y) for x, y in zip(p.logs[:size], predicted, strict=True)),
        )
        chains.append((a, b, c))
    return chains


def _spacing(max_denominator: int) -> float:
    """Half the least distance between two rationals of denominator at most max_denominator."""
    return 0.5 / (max_denominator * max(max_denominator - 1, 1))


def _accept(
    slopes: Sequence[tuple[float, float]],
    taus: Sequence[float],
    spans: tuple[float, float],
    max_denominator: int,
    ramification: int | None = None,
) -> tuple[tuple[Fraction, ...], float] | None:
    """The valuations the two slope estimates of each quantity agree on, or None.

    Each quantity takes the rational of denominator at most max_denominator nearest its later
    slope; r is ``ramification`` when given, else the least common denominator of those. Both
    slopes of every quantity must lie
    within _TOLERANCE |tau_a|^(1/r) / log(tau_a / tau_b) of it, tau_a being the larger value of
    tau the slope was taken from, and that bound must be below half the least distance between
    two candidates. Returns the valuations and the largest distance of a slope from its
    valuation.
    """
    candidates = tuple(Fraction(later).limit_denominator(max_denominator) for _, later in slopes)
    r = ramification or math.lcm(*(q.denominator for q in candidates))
    if r > max_denominator:
        return None
    deviation = 0.0
    for (earlier, later), q in zip(slopes, candidates, strict=True):
        for slope, tau, span in ((earlier, taus[0], spans[0]), (later, taus[1], spans[1])):
            bound = max(_TOLERANCE * tau ** (1 / r) / span, _FLOOR)
            if bound >= _spacing(max_denominator) or abs(slope - float(q)) > bound:
                return None
            deviation = max(deviation, abs(slope - float(q)))
    return candidates, deviation


def _branches(
    steps: Sequence[list[_Point]], taus: Sequence[Fraction], max_denominator: int
) -> list[_Branch] | None:
    """The valuations of every point of the last step, from the last three steps; None when a
    slope is not accepted."""
    ells = [math.log(float(t)) for t in taus[-3:]]
    spans = (ells[0] - ells[1], ells[1] - ells[2])
    branches = []
    for a, b, c in _follow(steps[-3:], ells):
        slopes = [
            ((y - x) / (ells[1] - ells[0]), (z - y) / (ells[2] - ells[1]))
            for x, y, z in zip(a.logs, b.logs, c.logs, strict=True)
        ]
        size = len(slopes) - 1
        larger = [float(t) for t in taus[-3:-1]]
        # The tolerance depends on the ramification of the branch, which any of the quantities,
        # the Hessian included, can reveal: a branch whose u and G have integer valuations can
        # still have v(det H) = -1/2. So r is first taken over every candidate valuation, and
        # over those of u and G alone when the determinant's candidate is no valuation at all,
        # as where points of X collide.
        candidates = [Fraction(later).limit_denominator(max_denominator) for _, later in slopes]
        r = math.lcm(*(q.denominator for q in candidates))
        if r > max_denominator:
            r = math.lcm(*(q.denominator for q in candidates[:size]))
        # A point that stays in X has the valuations 0 for u and G; its determinant can still
        # vanish or blow up where points collide, and it is not reported.
        accepted = _accept(slopes[:size], larger, spans, max_denominator, r)
        if accepted is None:
            return None
        valuations, deviation = accepted
        if any(valuations):
            whole = _accept(slopes, larger, spans, max_denominator, r)
            if whole is None:
                return None
            valuations, deviation = whole
        branches.append(_Branch(tuple(s for _, s in slopes), valuations, deviation, c.values))
    return branches


def _group(branches: Sequence[_Branch], tau: Fraction, n: int) -> tuple[EscapingBranches, ...]:
    """The escaping branches grouped by their valuations, with their leading coefficients."""
    groups: dict[tuple[Fraction, ...], list[_Branch]] = {}
    for branch in branches:
        if any(branch.valuations[: n + 1]):
            groups.setdefault(branch.valuations, []).append(branch)
    result = []
    for valuations in sorted(groups):
        members = groups[valuations]
        coefficients = tuple(
            tuple(
                value / float(tau) ** float(v)
                for value, v in zip(member.values, valuations[: n + 1], strict=True)
            )
            for member in members
        )
        result.append(
            EscapingBranches(
                branches=len(members),
                valuations=valuations[:n],
                polynomial_valuation=valuations[n],
                hessian_valuation=valuations[n + 1],
                ramification=math.lcm(*(v.denominator for v in valuations)),
                coefficients=coefficients,
            )
        )
    return tuple(result)


# --- the public function ------------------------------------------------------------------


def _draw_exponents(seed: int, n: int) -> tuple[Fraction, ...]:
    """D/2 and nu_1, ..., nu_n: each 1/2 + k/1000 for k drawn from 1 to 999, never 1."""
    rng = random.Random(seed)
    values: list[Fraction] = []
    while len(values) < n + 1:
        value = Fraction(1, 2) + Fraction(rng.randint(1, 999), 1000)
        if value != 1:
            values.append(value)
    return tuple(values)


def _rational_argument(value: object, name: str) -> Fraction:
    if isinstance(value, bool):
        raise ValidationError(f"{name} must be a rational number; got {value!r}")
    try:
        expr = sp.sympify(value, strict=True)
    except (sp.SympifyError, TypeError) as exc:
        raise ValidationError(f"{name} must be a rational number; got {value!r}") from exc
    if not expr.is_Rational:
        raise ValidationError(f"{name} must be a rational number; got {value!r}")
    return Fraction(int(expr.p), int(expr.q))


def _int_argument(value: object, name: str, least: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < least:
        raise ValidationError(f"{name} must be an integer of at least {least}; got {value!r}")
    return value


def escaping_critical_points(
    polynomial: sp.Expr,
    variables: Sequence[sp.Symbol],
    point: Mapping[sp.Expr, int | Fraction],
    parameter: sp.Expr,
    *,
    at: int | Fraction = 0,
    seed: int = 0,
    check_seed: int | None = None,
    steps: Sequence[int] = (15, 20, 25),
    precision: int = 512,
    max_denominator: int = 6,
    hessian: str = "logarithmic",
    timeout: float = 600,
    backend: str = "msolve",
) -> EscapingCriticalPoints:
    """The critical points of sum_e nu_e log u_e - (D/2) log G that escape as tau -> 0 on a line.

    The line sets ``parameter`` to ``at + tau`` and every other symbol of G to its value in
    ``point``. For generic exponents the critical points on X, the complement of {G = 0} in the
    torus, number |chi(X)| (Fevola, Mizera and Telen 2024, proof of Theorem 3.1). Where that number
    drops at tau = 0, the critical points that leave X are branches u(tau) of Puiseux series,
    u_e ~ c_e tau^(v_e), and their valuation vectors are tropical critical points (Agostini,
    Brysiewicz, Fevola, Kühne, Sturmfels and Telen, Likelihood degenerations, Adv. Math. 414
    (2023) 108863). A branch escapes when some v(u_e) or v(G) is not 0. This function returns,
    for every group of escaping branches with the same valuations, v(u_e), v(G), v(det H), H the
    Hessian of Phi = sum_e nu_e log u_e - (D/2) log G, the ramification and leading
    coefficients, with the counts at a generic point of the line and at tau = 0.

    **Method.** The exponents D/2 and nu_e are drawn with random.Random(seed), each 1/2 + k/1000
    with k from 1 to 999 and never 1. At tau = 10^(-k) for each k of ``steps``, msolve computes
    the critical points, the zeros of nu_e G - (D/2) u_e dG/du_e and 1 - t u_1 ... u_N G, as a
    rational univariate representation over Q. python-flint isolates the roots of its eliminant in
    ball arithmetic at ``precision`` bits, doubled up to four times until log|u_e|, log|G| and
    log|det H| are known to 10^-20 at every point, and each point is checked against the critical
    equations. Each point of the smallest tau is joined to one of the step before so that the
    slope between them, continued back, lands on a point of the step before that; the moduli of
    conjugate branches agree to leading order, so the choice among them does not change the
    slopes. The two slopes of each logarithm against log tau, over the last three values of tau,
    give its valuation.

    **Tolerance.** The slopes of a branch of ramification index r differ from its valuations by
    terms of order |tau|^(1/r) / log(tau_a / tau_b), tau_a > tau_b being the two values they are
    taken between, since the next term of a Puiseux series is smaller by a factor tau^(1/r). Each
    slope is rounded to the nearest rational of denominator at most ``max_denominator``; with r
    the least common denominator of those of a point, both slopes of every quantity must lie
    within 100 |tau_a|^(1/r) / log(tau_a / tau_b) (and at least 10^-12) of it, and that bound
    must be below half the least distance between two such rationals. When a slope fails, the
    next value of tau, 10^(-(2 k_last - k_before)), is added once; if a slope still fails,
    ComputationError is raised: a valuation is never guessed. The whole computation is repeated
    with the exponents of ``check_seed``, and the two must give the same groups and valuations.
    The ramification r is taken over every quantity, det H included, so a branch whose u and G
    have integer valuations but whose determinant does not gets the tolerance of its true r. The
    rule checks that each slope lies within the bound of a rational of denominator at most
    ``max_denominator``, not that the slopes converge: a valuation whose true denominator exceeds
    ``max_denominator`` is refused, or, for a very large denominator, could be taken for a nearby
    rational of small denominator.

    **What is exact and what is numerical.** The counts are exact counts of critical points with
    multiplicity, by :func:`~feynkit.point_count.critical_point_count`, as reliable as that
    function (modulo two large primes). The representations at each tau are exact, and the number
    of critical points at each is the degree of the eliminant, which must equal the generic count.
    The values of u_e, G and det H at the points are certified balls. The identification of the
    valuations, the joining of points across values of tau and the leading coefficients are
    numerical: a valuation is a rational that the slopes approach within the tolerance above,
    not a proof that the Puiseux series has that order. The number of escaping branches must
    equal the drop of the count, generic_count - special_count, or ComputationError is raised.

    Parameters
    ----------
    polynomial
        G, with the energy scale already set to 1.
    variables
        The N variables of G.
    point
        A value for every symbol of G other than the variables and the parameter, keyed as for
        :func:`~feynkit.point_count.critical_point_count`: by the symbol or, for a symbol
        occurring only to even powers, by its square.
    parameter
        The quantity that runs along the line: a symbol of G, or the square m**2 of a symbol
        occurring only to even powers, which then runs through m**2 = at + tau.
    at
        The special value of the parameter, a rational number.
    seed
        Seed of the exponents.
    check_seed
        Seed of the exponents of the check; seed + 1 by default; it must differ from ``seed``.
    steps
        Increasing positive integers k, three or more, for tau = 10^(-k); the last three give the
        valuations, and the largest tau is the generic point counted.
    precision
        The starting working precision in bits, at least 64.
    max_denominator
        The largest denominator a valuation may have.
    hessian
        "logarithmic", the Hessian in the coordinates log u_e, or "affine", in u_e. At a critical
        point det H_affine = det H_logarithmic / (u_1 ... u_N)^2, so the choice changes v(det H)
        by -2 sum_e v(u_e) and nothing else.
    timeout
        The most seconds for every solver run together.
    backend
        The backend of the counts, "msolve" or "singular"; the representations come from msolve.

    Returns
    -------
    EscapingCriticalPoints
        The counts and the groups of escaping branches.

    Raises
    ------
    ValidationError
        If an argument is malformed: ``variables`` not one or more distinct symbols, G not a
        polynomial with rational coefficients in its symbols, ``parameter`` not a symbol of G
        outside ``variables`` (or the square of one occurring only to even powers), ``point``
        keying the parameter, missing a symbol, having another key, a value that is not rational
        or a negative square, ``at`` not rational, ``seed`` or ``check_seed`` not an integer or
        equal, ``steps`` not three or more increasing positive integers, ``precision`` below 64,
        ``max_denominator`` below 1, ``hessian`` or ``backend`` not one of their values,
        ``timeout`` not a number of seconds; or if G vanishes identically on the line.
    RuntimeError
        If python-flint or msolve is not installed, or msolve fails or writes anything but a
        parametrisation.
    ComputationError
        If a solver runs out of time, a count fails (see
        :func:`~feynkit.point_count.critical_point_count`), the number of critical points at some
        tau is not the generic count, a valuation is not accepted, the two seeds disagree, or the
        number of escaping branches is not the drop of the count.
    """
    if backend not in _BACKENDS:
        raise ValidationError(f"backend must be 'msolve' or 'singular', not {backend!r}")
    if hessian not in _HESSIANS:
        raise ValidationError(f"hessian must be 'logarithmic' or 'affine', not {hessian!r}")
    variables = tuple(variables)
    if not variables or len(set(variables)) != len(variables):
        raise ValidationError("variables must be one or more distinct symbols")
    _check_timeout(timeout, optional=False)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValidationError(f"seed must be an integer; got {seed!r}")
    if check_seed is None:
        check_seed = seed + 1
    if not isinstance(check_seed, int) or isinstance(check_seed, bool) or check_seed == seed:
        raise ValidationError(f"check_seed must be an integer other than seed; got {check_seed!r}")
    steps = tuple(steps)
    if (
        len(steps) < 3
        or any(not isinstance(k, int) or isinstance(k, bool) or k < 1 for k in steps)
        or any(x >= y for x, y in zip(steps, steps[1:], strict=False))
    ):
        raise ValidationError(
            f"steps must be three or more increasing positive integers; got {steps!r}"
        )
    precision = _int_argument(precision, "precision", 64)
    max_denominator = _int_argument(max_denominator, "max_denominator", 1)
    special = _rational_argument(at, "at")

    g = sp.expand(sp.sympify(polynomial))
    symbols = tuple(sorted(g.free_symbols - set(variables), key=lambda x: x.name))
    try:
        sp.Poly(g, *variables, *symbols, domain="QQ")
    except (sp.PolynomialError, sp.CoercionFailed) as exc:
        raise ValidationError(
            "G must be a polynomial with rational coefficients in its symbols; set the energy "
            "scale to 1"
        ) from exc
    even = frozenset(x for x in symbols if all(d % 2 == 0 for d in _degrees(g, x)))
    key = sp.sympify(parameter)
    if key in symbols:
        moving = key
    elif isinstance(key, sp.Pow) and key.exp == 2 and key.base in even:
        moving = key.base
    else:
        raise ValidationError(
            f"the parameter {parameter} is not a symbol of G outside the variables, or the "
            "square of one occurring only to even powers"
        )
    if any(sp.sympify(k) in (moving, moving**2) for k in point):
        raise ValidationError(f"point gives a value for the parameter {parameter}")
    others = tuple(x for x in symbols if x != moving)
    values = _given_point(point, others, even)
    tau = sp.Dummy("tau")
    substitution: dict[sp.Symbol, sp.Expr] = {
        x: (
            sp.sqrt(sp.Rational(v.numerator, v.denominator))
            if x in even
            else sp.Rational(v.numerator, v.denominator)
        )
        for x, v in zip(others, values, strict=True)
    }
    line_value = sp.Rational(special.numerator, special.denominator) + tau
    if moving in even and key != moving:
        substitution[moving] = sp.sqrt(line_value)
    else:
        substitution[moving] = line_value
    on_line = sp.expand(g.subs(substitution))
    if on_line == 0 or sp.expand(on_line.subs(tau, 0)) == 0:
        raise ValidationError("G vanishes identically on the line or at the special point")
    line = sp.Poly(on_line, tau, *variables, domain="QQ")

    if not _flint_available():
        raise RuntimeError("escaping_critical_points needs python-flint, which is not installed")
    binary = _msolve_binary()
    if binary is None:
        raise RuntimeError("escaping_critical_points needs msolve, which was not found")

    deadline = time.monotonic() + timeout
    taus = [Fraction(1, 10**k) for k in steps]
    fixed = {_key(x, even): v for x, v in zip(others, values, strict=True)}

    def count_at(t: Fraction) -> int:
        here = dict(fixed)
        here[key] = special + t
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ComputationError(f"the computation did not finish within timeout={timeout} s")
        return critical_point_count(
            g, variables, here, seed=seed, timeout=remaining, backend=backend
        )

    generic = count_at(taus[0])
    special_count = count_at(Fraction(0))

    def run(seed_: int) -> tuple[tuple[EscapingBranches, ...], float, list[Fraction]]:
        exponents = _draw_exponents(seed_, len(variables))
        system = _System(exponents[0], exponents[1:])
        used = list(taus)

        def solve(t: Fraction) -> list[_Point]:
            g_t = sp.Poly(
                line.as_expr().subs(tau, sp.Rational(t.numerator, t.denominator)), *variables
            )
            return _critical_points(g_t, system, generic, hessian, binary, precision, deadline)

        computed = [solve(t) for t in used[-3:]]
        branches = _branches(computed, used, max_denominator)
        if branches is None:
            k = 2 * steps[-1] - steps[-2]
            used.append(Fraction(1, 10**k))
            computed.append(solve(used[-1]))
            branches = _branches(computed[-3:], used, max_denominator)
        if branches is None:
            raise ComputationError(
                f"a slope is not within the tolerance of a valuation of denominator at most "
                f"{max_denominator} at tau = 10^-{-round(math.log10(used[-1]))}"
            )
        groups = _group(branches, used[-1], len(variables))
        return groups, max(b.deviation for b in branches), used

    groups, deviation, used = run(seed)
    check, check_deviation, _ = run(check_seed)
    if [_signature(x) for x in groups] != [_signature(x) for x in check]:
        raise ComputationError(
            f"the valuations at seed {seed} and check_seed {check_seed} differ: "
            f"{[_signature(x) for x in groups]} and {[_signature(x) for x in check]}"
        )
    escaping = sum(x.branches for x in groups)
    if escaping != generic - special_count:
        raise ComputationError(
            f"{escaping} branches escape, but the count drops from {generic} to {special_count}"
        )
    return EscapingCriticalPoints(
        variables=variables,
        parameter=key,
        at=special,
        point=tuple(fixed.items()),
        seeds=(seed, check_seed),
        exponents=_draw_exponents(seed, len(variables)),
        generic_count=generic,
        special_count=special_count,
        escaping=escaping,
        groups=groups,
        hessian=hessian,
        taus=tuple(used),
        deviation=max(deviation, check_deviation),
        backend=backend,
    )


def _signature(group: EscapingBranches) -> tuple[object, ...]:
    return (
        group.branches,
        group.valuations,
        group.polynomial_valuation,
        group.hessian_valuation,
        group.ramification,
    )
