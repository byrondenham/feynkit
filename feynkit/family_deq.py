"""
Differential equations of an integral family, from IBP reductions.

For a complete :class:`~feynkit.family.IntegralFamily`, :func:`derivative` writes the
derivative of an integral J(n) with respect to a kinematic invariant (a squared mass, or a
symbol of the products of the external momenta) as a combination of integrals of the family.
:func:`system_integrals` lists the integrals to reduce for a set of masters,
:func:`kira_reductions` reads Kira's reductions of them into the family's signs and symbols,
and :func:`connection_matrix` and :func:`line_system` assemble the system Y' = M Y of the
masters: in one invariant, or along a line z(t) = z0 + t v in the space of invariants. The
matrix of :func:`line_system` with a rational dimension is what
:func:`feynkit.deq.local_analysis` takes.

Method
------
A mass enters only the constant of a function, and d/dc D^(-n) = -n D^(-n-1) (Weinzierl,
Feynman Integrals, Springer 2022, Eqs. (6.48)-(6.50), pp. 167-168). For the external
invariants, O_jk = p_j . d/dp_k acts on the integrand, the scalar products it produces are
written back in the functions of the complete family, and, with G the Gram matrix of the
independent external momenta,

    d/dx J = (1/2) sum_jk (G^(-1) dG/dx)_jk O_jk J + sum_alpha (dc_alpha/dx) (-n_alpha) J(n + e_alpha),

the chain rule for a function of the symmetric matrix G (Argeri and Mastrolia,
arXiv:0707.4037, Sec. 4.1, Eqs. (32)-(36), pp. 14-15; Gehrmann and Remiddi,
arXiv:hep-ph/9912329, Eq. (3.1), p. 5). The derivation is in the design note,
docs/design/2026-12-01-family-systems.md.

Integrals are J(n) = int prod d^D l/(i pi^(D/2)) prod_alpha D_alpha^(-n_alpha) with feynkit's
functions -q^2 + m^2; the normalisation does not depend on the invariants. Nothing here runs
an IBP program.
"""

from __future__ import annotations

import numbers
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path

import sympy as sp

from .core.exceptions import ValidationError
from .exporters.kira import KiraJob, read_reductions, read_trivial_sectors
from .family import IntegralFamily, _gram

__all__ = [
    "Reductions",
    "connection_matrix",
    "derivative",
    "family_invariants",
    "kira_reductions",
    "line_system",
    "system_integrals",
]

Index = tuple[int, ...]
Combination = dict[Index, sp.Expr]


def _gram_matrix(family: IntegralFamily) -> sp.Matrix:
    externals = family.routing.externals
    if not externals:
        return sp.zeros(0, 0)
    gram = _gram(family.integral, externals + 1)
    return sp.Matrix(externals, externals, lambda k, m: sp.expand(gram[k][m]))


def family_invariants(family: IntegralFamily) -> tuple[sp.Symbol, ...]:
    """
    The invariants of a family: the free symbols of its Gram matrix and of its masses.

    The Gram matrix is that of the independent external momenta p_1, ..., p_E of the routing,
    written in the integral's momentum products; the masses are the constants of the
    functions. Every integral of the family is a function of these symbols. Sorted by name.
    """
    symbols: set[sp.Symbol] = set(_gram_matrix(family).free_symbols)
    for f in family.functions:
        symbols |= sp.sympify(f.constant).free_symbols
    return tuple(sorted(symbols, key=lambda s: s.name))


def _invariant(family: IntegralFamily, invariant: object) -> sp.Symbol:
    """The family's symbol for an invariant given as a symbol or a name."""
    name = invariant.name if isinstance(invariant, sp.Symbol) else invariant
    for s in family_invariants(family):
        if s.name == name:
            return s
    names = ", ".join(s.name for s in family_invariants(family)) or "none"
    raise ValidationError(f"{invariant!r} is not an invariant of the family; they are {names}")


def _add(out: Combination, index: Index, value: sp.Expr) -> None:
    out[index] = out.get(index, sp.Integer(0)) + value


def _shift(n: Index, up: int, down: int | None = None) -> Index:
    out = list(n)
    out[up] += 1
    if down is not None:
        out[down] -= 1
    return tuple(out)


def _clean(out: Combination) -> Combination:
    cleaned = {}
    for index, value in out.items():
        value = sp.factor(sp.cancel(sp.together(value)))
        if value != 0:
            cleaned[index] = value
    return dict(sorted(cleaned.items()))


def _momentum_derivative(family: IntegralFamily, n: Index, j: int, k: int) -> Combination:
    """
    O_jk J(n), O_jk = p_j . d/dp_k on the integrand, as a combination of integrals.

    j and k count from 0. The coefficients are polynomials in the invariants.
    """
    loops, externals = family.routing.loops, family.routing.externals
    gram = _gram_matrix(family)
    products = [[gram[a, b] for b in range(externals)] for a in range(externals)]
    inverse = sp.Matrix(
        [
            [sp.Rational(x.numerator, x.denominator) for x in row]
            for row in family.coefficient_matrix
        ]
    ).inv()
    offsets = [f.offset(products) for f in family.functions]
    # The column of l_i . p_j among the scalar products.
    column = loops * (loops + 1) // 2
    out: Combination = {}
    for alpha, f in enumerate(family.functions):
        if n[alpha] == 0:
            continue
        factor = -n[alpha]
        raised = _shift(n, alpha)
        b, e = f.linear, f.external
        for i in range(loops):
            weight = b[i][k]
            if not weight:
                continue
            row = inverse.row(column + i * externals + j)
            for beta in range(family.size):
                if row[beta] == 0:
                    continue
                coefficient = 2 * factor * sp.Rational(weight.numerator, weight.denominator)
                coefficient *= row[beta]
                _add(out, _shift(n, alpha, beta), coefficient)
                _add(out, raised, -coefficient * offsets[beta])
        for m in range(externals):
            weight = e[k][m]
            if weight:
                value = 2 * factor * sp.Rational(weight.numerator, weight.denominator)
                _add(out, raised, value * gram[j, m])
    return out


def derivative(family: IntegralFamily, n: Sequence[int], invariant: object) -> Combination:
    """
    The derivative of J(n) with respect to an invariant, as {index: coefficient}.

    The coefficients are rational functions of the invariants; they do not depend on the
    dimension. A mass that enters both a propagator and the external kinematics, as on an
    on-shell leg, is differentiated in both.

    Parameters
    ----------
    family
        A complete family.
    n
        One integer index per function; an ISP has an index of at most zero.
    invariant
        A symbol of :func:`family_invariants`, or its name.

    Raises
    ------
    ValidationError
        If the family is not complete, n is not an index of it, the invariant is not one of
        the family's, or the Gram matrix of the external momenta is singular while the
        invariant enters it.
    """
    if not family.complete:
        raise ValidationError(
            "the family is not complete, so its scalar products are not all known"
        )
    index = family._indices(n)
    x = _invariant(family, invariant)
    out: Combination = {}
    gram = _gram_matrix(family)
    change = gram.diff(x) if gram.rows else gram
    if change.rows and not change.is_zero_matrix:
        det = sp.factor(gram.det())
        if det == 0:
            raise ValidationError(
                "the Gram matrix of the external momenta is singular, so a derivative in the "
                "external invariants is not defined by the momenta"
            )
        weights = gram.inv() * change
        for j in range(gram.rows):
            for k in range(gram.rows):
                if weights[j, k] == 0:
                    continue
                for term, value in _momentum_derivative(family, index, j, k).items():
                    _add(out, term, weights[j, k] * value / 2)
    for alpha, f in enumerate(family.functions):
        slope = sp.diff(sp.sympify(f.constant), x)
        if slope != 0 and index[alpha] != 0:
            _add(out, _shift(index, alpha), -index[alpha] * slope)
    return _clean(out)


def system_integrals(
    family: IntegralFamily,
    masters: Iterable[Sequence[int]],
    invariants: Iterable[object] | None = None,
) -> tuple[Index, ...]:
    """
    The integrals to reduce for the system of the masters: the masters and their derivatives.

    Parameters
    ----------
    family
        A complete family.
    masters
        The master integrals, as index tuples.
    invariants
        The invariants to differentiate in; by default all of :func:`family_invariants`.

    Returns
    -------
    tuple of index tuples
        Sorted; pass them as ``integrals`` to :func:`~feynkit.exporters.kira_job`.
    """
    chosen = family_invariants(family) if invariants is None else list(invariants)
    needed: set[Index] = set()
    for m in masters:
        needed.add(family._indices(m))
        for x in chosen:
            needed.update(derivative(family, m, x))
    return tuple(sorted(needed))


@dataclass(frozen=True)
class Reductions:
    """
    IBP reductions of a family: each integral as a combination of masters.

    Attributes
    ----------
    table
        {n: {m: c_m}}, J(n) = sum_m c_m J(m), in the family's signs and symbols, the
        dimension as the symbol of the integral.
    zero_sectors
        Sector identities N_id whose integrals vanish.
    """

    table: Mapping[Index, Mapping[Index, sp.Expr]]
    zero_sectors: frozenset[int] = field(default_factory=frozenset)

    def express(
        self, family: IntegralFamily, n: Sequence[int], masters: Sequence[Index]
    ) -> Mapping[Index, sp.Expr]:
        """
        J(n) as {master: coefficient}.

        Raises
        ------
        ValidationError
            If n is neither a master, nor in a zero sector, nor reduced by the table, or its
            reduction uses an integral that is not among the masters.
        """
        index = family._indices(n)
        if index in masters:
            return {index: sp.Integer(1)}
        if family.sector_id(index) in self.zero_sectors:
            return {}
        if index not in self.table:
            raise ValidationError(f"the reductions do not express the integral {index}")
        row = self.table[index]
        stray = [m for m in row if m not in masters]
        if stray:
            raise ValidationError(
                f"the reduction of {index} uses {stray[0]}, which is not among the masters; "
                "reduce with the same masters as the masters job"
            )
        return row


def kira_reductions(family: IntegralFamily, job: KiraJob, directory: str | Path) -> Reductions:
    """
    The reductions of a Kira run, in the family's signs and symbols.

    Reads ``kira_integrals.inc`` (:func:`~feynkit.exporters.read_reductions`) and the zero
    sectors (:func:`~feynkit.exporters.read_trivial_sectors`) under the job directory. Kira's
    integrals are J^K(n) = sigma(n) J(n) with sigma(n) = prod s_alpha^(n_alpha) for the signs
    of the job, so J^K(n) = sum c_m J^K(m) becomes J(n) = sum sigma(n) sigma(m) c_m J(m). The
    invariants get back the family's symbols by ``job.symbols`` and ``d`` becomes the dimension
    of the integral.

    Parameters
    ----------
    family
        The family that the job was written from.
    job
        The job, from :func:`~feynkit.exporters.kira_job` with ``integrals``.
    directory
        The job directory after the run.

    Raises
    ------
    ValidationError
        As the readers raise, or if the job's signs do not fit the family.
    """
    if len(job.signs) != family.size:
        raise ValidationError(
            f"the job has {len(job.signs)} functions; the family has {family.size}"
        )
    renamed = dict(job.symbols)
    names = {sp.Symbol(renamed.get(s.name, s.name)): s for s in family_invariants(family)}
    names[sp.Symbol("d")] = family.integral.dimension

    def sign(n: Index) -> int:
        return -1 if sum(e for s, e in zip(job.signs, n, strict=True) if s < 0) % 2 else 1

    table: dict[Index, dict[Index, sp.Expr]] = {}
    kira_names = [symbol.name for symbol in names if symbol.name != "d"]
    for n, row in read_reductions(directory, job.name, kira_names).items():
        table[n] = {m: sign(n) * sign(m) * c.xreplace(names) for m, c in row.items()}
    count = len(family.integral.graph.get_internal_edges())
    zero = read_trivial_sectors(directory, job.name, propagators=count)
    return Reductions(table=table, zero_sectors=zero)


def _masters(family: IntegralFamily, masters: Iterable[Sequence[int]]) -> list[Index]:
    out = [family._indices(m) for m in masters]
    if not out or len(set(out)) != len(out):
        raise ValidationError("the masters must be a non-empty list of distinct integrals")
    return out


def connection_matrix(
    family: IntegralFamily,
    masters: Iterable[Sequence[int]],
    reductions: Reductions,
    invariant: object,
) -> sp.Matrix:
    """
    M^x with d/dx J(m_i) = sum_k M^x_ik J(m_k), in the invariants and the dimension.

    Raises
    ------
    ValidationError
        As :func:`derivative` and :meth:`Reductions.express` raise.
    """
    basis = _masters(family, masters)
    out = sp.zeros(len(basis), len(basis))
    for i, m in enumerate(basis):
        for n, c in derivative(family, m, invariant).items():
            for master, value in reductions.express(family, n, basis).items():
                out[i, basis.index(master)] += c * value
    return out.applyfunc(lambda e: sp.factor(sp.cancel(sp.together(e))))


def _rational(value: object, where: str) -> sp.Rational:
    if isinstance(value, numbers.Rational) and not isinstance(value, bool):
        return sp.Rational(int(value.numerator), int(value.denominator))
    raise ValidationError(f"{where} must be an integer or a Fraction; got {value!r}")


def _substitute(expr: sp.Expr, values: Mapping[sp.Symbol, sp.Expr], where: str) -> sp.Expr:
    """A rational function at values, with an error where its denominator vanishes."""
    numerator, denominator = sp.fraction(sp.together(expr))
    den = sp.expand(denominator.xreplace(values))
    if den == 0:
        raise ValidationError(f"{where} has a denominator that vanishes on the line")
    return sp.cancel(sp.expand(numerator.xreplace(values)) / den)


def line_system(
    family: IntegralFamily,
    masters: Iterable[Sequence[int]],
    reductions: Reductions,
    base: Mapping[object, int | Fraction],
    direction: Mapping[object, int | Fraction],
    *,
    dimension: int | Fraction | None = None,
    variable: sp.Symbol | None = None,
) -> sp.Matrix:
    """
    M(t) with dY/dt = M(t) Y for the masters along the line z(t) = base + t direction.

    M(t) = sum_x v_x M^x(z(t)). The line and the dimension are put into each derivative and
    reduction coefficient before they are combined, so only rational functions of t are
    added. With a rational dimension the matrix is over Q(t), as
    :func:`feynkit.deq.local_analysis` takes it; with ``dimension=None`` the dimension stays the
    symbol of the integral.

    Parameters
    ----------
    family, masters, reductions
        As for :func:`connection_matrix`.
    base
        z0: a rational value for every invariant of :func:`family_invariants`, keyed by symbol
        or name.
    direction
        v: rational components, keyed as base; an invariant left out has component 0.
    dimension
        A rational dimension, or None.
    variable
        t; by default the symbol ``t``.

    Raises
    ------
    ValidationError
        If an invariant has no base value, a value is not rational, the direction is zero, a
        coefficient has a pole along the whole line, or as :func:`connection_matrix` raises.
    """
    t = sp.Symbol("t") if variable is None else variable
    if not isinstance(t, sp.Symbol):
        raise ValidationError(f"the variable must be a SymPy symbol; got {variable!r}")
    invariants = family_invariants(family)
    if t.name in {s.name for s in invariants} | {str(family.integral.dimension)}:
        raise ValidationError(f"the variable {t} is a symbol of the family")
    z0 = {_invariant(family, k): _rational(v, f"the base value of {k}") for k, v in base.items()}
    v = {_invariant(family, k): _rational(x, f"the direction of {k}") for k, x in direction.items()}
    missing = [s.name for s in invariants if s not in z0]
    if missing:
        raise ValidationError(f"the base point has no value for {', '.join(missing)}")
    if all(x == 0 for x in v.values()):
        raise ValidationError("the direction of the line is zero")
    values: dict[sp.Symbol, sp.Expr] = {s: z0[s] + v.get(s, 0) * t for s in invariants}
    if dimension is not None:
        values[family.integral.dimension] = _rational(dimension, "the dimension")
    basis = _masters(family, masters)
    cache: dict[Index, dict[Index, sp.Expr]] = {}
    out = sp.zeros(len(basis), len(basis))
    for i, m in enumerate(basis):
        total: Combination = {}
        for x, slope in v.items():
            if slope:
                for n, c in derivative(family, m, x).items():
                    _add(total, n, slope * c)
        for n, c in total.items():
            c_line = _substitute(c, values, f"the derivative of {m}")
            if c_line == 0:
                continue
            if n not in cache:
                cache[n] = {
                    k: _substitute(sp.sympify(value), values, f"the reduction of {n}")
                    for k, value in reductions.express(family, n, basis).items()
                }
            for master, value in cache[n].items():
                out[i, basis.index(master)] += c_line * value
    return out.applyfunc(lambda e: sp.factor(sp.cancel(sp.together(e))))
