"""
Local analysis of linear differential systems.

For a system Y' = M(t) Y with M a square matrix of rational functions of t over Q,
:func:`singular_places` lists the places at which M has a pole (monic irreducible polynomials in
t, and infinity), and :func:`local_exponents` decides whether such a place is a regular
singularity and returns the local exponents there with multiplicities. :func:`local_analysis` does
both for every pole. :func:`fit_affine_exponents` fits exponents that are affine in one parameter
from several rational values of it and checks the fit at a further value.

Method
------
At each place the matrix is expanded as a Laurent series in a local parameter x (x = t - alpha
at a root alpha of the place, x = 1/t at infinity) and reduced to a simple pole by the
rank-lowering step of Lee, arXiv:1411.0911, Sec. 3 (pp. 4-8), a form of Moser's reduction.
Moser's criterion, as Barkatou and Maddah state it (arXiv:1401.5438, pp. 3-4), decides when no
further reduction exists, and the place is then irregular. At a regular place the exponents are
the eigenvalues of the residue of the simple-pole form reached. All arithmetic is exact: over Q
at places of degree one and at infinity, and in the residue field Q[t]/(f) at a place f of higher
degree.

What is invariant
-----------------
Regularity does not depend on the basis. A change of basis holomorphic and invertible at the
place conjugates the residue of a simple pole, so when the given M already has a simple pole the
exponents returned are exactly invariant under such changes. Under a change of basis with poles at
the place only the multiset of exponents modulo the integers, with multiplicities, is invariant
(Lee, Prop. 1 p. 8, Claim 3 and Eq. (3.33) p. 9): the exponents e^(2 pi i lambda) of the local
monodromy.

The design note is docs/design/2026-12-01-linear-systems.md.
"""

from __future__ import annotations

import itertools
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import sympy as sp

from .core.exceptions import ComputationError, ValidationError

__all__ = [
    "EXPONENT_SYMBOL",
    "LocalExponents",
    "Place",
    "fit_affine_exponents",
    "local_analysis",
    "local_exponents",
    "singular_places",
]

#: The symbol in which characteristic polynomials of residues are returned.
EXPONENT_SYMBOL = sp.Symbol("lambda")

# Extra Laurent coefficients kept beyond the bound on the number of reduction steps.
_PRECISION_MARGIN = 3


# ---------------------------------------------------------------------------
# Residue fields
# ---------------------------------------------------------------------------


class _NumberFieldElement:
    """An element of Q[t]/(f), stored as its coefficients in 1, t, ..., t^(d-1)."""

    __slots__ = ("c", "field")

    def __init__(self, field: _NumberField, c: tuple[Fraction, ...]) -> None:
        self.field = field
        self.c = c

    def _coerce(self, other: Any) -> _NumberFieldElement:
        if isinstance(other, _NumberFieldElement):
            return other
        return self.field.convert(Fraction(other))

    def __add__(self, other: Any) -> _NumberFieldElement:
        o = self._coerce(other)
        return _NumberFieldElement(
            self.field, tuple(a + b for a, b in zip(self.c, o.c, strict=True))
        )

    __radd__ = __add__

    def __neg__(self) -> _NumberFieldElement:
        return _NumberFieldElement(self.field, tuple(-a for a in self.c))

    def __sub__(self, other: Any) -> _NumberFieldElement:
        return self + (-self._coerce(other))

    def __rsub__(self, other: Any) -> _NumberFieldElement:
        return self._coerce(other) - self

    def __mul__(self, other: Any) -> _NumberFieldElement:
        if not isinstance(other, _NumberFieldElement):
            q = Fraction(other)
            return _NumberFieldElement(self.field, tuple(a * q for a in self.c))
        return self.field.reduce(_poly_mul(list(self.c), list(other.c)))

    __rmul__ = __mul__

    def inverse(self) -> _NumberFieldElement:
        return self.field.inverse(self)

    def __truediv__(self, other: Any) -> _NumberFieldElement:
        if not isinstance(other, _NumberFieldElement):
            q = Fraction(other)
            return _NumberFieldElement(self.field, tuple(a / q for a in self.c))
        return self * other.inverse()

    def __rtruediv__(self, other: Any) -> _NumberFieldElement:
        return self._coerce(other) * self.inverse()

    def __bool__(self) -> bool:
        return any(self.c)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, (int, Fraction)):
            other = self.field.convert(Fraction(other))
        if not isinstance(other, _NumberFieldElement):
            return NotImplemented
        return self.c == other.c

    def __hash__(self) -> int:
        return hash(self.c)

    def is_rational(self) -> bool:
        return not any(self.c[1:])

    def __repr__(self) -> str:
        return f"_NumberFieldElement({list(self.c)})"


class _NumberField:
    """The residue field Q[t]/(f) of a monic irreducible f of degree d >= 2."""

    def __init__(self, modulus: list[Fraction]) -> None:
        # modulus: coefficients of f, lowest degree first, monic.
        self.modulus = modulus
        self.degree = len(modulus) - 1
        self.zero = self.convert(Fraction(0))
        self.one = self.convert(Fraction(1))
        gen = [Fraction(0)] * self.degree
        gen[1] = Fraction(1)
        self.gen = _NumberFieldElement(self, tuple(gen))

    def convert(self, q: Fraction) -> _NumberFieldElement:
        c = [Fraction(0)] * self.degree
        c[0] = Fraction(q)
        return _NumberFieldElement(self, tuple(c))

    def reduce(self, coeffs: list[Fraction]) -> _NumberFieldElement:
        c = list(coeffs)
        d = self.degree
        for k in range(len(c) - 1, d - 1, -1):
            a = c[k]
            if a:
                for j in range(d + 1):
                    c[k - d + j] -= a * self.modulus[j]
        c = (c + [Fraction(0)] * d)[:d]
        return _NumberFieldElement(self, tuple(c))

    def inverse(self, e: _NumberFieldElement) -> _NumberFieldElement:
        if not e:
            raise ZeroDivisionError("inverse of zero in a residue field")
        # Extended Euclid: s e + u f = 1.
        r0, r1 = list(self.modulus), _trim(list(e.c))
        s0: list[Fraction] = [Fraction(0)]
        s1: list[Fraction] = [Fraction(1)]
        while len(r1) > 1 or (len(r1) == 1 and r1[0] != 1):
            if len(r1) == 1:
                inv = 1 / r1[0]
                return self.reduce([a * inv for a in s1])
            q, r = _poly_divmod(r0, r1)
            r0, r1 = r1, r
            s0, s1 = s1, _poly_sub(s0, _poly_mul(q, s1))
        return self.reduce(s1)


Mat = list[list[Any]]


def _trim(p: list[Fraction]) -> list[Fraction]:
    while len(p) > 1 and not p[-1]:
        p.pop()
    return p


def _poly_mul(a: list[Any], b: list[Any]) -> list[Any]:
    out: list[Any] = [a[0] * 0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] = out[i + j] + x * y
    return out


def _poly_sub(a: list[Fraction], b: list[Fraction]) -> list[Fraction]:
    n = max(len(a), len(b))
    a = a + [Fraction(0)] * (n - len(a))
    b = b + [Fraction(0)] * (n - len(b))
    return _trim([x - y for x, y in zip(a, b, strict=True)])


def _poly_divmod(a: list[Fraction], b: list[Fraction]) -> tuple[list[Fraction], list[Fraction]]:
    a = list(a)
    b = _trim(list(b))
    if len(a) < len(b):
        return [Fraction(0)], _trim(a)
    q = [Fraction(0)] * (len(a) - len(b) + 1)
    lead = b[-1]
    for k in range(len(a) - len(b), -1, -1):
        c = a[k + len(b) - 1] / lead
        q[k] = c
        if c:
            for j, bj in enumerate(b):
                a[k + j] -= c * bj
    return _trim(q), _trim(a[: len(b) - 1] or [Fraction(0)])


# ---------------------------------------------------------------------------
# Linear algebra over a field (lists of lists; entries support + - * / and bool)
# ---------------------------------------------------------------------------


def _zeros(n: int, m: int, zero: Any) -> Mat:
    return [[zero] * m for _ in range(n)]


def _identity(n: int, zero: Any, one: Any) -> Mat:
    return [[one if i == j else zero for j in range(n)] for i in range(n)]


def _matmul(a: Mat, b: Mat) -> Mat:
    zero = b[0][0] * 0
    out = []
    for row in a:
        new = [zero] * len(b[0])
        for k, x in enumerate(row):
            if x:
                bk = b[k]
                for j in range(len(new)):
                    if bk[j]:
                        new[j] = new[j] + x * bk[j]
        out.append(new)
    return out


def _matadd(*ms: Mat) -> Mat:
    out = [list(r) for r in ms[0]]
    for m in ms[1:]:
        for i, row in enumerate(m):
            for j, x in enumerate(row):
                if x:
                    out[i][j] = out[i][j] + x
    return out


def _is_zero(a: Mat) -> bool:
    return not any(x for row in a for x in row)


def _rref(a: Mat) -> tuple[Mat, list[int]]:
    m = [list(r) for r in a]
    pivots: list[int] = []
    row = 0
    ncols = len(m[0]) if m else 0
    for col in range(ncols):
        piv = next((i for i in range(row, len(m)) if m[i][col]), None)
        if piv is None:
            continue
        m[row], m[piv] = m[piv], m[row]
        inv = 1 / m[row][col]
        m[row] = [x * inv for x in m[row]]
        for i in range(len(m)):
            if i != row and m[i][col]:
                f = m[i][col]
                m[i] = [x - f * y for x, y in zip(m[i], m[row], strict=True)]
        pivots.append(col)
        row += 1
        if row == len(m):
            break
    return m, pivots


def _rank(a: Mat) -> int:
    if not a:
        return 0
    return len(_rref(a)[1])


def _nullspace(a: Mat, zero: Any, one: Any) -> list[list[Any]]:
    """A basis of the right kernel of a."""
    ncols = len(a[0])
    r, pivots = _rref(a)
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for fcol in free:
        v = [zero] * ncols
        v[fcol] = one
        for i, pc in enumerate(pivots):
            v[pc] = -r[i][fcol]
        basis.append(v)
    return basis


def _inverse(a: Mat, zero: Any, one: Any) -> Mat:
    n = len(a)
    aug = [list(a[i]) + _identity(n, zero, one)[i] for i in range(n)]
    r, pivots = _rref(aug)
    if pivots[:n] != list(range(n)):
        raise ComputationError("internal: a change of basis is singular")
    return [row[n:] for row in r]


def _in_span(vectors: list[list[Any]], target: list[Any], zero: Any) -> list[Any] | None:
    """Coefficients c with sum c_j vectors_j = target, or None."""
    if not vectors:
        return [] if not any(target) else None
    m = len(target)
    aug = [[v[i] for v in vectors] + [target[i]] for i in range(m)]
    r, pivots = _rref(aug)
    k = len(vectors)
    if k in pivots:
        return None
    c = [zero] * k
    for i, pc in enumerate(pivots):
        c[pc] = r[i][k]
    return c


def _det(a: Mat) -> Any:
    m = [list(r) for r in a]
    n = len(m)
    det = m[0][0] * 0 + 1
    for col in range(n):
        piv = next((i for i in range(col, n) if m[i][col]), None)
        if piv is None:
            return m[0][0] * 0
        if piv != col:
            m[col], m[piv] = m[piv], m[col]
            det = -det
        det = det * m[col][col]
        inv = 1 / m[col][col]
        for i in range(col + 1, n):
            if m[i][col]:
                f = m[i][col] * inv
                m[i] = [x - f * y for x, y in zip(m[i], m[col], strict=True)]
    return det


def _charpoly(a: Mat, zero: Any, one: Any) -> list[Any]:
    """Coefficients of det(lambda I - a), highest degree first (Faddeev-LeVerrier)."""
    n = len(a)
    coeffs = [one]
    mk = _zeros(n, n, zero)
    ident = _identity(n, zero, one)
    for k in range(1, n + 1):
        mk = _matadd(_matmul(a, mk), [[coeffs[-1] * x for x in row] for row in ident])
        amk = _matmul(a, mk)
        tr = zero
        for i in range(n):
            tr = tr + amk[i][i]
        coeffs.append(-tr / k)
    return coeffs


def _jordan_chains(nil: Mat, zero: Any, one: Any) -> list[list[list[Any]]]:
    """Jordan chains [u0, ..., u_k] of a nilpotent matrix, with nil u_(a+1) = u_a, nil u0 = 0.

    Chains come in order of decreasing length, and together form a basis.
    """
    n = len(nil)
    powers = [_identity(n, zero, one)]
    while not _is_zero(powers[-1]):
        powers.append(_matmul(nil, powers[-1]))
    index = len(powers) - 1
    kernels: list[list[list[Any]]] = [[]] + [
        _nullspace(powers[j], zero, one) for j in range(1, index + 1)
    ]
    tops: list[tuple[list[Any], int]] = []
    for j in range(index, 0, -1):
        span = list(kernels[j - 1])
        for w, h in tops:
            v = w
            for _ in range(h - j):
                v = _matvec(nil, v)
            span.append(v)
        current = _rank([list(col) for col in zip(*span, strict=True)]) if span else 0
        for b in kernels[j]:
            trial = span + [b]
            rk = _rank([list(col) for col in zip(*trial, strict=True)])
            if rk > current:
                span, current = trial, rk
                tops.append((b, j))
    chains = []
    for w, h in tops:
        chain = [w]
        for _ in range(h - 1):
            chain.append(_matvec(nil, chain[-1]))
        chains.append(chain[::-1])
    return chains


def _matvec(a: Mat, v: list[Any]) -> list[Any]:
    zero = v[0] * 0
    out = []
    for row in a:
        s = zero
        for x, y in zip(row, v, strict=True):
            if x and y:
                s = s + x * y
        out.append(s)
    return out


# ---------------------------------------------------------------------------
# Input and places
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Place:
    """A place of Q(t): a monic irreducible polynomial in the variable, or infinity.

    Attributes
    ----------
    polynomial : sympy.Expr or None
        The monic irreducible polynomial, or None for infinity.
    variable : sympy.Symbol
        The variable t.
    """

    polynomial: sp.Expr | None
    variable: sp.Symbol

    @property
    def is_infinity(self) -> bool:
        """Whether this is the place at infinity."""
        return self.polynomial is None

    @property
    def degree(self) -> int:
        """The degree of the place (1 for infinity)."""
        if self.polynomial is None:
            return 1
        return int(sp.degree(self.polynomial, self.variable))

    def __str__(self) -> str:
        return "oo" if self.polynomial is None else str(self.polynomial)


def _entry_parts(expr: sp.Expr, t: sp.Symbol) -> tuple[list[Fraction], list[Fraction]] | None:
    """Numerator and denominator coefficient lists (lowest degree first), or None for zero."""
    expr = sp.cancel(sp.together(sp.sympify(expr)))
    if expr == 0:
        return None
    if expr.has(sp.Float):
        raise ValidationError(f"entry {expr} has a floating-point coefficient; use rationals")
    num, den = sp.fraction(expr)
    try:
        pn = sp.Poly(num, t, domain=sp.QQ)
        pd = sp.Poly(den, t, domain=sp.QQ)
    except (sp.PolynomialError, sp.CoercionFailed) as exc:
        raise ValidationError(
            f"entry {expr} is not a rational function of {t} over Q; substitute numbers for "
            "every parameter"
        ) from exc
    to_f = lambda c: Fraction(int(c.numerator), int(c.denominator))  # noqa: E731
    return [to_f(c) for c in pn.all_coeffs()[::-1]], [to_f(c) for c in pd.all_coeffs()[::-1]]


def _parse_matrix(
    matrix: Any, t: sp.Symbol
) -> tuple[int, list[list[tuple[list[Fraction], list[Fraction]] | None]]]:
    m = sp.Matrix(matrix)
    if m.rows != m.cols or m.rows == 0:
        raise ValidationError(f"the matrix must be square and non-empty, got {m.rows}x{m.cols}")
    if not isinstance(t, sp.Symbol):
        raise ValidationError(f"the variable must be a sympy Symbol, got {t!r}")
    parts = [[_entry_parts(m[i, j], t) for j in range(m.cols)] for i in range(m.rows)]
    return m.rows, parts


def _parse_place(place: Any, t: sp.Symbol) -> Place:
    if isinstance(place, Place):
        return place
    if place is None or place == sp.oo or (isinstance(place, str) and place in ("oo", "inf")):
        return Place(None, t)
    try:
        poly = sp.Poly(place, t, domain=sp.QQ)
    except (sp.PolynomialError, sp.CoercionFailed) as exc:
        raise ValidationError(f"place {place} is not a polynomial in {t} over Q") from exc
    if poly.degree() < 1:
        raise ValidationError(f"place {place} has degree below one")
    _, factors = poly.factor_list()
    if len(factors) != 1 or factors[0][1] != 1:
        raise ValidationError(f"place {place} is not irreducible over Q")
    return Place(poly.monic().as_expr(), t)


def singular_places(matrix: Any, variable: sp.Symbol) -> list[Place]:
    """The places at which the matrix of a system Y' = M Y has a pole.

    Parameters
    ----------
    matrix : sympy.Matrix or nested sequence
        Square matrix M of rational functions of ``variable`` with rational coefficients.
    variable : sympy.Symbol
        The variable t.

    Returns
    -------
    list of Place
        The monic irreducible factors over Q of the denominators of the entries, ordered by degree
        and then by their printed form, followed by infinity if x^(-2) M(1/x) has a pole at x = 0.
        These are poles of the given M; a change of basis can create or remove apparent ones
        (design note, "Definitions").
    """
    _, parts = _parse_matrix(matrix, variable)
    factors: set[sp.Expr] = set()
    infinite = False
    for row in parts:
        for e in row:
            if e is None:
                continue
            num, den = e
            # Order at infinity of the entry of -x^(-2) M(1/x): deg(den) - deg(num) - 2.
            if len(_trim(list(den))) - len(_trim(list(num))) - 2 < 0:
                infinite = True
            pd = sp.Poly(list(reversed(den)), variable, domain=sp.QQ)
            for f, _mult in pd.factor_list()[1]:
                factors.add(f.monic().as_expr())
    places = [
        Place(f, variable)
        for f in sorted(factors, key=lambda f: (sp.degree(f, variable), sp.default_sort_key(f)))
    ]
    if infinite:
        places.append(Place(None, variable))
    return places


# ---------------------------------------------------------------------------
# Laurent expansions at a place
# ---------------------------------------------------------------------------


class _Field:
    """The field of a computation: Q (elements Fraction) or a residue field."""

    def __init__(self, nf: _NumberField | None) -> None:
        self.nf = nf
        self.zero: Any = nf.zero if nf else Fraction(0)
        self.one: Any = nf.one if nf else Fraction(1)

    def convert(self, q: Fraction) -> Any:
        return self.nf.convert(q) if self.nf else Fraction(q)


def _series_quotient(a: list[Any], b: list[Any], terms: int, zero: Any) -> list[Any]:
    """The first ``terms`` coefficients of a/b for power series with b[0] != 0."""
    inv0 = 1 / b[0]
    out: list[Any] = []
    for k in range(terms):
        s = a[k] if k < len(a) else zero
        for j in range(1, min(k, len(b) - 1) + 1):
            if b[j]:
                s = s - b[j] * out[k - j]
        out.append(s * inv0)
    return out


def _taylor_shift(p: list[Fraction], alpha: Any, field: _Field) -> list[Any]:
    """Coefficients in x of p(alpha + x), lowest degree first."""
    out: list[Any] = [field.zero]
    for c in reversed(p):
        # out = out * (x + alpha) + c
        new = [field.zero] * (len(out) + 1)
        for i, x in enumerate(out):
            new[i + 1] = new[i + 1] + x
            new[i] = new[i] + x * alpha
        new[0] = new[0] + field.convert(c)
        out = new
    return out


def _first_nonzero(p: list[Any]) -> int:
    return next(i for i, x in enumerate(p) if x)


def _local_entries(
    parts: list[list[tuple[list[Fraction], list[Fraction]] | None]],
    place: Place,
    field: _Field,
) -> list[list[tuple[int, list[Any], list[Any]] | None]]:
    """Each entry as x^v a(x)/b(x) with a(0), b(0) non-zero, in the local parameter x."""
    out: list[list[tuple[int, list[Any], list[Any]] | None]] = []
    for row in parts:
        new_row: list[tuple[int, list[Any], list[Any]] | None] = []
        for e in row:
            if e is None:
                new_row.append(None)
                continue
            num, den = (_trim(list(e[0])), _trim(list(e[1])))
            if place.is_infinity:
                a = [field.convert(-c) for c in reversed(num)]
                b = [field.convert(c) for c in reversed(den)]
                new_row.append((len(den) - len(num) - 2, a, b))
            else:
                alpha = field.nf.gen if field.nf else field.convert(_rational_root(place))
                a = _taylor_shift(num, alpha, field)
                b = _taylor_shift(den, alpha, field)
                va, vb = _first_nonzero(a), _first_nonzero(b)
                new_row.append((va - vb, a[va:], b[vb:]))
        out.append(new_row)
    return out


def _rational_root(place: Place) -> Fraction:
    poly = sp.Poly(place.polynomial, place.variable, domain=sp.QQ)
    c0 = -poly.all_coeffs()[1] / poly.all_coeffs()[0]
    return Fraction(int(c0.p), int(c0.q))


class _Series:
    """A truncated Laurent series of n x n matrices: coefficients of x^low, ..., x^high."""

    def __init__(self, low: int, coeffs: list[Mat], field: _Field, n: int) -> None:
        self.low = low
        self.coeffs = coeffs
        self.field = field
        self.n = n
        self._normalise()

    @property
    def high(self) -> int:
        return self.low + len(self.coeffs) - 1

    def _normalise(self) -> None:
        while self.coeffs and _is_zero(self.coeffs[0]):
            self.coeffs.pop(0)
            self.low += 1

    def coeff(self, k: int) -> Mat:
        if k < self.low:
            return _zeros(self.n, self.n, self.field.zero)
        if k > self.high:
            raise ComputationError(
                f"internal: Laurent expansion exhausted (needed x^{k}, have up to x^{self.high})"
            )
        return self.coeffs[k - self.low]


def _expand(
    local: list[list[tuple[int, list[Any], list[Any]] | None]], n: int, field: _Field, high: int
) -> _Series:
    vals = [e[0] for row in local for e in row if e is not None]
    if not vals:
        return _Series(high + 1, [], field, n)
    low = min(vals)
    coeffs = [_zeros(n, n, field.zero) for _ in range(high - low + 1)]
    for i, row in enumerate(local):
        for j, e in enumerate(row):
            if e is None:
                continue
            v, a, b = e
            if v > high:
                continue
            series = _series_quotient(a, b, high - v + 1, field.zero)
            for k, c in enumerate(series):
                coeffs[v + k - low][i][j] = c
    return _Series(low, coeffs, field, n)


# ---------------------------------------------------------------------------
# Reduction to a simple pole
# ---------------------------------------------------------------------------


def _shear(series: _Series, proj: Mat) -> _Series:
    """The series of (Pb + x P) M (Pb + P/x) + P/x, Pb = I - P (design note, "The step")."""
    n, field = series.n, series.field
    ident = _identity(n, field.zero, field.one)
    pbar = [[ident[i][j] - proj[i][j] for j in range(n)] for i in range(n)]
    low, high = series.low - 1, series.high - 1
    coeffs = []
    for k in range(low, high + 1):
        mk = series.coeff(k)
        terms = [
            _matmul(_matmul(pbar, mk), pbar),
            _matmul(_matmul(proj, mk), proj),
            _matmul(_matmul(pbar, series.coeff(k + 1)), proj),
            _matmul(_matmul(proj, series.coeff(k - 1)), pbar),
        ]
        if k == -1:
            terms.append(proj)
        coeffs.append(_matadd(*terms))
    return _Series(low, coeffs, field, n)


def _moser_step(a0: Mat, a1: Mat, field: _Field) -> Mat | None:
    """The projector of Lee's Claim 2 for nilpotent a0, or None if Moser's criterion fails.

    Lee, arXiv:1411.0911: Jordan basis (3.3)-(3.7) p. 5, criterion (3.10)-(3.11) p. 5,
    Algorithm 1 p. 6, projector (3.20) p. 7.
    """
    zero, one = field.zero, field.one
    chains = _jordan_chains(a0, zero, one)
    sizes = [len(c) - 1 for c in chains]  # n_k
    starts = list(itertools.accumulate([0] + [len(c) for c in chains]))[:-1]
    ncells = len(chains)
    nontrivial = sum(1 for s in sizes if s > 0)
    columns = [vec for chain in chains for vec in chain]
    n = len(a0)

    def matrices(cols: list[list[Any]]) -> tuple[Mat, Mat]:
        u = [[cols[j][i] for j in range(n)] for i in range(n)]
        return u, _inverse(u, zero, one)

    def l0_of(cols: list[list[Any]], v: Mat) -> Mat:
        a1u = [_matvec(a1, cols[starts[j]]) for j in range(ncells)]
        return [
            [
                sum((x * y for x, y in zip(v[starts[k] + sizes[k]], a1u[j], strict=True)), zero)
                for j in range(ncells)
            ]
            for k in range(ncells)
        ]

    _, v = matrices(columns)
    l0 = l0_of(columns, v)
    # det(L0 + lambda L1), L1 = diag(n_k == 0), has degree at most ncells: test at ncells + 1 points.
    for lam in range(ncells + 1):
        lm = [
            [
                l0[k][j] + (field.convert(Fraction(lam)) if k == j and sizes[k] == 0 else zero)
                for j in range(ncells)
            ]
            for k in range(ncells)
        ]
        if _det(lm):
            return None

    chosen: list[int] = []
    while True:
        rows = [k for k in range(ncells) if k not in chosen]
        cols_l0 = [[l0[k][i] for k in rows] for i in range(ncells)]
        found = None
        for i in range(ncells):
            if i in chosen:
                continue
            c = _in_span(cols_l0[:i], cols_l0[i], zero)
            if c is not None:
                found = (i, c)
                break
        if found is None:
            raise ComputationError("internal: Moser's criterion holds but no reduction was found")
        i, c = found
        for j in range(i):
            if c[j]:
                for alpha in range(sizes[i] + 1):
                    target = columns[starts[i] + alpha]
                    source = columns[starts[j] + alpha]
                    columns[starts[i] + alpha] = [
                        x - c[j] * y for x, y in zip(target, source, strict=True)
                    ]
        _, v = matrices(columns)
        l0 = l0_of(columns, v)
        chosen.append(i)
        if i < nontrivial:
            break
    proj = _zeros(n, n, zero)
    for k in chosen:
        u0 = columns[starts[k]]
        vtop = v[starts[k]]
        for a in range(n):
            if u0[a]:
                for b in range(n):
                    if vtop[b]:
                        proj[a][b] = proj[a][b] + u0[a] * vtop[b]
    return proj


@dataclass(frozen=True)
class _Reduced:
    regular: bool
    poincare_rank: int
    residue: Mat | None


def _reduce(series: _Series) -> _Reduced:
    n, field = series.n, series.field
    while series.low <= -2:
        p = -series.low - 1
        a0 = series.coeff(series.low)
        a1 = series.coeff(series.low + 1)
        power = a0
        for _ in range(n - 1):
            power = _matmul(power, a0)
        if not _is_zero(power):
            return _Reduced(False, p, None)
        proj = _moser_step(a0, a1, field)
        if proj is None:
            return _Reduced(False, p, None)
        old = (series.low, _rank(a0))
        series = _shear(series, proj)
        new = (series.low, _rank(series.coeff(series.low)) if series.low == old[0] else 0)
        if not (new[0] > old[0] or new[1] < old[1]):
            raise ComputationError("internal: a reduction step did not lower the rank of A_0")
    residue = series.coeff(-1)
    return _Reduced(True, 0, residue)


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalExponents:
    """The local analysis of a system at one place.

    Attributes
    ----------
    place : Place
        The place.
    pole_order : int
        The order of the pole of the given matrix at the place, in the local parameter
        (x = t - alpha, or x = 1/t for the matrix -x^(-2) M(1/x) at infinity); 0 if no pole.
    regular : bool
        Whether the place is a regular singularity (or not singular).
    poincare_rank : int
        0 at a regular place; at an irregular place the least Poincare rank over all changes of
        basis (design note, "Algorithm").
    charpoly : sympy.Expr or None
        det(lambda I - R), R the residue of the simple-pole form reached, in
        :data:`EXPONENT_SYMBOL`; None at an irregular place. At a place f of degree above one its
        coefficients lie in Q[t]/(f), written as polynomials in t of degree below deg f.
    factors : tuple of (sympy.Expr, int)
        The monic irreducible factors of ``charpoly`` with multiplicities: over Q when its
        coefficients are rational, over Q[t]/(f) otherwise.
    exponents : tuple of (sympy.Expr, int)
        The roots of the linear factors, with multiplicities.
    split : bool
        Whether ``charpoly`` is a product of linear factors over the field of ``factors``.
    """

    place: Place
    pole_order: int
    regular: bool
    poincare_rank: int
    charpoly: sp.Expr | None
    factors: tuple[tuple[sp.Expr, int], ...]
    exponents: tuple[tuple[sp.Expr, int], ...]
    split: bool

    def exponent_list(self) -> list[sp.Expr]:
        """The exponents, each repeated by its multiplicity, in a sorted order."""
        out: list[sp.Expr] = []
        for e, m in self.exponents:
            out.extend([e] * m)
        return sorted(out, key=sp.default_sort_key)

    def exponents_mod_one(self) -> list[Fraction]:
        """The exponents reduced to [0, 1), with multiplicities, sorted.

        This is the part that does not depend on the basis (design note, "What is invariant").
        Requires a split polynomial with rational roots.
        """
        if not self.regular or not self.split:
            raise ValidationError(f"exponents at {self.place} are not all known rationals")
        out = []
        for e in self.exponent_list():
            if not e.is_Rational:
                raise ValidationError(f"exponent {e} at {self.place} is not rational")
            q = Fraction(int(e.p), int(e.q))
            out.append(q - (q.numerator // q.denominator))
        return sorted(out)


def _factorise(
    coeffs: list[Any], place: Place, field: _Field
) -> tuple[sp.Expr, tuple[tuple[sp.Expr, int], ...], tuple[tuple[sp.Expr, int], ...], bool]:
    lam = EXPONENT_SYMBOL
    t = place.variable
    rational = field.nf is None or all(c.is_rational() for c in coeffs)

    def to_expr(c: Any) -> sp.Expr:
        if isinstance(c, Fraction):
            return sp.Rational(c.numerator, c.denominator)
        return sp.Add(*[sp.Rational(q.numerator, q.denominator) * t**i for i, q in enumerate(c.c)])

    deg = len(coeffs) - 1
    charpoly = sp.expand(sum(to_expr(c) * lam ** (deg - i) for i, c in enumerate(coeffs)))
    if rational:
        qcoeffs = [c if isinstance(c, Fraction) else c.c[0] for c in coeffs]
        poly = sp.Poly(
            [sp.Rational(c.numerator, c.denominator) for c in qcoeffs], lam, domain=sp.QQ
        )
        _, flist = poly.factor_list()
        factors = [(f.monic(), m) for f, m in flist]
        exprs = tuple((f.as_expr(), m) for f, m in factors)
        roots = tuple((-f.all_coeffs()[1], m) for f, m in factors if f.degree() == 1)
        split = all(f.degree() == 1 for f, _ in factors)
        charpoly = sp.expand(poly.as_expr())
    else:
        assert field.nf is not None
        kfield = sp.QQ.alg_field_from_poly(sp.Poly(place.polynomial, t))

        def to_k(c: _NumberFieldElement) -> Any:
            return kfield([sp.QQ(q.numerator, q.denominator) for q in reversed(c.c)])

        poly = sp.Poly.from_list([to_k(c) for c in coeffs], lam, domain=kfield)
        _, flist = poly.factor_list()
        exprs_list = []
        roots_list = []
        for f, m in flist:
            fm = f.monic()
            kcoeffs = fm.rep.to_list()
            terms = []
            for i, kc in enumerate(kcoeffs):
                coeff = sp.Add(
                    *[
                        sp.Rational(int(q.numerator), int(q.denominator)) * t**j
                        for j, q in enumerate(reversed(kc.to_list()))
                    ]
                )
                terms.append(coeff * lam ** (len(kcoeffs) - 1 - i))
                if fm.degree() == 1 and i == 1:
                    roots_list.append((sp.expand(-coeff), m))
            exprs_list.append((sp.expand(sp.Add(*terms)), m))
        exprs = tuple(exprs_list)
        roots = tuple(roots_list)
        split = all(f.degree() == 1 for f, _ in flist)
    return charpoly, exprs, roots, split


def local_exponents(matrix: Any, variable: sp.Symbol, place: Any) -> LocalExponents:
    """Regularity and local exponents of Y' = M Y at one place.

    The matrix is expanded at the place and reduced to a simple pole by the rank-lowering step of
    Lee, arXiv:1411.0911, Sec. 3 (Algorithm 1 p. 6 and Claim 2 p. 7), applied while Moser's
    criterion holds (Lee (3.2) and (3.10), pp. 4-5; Barkatou and Maddah, arXiv:1401.5438,
    pp. 3-4). The place is irregular when the leading coefficient of a form of positive Poincare
    rank is not nilpotent or the criterion fails (Lee p. 8). If the given matrix already has a
    simple pole at the place no change of basis is made.

    Parameters
    ----------
    matrix : sympy.Matrix or nested sequence
        Square matrix M of rational functions of ``variable`` over Q.
    variable : sympy.Symbol
        The variable t.
    place : Place, sympy.Expr, or sympy.oo
        A monic or non-monic irreducible polynomial in t over Q, or infinity (``sympy.oo``).
        At infinity the system is written in x = 1/t, dY/dx = -x^(-2) M(1/x) Y, so the exponents
        are those of the solutions in powers of 1/t.

    Returns
    -------
    LocalExponents
        The exponents are those of a simple-pole form: exact when the given matrix has a simple
        pole at the place, and in general determined modulo the integers only (Lee, Prop. 1 p. 8,
        Claim 3 and (3.33) p. 9; design note, "What is invariant").

    Raises
    ------
    ValidationError
        If the matrix is not square, an entry is not a rational function of t over Q, or the
        place is not irreducible.
    """
    n, parts = _parse_matrix(matrix, variable)
    pl = _parse_place(place, variable)
    nf = None
    if not pl.is_infinity and pl.degree > 1:
        poly = sp.Poly(pl.polynomial, variable, domain=sp.QQ)
        nf = _NumberField([Fraction(int(c.p), int(c.q)) for c in reversed(poly.all_coeffs())])
    field = _Field(nf)
    local = _local_entries(parts, pl, field)
    vals = [e[0] for row in local for e in row if e is not None]
    low = min(vals) if vals else 0
    pole_order = max(0, -low)
    p0 = max(0, pole_order - 1)
    high = -1 + n * (p0 + 1) + _PRECISION_MARGIN
    series = _expand(local, n, field, high)
    reduced = _reduce(series)
    if not reduced.regular:
        return LocalExponents(pl, pole_order, False, reduced.poincare_rank, None, (), (), False)
    assert reduced.residue is not None
    coeffs = _charpoly(reduced.residue, field.zero, field.one)
    charpoly, factors, roots, split = _factorise(coeffs, pl, field)
    return LocalExponents(pl, pole_order, True, 0, charpoly, factors, roots, split)


def local_analysis(matrix: Any, variable: sp.Symbol) -> list[LocalExponents]:
    """:func:`local_exponents` at every place of :func:`singular_places`.

    Parameters
    ----------
    matrix : sympy.Matrix or nested sequence
        Square matrix M of rational functions of ``variable`` over Q.
    variable : sympy.Symbol
        The variable t.

    Returns
    -------
    list of LocalExponents
        In the order of :func:`singular_places`.
    """
    return [local_exponents(matrix, variable, pl) for pl in singular_places(matrix, variable)]


# ---------------------------------------------------------------------------
# Exponents affine in a parameter
# ---------------------------------------------------------------------------


def _fit_lines(
    samples: list[tuple[Fraction, list[Fraction]]],
) -> list[list[tuple[Fraction, Fraction]]]:
    """All multisets of lines a + b nu whose values at each sample nu are the sample multiset."""
    (nu1, e1), (nu2, e2) = samples[0], samples[1]
    counters = [Counter(es) for _, es in samples]
    candidates = set()
    for x, y in itertools.product(set(e1), set(e2)):
        b = (y - x) / (nu2 - nu1)
        a = x - b * nu1
        if all(a + b * nu in counters[j] for j, (nu, _) in enumerate(samples)):
            candidates.add((a, b))
    ordered = sorted(candidates)
    targets = sorted(e1)
    solutions: list[list[tuple[Fraction, Fraction]]] = []

    def search(pos: int, chosen: list[tuple[Fraction, Fraction]], start: int) -> None:
        if len(solutions) > 1:
            return
        if pos == len(targets):
            solutions.append(list(chosen))
            return
        x = targets[pos]
        # Lines for equal targets are taken in non-decreasing order to avoid repeats.
        first = start if pos > 0 and targets[pos - 1] == x else 0
        for idx in range(first, len(ordered)):
            a, b = ordered[idx]
            if a + b * nu1 != x:
                continue
            ok = True
            for j, (nu, _) in enumerate(samples):
                val = a + b * nu
                if counters[j][val] <= 0:
                    ok = False
            if not ok:
                continue
            for j, (nu, _) in enumerate(samples):
                counters[j][a + b * nu] -= 1
            chosen.append((a, b))
            search(pos + 1, chosen, idx)
            chosen.pop()
            for j, (nu, _) in enumerate(samples):
                counters[j][a + b * nu] += 1

    search(0, [], 0)
    return solutions


def fit_affine_exponents(
    matrix: Any,
    variable: sp.Symbol,
    parameter: sp.Symbol,
    place: Any,
    values: Sequence[Any],
    check: Any,
) -> tuple[tuple[sp.Expr, int], ...]:
    """Fit the exponents at a place as affine functions of one parameter.

    For each rational value nu in ``values`` the parameter is replaced by nu and the exponents at
    the place are computed with :func:`local_exponents`. The function looks for n affine
    functions a + b nu whose values at every nu are the computed exponents with multiplicities,
    and then checks them at ``check``, a value not used in the fit. The result is evidence on
    finitely many values, not a proof of affine dependence (design note, "Parameters").

    Parameters
    ----------
    matrix : sympy.Matrix
        Square matrix of rational functions of ``variable`` whose coefficients are rational
        functions of ``parameter`` over Q.
    variable : sympy.Symbol
        The variable t.
    parameter : sympy.Symbol
        The parameter.
    place : Place, sympy.Expr, or sympy.oo
        The place, as in :func:`local_exponents`.
    values : sequence of rationals
        At least three distinct values for the fit. Values at which the residue is resonant
        (two exponents differing by a non-zero integer) can give other integer shifts.
    check : rational
        A further value at which the fit is verified.

    Returns
    -------
    tuple of (sympy.Expr, int)
        The affine functions of ``parameter`` with multiplicities, sorted.

    Raises
    ------
    ValidationError
        If fewer than three distinct values are given, ``check`` is among them, an exponent is
        not rational, or a place is irregular.
    ComputationError
        If no affine fit exists, more than one does, or the fit fails at ``check``.
    """
    vals = [Fraction(str(sp.Rational(v))) for v in values]
    chk = Fraction(str(sp.Rational(check)))
    if len(set(vals)) < 3 or len(set(vals)) != len(vals):
        raise ValidationError("give at least three distinct values for the fit")
    if chk in vals:
        raise ValidationError("the check value must not be one of the fitting values")
    m = sp.Matrix(matrix)

    def exponents_at(nu: Fraction) -> list[Fraction]:
        sub = m.subs(parameter, sp.Rational(nu.numerator, nu.denominator))
        res = local_exponents(sub, variable, place)
        if not res.regular:
            raise ValidationError(f"the place {res.place} is irregular at {parameter} = {nu}")
        if not res.split:
            raise ValidationError(f"the exponents at {parameter} = {nu} are not all rational")
        out = []
        for e in res.exponent_list():
            if not e.is_Rational:
                raise ValidationError(f"exponent {e} at {parameter} = {nu} is not rational")
            out.append(Fraction(int(e.p), int(e.q)))
        return out

    samples = [(nu, exponents_at(nu)) for nu in vals]
    solutions = _fit_lines(samples)
    if not solutions:
        raise ComputationError("no affine fit of the exponents exists at these values")
    if len(solutions) > 1:
        raise ComputationError("the affine fit is not unique; give more values")
    lines = solutions[0]
    predicted = sorted(a + b * chk for a, b in lines)
    actual = sorted(exponents_at(chk))
    if predicted != actual:
        raise ComputationError(
            f"the affine fit fails at {parameter} = {chk}: predicted {predicted}, got {actual}"
        )
    counts = Counter(lines)
    out = [
        (
            sp.Rational(a.numerator, a.denominator)
            + sp.Rational(b.numerator, b.denominator) * parameter,
            mult,
        )
        for (a, b), mult in counts.items()
    ]
    return tuple(sorted(out, key=lambda x: sp.default_sort_key(x[0])))
