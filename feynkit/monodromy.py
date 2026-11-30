"""
Monodromy tuples over a prime field.

A monodromy tuple is a list of invertible matrices T_1, ..., T_k of size n: the local
monodromies of a local system of rank n on the sphere minus k points, or the images of
generators of a fundamental group. :class:`MonodromyTuple` checks the product relation and
commutations, and computes Jordan types, centraliser dimensions, the index of rigidity
(2 - k) n^2 + sum_i dim Z(T_i), the dimension of the algebra the T_i generate, invariant
pairings between two tuples, and the tuples on an invariant subspace and on the quotient by it.
:func:`lauricella_fc_monodromy` gives the circuit matrices of Lauricella's F_C as Goto
(arXiv:1403.1654) and Goto and Koike (arXiv:1807.10890) print them.

The field
---------
Parameters are rational and eigenvalues are roots of unity e^(pi i x), x rational. With d the
common denominator of the exponents x, the arithmetic runs in F_p for a prime p = 1 mod 2d,
in which a primitive 2d-th root of unity zeta exists, and e^(pi i x) maps to zeta^(x d); see
:class:`RootOfUnityField`. This is reduction modulo a prime of Z[zeta_2d] over p.

What a computation modulo p shows: every quantity here is a rank or a nullity, and reduction
modulo p never raises a rank; it lowers it for finitely many primes only. So the algebra
dimension modulo p is a lower bound for the one in characteristic zero, and dimension n^2 proves
absolute irreducibility; centraliser dimensions, the index of rigidity and the number of
independent invariant pairings modulo p are upper bounds; a matrix identity that fails modulo p
fails in characteristic zero, while one that holds modulo p is evidence, and a proof only once
the product of the primes at which it holds exceeds a bound on the norms of the entries, which
this module does not compute. :func:`at_primes` repeats a computation at several primes and
says whether the values agree.

Backends
--------
With python-flint installed (the ``backends`` extra) the linear algebra uses ``flint.nmod_mat``.
Without it a pure-Python path handles tuples of size n <= 8 (:data:`PURE_PYTHON_MAX_SIZE`);
beyond that every method raises a :class:`~feynkit.core.exceptions.ComputationError` whose
message starts with "undecided: ".

The design note is docs/design/2026-11-30-monodromy-tuples.md.
"""

from __future__ import annotations

import importlib.util
import itertools
import math
import numbers
import random
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Generic, TypeVar

import sympy as sp

from .core.exceptions import ComputationError, ValidationError

__all__ = [
    "FC_BASES",
    "PURE_PYTHON_MAX_SIZE",
    "JordanBlocks",
    "JordanType",
    "LauricellaFCMonodromy",
    "MonodromyTuple",
    "PrimeComparison",
    "RootOfUnityField",
    "at_primes",
    "lauricella_fc_monodromy",
]

Matrix = tuple[tuple[int, ...], ...]

#: The largest size n of a tuple that the pure-Python path accepts.
PURE_PYTHON_MAX_SIZE = 8

# Primes stay below 2^29, like the other prime-field computations of the library.
_PRIME_LIMIT = 2**29

_BACKENDS = ("auto", "flint", "python")

_T = TypeVar("_T")


def _undecided(reason: str) -> ComputationError:
    return ComputationError(f"undecided: {reason}")


def _flint_available() -> bool:
    """Whether python-flint can be imported."""
    return importlib.util.find_spec("flint") is not None


def _as_fraction(value: object, where: str) -> Fraction:
    """value as a Fraction; floats are rejected, since the arithmetic is exact.

    Raises
    ------
    ValidationError
        If value is not an integer, a rational number or a string such as "1/3".
    """
    if isinstance(value, bool):
        raise ValidationError(f"{where} must be rational, got {value!r}")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, numbers.Rational):
        return Fraction(int(value.numerator), int(value.denominator))
    if isinstance(value, str):
        try:
            return Fraction(value)
        except ValueError:
            pass
    raise ValidationError(f"{where} must be rational, got {value!r}")


# --- the field ----------------------------------------------------------------


def _prime_one_mod(modulus: int, index: int) -> int:
    """The index-th largest prime below 2^29 that is 1 modulo modulus (index 0 is the largest)."""
    x = (_PRIME_LIMIT - 2) // modulus * modulus + 1
    found = 0
    while x > modulus:
        if sp.isprime(x):
            if found == index:
                return x
            found += 1
        x -= modulus
    raise ComputationError(f"no prime p = 1 mod {modulus} below 2^29 at index {index}")


def _primitive_root_of_unity(order: int, p: int) -> int:
    """g^((p - 1)/order) for the least g >= 2 for which it has exact order ``order`` in F_p."""
    factors = list(sp.factorint(order))
    g = 2
    while g < p:
        z = pow(g, (p - 1) // order, p)
        if all(pow(z, order // q, p) != 1 for q in factors):
            return z
        g += 1
    raise ComputationError(f"F_{p} has no primitive root of unity of order {order}")


@dataclass(frozen=True)
class RootOfUnityField:
    """The prime field F_p with a chosen primitive 2d-th root of unity zeta.

    e^(pi i x) maps to zeta^(x d) for every rational x with x d an integer, and a rational r/s
    with p not dividing s maps to r s^(-1). Since p = 1 mod 2d, p splits completely in
    Z[zeta_2d], and this is the reduction modulo the prime above p at which zeta_2d = e^(pi i/d)
    becomes zeta. Results modulo p bound or support results in characteristic zero as the
    module docstring says.

    Attributes
    ----------
    denominator : int
        d, the common denominator of the exponents x.
    prime : int
        p, a prime with p = 1 mod 2d.
    zeta : int
        A primitive 2d-th root of unity in F_p, the image of e^(pi i/d).
    """

    denominator: int
    prime: int
    zeta: int

    def __post_init__(self) -> None:
        d, p, z = self.denominator, self.prime, self.zeta
        if d < 1:
            raise ValidationError(f"denominator must be positive, got {d}")
        if not sp.isprime(p) or p % (2 * d) != 1:
            raise ValidationError(f"prime must be a prime = 1 mod {2 * d}, got {p}")
        if pow(z, 2 * d, p) != 1 or any(pow(z, 2 * d // q, p) == 1 for q in sp.factorint(2 * d)):
            raise ValidationError(f"zeta = {z} is not a primitive {2 * d}-th root of unity mod {p}")

    @classmethod
    def for_exponents(cls, exponents: Iterable[object] = (), *, index: int = 0) -> RootOfUnityField:
        """The field for the roots of unity e^(pi i x), x in exponents.

        d is the least common denominator of the exponents, p the index-th largest prime below
        2^29 with p = 1 mod 2d (index 0 is the largest), and zeta = g^((p - 1)/2d) for the least
        g >= 2 that makes it primitive.

        Raises
        ------
        ValidationError
            If an exponent is not rational.
        """
        d = 1
        for x in exponents:
            d = math.lcm(d, _as_fraction(x, "an exponent").denominator)
        p = _prime_one_mod(2 * d, index)
        return cls(d, p, _primitive_root_of_unity(2 * d, p))

    @property
    def order(self) -> int:
        """2d, the order of zeta."""
        return 2 * self.denominator

    def element(self, value: object) -> int:
        """The rational value as an element of F_p, in [0, p).

        Raises
        ------
        ValidationError
            If value is not rational or p divides its denominator.
        """
        q = _as_fraction(value, "a field element")
        if q.denominator % self.prime == 0:
            raise ValidationError(f"{q} has no image in F_{self.prime}")
        return q.numerator * pow(q.denominator, -1, self.prime) % self.prime

    def exp_pi_i(self, x: object) -> int:
        """The image of e^(pi i x).

        Raises
        ------
        ValidationError
            If x is not rational or x d is not an integer.
        """
        q = _as_fraction(x, "an exponent") * self.denominator
        if q.denominator != 1:
            raise ValidationError(
                f"e^(pi i {q / self.denominator}) is not a {self.order}-th root of unity"
            )
        return pow(self.zeta, int(q.numerator) % self.order, self.prime)

    def exp_2pi_i(self, x: object) -> int:
        """The image of e^(2 pi i x)."""
        return self.exp_pi_i(2 * _as_fraction(x, "an exponent"))

    def exponent(self, value: int) -> Fraction | None:
        """x in [0, 2) with value the image of e^(pi i x), or None if there is none."""
        value %= self.prime
        power = 1
        for j in range(self.order):
            if power == value:
                return Fraction(j, self.denominator)
            power = power * self.zeta % self.prime
        return None


@dataclass(frozen=True)
class PrimeComparison(Generic[_T]):
    """The values of one computation at several primes.

    Attributes
    ----------
    values : tuple of (int, value)
        Each prime with the value computed there.
    """

    values: tuple[tuple[int, _T], ...]

    @property
    def agree(self) -> bool:
        """Whether the values at all primes are equal."""
        return all(v == self.values[0][1] for _, v in self.values)

    @property
    def value(self) -> _T:
        """The common value.

        Raises
        ------
        ComputationError
            If the values differ, with a message that starts with "undecided: ".
        """
        if not self.agree:
            raise _undecided(f"the values differ between primes: {self.values!r}")
        return self.values[0][1]


def at_primes(
    compute: Callable[[RootOfUnityField], _T], exponents: Iterable[object], count: int = 3
) -> PrimeComparison[_T]:
    """Run compute in the fields of the count largest suitable primes and compare.

    compute receives a :class:`RootOfUnityField` and must return a value that does not
    depend on the prime when the characteristic-zero answer does not: an integer, a boolean,
    or a structure of exponents such as :meth:`JordanType.shape`, not raw residues.

    Agreement at several primes is evidence that no prime was unlucky; it is not a proof.

    Raises
    ------
    ValidationError
        If count is not positive or an exponent is not rational.
    """
    if count < 1:
        raise ValidationError(f"count must be positive, got {count}")
    xs = list(exponents)
    values = []
    for index in range(count):
        field = RootOfUnityField.for_exponents(xs, index=index)
        values.append((field.prime, compute(field)))
    return PrimeComparison(tuple(values))


# --- linear algebra modulo p --------------------------------------------------


def _rref(rows: list[list[int]], ncols: int, p: int) -> tuple[list[list[int]], list[int]]:
    """The reduced row echelon form of rows over F_p (non-zero rows only) and its pivots."""
    a = [[x % p for x in row] for row in rows]
    pivots: list[int] = []
    r = 0
    for c in range(ncols):
        pivot = next((i for i in range(r, len(a)) if a[i][c]), None)
        if pivot is None:
            continue
        a[r], a[pivot] = a[pivot], a[r]
        inv = pow(a[r][c], -1, p)
        a[r] = [x * inv % p for x in a[r]]
        for i in range(len(a)):
            if i != r and a[i][c]:
                f = a[i][c]
                a[i] = [(x - f * y) % p for x, y in zip(a[i], a[r], strict=True)]
        pivots.append(c)
        r += 1
        if r == len(a):
            break
    return a[:r], pivots


def _poly_trim(f: list[int]) -> list[int]:
    while f and f[-1] == 0:
        f.pop()
    return f


def _poly_divmod(f: list[int], g: list[int], p: int) -> tuple[list[int], list[int]]:
    """Quotient and remainder of f by g in F_p[x], coefficients from the constant term up."""
    f = _poly_trim([x % p for x in f])
    g = _poly_trim([x % p for x in g])
    if not g:
        raise ZeroDivisionError("division by the zero polynomial")
    inv = pow(g[-1], -1, p)
    q = [0] * max(len(f) - len(g) + 1, 0)
    while len(f) >= len(g):
        c = f[-1] * inv % p
        shift = len(f) - len(g)
        q[shift] = c
        for i, y in enumerate(g):
            f[shift + i] = (f[shift + i] - c * y) % p
        _poly_trim(f)
    return q, f


def _poly_mulmod(f: list[int], g: list[int], m: list[int], p: int) -> list[int]:
    prod = [0] * (len(f) + len(g) - 1) if f and g else []
    for i, x in enumerate(f):
        if x:
            for j, y in enumerate(g):
                prod[i + j] = (prod[i + j] + x * y) % p
    return _poly_divmod(prod, m, p)[1]


def _poly_powmod(f: list[int], e: int, m: list[int], p: int) -> list[int]:
    result = [1]
    base = _poly_divmod(f, m, p)[1]
    while e:
        if e & 1:
            result = _poly_mulmod(result, base, m, p)
        base = _poly_mulmod(base, base, m, p)
        e >>= 1
    return result


def _poly_gcd(f: list[int], g: list[int], p: int) -> list[int]:
    f, g = _poly_trim([x % p for x in f]), _poly_trim([x % p for x in g])
    while g:
        f, g = g, _poly_divmod(f, g, p)[1]
    if f:
        inv = pow(f[-1], -1, p)
        f = [x * inv % p for x in f]
    return f


def _split_roots(g: list[int], p: int, rng: random.Random) -> list[int]:
    """The roots of g, a monic product of distinct linear factors over F_p (Cantor-Zassenhaus)."""
    if len(g) <= 1:
        return []
    if len(g) == 2:
        return [(-g[0]) % p]
    while True:
        a = rng.randrange(p)
        h = _poly_powmod([a, 1], (p - 1) // 2, g, p)
        h = h or [0]
        h[0] = (h[0] - 1) % p
        d = _poly_gcd(g, h, p)
        if 1 < len(d) < len(g):
            return _split_roots(d, p, rng) + _split_roots(_poly_divmod(g, d, p)[0], p, rng)


def _poly_roots(f: list[int], p: int) -> dict[int, int]:
    """The roots of f in F_p with their multiplicities."""
    f = _poly_trim([x % p for x in f])
    xp = _poly_powmod([0, 1], p, f, p)
    xp = xp + [0] * (2 - len(xp))
    xp[1] = (xp[1] - 1) % p
    g = _poly_gcd(f, xp, p)
    roots: dict[int, int] = {}
    for r in _split_roots(g, p, random.Random(0)):
        mult = 0
        while True:
            q, rem = _poly_divmod(f, [(-r) % p, 1], p)
            if rem:
                break
            f, mult = q, mult + 1
        roots[r] = mult
    return roots


class _Arith:
    """Matrix arithmetic over F_p, by python-flint or in pure Python."""

    def __init__(self, p: int, use_flint: bool) -> None:
        self.p = p
        self.flint: Any = None
        if use_flint:
            import flint

            self.flint = flint

    def _nmod(self, a: Sequence[Sequence[int]], nrows: int, ncols: int) -> Any:
        return self.flint.nmod_mat(nrows, ncols, [int(x) for row in a for x in row], self.p)

    @staticmethod
    def _rows(m: Any) -> list[list[int]]:
        return [[int(m[i, j]) for j in range(m.ncols())] for i in range(m.nrows())]

    def mul(self, a: Sequence[Sequence[int]], b: Sequence[Sequence[int]]) -> list[list[int]]:
        n, k, m = len(a), len(b), len(b[0]) if b else 0
        if self.flint is not None and n and k and m:
            return self._rows(self._nmod(a, n, k) * self._nmod(b, k, m))
        p = self.p
        cols = list(zip(*b, strict=True)) if b else []
        return [
            [sum(x * y for x, y in zip(row, col, strict=True)) % p for col in cols] for row in a
        ]

    def rref(self, rows: list[list[int]], ncols: int) -> tuple[list[list[int]], list[int]]:
        if self.flint is not None and rows and ncols:
            r, rank = self._nmod(rows, len(rows), ncols).rref()
            out = self._rows(r)[:rank]
            pivots = [next(j for j, x in enumerate(row) if x) for row in out]
            return out, pivots
        return _rref(rows, ncols, self.p)

    def rank(self, rows: list[list[int]], ncols: int) -> int:
        if not rows or not ncols:
            return 0
        if self.flint is not None:
            return int(self._nmod(rows, len(rows), ncols).rank())
        return len(_rref(rows, ncols, self.p)[1])

    def nullspace(self, rows: list[list[int]], ncols: int) -> list[list[int]]:
        """A basis of the x with rows x = 0."""
        r, pivots = self.rref(rows, ncols)
        free = [j for j in range(ncols) if j not in set(pivots)]
        basis = []
        for f in free:
            x = [0] * ncols
            x[f] = 1
            for row, c in zip(r, pivots, strict=True):
                x[c] = (-row[f]) % self.p
            basis.append(x)
        return basis

    def charpoly(self, a: Sequence[Sequence[int]]) -> list[int]:
        """det(x - a), coefficients from the constant term up (Faddeev-LeVerrier, n < p)."""
        n, p = len(a), self.p
        if self.flint is not None:
            return [int(c) for c in self._nmod(a, n, n).charpoly().coeffs()]
        coeffs = [0] * n + [1]
        m = [[0] * n for _ in range(n)]
        for k in range(1, n + 1):
            m = self.mul(a, m)
            for i in range(n):
                m[i][i] = (m[i][i] + coeffs[n - k + 1]) % p
            am = self.mul(a, m)
            trace = sum(am[i][i] for i in range(n))
            coeffs[n - k] = -trace * pow(k, -1, p) % p
        return coeffs

    def roots(self, f: list[int]) -> dict[int, int]:
        if self.flint is not None:
            return {int(r): int(e) for r, e in self.flint.nmod_poly(f, self.p).roots()}
        return _poly_roots(f, self.p)


# --- tuples -------------------------------------------------------------------


@dataclass(frozen=True)
class JordanBlocks:
    """The Jordan blocks of one eigenvalue.

    Attributes
    ----------
    value : int
        The eigenvalue, an element of F_p.
    exponent : Fraction or None
        x in [0, 2) with value the image of e^(pi i x), or None if value is not a 2d-th
        root of unity of the field.
    sizes : tuple of int
        The block sizes, largest first.
    """

    value: int
    exponent: Fraction | None
    sizes: tuple[int, ...]

    @property
    def multiplicity(self) -> int:
        """The algebraic multiplicity, the sum of the block sizes."""
        return sum(self.sizes)


@dataclass(frozen=True)
class JordanType:
    """The Jordan type of a matrix over F_p.

    The block sizes come from ranks: with r_j the rank of (T - lambda)^j, the number of
    blocks of size at least j is r_(j-1) - r_j. The eigenvalues are the roots in F_p of the
    characteristic polynomial. If the polynomial does not split over F_p, split is False and
    the type lists the eigenvalues in F_p only.

    Attributes
    ----------
    size : int
        n, the size of the matrix.
    eigenvalues : tuple of JordanBlocks
        One entry per eigenvalue in F_p, sorted by exponent (those without one last, by value).
    split : bool
        Whether the multiplicities add up to n.
    """

    size: int
    eigenvalues: tuple[JordanBlocks, ...]
    split: bool

    @property
    def is_semisimple(self) -> bool:
        """Whether the polynomial splits and every block has size 1."""
        return self.split and all(set(e.sizes) == {1} for e in self.eigenvalues)

    def shape(self) -> tuple[tuple[Fraction | None, tuple[int, ...]], ...]:
        """(exponent, sizes) per eigenvalue: the part of the type that can be compared across
        primes with :func:`at_primes`."""
        return tuple((e.exponent, e.sizes) for e in self.eigenvalues)


def _identity(n: int) -> list[list[int]]:
    return [[int(i == j) for j in range(n)] for i in range(n)]


@dataclass(frozen=True, init=False)
class MonodromyTuple:
    """A tuple of square matrices T_1, ..., T_k of size n over a :class:`RootOfUnityField`.

    The entries may be given as integers or rationals and are stored as residues in [0, p).
    Indices are 0-based. No convention of composition is built in: :meth:`product` multiplies
    in the order it is given, so a product relation is stated in the convention of its source.
    Invertibility is not checked.

    Every method that computes a rank answers for F_p; the module docstring says what that
    shows about characteristic zero.

    Parameters
    ----------
    field : RootOfUnityField
        The field of the entries.
    matrices : sequence of matrices
        The T_i, each a sequence of n rows of n entries.
    backend : str
        "auto" (python-flint when installed), "flint" or "python".

    Raises
    ------
    ValidationError
        If the matrices are not square of one size, an entry has no image in F_p, the tuple is
        empty, or the backend is unknown or not installed.
    """

    field: RootOfUnityField
    matrices: tuple[Matrix, ...]
    backend: str

    def __init__(
        self,
        field: RootOfUnityField,
        matrices: Sequence[Sequence[Sequence[object]]],
        backend: str = "auto",
    ) -> None:
        if backend not in _BACKENDS:
            raise ValidationError(f"backend must be one of {_BACKENDS}, got {backend!r}")
        if backend == "flint" and not _flint_available():
            raise ValidationError('backend="flint" needs python-flint (the backends extra)')
        if not matrices:
            raise ValidationError("a monodromy tuple needs at least one matrix")
        n = len(matrices[0])
        stored = []
        for i, m in enumerate(matrices):
            if len(m) != n or any(len(row) != n for row in m):
                raise ValidationError(f"matrix {i} is not square of size {n}")
            stored.append(tuple(tuple(field.element(x) for x in row) for row in m))
        object.__setattr__(self, "field", field)
        object.__setattr__(self, "matrices", tuple(stored))
        object.__setattr__(self, "backend", backend)

    @property
    def size(self) -> int:
        """n, the size of the matrices (the rank of the local system)."""
        return len(self.matrices[0])

    @property
    def length(self) -> int:
        """k, the number of matrices."""
        return len(self.matrices)

    def _arith(self) -> _Arith:
        use = self.backend == "flint" or (self.backend == "auto" and _flint_available())
        if not use and self.size > PURE_PYTHON_MAX_SIZE:
            raise _undecided(
                f"size {self.size} exceeds {PURE_PYTHON_MAX_SIZE}, the limit of the pure-Python "
                "path; install python-flint (the backends extra)"
            )
        return _Arith(self.field.prime, use)

    def _same(self, other: MonodromyTuple) -> None:
        if other.field != self.field:
            raise ValidationError("the two tuples are over different fields")
        if other.size != self.size or other.length != self.length:
            raise ValidationError(
                f"the tuples have shapes {self.length} x {self.size} and "
                f"{other.length} x {other.size}"
            )

    def _with(self, matrices: Sequence[Sequence[Sequence[int]]]) -> MonodromyTuple:
        return MonodromyTuple(self.field, matrices, backend=self.backend)

    # --- products and relations ---

    def product(self, order: Sequence[int] | None = None) -> Matrix:
        """T_(i_1) T_(i_2) ... T_(i_r) for order = (i_1, ..., i_r), by default (0, ..., k - 1).

        Raises
        ------
        ValidationError
            If an index is out of range.
        """
        arith = self._arith()
        indices = range(self.length) if order is None else order
        result = _identity(self.size)
        for i in indices:
            if not 0 <= i < self.length:
                raise ValidationError(f"index {i} out of range for {self.length} matrices")
            result = arith.mul(result, self.matrices[i])
        return tuple(tuple(row) for row in result)

    def satisfies_product_relation(self, order: Sequence[int] | None = None) -> bool:
        """Whether the product in the given order is the identity.

        False is a proof that the relation fails in characteristic zero; True holds modulo p.
        """
        return self.product(order) == tuple(tuple(row) for row in _identity(self.size))

    def commute(self, i: int, j: int) -> bool:
        """Whether T_i and T_j commute, modulo p."""
        return self.product([i, j]) == self.product([j, i])

    # --- local data ---

    def _ranks(self, arith: _Arith, t: Matrix, value: int) -> list[int]:
        """[n, rank(T - value), rank((T - value)^2), ...] up to the first repetition."""
        n, p = self.size, self.field.prime
        a = [[(t[r][c] - (value if r == c else 0)) % p for c in range(n)] for r in range(n)]
        ranks = [n]
        power = a
        while True:
            ranks.append(arith.rank(power, n))
            if ranks[-1] == ranks[-2]:
                return ranks[:-1]
            power = arith.mul(power, a)

    def jordan_type(self, i: int) -> JordanType:
        """The Jordan type of T_i over F_p; see :class:`JordanType`."""
        arith = self._arith()
        t = self.matrices[i]
        roots = arith.roots(arith.charpoly(t))
        blocks = []
        for value in roots:
            ranks = self._ranks(arith, t, value)
            at_least = [ranks[j - 1] - ranks[j] for j in range(1, len(ranks))]
            sizes = []
            for j, count in enumerate(at_least, start=1):
                more = at_least[j] if j < len(at_least) else 0
                sizes += [j] * (count - more)
            blocks.append(
                JordanBlocks(value, self.field.exponent(value), tuple(sorted(sizes, reverse=True)))
            )

        def key(b: JordanBlocks) -> tuple[int, Fraction, int]:
            return (0, b.exponent, b.value) if b.exponent is not None else (1, Fraction(0), b.value)

        blocks.sort(key=key)
        split = sum(b.multiplicity for b in blocks) == self.size
        return JordanType(self.size, tuple(blocks), split)

    def centraliser_dimension(self, i: int) -> int:
        """dim Z(T_i), the dimension of the matrices that commute with T_i, over F_p.

        From the Jordan type, sum over eigenvalues of sum_j (number of blocks of size >= j)^2,
        when the characteristic polynomial splits; otherwise the nullity of X -> T X - X T. The
        value is an upper bound for the one in characteristic zero.
        """
        jt = self.jordan_type(i)
        if jt.split:
            total = 0
            for e in jt.eigenvalues:
                for j in range(1, max(e.sizes) + 1):
                    total += sum(1 for s in e.sizes if s >= j) ** 2
            return total
        n, p, t = self.size, self.field.prime, self.matrices[i]
        rows = []
        for r in range(n):
            for c in range(n):
                row = [0] * (n * n)
                for s in range(n):
                    row[s * n + c] = (row[s * n + c] + t[r][s]) % p
                    row[r * n + s] = (row[r * n + s] - t[s][c]) % p
                rows.append(row)
        return n * n - self._arith().rank(rows, n * n)

    def rigidity_index(self) -> int:
        """(2 - k) n^2 + sum_i dim Z(T_i), over F_p.

        For a tuple with product 1 that lists the local monodromies at all k points this is the
        index of rigidity. Modulo p it is an upper bound for the value in characteristic zero.
        """
        n, k = self.size, self.length
        return (2 - k) * n * n + sum(self.centraliser_dimension(i) for i in range(k))

    # --- the algebra ---

    def algebra_dimension(self) -> int:
        """The dimension over F_p of the algebra generated by the T_i.

        The span of the identity is closed under right multiplication by the T_i. The value is a
        lower bound for the dimension in characteristic zero.
        """
        arith = self._arith()
        n, p = self.size, self.field.prime
        gens = self.matrices
        if arith.flint is not None:
            basis: list[list[list[int]]] = [_identity(n)]
            while True:
                cand = basis + [arith.mul(x, g) for x in basis for g in gens]
                rows, _ = arith.rref([[v for row in x for v in row] for x in cand], n * n)
                if len(rows) == len(basis):
                    return len(basis)
                basis = [[r[i * n : (i + 1) * n] for i in range(n)] for r in rows]
        echelon: list[tuple[int, list[int]]] = []
        queue = [_identity(n)]
        while queue:
            x = queue.pop()
            v = [e for row in x for e in row]
            for pivot, row in echelon:
                if v[pivot]:
                    f = v[pivot]
                    v = [(a - f * b) % p for a, b in zip(v, row, strict=True)]
            lead = next((j for j, e in enumerate(v) if e), None)
            if lead is None:
                continue
            inv = pow(v[lead], -1, p)
            echelon.append((lead, [e * inv % p for e in v]))
            if len(echelon) == n * n:
                break
            queue.extend(arith.mul(x, g) for g in gens)
        return len(echelon)

    def is_irreducible(self) -> bool:
        """Whether the algebra dimension over F_p is n^2.

        True proves that the tuple is absolutely irreducible in characteristic zero, by
        Burnside's theorem and the lower bound of :meth:`algebra_dimension`. False shows
        reducibility over the algebraic closure of F_p only; compare other primes with
        :func:`at_primes`.
        """
        return self.algebra_dimension() == self.size**2

    # --- pairings ---

    def invariant_pairings(self, other: MonodromyTuple) -> list[Matrix]:
        """A basis of the matrices Q with T_i^T Q T'_i = Q for all i, T'_i the matrices of other.

        With other the dual system these are the pairings between the system and its dual. The
        number of basis elements modulo p is an upper bound for the one in characteristic zero.

        Raises
        ------
        ValidationError
            If the tuples differ in field, size or length.
        """
        self._same(other)
        arith = self._arith()
        n, p = self.size, self.field.prime
        rows = []
        for t, u in zip(self.matrices, other.matrices, strict=True):
            for r in range(n):
                for c in range(n):
                    row = [t[a][r] * u[b][c] % p for a in range(n) for b in range(n)]
                    row[r * n + c] = (row[r * n + c] - 1) % p
                    rows.append(row)
        return [
            tuple(tuple(v[i * n : (i + 1) * n]) for i in range(n))
            for v in arith.nullspace(rows, n * n)
        ]

    # --- sub and quotient ---

    def _basis_matrix(self, basis: Sequence[Sequence[object]]) -> list[list[int]]:
        """The columns given as vectors, as an n x r matrix, checked to be independent."""
        n = self.size
        if not basis:
            raise ValidationError("the basis of the subspace is empty")
        cols = []
        for v in basis:
            if len(v) != n:
                raise ValidationError(f"a basis vector has {len(v)} entries, not {n}")
            cols.append([self.field.element(x) for x in v])
        if self._arith().rank(cols, n) != len(cols):
            raise ValidationError("the basis vectors are linearly dependent")
        return [list(row) for row in zip(*cols, strict=True)]

    def _completed(self, b: list[list[int]]) -> list[list[int]]:
        """b (n x r, independent columns) completed by unit vectors to an invertible n x n."""
        arith = self._arith()
        n = self.size
        cols = [list(c) for c in zip(*b, strict=True)]
        for e in range(n):
            unit = [int(i == e) for i in range(n)]
            if arith.rank(cols + [unit], n) == len(cols) + 1:
                cols.append(unit)
        return [list(row) for row in zip(*cols, strict=True)]

    def _split(self, basis: Sequence[Sequence[object]]) -> tuple[int, list[list[list[int]]]]:
        """r and the matrices P^(-1) T_i P, P the completed basis; checks invariance."""
        arith = self._arith()
        b = self._basis_matrix(basis)
        r, n = len(b[0]), self.size
        full = self._completed(b)
        aug = [row + [int(i == j) for j in range(n)] for i, row in enumerate(full)]
        rows, _ = arith.rref(aug, 2 * n)
        inverse = [row[n:] for row in rows]
        out = []
        for i, t in enumerate(self.matrices):
            conj = arith.mul(arith.mul(inverse, t), full)
            if any(conj[a][c] for a in range(r, n) for c in range(r)):
                raise ValidationError(f"the subspace is not invariant under matrix {i}")
            out.append(conj)
        return r, out

    def restriction(self, basis: Sequence[Sequence[object]]) -> MonodromyTuple:
        """The tuple on the invariant subspace spanned by the basis vectors, in that basis.

        Raises
        ------
        ValidationError
            If the vectors are dependent or the subspace is not invariant under every T_i.
        """
        r, conj = self._split(basis)
        return self._with([[row[:r] for row in m[:r]] for m in conj])

    def quotient(self, basis: Sequence[Sequence[object]]) -> MonodromyTuple:
        """The tuple on the quotient by the invariant subspace spanned by the basis vectors.

        The quotient basis is the images of the unit vectors that complete the given basis, the
        first of them in order of index that keep the set independent.

        Raises
        ------
        ValidationError
            If the vectors are dependent or the subspace is not invariant under every T_i.
        """
        r, conj = self._split(basis)
        return self._with([[row[r:] for row in m[r:]] for m in conj])


# --- Lauricella's F_C ---------------------------------------------------------

#: The bases of :func:`lauricella_fc_monodromy`.
FC_BASES = ("delta", "delta_prime", "gk18")


@dataclass(frozen=True)
class LauricellaFCMonodromy:
    """The circuit matrices of Lauricella's F_C(a, b, c; x) in m variables in a printed basis.

    Attributes
    ----------
    a, b : Fraction
        The parameters a and b.
    c : tuple of Fraction
        c_1, ..., c_m.
    basis : str
        "delta", "delta_prime" or "gk18"; see :func:`lauricella_fc_monodromy`.
    subsets : tuple of tuple of int
        The subsets I of {1, ..., m} that index the basis, in its order.
    generators : MonodromyTuple
        The matrices of the loops rho_0, rho_1, ..., rho_m, in this order (index i is rho_i).
    intersection_matrix : tuple of tuple of int or None
        The printed intersection matrix H, with M_i^T H M_i^vee = H for the matrices M_i^vee
        at (-a, -b, -c); None for "delta_prime".
    """

    a: Fraction
    b: Fraction
    c: tuple[Fraction, ...]
    basis: str
    subsets: tuple[tuple[int, ...], ...]
    generators: MonodromyTuple
    intersection_matrix: Matrix | None

    @property
    def field(self) -> RootOfUnityField:
        """The field of the matrices."""
        return self.generators.field

    @property
    def rank(self) -> int:
        """2^m, the rank of the system."""
        return self.generators.size


def _fc_conditions(a: Fraction, b: Fraction, c: tuple[Fraction, ...], goto: bool) -> None:
    """Raise ValidationError if the parameters break the conditions of the chosen source."""
    m = len(c)
    for size in range(m + 1):
        for subset in _combinations(m, size):
            s = sum((c[i - 1] for i in subset), Fraction(0))
            for name, value in (("a", a), ("b", b)):
                if (value - s).denominator == 1:
                    raise ValidationError(
                        f"{name} - sum of c_i over {set(subset) or '{}'} is an integer; the "
                        "irreducibility condition (Got14 Rem. 7.6, GK18 Prop. 2.6) fails"
                    )
    if not goto:
        return
    total = sum(c, Fraction(0))
    if any(ck.denominator == 1 for ck in c):
        raise ValidationError("some c_k is an integer; Got14 Rem. 7.6 needs c_k not in Z")
    if (2 * (a - total)).denominator == 1:
        raise ValidationError("a - sum c_k is in Z/2; Got14 Rem. 7.6 excludes it")
    if (a + b - total + Fraction(m + 1, 2)).denominator == 1:
        raise ValidationError(
            "a + b - sum c_k + (m + 1)/2 is an integer; Got14 Rem. 7.6 excludes it"
        )


def _combinations(m: int, size: int) -> list[tuple[int, ...]]:
    return list(itertools.combinations(range(1, m + 1), size))


def lauricella_fc_monodromy(
    a: object,
    b: object,
    c: Sequence[object],
    *,
    basis: str = "delta",
    field: RootOfUnityField | None = None,
    backend: str = "auto",
) -> LauricellaFCMonodromy:
    """The circuit matrices of the system E_C(a, b, c) of Lauricella's F_C in m = len(c) variables.

    The loops are Goto's (Got14, p. 7): base point (1/2m^2, ..., 1/2m^2); rho_k (k >= 1) a
    positive circle in x_k; rho_0 a positive loop around R(x) = 0 near (1/m^2, ..., 1/m^2). In
    Got14's convention (rho rho')_* = rho'_* o rho_*, so a word rho_(i_1) ... rho_(i_r) acts by
    M_(i_r) ... M_(i_1), and the columns of a matrix are the coordinates of the images of the
    basis vectors. With alpha = e^(2 pi i a), beta = e^(2 pi i b), gamma_k = e^(2 pi i c_k) and
    gamma_I the product of gamma_i over I, the bases are:

    - "delta": Got14's twisted cycles Delta_I, ordered by size of I then lexicographically, each
      a constant multiple of the series solution f_I (Fact 4.2, p. 7). M_k is diagonal with
      entry gamma_k^(-1) when k is in I and 1 otherwise (Cor. 5.5, p. 8), and
      M_0 = E - (beta - 1)(alpha - gamma_all)/(alpha beta) N H, N the matrix of ones and H the
      diagonal intersection matrix of Fact 4.2 (Cor. 5.9, p. 10), returned as
      intersection_matrix: M_i^T H M_i^vee = H, M_i^vee the matrices at (-a, -b, -c).
    - "delta_prime": Got14's basis Delta'_I = Delta P (p. 11), in which M'_0 = E - N_0 and
      M'_k = M_k + N_k (Cor. 6.3, p. 12). No intersection matrix is printed for it.
    - "gk18": the basis of GK18 Prop. 2.5 (p. 4), indexed by (i_1, ..., i_m) in {0, 1}^m with
      i_1 fastest, here the subset of the k with i_k = 1. M_k is G_k = ((1, -gamma_k^(-1)),
      (0, gamma_k^(-1))) in the k-th tensor factor, M_0 = E - N_0 with N_0 non-zero only in
      its last row, and the printed H satisfies M_i^T H M_i^vee = H.

    The relations rho_i rho_j = rho_j rho_i (i, j >= 1) and (rho_0 rho_k)^2 = (rho_k rho_0)^2
    hold (Got14 Thm 5.2, p. 8), and Ter18 Thm 1.1 (p. 3) adds the commutations that complete a
    presentation. The loop at infinity is not returned: Got14 gives only its eigenvalues for
    m >= 2 (Rem. 5.10, p. 10).

    Parameters
    ----------
    a, b : rational
        The parameters a and b.
    c : sequence of rational
        c_1, ..., c_m, m >= 1.
    basis : str
        One of :data:`FC_BASES`.
    field : RootOfUnityField, optional
        The field; by default the one of RootOfUnityField.for_exponents for 2a, 2b, 2c_k.
    backend : str
        The backend of the returned tuple; see :class:`MonodromyTuple`.

    Raises
    ------
    ValidationError
        If a parameter is not rational, c is empty, the basis is unknown, the field has no
        image of some alpha, beta, gamma_k, or the parameters break the source's conditions:
        for the two Got14 bases those of Got14 Rem. 7.6 (p. 20), a - sum_I c_i,
        b - sum_I c_i, c_k not in Z, a - sum c_k not in Z/2 and a + b - sum c_k + (m + 1)/2
        not in Z; for "gk18" the first two, the condition of GK18 Prop. 2.6 (p. 5).
    """
    if basis not in FC_BASES:
        raise ValidationError(f"basis must be one of {FC_BASES}, got {basis!r}")
    fa, fb = _as_fraction(a, "a"), _as_fraction(b, "b")
    fc = tuple(_as_fraction(x, "c_k") for x in c)
    m = len(fc)
    if m < 1:
        raise ValidationError("c must have at least one entry")
    _fc_conditions(fa, fb, fc, goto=basis != "gk18")
    if field is None:
        field = RootOfUnityField.for_exponents([2 * fa, 2 * fb] + [2 * x for x in fc])
    p = field.prime
    al, be = field.exp_2pi_i(fa), field.exp_2pi_i(fb)
    ga = [field.exp_2pi_i(x) for x in fc]

    def inv(x: int) -> int:
        return pow(x % p, -1, p)

    def gprod(subset: Iterable[int]) -> int:
        out = 1
        for i in subset:
            out = out * ga[i - 1] % p
        return out

    full = tuple(range(1, m + 1))
    g_all = gprod(full)
    n = 2**m
    if basis == "gk18":
        subsets = tuple(tuple(k + 1 for k in range(m) if index >> k & 1) for index in range(n))
    else:
        subsets = tuple(s for size in range(m + 1) for s in _combinations(m, size))
    position = {s: i for i, s in enumerate(subsets)}
    eye = _identity(n)
    gens: list[list[list[int]]] = []
    h_matrix: list[list[int]] | None = None

    if basis in ("delta", "delta_prime"):
        # Got14 Cor. 5.5 (p. 8): M_k diagonal.
        diag_k = [
            [
                [
                    (inv(ga[k - 1]) if (k in s and r == c_) else int(r == c_))
                    for c_, s in enumerate(subsets)
                ]
                for r in range(n)
            ]
            for k in full
        ]
        if basis == "delta":
            # Got14 Fact 4.2 (p. 7): the diagonal intersection matrix.
            denom = 1
            for g in ga:
                denom = denom * (g - 1) % p
            denom = denom * (al - g_all) % p * (be - 1) % p
            hd = []
            for s in subsets:
                gs = gprod(s)
                num = gprod(j for j in full if j not in s) * (al - gs) % p * (be - gs) % p
                hd.append((-1) ** len(s) * num * inv(denom) % p)
            h_matrix = [[hd[r] if r == c_ else 0 for c_ in range(n)] for r in range(n)]
            # Got14 Cor. 5.9 (p. 10): M_0 = E - coef N H.
            coef = (be - 1) * (al - g_all) % p * inv(al * be) % p
            m0 = [[(int(r == c_) - coef * hd[c_]) % p for c_ in range(n)] for r in range(n)]
            gens = [m0] + diag_k
        else:
            # Got14 Cor. 6.3 (p. 12): M'_0 = E - N_0, N_0 non-zero only in the column of the
            # empty set; M'_k = M_k + N_k, N_k with entry 1 at (I' - {k}, I') for k in I'.
            m0 = [row[:] for row in eye]
            for s in subsets:
                if s == full:
                    entry = (al - g_all) * (be - g_all) % p * inv(al * be % p * g_all) % p
                else:
                    entry = (inv(gprod(s)) + (-1) ** (m - len(s)) * g_all * inv(al * be)) % p
                m0[position[s]][position[()]] = (m0[position[s]][position[()]] - entry) % p
            gens = [m0]
            for k, mk in zip(full, diag_k, strict=True):
                mk = [row[:] for row in mk]
                for s in subsets:
                    if k in s:
                        rest = tuple(i for i in s if i != k)
                        mk[position[rest]][position[s]] = (mk[position[rest]][position[s]] + 1) % p
                gens.append(mk)
    else:
        # GK18 Prop. 2.5 (p. 4).
        bits = [tuple(int(k in s) for k in full) for s in subsets]
        for k in range(m):
            gk = [[1, -inv(ga[k]) % p], [0, inv(ga[k])]]
            mk = [
                [
                    (
                        gk[bits[r][k]][bits[c_][k]]
                        if all(bits[r][j] == bits[c_][j] for j in range(m) if j != k)
                        else 0
                    )
                    for c_ in range(n)
                ]
                for r in range(n)
            ]
            gens.append(mk)
        sign_n = (-1) ** m
        v = []
        for bit in bits:
            if not any(bit):
                v.append(sign_n * (al - 1) * (be - 1) % p * g_all % p * inv(al * be) % p)
            else:
                size = sum(bit)
                on = gprod(k + 1 for k in range(m) if bit[k])
                off = gprod(k + 1 for k in range(m) if not bit[k])
                v.append(
                    (-1) ** (m + size)
                    * (al * be + (-1) ** size * on)
                    % p
                    * off
                    % p
                    * inv(al * be)
                    % p
                )
        m0 = [row[:] for row in eye]
        m0[n - 1] = [(m0[n - 1][c_] - v[c_]) % p for c_ in range(n)]
        gens = [m0] + gens
        h_matrix = []
        for bi in bits:
            row = []
            for bj in bits:
                meet = [x * y for x, y in zip(bi, bj, strict=True)]
                entry = 1
                if not any(meet):
                    for k in range(m):
                        entry = (
                            entry
                            * pow(-ga[k] % p, bj[k], p)
                            * pow((1 - ga[k]) % p, 1 - bi[k] - bj[k], p)
                            % p
                        )
                    entry = entry * (al - 1) % p * inv(al - g_all) % p
                else:
                    on = gprod(k + 1 for k in range(m) if meet[k])
                    entry = (
                        (al * be + (-1) ** sum(meet) * on) % p * inv((al - g_all) * (be - 1)) % p
                    )
                    for k in range(m):
                        entry = entry * pow(-ga[k] % p, bj[k] * (1 - bi[k]), p) % p
                        entry = entry * pow((1 - ga[k]) % p, (1 - bi[k]) * (1 - bj[k]), p) % p
                row.append(entry)
            h_matrix.append(row)

    generators = MonodromyTuple(field, gens, backend=backend)
    h = None if h_matrix is None else tuple(tuple(r) for r in h_matrix)
    return LauricellaFCMonodromy(fa, fb, fc, basis, subsets, generators, h)
