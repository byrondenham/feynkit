"""
Lauricella's F_C and the banana integral, evaluated in two independent ways.

All results are floating-point evidence at the stated precision, with an error
estimate that is a heuristic, never a proof. Two things are provided.

**The series.** :func:`lauricella_fc` sums

    F_C(a, b; c; x) = sum_n (a)_|n| (b)_|n| prod_k x_k^(n_k) / ((c_k)_(n_k) n_k!),

over n in N_0^K, in its region of convergence sum_k sqrt(|x_k|) < 1 (Lauricella,
Rend. Circ. Mat. Palermo 7 (1893) 111-158; the region is stated in Bonisch, Duhr,
Fischbach, Klemm and Nega, arXiv:2108.05310, Eqs. (C.1) and (C.5)). The terms of
total degree t are the convolution of the one-variable sequences
x_k^n / ((c_k)_n n!), so each degree costs O(K t) multiplications, and the
sum is taken in increasing degree until a tail estimate falls below the
requested precision.

**The banana integral.** For N = L + 1 propagators, a Euclidean external
momentum p > 0, s = D/2 and powers nu_i > 0,

    I = int prod_(l=1)^L d^D k_l / pi^s  prod_(i=1)^N (q_i^2 + m_i^2)^(-nu_i),

with q_1 + ... + q_N = p. :func:`banana_series` evaluates it as the sum of the
2^N - 1 terms of the expansion of Brunello, Flieger, Goto, Matsubara-Heo and
Takayama, arXiv:2611.27546, Thm 5.2 (Eqs. (5.1), (5.9), (5.10)), which appeared
earlier in Bonisch et al., arXiv:2108.05310, Eq. (5.18), and for the sunrise in
Kalmykov and Kniehl, arXiv:1612.06637, Eq. (2.9); it is valid for
m_1 + ... + m_N < p. :func:`banana_bessel` evaluates it as the one-dimensional
integral

    I = 2^(-s) p^(1-s) int_0^oo x^s J_(s-1)(p x)
        prod_i (2 / Gamma(nu_i)) (x / (2 m_i))^(nu_i - s) K_(nu_i - s)(m_i x) dx,

which follows from the Schwinger representation of each propagator and the
radial Fourier transform (see ``docs/design/2026-11-30-lauricella-fc.md``). The two
share no code, so their agreement tests the published series. The constants of
the integral, and the continuation of the series in the powers nu_i, are set out
in the design note.

Conditions (each checked, with a :class:`~feynkit.core.exceptions.ValidationError`
that names the failure):

- the series: nu_k - s is not an integer for any k (the Gamma functions of the
  coefficients and the parameters c_k = 1 +- (nu_k - s) would have poles), the
  parameter a of each term is not a non-positive integer, and
  m_1 + ... + m_N < p;
- the integral: s > 0, and s - sum_i max(s - nu_i, 0) > 0, which is the
  condition for convergence at x = 0.

Where both apply, the two agree with I. Outside the region of the series, or
where the integral at x = 0 diverges, the other may still be used.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, TypeAlias

import mpmath as mp

from feynkit.core.exceptions import ComputationError, ValidationError

__all__ = [
    "BananaTerm",
    "BananaValue",
    "FcValue",
    "banana_bessel",
    "banana_series",
    "banana_terms",
    "lauricella_fc",
]

Num: TypeAlias = Any
"""An mpmath number (mpf or mpc); mpmath has no type stubs."""

Scalar: TypeAlias = int | float | str | Fraction | Num
"""A number that mpmath accepts. A float is taken exactly as given."""

_GUARD = 12
"""Digits beyond the requested precision at which every sum is carried."""


@dataclass(frozen=True)
class FcValue:
    """A value of F_C with the degree used and an error estimate.

    Attributes
    ----------
    value
        The partial sum of all terms of total degree at most ``degree``.
    degree
        The highest total degree summed.
    error
        An estimate of the absolute error: the geometric tail estimate of the
        discarded terms plus the rounding of the working precision on the sum
        of the absolute values of the terms. A heuristic, not a rigorous bound.
    """

    value: Num
    degree: int
    error: Num


@dataclass(frozen=True)
class BananaValue:
    """A value of the banana integral with an error estimate.

    Attributes
    ----------
    value
        The value of I.
    error
        An estimate of the absolute error; heuristic, see :class:`FcValue`.
    method
        ``"series"`` or ``"bessel"``.
    """

    value: Num
    error: Num
    method: str


@dataclass(frozen=True)
class BananaTerm:
    """One of the 2^N - 1 terms of the series for the banana integral.

    With y_k = m_k^2 / p^2, J the ``subset`` and R its complement (non-empty),
    the term is

        (p^2)^(p_exponent) * coefficient * prod_(j in J) y_j^(exponents[j])
            * F_C(a, b; c; -y).

    Attributes
    ----------
    subset
        J, as increasing 0-based indices of the propagators.
    coefficient
        Gamma(a) / Gamma(1 - b) * prod_(j in J) Gamma(nu_j - s) / Gamma(nu_j)
        * prod_(k in R) Gamma(s - nu_k) / Gamma(nu_k).
    exponents
        The exponent of y_k, one per propagator: s - nu_k for k in J, else 0.
    p_exponent
        The exponent of p^2 in front: L s - sum_i nu_i.
    a, b
        a = nu_R - (|R| - 1) s and b = 1 + nu_R - |R| s, nu_R = sum_(k in R) nu_k.
    c
        c_k = 1 - nu_k + s for k in J and 1 + nu_k - s for k in R.
    argument
        The arguments of F_C, -y_k.
    fc
        The F_C value, to the precision of the call.
    value
        The whole term, with its error estimate in ``error``.
    error
        The absolute error estimate of ``value``.
    """

    subset: tuple[int, ...]
    coefficient: Num
    exponents: tuple[Num, ...]
    p_exponent: Num
    a: Num
    b: Num
    c: tuple[Num, ...]
    argument: tuple[Num, ...]
    fc: FcValue
    value: Num
    error: Num


# ---------------------------------------------------------------------------
# validation helpers


def _to_mp(x: object, name: str) -> Num:
    try:
        return mp.mpmathify(x)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} is not a number mpmath accepts: {x!r}") from exc


def _is_nonpositive_integer(x: Num) -> bool:
    return bool(mp.im(x) == 0 and mp.isint(mp.re(x)) and mp.re(x) <= 0)


def _real(x: object, name: str) -> Num:
    v = _to_mp(x, name)
    if isinstance(v, mp.mpc) and v.imag != 0 or not mp.isfinite(v):
        raise ValidationError(f"{name} must be a finite real number, got {x!r}")
    return mp.mpf(mp.re(v))


def _check_precision(precision: int) -> None:
    if not isinstance(precision, int) or isinstance(precision, bool) or precision < 1:
        raise ValidationError(
            f"precision must be a positive integer number of digits, got {precision!r}"
        )


# ---------------------------------------------------------------------------
# F_C


def lauricella_fc(
    a: Scalar,
    b: Scalar,
    c: Sequence[Scalar],
    x: Sequence[Scalar],
    *,
    precision: int = 30,
    max_degree: int = 4000,
) -> FcValue:
    """Evaluate Lauricella's F_C(a, b; c_1, ..., c_K; x_1, ..., x_K) by its series.

    F_C = sum_n (a)_|n| (b)_|n| prod_k x_k^(n_k) / ((c_k)_(n_k) n_k!) over
    n in N_0^K, which converges when sum_k sqrt(|x_k|) < 1, whatever a, b and c
    (Bonisch, Duhr, Fischbach, Klemm and Nega, arXiv:2108.05310, Eq. (C.5)). The
    terms of total degree t are (a)_t (b)_t times the degree-t coefficient of the
    product of the one-variable series sum_n x_k^n / ((c_k)_n n!), so the sum is
    one convolution per variable and degree.

    The sum is extended, doubling the degree, until the estimated tail is below
    10^(-precision) times the sum, or ``max_degree`` is reached. The tail is
    estimated from the last ratio of consecutive absolute terms, bounded below
    by the asymptotic ratio (sum_k sqrt(|x_k|))^2, as a geometric series. That
    is a heuristic estimate; the result is floating-point evidence, not a proof.

    Parameters
    ----------
    a, b
        The two upper parameters; any numbers, including non-positive integers,
        for which the series terminates.
    c
        The K lower parameters, none a non-positive integer.
    x
        The K arguments, real or complex, with sum_k sqrt(|x_k|) < 1.
    precision
        Decimal digits asked for. The sums are carried at ``precision`` + 12 digits, and
        at more when the terms cancel so that the rounding would exceed 10^(-precision) of
        the sum (up to 4000 extra digits, then ``ComputationError``).
    max_degree
        The highest total degree tried.

    Returns
    -------
    FcValue
        The value, the degree used and the error estimate.

    Raises
    ------
    ValidationError
        For no variables, lists of different length, a c_k that is a
        non-positive integer, or a point outside sum_k sqrt(|x_k|) < 1.
    ComputationError
        If ``max_degree`` is reached before the tail estimate is small enough, or the
        cancellation needs more than 4000 extra digits.
    """
    _check_precision(precision)
    if max_degree < 1:
        raise ValidationError(f"max_degree must be at least 1, got {max_degree}")
    if len(c) != len(x) or len(x) == 0:
        raise ValidationError(
            f"c and x need the same positive number of entries, got {len(c)} and {len(x)}"
        )

    def parse() -> tuple[Num, Num, list[Num], list[Num]]:
        av = _to_mp(a, "a")
        bv = _to_mp(b, "b")
        cv = [_to_mp(ck, f"c[{k}]") for k, ck in enumerate(c)]
        xv = [_to_mp(xk, f"x[{k}]") for k, xk in enumerate(x)]
        for k, ck in enumerate(cv):
            if _is_nonpositive_integer(ck):
                raise ValidationError(f"c[{k}] = {ck} is a non-positive integer")
        rho_root = mp.fsum(mp.sqrt(abs(xk)) for xk in xv)
        if not rho_root < 1:
            raise ValidationError(
                "x is outside the region of convergence: sum of sqrt(|x_k|) = "
                f"{mp.nstr(rho_root, 8)} is not below 1"
            )
        return av, bv, cv, xv

    return _fc_adaptive(parse, precision, max_degree)


class _Shortfall(Exception):
    """Rounding at the working precision exceeds the tolerance; carries the digits to add."""

    def __init__(self, digits: int) -> None:
        super().__init__(digits)
        self.digits = digits


_MAX_EXTRA_DIGITS = 4000
"""The most digits added to the working precision to beat cancellation in the sum."""


def _fc_adaptive(
    parse: Callable[[], tuple[Num, Num, list[Num], list[Num]]],
    precision: int,
    max_degree: int,
) -> FcValue:
    """Sum F_C, raising the working precision until the rounding is below the tolerance.

    ``parse`` makes the parameters at the working precision in force when it is
    called, so that numbers given as strings are read afresh at each attempt.
    """
    extra = 0
    while True:
        with mp.workdps(precision + _GUARD + extra):
            av, bv, cv, xv = parse()
            rho = mp.fsum(mp.sqrt(abs(xk)) for xk in xv) ** 2
            try:
                return _fc_sum(av, bv, cv, xv, rho, precision, max_degree)
            except _Shortfall as short:
                extra += short.digits
        if extra > _MAX_EXTRA_DIGITS:
            raise ComputationError(
                f"F_C: cancellation between the terms needs more than {_MAX_EXTRA_DIGITS} "
                "extra digits of working precision"
            )


def _fc_sum(
    a: Num,
    b: Num,
    c: list[Num],
    x: list[Num],
    rho: Num,
    precision: int,
    max_degree: int,
) -> FcValue:
    """The doubling loop of :func:`lauricella_fc`, at the working precision of the caller.

    Raises :class:`_Shortfall` when the rounding error exceeds the tolerance.
    """
    tol = mp.mpf(10) ** (-precision)
    eps = mp.mpf(10) ** (-(mp.mp.dps - 2))
    degree = min(16, max_degree)
    while True:
        terms = _fc_terms(a, b, c, x, degree)
        total = mp.fsum(terms)
        absterms = [abs(t) for t in terms]
        abssum = mp.fsum(absterms)
        # ratio of the last non-zero absolute terms, never below the asymptotic one
        ratio = rho
        nz = [i for i, t in enumerate(absterms) if t != 0]
        if len(nz) >= 2 and nz[-1] == degree and nz[-2] == degree - 1:
            ratio = max(ratio, absterms[-1] / absterms[-2])
        tail = absterms[-1] * ratio / (1 - ratio) if ratio < 1 else mp.inf
        rounding = eps * abssum * (degree + 8)  # the recurrences accumulate ~ degree roundings
        error = tail + rounding
        # a polynomial (terminating) series has exact zero terms from some degree on
        terminated = absterms[-1] == 0 and degree >= 2 and absterms[-2] == 0 and absterms[-3] == 0
        if terminated:
            error = rounding
        if terminated or tail <= tol * abs(total) or (total == 0 and tail <= tol * abssum):
            if total != 0 and rounding > tol * abs(total):
                # cancellation: the working precision cannot deliver the digits asked for
                shortfall = int(mp.ceil(mp.log10(rounding / (tol * abs(total))))) + 3
                raise _Shortfall(shortfall)
            return FcValue(total, degree, error)
        if degree >= max_degree:
            raise ComputationError(
                f"F_C: tail estimate {mp.nstr(tail, 3)} still above the tolerance at the "
                f"maximal degree {max_degree}; the point is too close to the boundary "
                "of the region, raise max_degree"
            )
        degree = min(2 * degree, max_degree)


def _fc_terms(
    a: Num,
    b: Num,
    c: list[Num],
    x: list[Num],
    degree: int,
) -> list[Num]:
    """The terms of total degree 0, ..., degree."""
    conv: list[Num] = [mp.mpf(1)] + [mp.mpf(0)] * degree
    for ck, xk in zip(c, x, strict=True):
        u = [mp.mpf(1)]
        for n in range(1, degree + 1):
            u.append(u[-1] * xk / ((ck + n - 1) * n))
        conv = [mp.fsum(conv[i] * u[t - i] for i in range(t + 1)) for t in range(degree + 1)]
    terms: list[Num] = []
    pa: Num = mp.mpf(1)
    for t in range(degree + 1):
        terms.append(pa * conv[t])
        pa = pa * (a + t) * (b + t)
    return terms


# ---------------------------------------------------------------------------
# banana: inputs


def _banana_inputs(
    nu: Sequence[Scalar], masses: Sequence[Scalar], p: Scalar, s: Scalar
) -> tuple[list[Num], list[Num], Num, Num]:
    if len(nu) != len(masses) or len(nu) == 0:
        raise ValidationError(
            f"nu and masses need the same positive number of entries, got {len(nu)} and {len(masses)}"
        )
    nuv = [_real(v, f"nu[{k}]") for k, v in enumerate(nu)]
    mv = [_real(v, f"masses[{k}]") for k, v in enumerate(masses)]
    pv = _real(p, "p")
    sv = _real(s, "s")
    for k, v in enumerate(nuv):
        if not v > 0:
            raise ValidationError(f"nu[{k}] = {v} must be positive")
    for k, v in enumerate(mv):
        if not v > 0:
            raise ValidationError(f"masses[{k}] = {v} must be positive")
    if not pv > 0:
        raise ValidationError(f"p = {pv} must be positive (Euclidean momentum)")
    return nuv, mv, pv, sv


# ---------------------------------------------------------------------------
# banana: the series


def banana_terms(
    nu: Sequence[Scalar],
    masses: Sequence[Scalar],
    p: Scalar,
    s: Scalar,
    *,
    precision: int = 30,
    max_degree: int = 4000,
) -> list[BananaTerm]:
    """The 2^N - 1 terms of the F_C series of the banana integral.

    For the propagators 0, ..., N - 1 with powers ``nu``, masses ``masses``,
    Euclidean external momentum ``p`` and s = D/2, y_k = m_k^2 / p^2 and each
    proper subset J of the propagators (J = all is the term whose coefficient
    contains 1/Gamma(0), which vanishes and is absent), with R the complement:

        (p^2)^(L s - nu_tot) Gamma(a) / Gamma(1 - b)
          * prod_(j in J) Gamma(nu_j - s) / Gamma(nu_j) * y_j^(s - nu_j)
          * prod_(k in R) Gamma(s - nu_k) / Gamma(nu_k)
          * F_C(a, b; c; -y),

    with a, b and c as in :class:`BananaTerm`. This is the expansion of
    Brunello et al., arXiv:2611.27546, Thm 5.2, Eq. (5.9) with the coefficients
    of Eq. (5.10) and the functions of Eq. (5.1), at x_0 = -p^2 and x_i = m_i^2,
    where the phases cancel; I = (the integral of the paper) / prod_i Gamma(nu_i).
    See the design note for the comparison term by term.

    Conditions: m_1 + ... + m_N < p (the region of F_C); nu_k - s not an integer
    for any k; the parameter a of each term not a non-positive integer.

    Returns
    -------
    list[BananaTerm]
        The terms, ordered by size of J and then lexicographically.

    Raises
    ------
    ValidationError
        When a condition fails, or an input is not a real number with nu_i, m_i,
        p > 0.
    ComputationError
        If an F_C sum does not converge to the precision within ``max_degree``.
    """
    _check_precision(precision)
    with mp.workdps(precision + 2 * _GUARD):
        nuv, mv, pv, sv = _banana_inputs(nu, masses, p, s)
        n = len(nuv)
        if not sum(mv) < pv:
            raise ValidationError(
                f"the series needs m_1 + ... + m_N < p, got {mp.nstr(sum(mv), 8)} and {mp.nstr(pv, 8)}"
            )
        for k, v in enumerate(nuv):
            if mp.isint(v - sv):
                raise ValidationError(
                    f"nu[{k}] - s = {mp.nstr(v - sv, 8)} is an integer: the Gamma functions "
                    "of the coefficients and the parameter c_k have poles there"
                )
        y = [(m / pv) ** 2 for m in mv]
        loops = n - 1
        p_exp = loops * sv - mp.fsum(nuv)
        out: list[BananaTerm] = []
        for r in range(n):
            for subset in itertools.combinations(range(n), r):
                out.append(_banana_term(subset, nuv, y, pv, sv, p_exp, precision, max_degree))
        return out


def _banana_term(
    subset: tuple[int, ...],
    nu: list[Num],
    y: list[Num],
    p: Num,
    s: Num,
    p_exp: Num,
    precision: int,
    max_degree: int,
) -> BananaTerm:
    n = len(nu)
    inside = set(subset)
    rest = [k for k in range(n) if k not in inside]
    nu_r = mp.fsum(nu[k] for k in rest)
    a = nu_r - (len(rest) - 1) * s
    b = 1 + nu_r - len(rest) * s
    if _is_nonpositive_integer(a):
        raise ValidationError(
            f"the parameter a = {mp.nstr(a, 8)} of the term with J = {subset} is a "
            "non-positive integer, where Gamma(a) has a pole"
        )
    c = tuple((1 - nu[k] + s) if k in inside else (1 + nu[k] - s) for k in range(n))
    coefficient = mp.gamma(a) * mp.rgamma(1 - b)
    for k in range(n):
        g = mp.gamma(nu[k] - s) if k in inside else mp.gamma(s - nu[k])
        coefficient *= g / mp.gamma(nu[k])
    exponents = tuple((s - nu[k]) if k in inside else mp.mpf(0) for k in range(n))
    prefactor = p ** (2 * p_exp) * coefficient
    for k in subset:
        prefactor *= y[k] ** exponents[k]
    argument = tuple(-yk for yk in y)
    fc = _fc_adaptive(lambda: (a, b, list(c), list(argument)), precision, max_degree)
    return BananaTerm(
        subset=subset,
        coefficient=coefficient,
        exponents=exponents,
        p_exponent=p_exp,
        a=a,
        b=b,
        c=c,
        argument=argument,
        fc=fc,
        value=prefactor * fc.value,
        error=abs(prefactor) * fc.error,
    )


def banana_series(
    nu: Sequence[Scalar],
    masses: Sequence[Scalar],
    p: Scalar,
    s: Scalar,
    *,
    precision: int = 30,
    max_degree: int = 4000,
) -> BananaValue:
    """The banana integral as the sum of the F_C terms of :func:`banana_terms`.

    The error estimate is the sum of the term errors plus the rounding of the
    working precision on the sum of the absolute values of the terms, which
    shows cancellation between terms. Arguments, conditions and exceptions as
    for :func:`banana_terms`. Floating-point evidence at ``precision`` digits,
    not a proof.
    """
    terms = banana_terms(nu, masses, p, s, precision=precision, max_degree=max_degree)
    with mp.workdps(precision + 2 * _GUARD):
        total = mp.fsum(t.value for t in terms)
        err = mp.fsum(t.error for t in terms)
        err += mp.mpf(10) ** (-(mp.mp.dps - 2)) * mp.fsum(abs(t.value) for t in terms)
        return BananaValue(total, err, "series")


# ---------------------------------------------------------------------------
# banana: the integral


def banana_bessel(
    nu: Sequence[Scalar],
    masses: Sequence[Scalar],
    p: Scalar,
    s: Scalar,
    *,
    precision: int = 30,
) -> BananaValue:
    """The banana integral as a one-dimensional integral of Bessel functions.

    I = 2^(-s) p^(1-s) int_0^oo x^s J_(s-1)(p x)
        prod_i (2 / Gamma(nu_i)) (x / (2 m_i))^(nu_i - s) K_(nu_i - s)(m_i x) dx.

    The integrand decays like exp(-(m_1 + ... + m_N) x) and oscillates with
    period 2 pi / p, so the integral is cut at X where the decay reaches the
    precision + 6 digits and split at the spacing pi / p of the zeros of the
    Bessel function J. The first piece, with the power singularity at x = 0,
    is done by mpmath's tanh-sinh quadrature and the others by Gauss-Legendre.
    The error estimate is the sum of mpmath's quadrature error estimates plus a
    tail estimate, the envelope of the integrand at X from the leading
    asymptotics of the Bessel functions divided by m_1 + ... + m_N. Both are
    heuristics, not bounds.

    There is no restriction on p relative to the masses. Conditions: s > 0, and
    s - sum_i max(s - nu_i, 0) > 0, which is convergence at x = 0: by DLMF
    10.7.3, 10.27.3 and 10.30.2-3 the integrand there is of order
    x^(2 s - 1 + 2 sum_i min(nu_i - s, 0)), times logarithms where nu_i = s.
    Where the momentum integral itself diverges and the one-dimensional
    integral converges, the latter is its analytic continuation in nu and s.

    Raises
    ------
    ValidationError
        When a condition fails, or an input is not a real number with nu_i, m_i,
        p > 0.
    """
    _check_precision(precision)
    with mp.workdps(precision + _GUARD):
        nuv, mv, pv, sv = _banana_inputs(nu, masses, p, s)
        if not sv > 0:
            raise ValidationError(f"s = {sv} must be positive")
        deficit = mp.fsum(max(sv - v, mp.mpf(0)) for v in nuv)
        if not sv - deficit > 0:
            raise ValidationError(
                "the integral diverges at x = 0: need s - sum_i max(s - nu_i, 0) > 0, got "
                f"{mp.nstr(sv - deficit, 8)}"
            )
        msum = mp.fsum(mv)
        # power of x in the integrand at large x: s - 1/2 + sum_i (nu_i - s - 1/2)
        gamma_pow = sv - mp.mpf(1) / 2 + mp.fsum(v - sv - mp.mpf(1) / 2 for v in nuv)
        target = mp.log(10) * (precision + 6)
        big_x = target / msum
        for _ in range(4):
            big_x = (
                target + max(gamma_pow, mp.mpf(0)) * mp.log(max(big_x * msum, mp.mpf(2)))
            ) / msum

        def integrand(x: Num) -> Num:
            out = x**sv * mp.besselj(sv - 1, pv * x)
            for nk, mk in zip(nuv, mv, strict=True):
                out *= 2 / mp.gamma(nk) * (x / (2 * mk)) ** (nk - sv) * mp.besselk(nk - sv, mk * x)
            return out

        step = mp.pi / pv
        pieces = int(big_x / step) + 2
        points = [k * step for k in range(pieces + 1)]
        total = mp.mpf(0)
        qerr = mp.mpf(0)
        for i, (lo, hi) in enumerate(zip(points[:-1], points[1:], strict=True)):
            # tanh-sinh on the piece with the endpoint singularity, Gauss-Legendre elsewhere
            method = "tanh-sinh" if i == 0 else "gauss-legendre"
            val, e = mp.quad(integrand, [lo, hi], error=True, method=method)
            total += val
            qerr += e
        x_end = points[-1]
        envelope = x_end**sv * mp.sqrt(2 / (mp.pi * pv * x_end))
        for nk, mk in zip(nuv, mv, strict=True):
            envelope *= (
                2
                / mp.gamma(nk)
                * (x_end / (2 * mk)) ** (nk - sv)
                * mp.sqrt(mp.pi / (2 * mk * x_end))
                * mp.exp(-mk * x_end)
            )
        tail = abs(envelope) / msum
        scale = 2 ** (-sv) * pv ** (1 - sv)
        return BananaValue(scale * total, scale * (qerr + tail), "bessel")
